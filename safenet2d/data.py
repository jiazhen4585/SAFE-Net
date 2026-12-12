"""Ped-ART input preparation and patient-separated fitting partitions."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, Sampler, get_worker_info


@dataclass(frozen=True)
class Slice:
    path: Path
    subject_id: str
    label: int
    index: int | None


def read_splits(manifest, sequence):
    """Read fixed patient-grouped splits without generating new study members."""
    manifest = Path(manifest)
    columns = {"sequence", "fold", "split", "subject_id", "path", "label"}
    folds = {}
    source_subject = {}
    slice_label = {}
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not columns.issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest requires columns {sorted(columns)}")
        for line, row in enumerate(reader, start=2):
            if row["sequence"] != sequence:
                continue
            fold, label = int(row["fold"]), int(row["label"])
            split, subject = row["split"], row["subject_id"].strip()
            index_text = (row.get("slice_index") or "").strip()
            index = int(index_text) if index_text else None
            if fold not in range(5) or label not in (0, 1) or split not in {"fit", "val", "test"}:
                raise ValueError(f"Invalid fold, label, or split on line {line}")
            if not subject or not row["path"].strip() or (index is not None and index < 0):
                raise ValueError(f"Invalid subject, input path, or slice index on line {line}")
            path = (manifest.parent / row["path"]).resolve()
            if source_subject.setdefault(path, subject) != subject:
                raise ValueError(f"One image or volume has multiple subject IDs on line {line}")
            if slice_label.setdefault((path, index), label) != label:
                raise ValueError(f"Conflicting labels for one slice on line {line}")
            partitions = folds.setdefault(fold, {"fit": [], "val": [], "test": []})
            partitions[split].append(Slice(path, subject, label, index))
    if not folds:
        raise ValueError(f"No {sequence} rows in {manifest}")

    outer_subjects = set()
    case_sets = []
    for fold, split_rows in folds.items():
        subjects, inputs = set(), set()
        for split, rows in split_rows.items():
            partition_subjects = {row.subject_id for row in rows}
            partition_inputs = {(row.path, row.index) for row in rows}
            if {row.label for row in rows} != {0, 1}:
                raise ValueError(f"Fold {fold} {split} must contain both classes")
            if subjects & partition_subjects or inputs & partition_inputs or len(partition_inputs) != len(rows):
                raise ValueError(f"Fold {fold} has overlapping or duplicate fit/val/test rows")
            subjects.update(partition_subjects)
            inputs.update(partition_inputs)
        test_subjects = {row.subject_id for row in split_rows["test"]}
        if outer_subjects & test_subjects:
            raise ValueError("A child appears in more than one outer test fold")
        outer_subjects.update(test_subjects)
        case_sets.append(subjects)
        if len(folds) == 5 and inputs != slice_label.keys():
            raise ValueError("Each complete five-fold partition must cover the same slices")
    if len(folds) == 5 and any(subjects != outer_subjects for subjects in case_sets):
        raise ValueError("Each complete five-fold partition must cover the same subjects")
    return folds


def partition_digest(rows, manifest):
    """Bind held-out evaluation to this fold without storing the input records."""
    root = Path(manifest).resolve().parent
    records = []
    for role, samples in rows.items():
        for sample in samples:
            path = sample.path
            if path.is_relative_to(root):
                path = path.relative_to(root)
            records.append((role, sample.subject_id, path.as_posix(),
                            -1 if sample.index is None else sample.index, sample.label))
    encoded = json.dumps(sorted(records), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def scaled_image(values):
    """Clip finite intensities at P2 and P98 and rescale to [0, 1]."""
    values = np.asarray(values, dtype=np.float32)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Expected nonempty MRI data with finite intensities")
    low, high = np.percentile(values, (2, 98))
    if high <= low:
        return np.zeros_like(values)
    return np.clip((values - low) / (high - low), 0, 1).astype(np.float32, copy=False)


def resize_slice(values, image_size):
    image = Image.fromarray(np.asarray(values, dtype=np.float32))
    image = image.resize((image_size, image_size), Image.Resampling.LANCZOS)
    return np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)


def open_axial_volume(path):
    """Read a 3D NIfTI whose stored final axis indexes axial slices."""
    volume = nib.load(path)
    if len(volume.shape) != 3:
        raise ValueError(f"Expected a scalar 3D NIfTI volume: {path}")
    if nib.aff2axcodes(volume.affine)[-1] not in {"S", "I"}:
        raise ValueError(f"The last stored axis must run inferior–superior for axial slices: {path}")
    return volume


def read_slice(path, index, image_size):
    path = Path(path)
    if path.name.lower().endswith((".nii", ".nii.gz")):
        volume = open_axial_volume(path)
        if index is None or not 0 <= index < volume.shape[-1]:
            raise ValueError(f"Expected a valid zero-based axial index for {path}")
        values = scaled_image(np.asarray(volume.dataobj[:, :, index]))
    else:
        if index is not None:
            raise ValueError(f"slice_index applies to NIfTI only: {path}")
        with Image.open(path) as image:
            values = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    return resize_slice(values, image_size)


def complete_volume_slices(path):
    """Prepare a shared set of nonblank stored axial planes for five models."""
    volume = open_axial_volume(path)
    mapped = scaled_image(volume.get_fdata(dtype=np.float32))
    indices = np.flatnonzero(np.any(mapped > 0, axis=(0, 1)))
    return indices, [np.rot90(mapped[:, :, index]) for index in indices]


def augment_slice(values):
    """S32 geometry, in the stated order and with float half-intensity fill."""
    image = Image.fromarray(values)
    width, height = image.size
    scale = random.uniform(0.75, 1.5)
    root_aspect = math.sqrt(1 + 0.15 * (scale - 1))
    size = (max(1, int(width * scale * root_aspect)), max(1, int(height * scale / root_aspect)))
    resized = image.resize(size, Image.Resampling.BICUBIC)
    canvas = Image.new("F", image.size, 0.5)
    canvas.paste(resized, ((width - size[0]) // 2, (height - size[1]) // 2))
    if random.random() < 0.5:
        canvas = canvas.rotate(random.randrange(-15, 15), Image.Resampling.BILINEAR, fillcolor=0.5)
    if random.random() < 0.5:
        canvas = ImageOps.mirror(canvas)
    return np.clip(np.asarray(canvas, dtype=np.float32), 0.0, 1.0)


def fitting_statistics(rows, image_size):
    count, total, square = 0, 0.0, 0.0
    for row in rows:
        values = read_slice(row.path, row.index, image_size).astype(np.float64)
        count += values.size
        total += values.sum()
        square += np.square(values).sum()
    mean = total / count
    std = math.sqrt(max(0, square / count - mean ** 2))
    if not math.isfinite(std) or std <= 0:
        raise ValueError("Fitting slices must have nonzero intensity variance")
    return float(mean), std


def model_input(values, mean, std):
    return torch.from_numpy(np.ascontiguousarray((values - mean) / std)).unsqueeze(0)


class SliceDataset(Dataset):
    def __init__(self, rows, image_size, normalization, *, augment=False):
        self.rows = rows
        self.image_size = image_size
        self.normalization = normalization
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        values = read_slice(row.path, row.index, self.image_size)
        if self.augment:
            values = augment_slice(values)
        return model_input(values, *self.normalization), row.label


class BalancedBatches(Sampler):
    """Shuffle class lists, cycle them, and draw equal class counts per batch."""

    def __init__(self, rows, batch_size, seed):
        if batch_size < 2 or batch_size % 2:
            raise ValueError("Fitting requires an even batch size of at least two")
        self.groups = [[i for i, row in enumerate(rows) if row.label == label] for label in (0, 1)]
        self.batch_size = batch_size
        self.num_batches = len(rows) // batch_size
        self.rng = np.random.RandomState(seed)
        if not self.num_batches or not all(self.groups):
            raise ValueError("Fitting requires at least one full balanced batch")

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        groups = [cycle(self.rng.permutation(group).tolist()) for group in self.groups]
        for _ in range(self.num_batches):
            batch = [next(group) for group in groups for _ in range(self.batch_size // 2)]
            self.rng.shuffle(batch)
            yield batch


def seed_worker(worker_id):
    seed = get_worker_info().dataset.worker_seed + worker_id
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
