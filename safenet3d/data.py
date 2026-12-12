"""MR-ART public cohort manifests and volume preprocessing."""

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import random

import nibabel as nib
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, Sampler


MODEL_SHAPE = (32, 224, 224)
ACQUISITIONS = {"STAND": "standard", "HM1": "headmotion1", "HM2": "headmotion2"}
MANIFEST_FIELDS = ("fold", "split", "subject_id", "condition", "path")


@dataclass(frozen=True)
class Volume:
    subject: str
    condition: str
    path: Path

    @property
    def label(self):
        return int(self.condition != "STAND")


def write_manifest(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def prepare_public_manifest(root, output):
    """Resolve the archived participant folds against an MR-ART v1.0.2 checkout."""
    expected = Path(__file__).with_name("mrart_folds.csv")
    with expected.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    paths_by_name = defaultdict(list)
    for path in root.rglob("*_T1w.nii.gz"):
        paths_by_name[path.name].append(path.resolve())
    for row in rows:
        acquisition = ACQUISITIONS[row["condition"]]
        name = f"{row['subject_id']}_acq-{acquisition}_T1w.nii.gz"
        matches = paths_by_name[name]
        if len(matches) != 1:
            raise ValueError(f"Expected one MR-ART file named {name}; found {len(matches)} under {root}")
        row["path"] = matches[0]
    write_manifest(output, rows)


def read_fold(path, fold):
    splits = defaultdict(list)
    subject_roles = {}
    seen_scans = set()
    seen_paths = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(MANIFEST_FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError(f"Manifest must contain the columns {', '.join(MANIFEST_FIELDS)}")
        for row in reader:
            if int(row["fold"]) != fold:
                continue
            role, subject, condition = (row[key].strip() for key in ("split", "subject_id", "condition"))
            if role not in ("train", "val", "test") or not subject or condition not in ACQUISITIONS:
                raise ValueError(f"Invalid role, subject or acquisition in manifest row {reader.line_num}")
            previous = subject_roles.setdefault(subject, role)
            if previous != role:
                raise ValueError(f"Participant {subject} appears in both {previous} and {role} in fold {fold}")
            identity = subject, condition
            scan_path = (path.parent / row["path"]).resolve()
            if identity in seen_scans or scan_path in seen_paths:
                raise ValueError(f"Duplicate scan or NIfTI path in fold {fold}: {identity}")
            seen_scans.add(identity)
            seen_paths.add(scan_path)
            splits[role].append(Volume(subject, condition, scan_path))
    if not splits:
        raise ValueError(f"No records for fold {fold} in {path}")
    return splits


def read_volume(path):
    """Use stored array order, full-volume population z-score and area resizing."""
    source = nib.load(str(path))
    if len(source.shape) != 3:
        raise ValueError(f"Expected a scalar 3D NIfTI volume: {path}")
    array = source.get_fdata(dtype=np.float32).transpose(2, 1, 0)
    if not np.isfinite(array).all():
        raise ValueError(f"Non-finite voxels in NIfTI volume: {path}")
    array = (array - array.mean()) / max(float(array.std()), 1e-8)
    tensor = torch.from_numpy(np.ascontiguousarray(array))[None, None]
    return F.interpolate(tensor, size=MODEL_SHAPE, mode="area").squeeze(0)


class VolumeDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        return read_volume(row.path), row.label, row.subject, row.condition


class BalancedBatchSampler(Sampler):
    def __init__(self, records, batch_size):
        if batch_size < 2 or batch_size % 2:
            raise ValueError("MR-ART balanced batches require an even batch size of at least two")
        self.batch_size = batch_size
        self.standard = [index for index, row in enumerate(records) if row.label == 0]
        self.motion = [index for index, row in enumerate(records) if row.label == 1]
        self.batches = len(records) // batch_size
        if not self.standard or not self.motion or not self.batches:
            raise ValueError("One full training batch and both acquisition classes are required")

    def __len__(self):
        return self.batches

    def __iter__(self):
        half = self.batch_size // 2
        for _ in range(self.batches):
            batch = random.choices(self.standard, k=half) + random.choices(self.motion, k=half)
            random.shuffle(batch)
            yield batch
