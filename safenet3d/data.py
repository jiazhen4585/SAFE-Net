"""Index and preprocess adult MR-ART volumes."""

import csv
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset


MODEL_SHAPE = (32, 224, 224)
ACQUISITIONS = {"STAND": "standard", "HM1": "headmotion1", "HM2": "headmotion2"}
INDEX_FIELDS = ("subject_id", "condition", "path")
MANIFEST_FIELDS = ("fold", "split") + INDEX_FIELDS


@dataclass(frozen=True)
class Volume:
    subject: str
    condition: str
    path: Path

    @property
    def label(self):
        return int(self.condition != "STAND")


def write_manifest(path, rows, fields=MANIFEST_FIELDS):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def prepare_public_manifest(root, output):
    """Index downloaded MR-ART v1.0.2 scans without assigning folds."""
    root = Path(root)
    condition_for = {value: key for key, value in ACQUISITIONS.items()}
    rows, seen_scans, seen_paths = [], set(), set()
    for path in sorted(root.rglob("sub-*_acq-*_T1w.nii.gz")):
        match = re.fullmatch(r"(sub-[A-Za-z0-9]+)_acq-([A-Za-z0-9]+)_T1w\.nii\.gz", path.name)
        if not match or match[2] not in condition_for:
            continue
        subject, condition = match[1], condition_for[match[2]]
        if not path.is_file():
            raise ValueError(f"Missing local file for {path.name}")
        resolved = path.resolve()
        if (subject, condition) in seen_scans or resolved in seen_paths:
            raise ValueError(f"Duplicate MR-ART scan for {subject} and {condition}")
        seen_scans.add((subject, condition))
        seen_paths.add(resolved)
        rows.append(dict(subject_id=subject, condition=condition, path=resolved))
    if not rows:
        raise ValueError(f"No MR-ART T1w scans found under {root}")
    write_manifest(Path(output), rows, fields=INDEX_FIELDS)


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


def _prefilter(volume, target):
    """Low-pass each shrinking axis before area resampling (N, C, Z, Y, X)."""
    for axis, (size, output) in enumerate(zip(volume.shape[2:], target), start=2):
        if size <= output:
            continue
        # Public defaults in source voxels. Keep the kernel separable so
        # filtering a full-resolution scan does not require a 3D patch array.
        sigma = 0.5 * math.sqrt((size / output) ** 2 - 1.0)
        radius = math.ceil(3 * sigma)
        offsets = torch.arange(-radius, radius + 1, dtype=volume.dtype)
        weights = torch.softmax(-0.5 * (offsets / sigma).square(), dim=0)
        padding = [0] * 6
        pair = 2 * (4 - axis)
        padding[pair:pair + 2] = [radius, radius]
        padded = F.pad(volume, padding, mode="replicate")
        filtered = torch.zeros_like(volume)
        for offset, weight in enumerate(weights.tolist()):
            filtered.add_(padded.narrow(axis, offset, size), alpha=weight)
        volume = filtered
    return volume


def _resize_volume(volume):
    """Fit the axial plane to the target rectangle, then pad symmetrically."""
    depth, height, width = MODEL_SHAPE
    h, w = volume.shape[-2:]
    scale = min(height / h, width / w)
    new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    target = (depth, new_h, new_w)
    filtered = _prefilter(volume, target)
    resized = F.interpolate(filtered, size=target, mode="area")
    dh, dw = height - new_h, width - new_w
    return F.pad(resized, (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2), value=0.0)


def read_volume(path):
    """Load stored XYZ as ZYX, standardize, prefilter, resize and pad."""
    source = nib.load(str(path))
    if len(source.shape) != 3 or min(source.shape) < 1:
        raise ValueError(f"Expected a scalar 3D NIfTI volume: {path}")
    array = source.get_fdata(dtype=np.float32).transpose(2, 1, 0)
    if not np.isfinite(array).all():
        raise ValueError(f"Non-finite voxels in NIfTI volume: {path}")
    mean = float(array.mean(dtype=np.float64))
    std = float(array.std(dtype=np.float64))
    array = (array - mean) / max(std, 1e-8)
    tensor = torch.from_numpy(np.ascontiguousarray(array))[None, None]
    return _resize_volume(tensor).squeeze(0)


class VolumeDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        return read_volume(row.path), row.label, row.subject, row.condition
