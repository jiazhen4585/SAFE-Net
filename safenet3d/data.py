"""MR-ART public cohort manifests and volume preprocessing."""

import csv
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
    """Index downloaded MR-ART v1.0.2 scans locally without a study split."""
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
