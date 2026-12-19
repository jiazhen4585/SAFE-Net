"""Predict slice artifacts and combine five sequence-specific models for a volume."""

import hashlib
from pathlib import Path

import numpy as np
import torch

from .data import complete_volume_slices, model_input, read_slice, resize_slice
from .experiment import ARCHITECTURE, read_checkpoint


def bundled_checkpoints(sequence):
    """Return the five packaged weights in fold order after checking their bytes."""
    if sequence not in ("T1", "T2"):
        raise ValueError(f"Unknown sequence {sequence!r}")
    root = Path(__file__).resolve().parents[1]
    sums = root / "weights" / "SHA256SUMS"
    if not sums.is_file():
        raise FileNotFoundError("Missing weights/SHA256SUMS. Download the full SAFE-Net repository.")
    expected = {}
    for line in sums.read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        expected[name] = digest
    paths = []
    for fold in range(5):
        name = f"weights/{sequence}/fold_{fold}.pt"
        path = root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected.get(name):
            raise ValueError(f"Missing or damaged weight file: {name}. Download it again.")
        paths.append(path)
    return paths


@torch.inference_mode()
def infer_slice(path, checkpoint, sequence, device, slice_index=None):
    model, size, normalization = read_checkpoint(checkpoint, device, sequence)
    values = read_slice(path, slice_index, size)
    tensor = model_input(values, *normalization).unsqueeze(0).to(device)
    probability = model(tensor).float().softmax(1)[0, 1].item()
    if not np.isfinite(probability):
        raise RuntimeError("Model produced a nonfinite probability")
    return {"sequence": sequence, "architecture": ARCHITECTURE, "probability": probability,
            "artifact_present": int(probability >= 0.5)}


@torch.inference_mode()
def infer_slice_ensemble(path, sequence, device, slice_index=None):
    """Return five fold scores and their arithmetic mean for a single slice."""
    values = read_slice(path, slice_index, 512)
    probabilities = []
    for fold, checkpoint in enumerate(bundled_checkpoints(sequence)):
        model, size, normalization = read_checkpoint(checkpoint, device, sequence, fold)
        if size != 512:
            raise ValueError("Bundled models require a 512 x 512 input")
        tensor = model_input(values, *normalization).unsqueeze(0).to(device)
        probabilities.append(model(tensor).float().softmax(1)[0, 1].item())
        del model
    if not np.isfinite(probabilities).all():
        raise RuntimeError("Model produced a nonfinite probability")
    probability = float(np.mean(probabilities))
    return {"sequence": sequence, "architecture": ARCHITECTURE,
            "fold_probabilities": probabilities, "probability": probability,
            "threshold": 0.5, "artifact_present": int(probability >= 0.5)}


def aggregate_probabilities(probabilities, sequence):
    """Rows are outer-fold models, columns are the same eligible axial slices."""
    probs = np.asarray(probabilities)
    if (probs.ndim != 2 or probs.shape[0] != 5 or not probs.shape[1]
            or not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1))):
        raise ValueError("Expected probability scores from five models on the same nonempty slice set")
    if sequence == "T1":
        counts = np.count_nonzero(probs >= 0.95, axis=1)
        return float(counts.mean()), 3.0
    if sequence == "T2":
        return float(np.percentile(probs.mean(axis=0, dtype=np.float64), 95, method="linear")), 0.79
    raise ValueError(f"Unknown sequence {sequence!r}")


@torch.inference_mode()
def infer_volume(path, checkpoints, sequence, device, batch_size=8):
    if len(checkpoints) != 5 or len({Path(path).resolve() for path in checkpoints}) != 5:
        raise ValueError("Supply five distinct checkpoints in outer-fold order 0–4")
    indices, slices = complete_volume_slices(path)
    if not len(slices):
        raise ValueError(f"No eligible slices in {path}")
    fold_probabilities = []
    for fold, checkpoint in enumerate(checkpoints):
        model, size, normalization = read_checkpoint(checkpoint, device, sequence, fold)
        probabilities = []
        for start in range(0, len(slices), batch_size):
            selected = slices[start:start + batch_size]
            tensor = torch.stack([model_input(resize_slice(plane, size), *normalization) for plane in selected])
            probabilities.extend(model(tensor.to(device)).float().softmax(1)[:, 1].cpu().tolist())
        fold_probabilities.append(probabilities)
        del model
    score, cutoff = aggregate_probabilities(np.asarray(fold_probabilities, dtype=np.float32), sequence)
    return {"sequence": sequence, "architecture": ARCHITECTURE, "score": score, "threshold": cutoff,
            "artifact_present": int(score >= cutoff), "slice_indices": indices.tolist(),
            "fold_probabilities": fold_probabilities}
