"""Score a single MRI slice or aggregate five models' predictions for a volume."""

from pathlib import Path

import numpy as np
import torch

from .data import complete_volume_slices, model_input, read_slice, resize_slice
from .experiment import ARCHITECTURE, read_checkpoint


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
