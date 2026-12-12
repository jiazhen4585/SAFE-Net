"""Slice inference and the S150 five-fold rules for complete volumes."""

from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from PIL import Image

from .data import model_input, read_slice, resize_slice, scaled_image
from .experiment import LEGACY_CRAF, read_checkpoint


def legacy_resize(values, image_size):
    """Match the archived uint8 bicubic fit and mid-gray letterbox."""
    image = Image.fromarray((values * 255).astype(np.uint8))
    scale = min(image_size / image.width, image_size / image.height)
    width, height = (max(1, int(edge * scale)) for edge in image.size)
    canvas = Image.new("L", (image_size, image_size), 128)
    resized = image.resize((width, height), Image.Resampling.BICUBIC)
    canvas.paste(resized, ((image_size - width) // 2, (image_size - height) // 2))
    return np.asarray(canvas, dtype=np.float32) / 255.0


@torch.inference_mode()
def infer_slice(path, checkpoint, sequence, device, architecture, slice_index=None):
    model, size, normalization = read_checkpoint(checkpoint, device, architecture, sequence)
    if architecture == LEGACY_CRAF:
        if slice_index is None:
            with Image.open(path) as image:
                raw = np.asarray(image.convert("L"), dtype=np.float32) / 255
        else:
            indices, slices, _ = complete_volume_slices(path, architecture)
            matches = np.flatnonzero(indices == slice_index)
            if not matches.size:
                raise ValueError(f"Slice {slice_index} did not pass historical volume preprocessing")
            raw = slices[int(matches[0])]
        values = legacy_resize(raw, size)
    else:
        values = read_slice(path, slice_index, size)
    tensor = model_input(values, *normalization).unsqueeze(0).to(device)
    probability = model(tensor).float().softmax(1)[0, 1].item()
    if not np.isfinite(probability):
        raise RuntimeError("Model produced a nonfinite probability")
    return {"sequence": sequence, "architecture": architecture, "probability": probability,
            "artifact_present": int(probability >= 0.5)}


def complete_volume_slices(path, architecture):
    image = nib.load(path)
    values = image.get_fdata(dtype=np.float32)
    if values.ndim != 3 or not np.isfinite(values).all():
        raise ValueError("Expected one finite 3D NIfTI volume")
    if architecture == LEGACY_CRAF:
        positive = values[values > 0]
        if positive.size < 10:
            raise ValueError("Expected at least ten positive voxels for historical preprocessing")
        mapped = scaled_image(values, 1, 99, reference=positive)
        # The historical pipeline discarded slices that were empty in the uint8 export.
        indices = np.flatnonzero(np.any(mapped >= (1 / 255), axis=(0, 1)))
        return indices, [mapped[:, :, index] for index in indices], legacy_resize
    mapped = scaled_image(values, 2, 98)
    indices = np.flatnonzero(np.any(mapped > 0, axis=(0, 1)))
    return indices, [np.rot90(mapped[:, :, index]) for index in indices], resize_slice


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
def infer_volume(path, checkpoints, sequence, device, architecture, batch_size=8):
    if len(checkpoints) != 5 or len({Path(path).resolve() for path in checkpoints}) != 5:
        raise ValueError("Supply five distinct checkpoints in outer-fold order 0–4")
    indices, slices, resize = complete_volume_slices(path, architecture)
    if not len(slices):
        raise ValueError(f"No eligible slices in {path}")
    fold_probabilities = []
    for fold, checkpoint in enumerate(checkpoints):
        model, size, normalization = read_checkpoint(checkpoint, device, architecture, sequence, fold)
        probabilities = []
        for start in range(0, len(slices), batch_size):
            selected = slices[start:start + batch_size]
            tensor = torch.stack([model_input(resize(plane, size), *normalization) for plane in selected])
            probabilities.extend(model(tensor.to(device)).float().softmax(1)[:, 1].cpu().tolist())
        fold_probabilities.append(probabilities)
        del model
    score, cutoff = aggregate_probabilities(np.asarray(fold_probabilities, dtype=np.float32), sequence)
    return {"sequence": sequence, "architecture": architecture, "score": score, "threshold": cutoff,
            "artifact_present": int(score >= cutoff), "slice_indices": indices.tolist(),
            "fold_probabilities": fold_probabilities}
