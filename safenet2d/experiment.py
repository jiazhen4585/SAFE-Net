"""Training, checkpoint selection, and held-out evaluation for 2D SAFE-Net."""

import csv
import itertools
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from .data import BalancedBatches, SliceDataset, fitting_statistics, partition_digest, read_splits, seed_worker
from .model import SafeNet2D

ARCHITECTURE = "safenet2d_craf"
DEFAULT_RECIPE = (0.01, 5e-4, 0.3)
SEARCH_RECIPES = list(itertools.product((0.005, 0.01, 0.02), (1e-4, 5e-4), (0.2, 0.3)))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def metrics(labels, probabilities):
    label = np.asarray(labels, dtype=np.int64)
    probability = np.asarray(probabilities, dtype=np.float64)
    if not np.isfinite(probability).all():
        raise RuntimeError("Model produced a nonfinite probability")
    prediction = probability >= 0.5
    tp = int(np.sum((label == 1) & prediction))
    tn = int(np.sum((label == 0) & ~prediction))
    fp = int(np.sum((label == 0) & prediction))
    fn = int(np.sum((label == 1) & ~prediction))
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return {
        "accuracy": (tp + tn) / len(label),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "ppv": tp / (tp + fp) if tp + fp else None,
        "npv": tn / (tn + fn) if tn + fn else None,
        "f1": (2 * tp) / (2 * tp + fp + fn),
        "auc": float(roc_auc_score(label, probability)),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn, "n": len(label),
    }


@torch.inference_mode()
def evaluate_batches(model, loader, device):
    model.eval()
    labels, probabilities = [], []
    for images, batch_labels in loader:
        logits = model(images.to(device))
        probabilities.extend(logits.float().softmax(1)[:, 1].cpu().tolist())
        labels.extend(batch_labels.tolist())
    return metrics(labels, probabilities), probabilities


def save_predictions(path, rows, probabilities):
    if len(rows) != len(probabilities):
        raise ValueError("Prediction count does not match the evaluated partition")
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["subject_id", "input", "slice_index", "label", "probability", "prediction"])
        for row, probability in zip(rows, probabilities):
            writer.writerow([row.subject_id, str(row.path), row.index, row.label, probability, int(probability >= 0.5)])


def read_checkpoint(path, device, sequence=None, fold=None, expected_partition=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("architecture") != ARCHITECTURE:
        raise ValueError("Expected a safenet2d_craf checkpoint from the SAFE-Net 2D trainer")
    if sequence is not None and state["sequence"] != sequence:
        raise ValueError(f"{path} contains a {state['sequence']} checkpoint, expected {sequence}")
    if fold is not None and state["fold"] != fold:
        raise ValueError(f"{path} contains outer fold {state['fold']}, expected {fold}")
    if expected_partition is not None and state.get("partition_sha256") != expected_partition:
        raise ValueError("Cannot verify the evaluation partition against the training checkpoint")
    normalization = state["normalization"]
    mean, std = float(normalization["mean"]), float(normalization["std"])
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
        raise ValueError("Checkpoint normalization requires a finite mean and a positive finite SD")
    image_size = state["image_size"]
    model = SafeNet2D(image_size=image_size, classifier_dropout=state["recipe"]["classifier_dropout"])
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval(), image_size, (mean, std)


def fit_candidate(rows, normalization, recipe, config, device, on_improvement):
    seed = config.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    learning_rate, weight_decay, classifier_dropout = recipe
    model = SafeNet2D(image_size=config.image_size, classifier_dropout=classifier_dropout).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200, eta_min=1e-4)
    criterion = nn.CrossEntropyLoss()
    fit_dataset = SliceDataset(rows["fit"], config.image_size, normalization, augment=True)
    fit_dataset.worker_seed = seed + 1000 * config.fold
    generator = torch.Generator().manual_seed(fit_dataset.worker_seed)
    fit_loader = DataLoader(
        fit_dataset, batch_sampler=BalancedBatches(rows["fit"], config.batch_size, seed),
        num_workers=config.workers, worker_init_fn=seed_worker,
        persistent_workers=bool(config.workers), generator=generator,
    )
    if not config.workers:
        random.seed(fit_dataset.worker_seed)
    val_loader = DataLoader(SliceDataset(rows["val"], config.image_size, normalization), batch_size=config.batch_size)
    history = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        train_loss = 0.0
        for images, labels in fit_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images.to(device)), labels.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            train_loss += loss.detach().item()
        values, _ = evaluate_batches(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss / len(fit_loader),
                        "learning_rate": optimizer.param_groups[0]["lr"], "validation": values})
        on_improvement(epoch, values, model)
        scheduler.step()
    return history


def train(config, device):
    output = Path(config.out)
    if config.search and (config.learning_rate, config.weight_decay, config.classifier_dropout) != DEFAULT_RECIPE:
        raise ValueError("Use the predefined candidate grid or a single recipe")
    rows = read_splits(config.manifest, config.sequence)[config.fold]
    partition = partition_digest(rows, config.manifest)
    normalization = fitting_statistics(rows["fit"], config.image_size)
    output.mkdir(parents=True, exist_ok=False)
    recipes = SEARCH_RECIPES if config.search else [(config.learning_rate, config.weight_decay, config.classifier_dropout)]
    summary, best_rank = [], None
    checkpoint = output / "best.pt"
    for candidate, recipe in enumerate(recipes, start=1):
        recipe_dict = dict(zip(("learning_rate", "weight_decay", "classifier_dropout"), recipe))

        def select(epoch, values, model):
            nonlocal best_rank
            rank = (values["auc"], values["balanced_accuracy"], -epoch)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                temporary = output / "best.tmp"
                torch.save({
                    "architecture": ARCHITECTURE, "image_size": config.image_size, "sequence": config.sequence,
                    "partition_sha256": partition,
                    "fold": config.fold, "seed": config.seed, "epoch": epoch, "candidate": candidate,
                    "recipe": recipe_dict, "normalization": dict(zip(("mean", "std"), normalization)),
                    "validation": values, "model": model.state_dict(),
                }, temporary)
                temporary.replace(checkpoint)

        history = fit_candidate(rows, normalization, recipe, config, device, select)
        summary.append({"candidate": candidate, "recipe": recipe_dict, "epochs": history})
        write_json(output / "training.json", summary)
    for role in ("val", "test"):
        evaluate(config.manifest, config.sequence, config.fold, role, checkpoint, output, device, config.batch_size)
    return checkpoint


def evaluate(manifest, sequence, fold, split, checkpoint, output, device, batch_size=8):
    partitions = read_splits(manifest, sequence)[fold]
    rows = partitions[split]
    model, image_size, normalization = read_checkpoint(
        checkpoint, device, sequence=sequence, fold=fold,
        expected_partition=partition_digest(partitions, manifest),
    )
    loader = DataLoader(SliceDataset(rows, image_size, normalization), batch_size=batch_size)
    values, probabilities = evaluate_batches(model, loader, device)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f"{split}_metrics.json", values)
    save_predictions(output / f"{split}_predictions.csv", rows, probabilities)
    return values
