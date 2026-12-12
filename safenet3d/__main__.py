"""Train and evaluate the adult volumetric SAFE-Net adaptation."""

import argparse
import csv
import json
from pathlib import Path
import random

import nibabel as nib
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from .data import (
    MODEL_SHAPE, BalancedBatchSampler, VolumeDataset, prepare_public_manifest,
    read_fold, read_volume, write_manifest,
)
from .model import NyquistNet3D_Pro


THRESHOLD = 0.50
SEED = 0


def resolve_device(name):
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run with --device cpu or use a CUDA-enabled PyTorch installation.")
    return device


def scores(rows):
    labels = [row["label"] for row in rows]
    predictions = [row["prediction"] for row in rows]
    probabilities = [row["probability"] for row in rows]
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(labels, predictions, labels=[0, 1]).ravel())
    sensitivity = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    return {
        "n": len(rows), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": (tn + tp) / len(rows),
        "sensitivity": sensitivity, "specificity": specificity,
        "ppv": tp / (tp + fp) if tp + fp else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "auc": float(roc_auc_score(labels, probabilities)) if len(set(labels)) == 2 else None,
    }


@torch.inference_mode()
def predict_loader(model, loader, device):
    model.eval()
    rows = []
    for image, target, subject, condition in loader:
        probabilities = model(image.to(device)).softmax(dim=1)[:, 1].cpu().tolist()
        for patient, acquisition, label, probability in zip(subject, condition, target.tolist(), probabilities):
            if not np.isfinite(probability):
                raise RuntimeError("The model produced a non-finite probability")
            rows.append(dict(subject_id=patient, condition=acquisition, label=label,
                             probability=probability, prediction=int(probability >= THRESHOLD)))
    return rows


def evaluate_loader(records, batch_size, workers):
    if not records:
        raise ValueError("The requested evaluation split is empty")
    return DataLoader(VolumeDataset(records), batch_size=batch_size, num_workers=workers)


def fit(manifest, fold, output, device, epochs, batch_size, workers, phase):
    splits = read_fold(manifest, fold)
    loader = DataLoader(VolumeDataset(splits["train"]),
                        batch_sampler=BalancedBatchSampler(splits["train"], batch_size),
                        num_workers=workers)
    validation = evaluate_loader(splits["val"], batch_size, workers) if splits["val"] else None
    output.mkdir(parents=True, exist_ok=False)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    model = NyquistNet3D_Pro(phase=phase).to(device)
    loss = nn.CrossEntropyLoss(weight=torch.tensor([2.0, 1.0], device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.7)
    selected = -1.0
    with (output / "epochs.jsonl").open("x", encoding="utf-8") as history:
        for epoch in range(1, epochs + 1):
            model.train()
            batch_losses = []
            for image, target, *_ in loader:
                optimizer.zero_grad(set_to_none=True)
                objective = loss(model(image.to(device)), target.to(device))
                if not torch.isfinite(objective):
                    raise RuntimeError(f"Non-finite training loss at epoch {epoch}")
                objective.backward()
                optimizer.step()
                batch_losses.append(float(objective.detach()))
            report = dict(epoch=epoch, train_loss=float(np.mean(batch_losses)),
                          training_batches=len(batch_losses), lr=optimizer.param_groups[0]["lr"])
            checkpoint = dict(model=model.state_dict(), epoch=epoch, fold=fold, phase=phase,
                              input_shape=MODEL_SHAPE, threshold=THRESHOLD)
            if validation is not None:
                report["validation"] = scores(predict_loader(model, validation, device))
                value = report["validation"]["accuracy"]
                if value > selected:
                    selected = value
                    torch.save(checkpoint, output / "best_validation.pt")
            scheduler.step()
            history.write(json.dumps(report) + "\n")
            history.flush()
            print(json.dumps(report), flush=True)
    torch.save(checkpoint, output / "final.pt")


def load_model(checkpoint, device):
    # Checkpoint loading requires the full model released after formal acceptance.
    raise NotImplementedError("SAFE-Net checkpoint loading requires the full release.")


def evaluate(manifest, fold, split, checkpoint, output, device, batch_size, workers):
    model = load_model(checkpoint, device)
    loader = evaluate_loader(read_fold(manifest, fold)[split], batch_size, workers)
    rows = predict_loader(model, loader, device)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return scores(rows)


@torch.inference_mode()
def infer(checkpoint, volume, device):
    model = load_model(checkpoint, device)
    image = read_volume(volume).unsqueeze(0).to(device)
    probability = model(image).softmax(dim=1).squeeze(0)[1].item()
    if not np.isfinite(probability):
        raise RuntimeError("The model produced a non-finite probability")
    return dict(probability=probability, prediction=int(probability >= THRESHOLD), threshold=THRESHOLD)


def smoke(output, device, phase):
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(SEED)
    rows = []
    for split in ("train", "val", "test"):
        for label, condition in enumerate(("STAND", "HM1")):
            image = rng.normal(size=(24, 24, 8)).astype(np.float32)
            if label:
                image[:, ::3] += 2.0
            subject = f"synthetic-{split}-{label}"
            path = output.resolve() / f"{subject}.nii.gz"
            nib.save(nib.Nifti1Image(image, np.eye(4)), str(path))
            rows.append(dict(fold=0, split=split, subject_id=subject, condition=condition, path=path))
    manifest = output / "synthetic_manifest.csv"
    write_manifest(manifest, rows)
    fit(manifest, 0, output / "model", device, 1, 2, 0, phase)
    checkpoint = output / "model" / "best_validation.pt"
    result = evaluate(manifest, 0, "test", checkpoint, output / "predictions.csv", device, 1, 0)
    result["single_volume"] = infer(checkpoint, rows[-1]["path"], device)
    result.update(device=str(device), input_shape=MODEL_SHAPE, phase_gate=phase)
    if device.type == "cuda":
        result["gpu"] = torch.cuda.get_device_name(device)
    (output / "smoke_receipt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Resolve archived folds against a local MR-ART copy")
    prepare.add_argument("--dataset", required=True, type=Path)
    prepare.add_argument("--output", required=True, type=Path)
    train = commands.add_parser("train")
    assess = commands.add_parser("evaluate")
    one = commands.add_parser("infer")
    demo = commands.add_parser("smoke")
    for command in (train, assess):
        command.add_argument("--manifest", required=True, type=Path)
        command.add_argument("--fold", required=True, type=int, choices=range(5))
        command.add_argument("--batch-size", type=positive_int, default=8)
        command.add_argument("--workers", type=int, default=2)
    for command in (train, assess, one, demo):
        command.add_argument("--device", default="cuda")
    for command in (train, assess, demo):
        command.add_argument("--output", required=True, type=Path)
    for command in (train, demo):
        command.add_argument("--gate", choices=("amplitude-phase", "amplitude"), default="amplitude-phase")
    train.add_argument("--epochs", type=positive_int, default=500)
    for command in (assess, one):
        command.add_argument("--checkpoint", required=True, type=Path)
    assess.add_argument("--split", choices=("val", "test"), default="test")
    one.add_argument("--volume", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare_public_manifest(args.dataset, args.output)
        return
    device = resolve_device(args.device)
    if args.command == "train":
        fit(args.manifest, args.fold, args.output, device, args.epochs, args.batch_size,
            args.workers, args.gate == "amplitude-phase")
        return
    if args.command == "evaluate":
        result = evaluate(args.manifest, args.fold, args.split, args.checkpoint, args.output,
                          device, args.batch_size, args.workers)
    elif args.command == "infer":
        result = infer(args.checkpoint, args.volume, device)
    else:
        result = smoke(args.output, device, args.gate == "amplitude-phase")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
