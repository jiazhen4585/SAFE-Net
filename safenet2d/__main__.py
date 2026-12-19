"""Run with python -m safenet2d."""

import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from PIL import Image

from .experiment import DEFAULT_RECIPE, evaluate, train, write_json
from .inference import bundled_checkpoints, infer_slice, infer_slice_ensemble, infer_volume


def create_demo(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(17)
    fields = ["sequence", "fold", "split", "subject_id", "path", "label"]
    with (output / "slices.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for sequence_index, sequence in enumerate(("T1", "T2")):
            def synthetic_slice(label):
                values = rng.uniform(0.04, 0.6, size=(128, 128)).astype(np.float32)
                values[24:105, 24:105] += 0.1 + sequence_index * 0.07
                values[::9] += label * 0.19
                return np.clip(values, 0, 1)

            for index in range(12):
                filename = f"{sequence}_{index:02d}.png"
                Image.fromarray((synthetic_slice(index % 2) * 255).astype(np.uint8)).save(output / filename)
                split = "fit" if index < 8 else "val" if index < 10 else "test"
                writer.writerow(dict(sequence=sequence, fold=0, split=split, subject_id=f"SYN{index:02d}",
                                     path=filename, label=index % 2))
            volume = np.stack([np.zeros((128, 128), dtype=np.float32)]
                              + [synthetic_slice(index % 2) for index in range(4)], axis=-1)
            nib.save(nib.Nifti1Image(volume, np.eye(4)), output / f"{sequence}_volume.nii.gz")


def positive_integer(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return count


def device_and_sequence(parser):
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--sequence", choices=("T1", "T2"), required=True)


def split_arguments(parser):
    device_and_sequence(parser)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=positive_integer, default=8)


def main():
    parser = argparse.ArgumentParser(
        description="Train SAFE-Net or score MRI slices and volumes.",
        epilog="Inference uses the five included weights for the requested sequence by default.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("make-demo", help="Create a one-fold synthetic input set for both sequences")
    demo.add_argument("--out", type=Path, required=True)
    fit = commands.add_parser("train", help="Fit one outer fold and evaluate its selected checkpoint")
    split_arguments(fit)
    fit.add_argument("--seed", type=int, default=17)
    fit.add_argument("--epochs", type=positive_integer, default=200)
    fit.add_argument("--workers", type=int, default=0)
    fit.add_argument("--image-size", type=positive_integer, default=512, help="Square input size in pixels (default 512, minimum 16)")
    fit.add_argument("--learning-rate", type=float, default=DEFAULT_RECIPE[0])
    fit.add_argument("--weight-decay", type=float, default=DEFAULT_RECIPE[1])
    fit.add_argument("--classifier-dropout", type=float, default=DEFAULT_RECIPE[2])
    fit.add_argument("--search", action="store_true", help="Try all 12 combinations of learning rate, weight decay and classifier dropout")
    score = commands.add_parser("evaluate", help="Evaluate all slices from a validation or test partition")
    split_arguments(score)
    score.add_argument("--checkpoint", type=Path, required=True)
    score.add_argument("--split", choices=("val", "test"), default="test")
    slice_parser = commands.add_parser("infer-slice", help="Score a prepared image or one axial NIfTI slice")
    volume_parser = commands.add_parser("infer-volume", help="Score a T1 or T2 volume using five fold-specific models")
    for inference in (slice_parser, volume_parser):
        device_and_sequence(inference)
        inference.add_argument("--input", type=Path, required=True)
        inference.add_argument("--out", type=Path)
    slice_parser.add_argument("--checkpoint", type=Path, help="Use one checkpoint instead of the five-model mean")
    slice_parser.add_argument("--slice-index", type=int)
    volume_parser.add_argument("--checkpoints", type=Path, nargs=5, metavar="CHECKPOINT",
                               help="Use five custom files in fold order 0 to 4")
    volume_parser.add_argument("--batch-size", type=positive_integer, default=8)
    args = parser.parse_args()

    if args.command == "make-demo":
        create_demo(args.out)
        return
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if args.command == "train":
        if args.workers < 0:
            parser.error("--workers must be nonnegative")
        print(train(args, device))
        return
    if args.command == "evaluate":
        result = evaluate(args.manifest, args.sequence, args.fold, args.split, args.checkpoint, args.out, device, args.batch_size)
    elif args.command == "infer-slice":
        if args.checkpoint is None:
            result = infer_slice_ensemble(args.input, args.sequence, device, args.slice_index)
        else:
            result = infer_slice(args.input, args.checkpoint, args.sequence, device, args.slice_index)
    else:
        checkpoints = args.checkpoints or bundled_checkpoints(args.sequence)
        result = infer_volume(args.input, checkpoints, args.sequence, device, args.batch_size)
    if args.command != "evaluate" and args.out:
        write_json(args.out, result)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
