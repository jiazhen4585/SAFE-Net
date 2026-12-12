"""Prepare a local MR-ART volume manifest."""

import argparse
from pathlib import Path

from .data import prepare_public_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Resolve the folds against a local MR-ART copy")
    prepare.add_argument("--dataset", required=True, type=Path)
    prepare.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare_public_manifest(args.dataset, args.output)


if __name__ == "__main__":
    main()
