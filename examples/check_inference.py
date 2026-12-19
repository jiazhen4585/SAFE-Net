"""Exercise both public inference paths on generated inputs only.

Run from the repository root using python examples/check_inference.py
"""

import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def cli(*args):
    result = subprocess.run(
        [sys.executable, "-m", "safenet2d", *map(str, args)],
        cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True,
    )
    return json.loads(result.stdout) if result.stdout.strip() else None


def require(value, message):
    if not value:
        raise ValueError(message)


def check_sequence(folder, sequence):
    args = ["--sequence", sequence, "--device", "cpu", "--input"]
    image = folder / f"{sequence}_00.png"
    scan = folder / f"{sequence}_volume.nii.gz"
    result = cli("infer-slice", *args, image)
    probs = result["fold_probabilities"]
    require(result["sequence"] == sequence, "Unexpected slice sequence")
    require(len(probs) == 5 and all(0 <= x <= 1 for x in probs), "Invalid slice probabilities")
    mean = statistics.mean(probs)
    require(math.isclose(mean, result["probability"], abs_tol=1e-7), "Check slice averaging")
    require(result["threshold"] == 0.5 and result["artifact_present"] == int(mean >= 0.5),
            "Check slice decision")

    selected = ROOT / "weights" / sequence / "fold_0.pt"
    single = cli("infer-slice", *args, image, "--checkpoint", selected)
    require(math.isclose(probs[0], single["probability"], abs_tol=1e-6), "Check fold 0")
    indexed = cli("infer-slice", *args, scan, "--slice-index", 1, "--checkpoint", selected)
    require(0 <= indexed["probability"] <= 1, "Invalid indexed NIfTI score")

    volume = cli("infer-volume", *args, scan, "--batch-size", 2)
    require(volume["sequence"] == sequence, "Unexpected volume sequence")
    require(volume["slice_indices"] == [1, 2, 3, 4], "Check blank-plane removal")
    matrix = volume["fold_probabilities"]
    require(len(matrix) == 5 and all(len(row) == 4 for row in matrix), "Expected five rows of four scores")
    require(all(0 <= p <= 1 for row in matrix for p in row), "Invalid volume probabilities")
    if sequence == "T1":
        # The volume inference path compares probabilities in float32.
        import numpy as np
        threshold = float(np.float32(0.95))
        score = statistics.mean(sum(p >= threshold for p in row) for row in matrix)
        cutoff = 3.0
    else:
        means = sorted(statistics.mean(col) for col in zip(*matrix))
        # Four eligible slices put the linear 95th percentile at index 2.85.
        score = 0.15 * means[2] + 0.85 * means[3]
        cutoff = 0.79
    require(math.isclose(score, volume["score"], abs_tol=1e-7), "Check volume aggregation")
    require(volume["threshold"] == cutoff and volume["artifact_present"] == int(score >= cutoff),
            "Check volume decision")
    print(f"{sequence} passed checks for five checkpoints, single and ensemble slices, indexed NIfTI and volume.")


def main():
    with tempfile.TemporaryDirectory() as root:
        folder = Path(root) / "demo"
        cli("make-demo", "--out", folder)
        for sequence in ("T1", "T2"):
            check_sequence(folder, sequence)


if __name__ == "__main__":
    main()
