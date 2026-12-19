"""Check five equally weighted folds using only aggregate TP/FN/TN/FP counts."""

import argparse
from statistics import mean, stdev


METRICS = ("ACC", "SEN", "SPEC", "PPV", "NPV", "F1")


def parse_counts(text):
    try:
        counts = tuple(int(v) for v in text.split("/"))
    except ValueError:
        counts = ()
    if len(counts) != 4 or min(counts) < 0 or not sum(counts):
        raise argparse.ArgumentTypeError("Use four nonnegative TP/FN/TN/FP counts with a positive total")
    return counts


def fold_percentages(counts, adult=False):
    tp, fn, tn, fp = counts
    ratios = (
        (tp + tn, sum(counts)), (tp, tp + fn), (tn, tn + fp),
        (tp, tp + fp), (tn, tn + fn), (2 * tp, 2 * tp + fp + fn),
    )
    values = [100 * a / b if b else None for a, b in ratios]
    return [round(v, 2) if adult and v is not None else v for v in values]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("pediatric", "adult"))
    parser.add_argument("counts", nargs=5, type=parse_counts, metavar="TP/FN/TN/FP")
    args = parser.parse_args()
    rows = [fold_percentages(counts, adult=args.task == "adult") for counts in args.counts]
    print("Metric (%)    Fold 1  Fold 2  Fold 3  Fold 4  Fold 5    Mean      SD")
    for name, values in zip(METRICS, zip(*rows)):
        # Preserve all five folds. Do not silently average over fewer folds.
        summary = (None, None) if None in values else (mean(values), stdev(values))
        cells = ["NA" if value is None else f"{value:.2f}" for value in values + summary]
        print(f"{name:<12}" + "".join(f"{cell:>8}" for cell in cells))


if __name__ == "__main__":
    main()
