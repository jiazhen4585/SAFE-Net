# Adult MR-ART data preparation

This package indexes adult T1-weighted MRI volumes and prepares single-channel 3D tensors. It groups the standard acquisition (STAND) as class 0 and both instructed head-motion acquisitions (HM1 and HM2) as class 1. The package provides data preparation only.

## Index local scans

[Download MR-ART v1.0.2 from OpenNeuro (ds004173)](https://openneuro.org/datasets/ds004173/versions/1.0.2). After installing the [dependencies](../requirements.txt), run the following command from the repository root. Replace the dataset path with your local directory.

```sh
python -m safenet3d prepare --dataset /path/to/mrart --output runs/mrart.csv
```

The command searches for T1w files with the acquisition labels `standard`, `headmotion1`, or `headmotion2`. It writes `subject_id,condition,path` to a new local CSV and leaves fold assignments to the user. Choose an unused output path. Keep the index private because it contains participant identifiers and local paths.

## Use a local split

To call [`read_fold`](data.py), add `fold` and `split` columns to a private copy of the index. Assign each participant's acquisitions the same role (`train`, `val`, or `test`) within each fold. The loader checks participant separation and duplicate scans.

The [MR-ART fold example](../examples/mrart_folds.txt) shows how to keep all available acquisitions together. It includes participant and volume counts for all five folds and uses fictional codes.

See the [3D input example](../PREPROCESSING.md#adult-mr-art-inputs) for the tensor dimensions and intensity transforms. For pediatric slice aggregation, use the [2D volume scoring function](../README.md#score-a-volume-from-slice-probabilities).
