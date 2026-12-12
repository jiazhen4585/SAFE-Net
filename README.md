# SAFE-Net

SAFE-Net classifies pediatric brain MRI slices as artifact-free or artifact-present. It uses separate models for T1-weighted (T1WI) and T2-weighted (T2WI) images. For a complete volume, it combines predictions from five models trained on different folds of the same sequence.

## What you can run

- [Prepare pediatric MRI slices](PREPROCESSING.md) from synthetic examples, local NIfTI volumes, or prepared grayscale images.
- [Score a volume](#score-a-volume-from-slice-probabilities) from a matrix of slice probabilities.
- [Index and preprocess adult MR-ART scans](safenet3d/README.md) from a local download.

The [2D network](safenet2d/model.py) includes the Transformer and CNN branches and the interfaces for Frequency-Domain Statistical Gating (FDSG), Anisotropic Artifact Perception (AAP), and Cross-Representation Attention Fusion (CRAF). **The three core implementations and trained weights are planned for a future release.** Until then, constructing the network raises `NotImplementedError`. Training, model evaluation, and inference from images require those implementations.

## Quick start

Run these commands from the repository root in a clean Python environment. The examples were tested with Python 3.9.18.

```sh
python -m pip install -r requirements.txt
python -m safenet2d make-demo --out demo/2d
```

The command creates labeled synthetic PNG slices, a CSV manifest, and two NIfTI volumes in a new directory. To inspect a prepared slice, run the following Python code from the same directory as this README.

```python
from safenet2d.data import read_slice

image = read_slice("demo/2d/T1_volume.nii.gz", index=1, image_size=512)
print(image.shape)  # (512, 512)
```

See the [preprocessing guide](PREPROCESSING.md) for the input formats, geometry, normalization, and local split checks.

## Score a volume from slice probabilities

[`aggregate_probabilities`](safenet2d/inference.py) accepts a matrix of shape `(5, N)`. Each row contains one model's probabilities for the same N eligible slices in the same order. Use at least one slice and finite probabilities in the range [0, 1]. The function returns a score and a cutoff. A score at or above the cutoff gives a positive decision.

| Sequence | Score | Cutoff |
| --- | --- | ---: |
| `T1` | Count slices with probability ≥ 0.95 in each row, then average the five counts. | 3.0 |
| `T2` | Average the five probabilities in each column, then take the 95th percentile of those means using linear interpolation. | 0.79 |

This example uses synthetic probabilities and runs without model weights.

```python
from safenet2d.inference import aggregate_probabilities

probabilities = [
    [0.97, 0.96, 0.98, 0.12],
    [0.96, 0.99, 0.95, 0.11],
    [0.99, 0.97, 0.96, 0.97],
    [0.95, 0.96, 0.91, 0.20],
    [0.96, 0.99, 0.97, 0.15],
]
score, cutoff = aggregate_probabilities(probabilities, "T1")
print(score, cutoff, score >= cutoff)  # 3.0 3.0 True
```

## 2D training and evaluation

The [trainer](safenet2d/experiment.py) handles one sequence and one outer fold per run. Its defaults are seed 17, 200 epochs, and batches of eight slices. Fitting batches contain equal numbers of both classes. Validation and testing use every slice in their respective partitions.

The trainer uses cross-entropy and SGD with momentum 0.9. The learning rate follows a cosine schedule with a period of 200 epochs and a minimum of 0.0001. By default the trainer runs one configuration. The `--search` option evaluates all 12 combinations below.

| Setting | Default | Search values |
| --- | ---: | --- |
| Initial learning rate | 0.01 | 0.005, 0.01, 0.02 |
| Weight decay | 0.0005 | 0.0001, 0.0005 |
| Classifier dropout | 0.3 | 0.2, 0.3 |

The trainer selects the highest validation ROC-AUC, breaking ties by balanced accuracy at a probability cutoff of 0.50 and then by earliest epoch. Evaluation returns metrics for one fold. To summarize five folds, compute the unweighted mean and sample standard deviation of each metric. Undefined positive or negative predictive values are stored as JSON `null`.

## Data availability

The participating institutions share responsibility for access to and use of the multicenter pediatric MRI data. Unrestricted public download is currently unavailable. Access depends on institutional approvals, consent conditions, and data-use agreements. The planned inference release will let users process their own images.

[Download MR-ART v1.0.2 directly from OpenNeuro (ds004173)](https://openneuro.org/datasets/ds004173/versions/1.0.2) for the adult 3D workflow.

This repository contains no MRI scans or dataset split manifests. Keep local images, participant identifiers, split files, and predictions outside version control.
