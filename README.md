# SAFE-Net

SAFE-Net (Spatial-Aware and Frequency-Enhanced Network) flags pediatric brain MRI slices with visible degradation judged likely to affect diagnostic interpretation. A negative slice falls below this criterion and may still contain a mild artifact. Separate models process T1-weighted (T1WI) and T2-weighted (T2WI) images.

The pediatric external evaluation combines five 2D models for each complete sequence. The [adult 3D experiment](safenet3d/README.md#adult-3d-experiment) uses a separate model to classify instructed motion in MR-ART scans.

## What you can run

- [Run inference on a slice or complete volume](#run-inference-on-your-images) with five pretrained models for each sequence.
- [Prepare pediatric MRI slices](PREPROCESSING.md) from synthetic examples, local NIfTI volumes, or prepared grayscale images.
- [Explore the data partitions](#data-partitions) with fictional participant codes and aggregate counts.
- [Score a volume](#score-a-volume-from-slice-probabilities) from a matrix of slice probabilities.
- [Index and preprocess adult MR-ART scans](safenet3d/README.md) from a local download.
- [Check six metrics from five sets of aggregate counts](#check-fold-metrics) with the Python standard library.

For the experiment settings, see [2D training and evaluation](#2d-training-and-evaluation), [volume cutoff selection](PREPROCESSING.md#how-the-volume-cutoffs-were-chosen) and the [adult training protocol](safenet3d/README.md#adult-3d-experiment).

The [2D model](safenet2d/model.py) combines Transformer and CNN features. The [core implementation](safenet2d/core.py) includes amplitude-only Frequency-Domain Statistical Gating (FDSG), Anisotropic Artifact Perception (AAP), and gated Cross-Representation Attention Fusion (CRAF).

## Quick start

Clone the repository or download the complete ZIP. It includes [ten PyTorch checkpoints](weights/) totaling about 224 MB. Run these commands from the repository root in a clean Python environment. The [pinned dependencies](requirements.txt) and Python 3.9.18 describe the public examples. These versions identify the example environment only. The exact source revision and GPU environment of the original runs are unspecified.

```sh
python -m pip install -r requirements.txt
python -m safenet2d make-demo --out demo/2d
python -m safenet2d infer-slice --sequence T1 --input demo/2d/T1_00.png --device cpu
python -m safenet2d infer-volume --sequence T2 --input demo/2d/T2_volume.nii.gz --device cpu
```

Inference runs locally. Omit `--device cpu` to use CUDA when available. When using the default weights, the CLI verifies the selected sequence against the bundled [SHA-256 checksums](weights/SHA256SUMS) before loading its five models.

The demo command creates labeled synthetic PNG slices, a CSV manifest, and two NIfTI volumes in a new directory. To inspect a prepared slice, run the following Python code from the same directory as this README.

```python
from safenet2d.data import read_slice, read_splits

fold = read_splits("demo/2d/slices.csv", "T1")[0]
print({role: len(rows) for role, rows in fold.items()})  # {'fit': 8, 'val': 2, 'test': 2}
image = read_slice("demo/2d/T1_volume.nii.gz", index=1, image_size=512)
print(image.shape)  # (512, 512)
```

See the [preprocessing guide](PREPROCESSING.md) for the input formats, geometry, normalization, and local split checks.

## Run inference on your images

**One slice.** Use a prepared 8-bit grayscale PNG, or supply a zero-based axial index for a scalar NIfTI scan. The index refers to the last stored axis. Replace the example paths with your own paths.

```sh
python -m safenet2d infer-slice --sequence T1 --input slice.png --out predictions/t1.json
python -m safenet2d infer-slice --sequence T2 --input scan.nii.gz --slice-index 12 --out predictions/t2.json
```

The JSON field `fold_probabilities` lists five probabilities in fold order 0–4. Each model applies its own training normalization. The arithmetic mean is `probability`, and `artifact_present` is 1 when the mean is at least 0.50. To use one model, add `--checkpoint weights/T1/fold_0.pt` for T1 or the corresponding T2 path. A single checkpoint returns one probability.

**A complete volume.** Use an axial `.nii` or `.nii.gz` file. The command runs the five models on the same retained slices and returns their probabilities, stored slice indices, a sequence-specific score, the threshold, and the binary decision.

```sh
python -m safenet2d infer-volume --sequence T1 --input scan.nii.gz --batch-size 2 --out predictions/volume.json
```

For a volume, the loader uses whole-volume intensity scaling, omits blank slices and rotates each retained plane 90° counterclockwise. Indexed single-slice inference uses per-slice scaling and preserves stored orientation. See [preprocessing](PREPROCESSING.md) before comparing the two paths. To override the bundled volume models, pass five paths to `--checkpoints` in fold order 0–4, all for the chosen sequence.

## About the weights

The repository provides the ten pediatric SAFE-Net checkpoints used in the study. The authors matched each file to its training and partition records. Each sequence has five independently fitted models. The filenames use zero-based indices, so `fold_0.pt` through `fold_4.pt` correspond to folds 1 through 5 in Table S1.

| Sequence | Files | Internal slice evaluation | External volume evaluation |
| --- | --- | --- | --- |
| T1WI | [Five T1WI checkpoints](weights/T1/) | Table 3, one held-out model per child | Table 6, all five T1WI models |
| T2WI | [Five T2WI checkpoints](weights/T2/) | Table 4, one held-out model per child | Table 6, all five T2WI models |

For each 200-epoch run, selection used the highest validation ROC-AUC, followed by higher validation balanced accuracy at 0.50 and then the earlier epoch. Outer test observations played no role in selecting models. Within each sequence, all examinations from a child stayed in a single partition in each run. Both T2WI project IDs for the same child were in the fifth test fold. The authors verified that no T2WI examination appeared in more than one test fold.

For a new image, `infer-slice` averages the five probabilities by default. To score an internal test slice, use `--checkpoint` with its own held-out model. For external volumes, `infer-volume` applies the [sequence-specific rule](#score-a-volume-from-slice-probabilities) to all five models. The study's participant assignments are restricted, so the public examples cannot identify an internal child's fold.

The inference files contain the model state, sequence, fold, image size, classifier dropout and training normalization constants. Study images, identifiers, individual assignments, predictions and training histories remain outside this release. Use `infer-slice` and `infer-volume` for these files. The `evaluate` command requires a partition digest from your own local training run.

### Check inference without study data

Run `python examples/check_inference.py` from the repository root. The [inference check](examples/check_inference.py) creates temporary synthetic images, checks the bundled files against [their SHA-256 digests](weights/SHA256SUMS), and exercises both sequences on the CPU. It checks single-model and ensemble predictions, blank-slice removal and the two volume decision rules. These checks test software behavior. Recalculating cohort performance requires the original data and individual assignments.

## Data partitions

**All participant and project codes in the examples are fictional.** The counts describe the full cohorts. The examples show how to group scans without disclosing individual assignments.

| Workflow | Population | Partition details |
| --- | --- | --- |
| [Pediatric 2D classification](examples/pediatric_folds.txt) | 451 children in Ped-ART | Separate five-fold splits for T1WI and T2WI, with all scans from each child kept together within a sequence |
| [Pediatric external validation](examples/external_validation.txt) | 70 children at a separate site | 64 T1WI and 46 T2WI volumes, each scored by all five models for its sequence |
| [Adult 3D classification](examples/mrart_folds.txt) | 148 adults in MR-ART | Five participant-level folds covering 436 scans in a separate experiment |

| Example code | Role | 2D `split` value | 3D `split` value |
| --- | --- | --- | --- |
| `TR` | Training | `fit` | `train` |
| `VA` | Internal validation for model selection | `val` | `val` |
| `TE` | Held-out testing | `test` | `test` |
| `EX` | External validation of complete pediatric volumes | Separate evaluation | Does not apply |

Use the lowercase values in local split files. For each pediatric sequence, the approximate proportions were 72% fitting, 8% validation and 20% outer testing. The small demo illustrates one run only. Keep external volumes outside the internal folds. See the [2D manifest fields](PREPROCESSING.md#local-manifest) and [3D indexing instructions](safenet3d/README.md#use-a-local-split) for the input formats.

## Score a volume from slice probabilities

[`aggregate_probabilities`](safenet2d/inference.py) accepts a matrix of shape `(5, N)`. Each row contains one model's probabilities for the same N eligible slices in the same order. Use at least one slice and finite probabilities in the range [0, 1]. The function returns a score and a cutoff. A score at or above the cutoff gives a positive decision.

| Sequence | Score | Cutoff |
| --- | --- | ---: |
| `T1` | Count slices with probability ≥ 0.95 in each row, then average the five counts. | 3.0 |
| `T2` | Average the five probabilities in each column, then take the 95th percentile of those means using linear interpolation. | 0.79 |

The cutoffs were fixed using internal data. The [cutoff selection procedure](PREPROCESSING.md#how-the-volume-cutoffs-were-chosen) used a single held-out model per child for T2WI. In external evaluation, accuracy uses the combined decision. External ROC-AUC is the equally weighted mean of the five individual model AUCs, each calculated across the same volumes within a sequence.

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

t2 = [[0.1, 0.9], [0.2, 0.8], [0.1, 0.9], [0.2, 0.8], [0.15, 0.85]]
score, cutoff = aggregate_probabilities(t2, "T2")
print(round(score, 3), cutoff, score >= cutoff)  # 0.815 0.79 True
```

## 2D training and evaluation

### Model and targets

Two radiologists initially labeled separate subsets of slices for each sequence and resolved ambiguous cases jointly. Training, selection and evaluation used the original binary labels. Artifact subtypes were descriptive. The class-1 softmax probability is the score. The fixed threshold for slice classification is 0.50, including equality.

For a 512 × 512 grayscale input, the [Transformer](safenet2d/model.py) maps 1,024 non-overlapping 16 × 16 patches to 256-dimensional tokens. It uses learned positions and a separate classification token. Two pre-normalized blocks use eight heads, attention scale 1/16 and dropout 0.1. The CNN has four residual stages with 32, 64, 128 and 256 channels. AAP follows stages 2 and 3. FDSG acts in both branches. CRAF combines the global vector and local tokens before the 512 → 128 → 2 classifier.

### Fitting and selection

The [trainer](safenet2d/experiment.py) runs one sequence and one outer fold at a time. Each candidate starts with random weights and runs for 200 epochs without early stopping. The primary seed is 17 for Python, NumPy and PyTorch. Separate runs with seeds 59 and 103 assess variation. With zero-based fold `f`, augmentation uses `seed + 1000*f` in the main process and adds worker index `w` when using workers.

The [sampler](safenet2d/data.py) shuffles and cycles the two class lists, draws four slices from each and shuffles the batch. The trainer takes one optimizer step per batch. Validation and testing use each listed slice once per evaluation.

The trainer uses cross-entropy and SGD with momentum 0.9. The cosine scheduler steps after each epoch with `T_max=200` and a minimum learning rate of 0.0001. By default the trainer runs one configuration. The `--search` option evaluates all 12 combinations below.

| Setting | Default | Search values |
| --- | ---: | --- |
| Initial learning rate | 0.01 | 0.005, 0.01, 0.02 |
| Weight decay | 0.0005 | 0.0001, 0.0005 |
| Classifier dropout | 0.3 | 0.2, 0.3 |

Across candidates and epochs the trainer selects the highest validation ROC-AUC, breaking ties by validation balanced accuracy at 0.50 and then by earlier epoch. An exact tie retains the first checkpoint encountered. The outer test set is evaluated only after selection. A local run records its configuration and validation history in `training.json` and the selected model in `best.pt`. Evaluation verifies the sequence, fold and partition digest before writing local metrics and predictions.

## Check fold metrics

[`examples/fold_metrics.py`](examples/fold_metrics.py) accepts five sets of counts in **TP/FN/TN/FP** order for a single task and sequence. Try these fictional counts, then substitute your own. No images, weights or participant records are needed.

```sh
python examples/fold_metrics.py pediatric 8/2/9/1 9/1/7/3 7/3/10/0 8/2/8/2 9/1/9/1
```

The script reports accuracy, sensitivity, specificity, positive and negative predictive values, and F1. It gives each fold equal weight and uses the sample standard deviation. Pediatric metrics retain full precision until display. For MR-ART use `adult` to round each fold percentage to two decimals before summarizing. The adult comparison used ACC, SEN, SPEC, PPV and F1. The script also provides NPV. Undefined metrics appear as `NA` in the check and `null` in the 2D trainer's JSON.

### What requires individual predictions

ROC-AUC uses continuous scores. The paired pediatric comparisons also require the original test folds, labels and links from project IDs to children. For each of 15,000 bootstrap replicates, children were sampled with replacement within each test fold. A sampled child contributed all associated slices with the same multiplicity across models. The analysis averaged the five paired differences for each sequence and endpoint, then used percentile intervals and two-sided normal tests with bootstrap standard errors. Holm correction covered the 60 comparisons across 15 comparators, two sequences and two endpoints (accuracy and ROC-AUC).

External volume evaluation uses a different sampling unit. See the [external validation example](examples/external_validation.txt) for the reference labels, selection limits and interval calculations. Aggregate counts alone cannot reproduce the paired tests or ROC-AUC.

## Data availability

The participating institutions share responsibility for access to and use of the multicenter pediatric MRI data. Unrestricted public download is currently unavailable. Access depends on institutional approvals, consent conditions, and data-use agreements. You can run inference locally on your own images without access to the study data.

[Download MR-ART v1.0.2 directly from OpenNeuro (ds004173)](https://openneuro.org/datasets/ds004173/versions/1.0.2) for the adult 3D workflow.

This repository contains no MRI scans or individual split assignments from either dataset. Keep local images, participant identifiers, split files, and predictions outside version control.
