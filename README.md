# SAFE-Net

SAFE-Net detects artifacts in pediatric brain MRI. It combines Frequency-Domain Statistical Gating (FDSG), Anisotropic Artifact Perception (AAP), and Cross-Representation Attention Fusion (CRAF). We train separate slice classifiers for T1WI and T2WI. For external evaluation, five fold-specific models for the same sequence contribute to each volume decision.

## Code and weights

This preview includes preprocessing, the pediatric model structure, and the interfaces for FDSG, AAP, and CRAF. The three implementations and trained weights are currently withheld. **We plan to release the complete core code and trained weights for inference after formal acceptance of the paper, subject to the pending patent application and institutional permissions.**

You can run the [preprocessing examples](PREPROCESSING.md) and calculate volume scores from supplied slice probabilities. End-to-end training, evaluation, and image inference require the withheld implementations. The adult MR-ART directory currently covers data preparation only.

## Data availability

**Ped-ART and the Wuxi external cohort.** The participating institutions share responsibility for protecting pediatric data and governing their use. These images and patient-level records are currently unavailable for unrestricted public download. Access remains subject to the institutions' approvals, consent conditions, and data-use agreements. The planned release of inference code and weights will allow researchers to use their own images without access to the study cohorts.

**MR-ART.** [Download MR-ART v1.0.2 from OpenNeuro (ds004173)](https://openneuro.org/datasets/ds004173/versions/1.0.2). The [adult preparation command](safenet3d/README.md) reads a local copy.

This release contains no study images or dataset split manifests. Keep your images, participant identifiers, split files, and predictions outside version control.

## Repository layout

| Directory | Contents |
| --- | --- |
| [`safenet2d/`](safenet2d/) | Manuscript SAFE-Net architecture with a CRAF fusion interface, pediatric T1WI and T2WI slice workflows, and five-fold complete-volume scoring. |
| [`safenet3d/`](safenet3d/) | Local scan indexing and volume preprocessing for the separate adult MR-ART experiment. |

## Getting started

The preprocessing examples were tested with Python 3.9.18. Install the dependencies and inspect the available commands from the repository root.

```sh
python -m pip install -r requirements.txt
python -m safenet2d --help
python -m safenet3d --help
```

Generate a small synthetic dataset for inspecting the 2D input format.

```sh
python -m safenet2d make-demo --out demo/2d
```

The [adult MR-ART notes](safenet3d/README.md) describe how to index locally downloaded volumes.

## Pediatric training protocol

The training entry point covers one sequence and one outer fold at a time. Its default runs one configuration. The `--search` flag selects the 12-candidate grid in Supplementary Tables S31 and S104. The reference protocol uses seed 17, 200 epochs, and batches of eight slices. Only the fitting sampler balances the classes. Checkpoints are ranked by validation ROC-AUC, then balanced accuracy at 0.50, then the earliest epoch.

Evaluation returns per-fold metrics. To summarize the five held-out folds as in the manuscript, compute each metric within each fold and report the unweighted mean and sample standard deviation across the five values. If a fold has no predicted positives or no predicted negatives, the corresponding PPV or NPV is undefined and recorded as JSON `null`. The preview contains no pediatric study splits or prediction records.

## Pediatric complete-volume scoring

The external scoring rule in Supplementary Table S150 is available as [`aggregate_probabilities`](safenet2d/inference.py). Supply a matrix with five model rows and one column per eligible slice in the same order for every model. The function returns the score and the fixed cutoff. A score at or above the cutoff is positive.

- **T1WI** — Count slices with probability at least 0.95 within each model, then average the five counts. The cutoff is 3.0.
- **T2WI** — Average the five probabilities at each slice, then take the linearly interpolated 95th percentile across slices. The cutoff is 0.79.

These rules apply the cutoffs selected on internal out-of-fold scores. The preview does not include the original threshold selection records. The combined volume decision and the mean of the five individual model ROC-AUCs are separate quantities.
