# SAFE-Net

SAFE-Net detects artifacts in magnetic resonance images. The model described in the manuscript has three modules: FDSG, AAP, and CRAF. It classifies pediatric MRI slices and combines the predictions of five fold-specific models for complete-volume decisions.

## Code availability

The public version retains the interfaces for FDSG, AAP, and CRAF. The three module bodies contain only release placeholders. **We will release the complete core code after the paper is formally accepted for publication.**

The [preprocessing guide](PREPROCESSING.md) describes the available data preparation code and input formats. End-to-end training, evaluation, and inference require the three core implementations.

## Repository layout

| Directory | Contents |
| --- | --- |
| [`safenet2d/`](safenet2d/) | Manuscript SAFE-Net architecture with a CRAF fusion interface, pediatric T1WI and T2WI slice workflows, and five-fold complete-volume scoring. |
| [`safenet3d/`](safenet3d/) | Data preparation and the public participant-grouped fold plan for the separate adult MR-ART experiment. |

## Getting started

Install the dependencies and inspect the available commands from the repository root.

```sh
python -m pip install -r requirements.txt
python -m safenet2d --help
python -m safenet3d --help
```

Generate a small synthetic dataset for inspecting the 2D input format.

```sh
python -m safenet2d make-demo --out demo/2d
```

The [adult MR-ART notes](safenet3d/README.md) describe how to prepare a local volume manifest.

## Pediatric complete-volume scoring

`python -m safenet2d infer-volume` uses five CRAF-based slice models for the same sequence. For T1WI, it counts slices with probability at least 0.95 within each fold and averages the five counts. The decision threshold is 3.0. For T2WI, it averages the five probabilities for each slice and takes the linearly interpolated 95th percentile. The decision threshold is 0.79.
