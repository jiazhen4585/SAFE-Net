# SAFE-Net

SAFE-Net detects artifacts in magnetic resonance images. This repository provides the project structure and supporting code for pediatric 2D slice classification and adult 3D volume classification.

## Code availability

The public version retains the interfaces for FDSG, AAP, and CRAF. Their bodies contain only release placeholders. The corresponding volumetric FDSG and AAP implementations and the historical 3D ATFF fusion are also reserved for the full release. **We will release the complete core code after the paper is formally accepted for publication.**

The 2D and 3D data preparation code and command-line help are available now. End-to-end model training, evaluation, and inference require the core implementations. Trained model weights and MRI images are outside the scope of this preview.

## Repository layout

| Directory | Contents |
| --- | --- |
| [`safenet2d/`](safenet2d/) | Pediatric T1WI and T2WI slice pipelines and five-fold complete-volume scoring. |
| [`safenet3d/`](safenet3d/) | Adult MR-ART volumetric pipeline and the public participant-grouped fold plan. |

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
