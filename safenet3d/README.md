# Adult MR-ART data preparation

This directory prepares adult T1-weighted volumes for movement-condition classification. STAND is the negative class. HM1 and HM2 form the positive class.

[Download MR-ART v1.0.2 from OpenNeuro (ds004173)](https://openneuro.org/datasets/ds004173/versions/1.0.2). MRI scans are hosted by OpenNeuro. From the repository root, point the command at your local copy to create a manifest.

```sh
python -m safenet3d prepare --dataset /path/to/mrart --output runs/mrart.csv
```

The included CSV contains split metadata for public MR-ART identifiers. It keeps each participant's acquisitions together within a fold. This is a reference split for data preparation. Its correspondence to the updated Table 5 evaluation has not been established. The preview does not include the adult training code, fitted models, or evaluation records.

See the [preprocessing guide](../PREPROCESSING.md#adult-mr-art-inputs) for the adult input grid and intensity transforms. Pediatric five-fold whole-volume scoring is implemented in [`safenet2d/`](../safenet2d/).
