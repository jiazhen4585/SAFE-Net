# Adult MR-ART data preparation

This directory prepares T1-weighted MR-ART volumes for the separate adult volumetric experiment. The public fold plan keeps all acquisitions from each participant together within a fold.

From the repository root, supply the location of a local MR-ART copy to prepare a manifest.

```sh
python -m safenet3d prepare --dataset /path/to/mrart --output runs/mrart.csv
```

See the [preprocessing guide](../PREPROCESSING.md#adult-mr-art-inputs) for the adult input grid and intensity transforms. Pediatric five-fold whole-volume scoring is implemented in [`safenet2d/`](../safenet2d/).
