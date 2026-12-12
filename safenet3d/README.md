# Adult MR-ART data preparation

This directory prepares adult T1-weighted volumes for movement-condition classification. STAND is the negative class. HM1 and HM2 form the positive class.

[Download MR-ART v1.0.2 from OpenNeuro (ds004173)](https://openneuro.org/datasets/ds004173/versions/1.0.2). From the repository root, point the command at your local copy to create a scan index.

```sh
python -m safenet3d prepare --dataset /path/to/mrart --output runs/mrart.csv
```

The command finds standard, headmotion1, and headmotion2 T1w files and writes `subject_id,condition,path` locally. It indexes the acquisitions present in your copy and makes no fold assignments. Keep this file private because it contains identifiers and local paths.

For a local split, add `fold` and `split` columns to a private copy of the index. Use the same role (`train`, `val`, or `test`) for all acquisitions of a participant in each fold. The `read_fold` function checks participant separation within each fold. This preview excludes study split files, adult training code, fitted models, and evaluation records. The local index alone cannot reproduce Table 5.

See the [preprocessing guide](../PREPROCESSING.md#adult-mr-art-inputs) for the adult input grid and intensity transforms. Pediatric five-fold whole-volume scoring is implemented in [`safenet2d/`](../safenet2d/).
