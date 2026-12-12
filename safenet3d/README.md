# Adult MR-ART volume pipeline

The adult pipeline works with T1-weighted MR-ART volumes. The public fold plan lists participant identifiers and acquisition conditions and keeps all acquisitions from each participant together within a fold.

From the repository root, supply the location of a local MR-ART copy to prepare a manifest.

```sh
python -m safenet3d prepare --dataset /path/to/mrart --output runs/mrart.csv
```

The CLI also defines training, evaluation, and inference commands. These require the complete core implementations, which will be released after the paper is formally accepted for publication. [Code availability](../README.md#code-availability)
