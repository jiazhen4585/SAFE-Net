# Adult MR-ART data preparation

This package indexes adult T1-weighted MRI volumes and prepares single-channel 3D tensors. It groups the standard acquisition (STAND) as class 0 and both instructed head-motion acquisitions (HM1 and HM2) as class 1. The public tools cover scan indexing, partition checks and preprocessing. The training protocol below describes how the adult model was evaluated. A 3D trainer and trained weights are outside this release.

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

## Adult 3D experiment

The adult model takes a complete 32 × 224 × 224 volume. It was trained independently of the pediatric models. The binary target comes from the instructed acquisition condition. The radiologist quality grades did not change these labels.

- **Architecture.** Non-overlapping 4 × 16 × 16 patches give 1,568 Transformer tokens of width 256. The encoder has two blocks, eight heads and dropout 0.2. The CNN has a stride-2 stem and four residual stages of widths 32, 64, 128 and 256. Its final 2 × 14 × 14 grid gives 392 local tokens. The model uses FDSG in both branches, AAP after CNN stages 2 and 3, and CRAF before a 512 → 128 → 2 classifier with ReLU and dropout 0.3.
- **Assignment.** Group all available scans from each adult in one role per fold. Draw 12 validation participants from the development portion of each run. The [fold counts](../examples/mrart_folds.txt) distinguish participants from scans.
- **Training.** Use random initialization with training seed 0. Draw one STAND and one pooled HM1/HM2 scan per batch, sampling with replacement within each class and shuffling each pair. Use unweighted cross-entropy and no stochastic spatial augmentation. Train with Adam for 500 epochs at an initial learning rate of 0.0002 and weight decay of 0.0001. Step ExponentialLR once every 50 epochs with a factor of 0.7.
- **Selection.** Rank checkpoints by validation ROC-AUC, then by overall validation accuracy, then by earlier epoch. Save the last epoch separately. Evaluate the validation-selected checkpoint on the held-out scans, once per scan.
- **Reporting.** A class-1 softmax probability ≥ 0.50 predicts instructed motion. ROC-AUC uses continuous probabilities. For accuracy, sensitivity, specificity, PPV and F1, round each fold's percentage to two decimals before calculating the equally weighted mean and sample standard deviation.
