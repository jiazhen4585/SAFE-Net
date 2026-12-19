# Data preprocessing

The 2D examples run on synthetic data. The 3D workflow uses adult T1-weighted scans from a local [MR-ART download](https://openneuro.org/datasets/ds004173/versions/1.0.2). See [Data availability](README.md#data-availability) for access conditions.

## Pediatric 2D slice classification

The [slice loader](safenet2d/data.py) processes T1WI and T2WI separately. It produces one grayscale channel per slice. The default spatial dimensions are 512 × 512 pixels.

### Input formats

- **NIfTI** — Use a scalar 3D `.nii` or `.nii.gz` file. The last stored axis must index axial slices. The loader checks the affine for an inferior or superior axis code and uses zero-based indices in stored order. It clips each selected slice at its 2nd and 98th percentiles and maps the clipped interval to [0, 1]. A collapsed percentile range produces an all-zero slice.
- **Prepared images** — Supply an 8-bit grayscale image that has already been clipped and scaled. The loader divides the pixel values by 255. Leave the slice index empty.

Both paths resize to a square using floating-point Lanczos interpolation and clip interpolation overshoot to [0, 1].

### Local manifest

Create a CSV with the following fields. Keep the file on your own system.

| Field | Values |
| --- | --- |
| `sequence` | `T1` or `T2` |
| `fold` | Outer fold number from 0 through 4 |
| `split` | `fit`, `val`, or `test` |
| `subject_id` | A consistent local identifier for a child across all scans and repeat examinations |
| `path` | Absolute path or a path relative to the CSV directory |
| `label` | 0 for artifact-free, 1 for artifact-present |
| `slice_index` | Zero-based plane index for NIfTI inputs. This column is optional for prepared images. |

Keep all observations from each child in one role per fold within each sequence. Map linked project IDs to the same `subject_id` before splitting. Each partition must contain both classes. In a complete five-fold manifest, each child belongs to the outer test set exactly once per sequence. The synthetic demo contains only fold 0.

The [pediatric fold example](examples/pediatric_folds.txt) shows how two project IDs stay together and how T1WI and T2WI folds can differ. Keep [external validation volumes](examples/external_validation.txt) outside this CSV.

The loader checks that each source file belongs to one subject, slice labels agree across folds, and all five folds cover the same inputs. It cannot identify duplicate images stored at different paths. The trainer saves a SHA-256 digest of the selected fold's roles, identifiers, paths, indices, and labels. Evaluation checks this digest against the supplied manifest. Image contents are outside the digest. Image inference uses the normalization stored in the checkpoint and requires no split file.

### Normalization and augmentation

For each sequence and outer fold, compute the pixel mean and population standard deviation across the resized fitting slices before augmentation. Apply the following operations to fitting slices only.

1. Sample scale `s` uniformly from [0.75, 1.5] and set `a = 1 + 0.15(s - 1)`.
2. Resize with horizontal factor `s√a` and vertical factor `s/√a` using bicubic interpolation. Center crop or pad to the input dimensions.
3. With probability 0.5, rotate by an integer angle from −15° through 14° using bilinear interpolation.
4. With probability 0.5, flip horizontally.

Padding and rotation use a fill intensity of 0.5. Normalize each slice as `(x - mean) / std` after augmentation. Validation and testing use deterministic resizing and the same fitting statistics.

## Pediatric complete-volume scoring

The volume loader computes the 2nd and 98th percentiles across the **entire volume**. It scales the volume to [0, 1], keeps planes with at least one nonzero value after scaling, and rotates each retained plane 90° counterclockwise in its stored array. Each model receives the same planes after square Lanczos resizing and uses its own fitting statistics.

The indexed slice loader uses per-slice scaling and preserves the stored orientation. Use [`complete_volume_slices`](safenet2d/data.py) to inspect the inputs for volume scoring. The [five-model aggregation example](README.md#score-a-volume-from-slice-probabilities) explains how to combine probabilities.

### Try both input paths

From the repository root, generate a new set of example files.

```sh
python -m safenet2d make-demo --out demo/preprocessing
```

```python
from safenet2d.data import complete_volume_slices, read_slice, resize_slice

path = "demo/preprocessing/T1_volume.nii.gz"
slice_image = read_slice(path, index=1, image_size=512)
indices, planes = complete_volume_slices(path)
first_volume_image = resize_slice(planes[0], image_size=512)
print(slice_image.shape, indices.tolist(), first_volume_image.shape)
# (512, 512) [1, 2, 3, 4] (512, 512)
```

## Adult MR-ART inputs

The [3D loader](safenet3d/data.py) transposes the stored voxel array from XYZ to ZYX, applies a whole-volume z-score, and uses area interpolation to produce a 32 × 224 × 224 grid in depth, height, and width. Effective voxel spacing depends on the source volume.

Follow the [local scan indexing instructions](safenet3d/README.md) and pass the path of a downloaded scan to the loader.

```python
from safenet3d.data import read_volume

volume = read_volume("path/to/mrart_volume.nii.gz")
print(tuple(volume.shape))  # (1, 32, 224, 224)
```
