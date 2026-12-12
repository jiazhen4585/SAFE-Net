# Data preprocessing

See [Data availability](README.md#data-availability) for the access conditions on Ped-ART and the Wuxi cohort. The examples below use synthetic pediatric inputs and a user-supplied local copy of [MR-ART v1.0.2](https://openneuro.org/datasets/ds004173/versions/1.0.2). Prepare manifests locally. This release includes no study images or split assignments.

## Pediatric 2D slice classification

The primary slice pipeline follows the manuscript's Preprocessing section and Supplementary Tables S17 and S32. T1WI and T2WI are processed as separate sequences. [Implementation](safenet2d/data.py)

1. **Read the axial slice.** The raw input is a scalar 3D NIfTI whose last stored axis indexes axial slices. Supply a zero-based index in stored order. The loader checks that the NIfTI affine labels the final axis as inferior or superior and preserves the stored voxel grid and slice indices.
2. **Prepare a single intensity channel.** For a raw slice, clip intensities at its 2nd and 98th percentiles, scale the clipped interval to `[0, 1]`, and resize to `512 × 512` using Lanczos interpolation. The implementation keeps floating-point values and clips interpolation overshoot to the same interval. Prepared 8-bit grayscale exports can also be supplied. The loader converts these exports to `[0, 1]` by dividing by 255. Use already clipped and scaled grayscale exports for this path.
3. **Compute normalization from the fitting split.** For each sequence and outer fold, calculate the pixel mean and population standard deviation over the deterministic prepared fitting slices. Apply `(x - mean) / std` with these values to that fold's fitting, validation, and test inputs.
4. **Apply fitting-only augmentation before normalization.** Draw a scale `s` uniformly from `[0.75, 1.5]` and set `a = 1 + 0.15(s - 1)`. Resize with horizontal factor `s√a` and vertical factor `s/√a` using bicubic interpolation, then center crop or pad. With probability 0.5, rotate by an integer angle from −15° to 14° using bilinear interpolation. With probability 0.5, flip horizontally. The fill intensity is 0.5. Validation and testing use deterministic resize and normalization.

The manifest schema is `sequence,fold,split,subject_id,path,label,slice_index`. Use `T1` or `T2`, folds `0` through `4`, and the roles `fit`, `val`, and `test`. Label `0` means artifact-free and `1` means artifact-present. Paths are relative to the manifest directory unless absolute. Leave `slice_index` empty for a prepared grayscale image. Use a stable subject identifier across all scans and slices from a child.

Code folds 0–4 correspond to manuscript folds 1–5. Keep all slices, linked series, and repeat examinations of each child in one role per fold. Each child belongs to the outer test set exactly once per sequence. Keep the manifest unchanged between training and evaluation. The loader relies on the supplied subject identifiers. The demo contains only fold 0 and omits the optional NIfTI index column for its PNG rows.

The loader checks that a source file belongs to one subject, a slice has a consistent label across folds, and complete five-fold manifests cover the same inputs. It cannot link copies of an image saved under different paths. The trainer saves a SHA-256 digest of the selected fold's roles, identifiers, image paths, indices, and labels. Evaluation checks this digest before using a checkpoint. This check covers manifest records and does not verify image contents. Standalone image inference requires no study manifest.

## Pediatric complete-volume scoring

The five-model scoring step follows Supplementary Table S150. Every fold processes the same eligible axial slices and uses its own fitting normalization. The reference raw-volume adapter clips and scales by the **whole volume's** 2nd and 98th percentiles, retains planes with a nonzero value after scaling, rotates each plane 90 degrees counterclockwise in its stored array, and applies square Lanczos resizing. The JSON output includes the retained source indices and a probability row for each of the five folds. [Slice preparation](safenet2d/data.py) · [Volume scoring](safenet2d/inference.py)

The indexed slice loader scales one plane at a time and preserves its stored orientation. The volume adapter uses a different intensity range and orientation. Table S150 defines the aggregation and cutoffs. The adapter provides a reference input path and has not been verified against the original Wuxi input tensors.

Run the preparation steps on generated data without model code or weights.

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
```

## Adult MR-ART inputs

The separate adult dataset uses a target grid of `32 × 224 × 224` in depth, height, and width, as specified in the manuscript. The loader converts stored array order to ZYX for the tensor, applies a whole-volume z-score, and uses area interpolation to reach that grid. The output is a single-channel tensor shaped `[1, 32, 224, 224]`. Effective voxel spacing depends on the source volume. [Implementation](safenet3d/data.py) · [Local scan indexing](safenet3d/README.md)

```python
from safenet3d.data import read_volume

volume = read_volume("path/to/mrart_volume.nii.gz")
print(tuple(volume.shape))
```
