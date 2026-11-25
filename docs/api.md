# Current API notes

See the [API reference](reference/index.md) for full signatures and the
[workflow](workflow.md) for the processing commands.

## U-FISH model selection

`DataRegistration` uses the official generic U-FISH weights when `ufish_model=None`.
Other aliases include `simfish`, `merfish`, `seqfish`, `deepspot`, and `exseq`. You can
also supply a local `.onnx` or `.pth` path. Use `--ufish-model` on the
preprocessing CLI to select a model. Regenerate the stored predictions when
changing models.

```python
from merfish3danalysis.DataRegistration import DataRegistration

registration = DataRegistration(datastore=datastore, ufish_model=None)
```

## RLGC deconvolution and PSFs

```python
from merfish3danalysis.utils.rlgc import chunked_rlgc

deconvolved = chunked_rlgc(image=image_zyx, psf=psf_zyx, gpu_id=0, crop_yx=2048)
```

`crop_yx` sets the retained lateral chunk size. Each chunk uses the full Z
stack and a discarded lateral halo one PSF support wide. A CUDA allocation
failure before reconstruction updates reduces the retained extent by one
quarter. Registration reuses a successful smaller crop on subsequent images.

RLGC rolls back one update when both prediction-to-half KL scores increase.
Lateral chunks share the largest first-local rollback iteration. Chunks that
need more updates resume from a host checkpoint with their original random
state. Set `use_kl=False` to use the voxel fraction and relative change
thresholds, or set `max_iterations` to cap the iteration count.

Supply camera-calibrated counts and a centered PSF on the same voxel grid. The
solver normalizes the PSF by default. Optional `read_noise` is RMS in the same
units as the image. Optional `detector_response` is a positive YX sensitivity
map for images that have yet to be flat-field corrected. Datastore creation
generates a 3D PSF for each channel, including experiments decoded in 2D.

## Preprocessing

The preprocessing CLI deconvolves fiducial and readout images and enables
SOFIMA registration by default. Use `--fiducial-decon-only` to deconvolve
fiducials and process corrected readouts. Use `--no-decon` to disable
deconvolution on both channels. When using `DataRegistration` directly,
`decon_readout=False` is the default.

To rerun global registration and fusion without repeating local preprocessing:

```bash
uv run qi2lab-preprocess /path/to/experiment --global-registration-only --overwrite
```

To recompute local fiducial registration and SOFIMA fields before global
registration and fusion, while retaining readout outputs:

```bash
uv run qi2lab-preprocess /path/to/experiment --fiducial-registration-only --overwrite
```

## Pixel decoding

The decoder implements the mathematical method of
[CoSiD](https://doi.org/10.1093/bioinformatics/btag707) using the existing GPU,
datastore, and registration APIs. Before warping, retain the native processed
intensity where the U-FISH prediction is strictly greater than 0.05 and set
the remaining pixels to zero. There is no prediction weighting, low-pass
filtering, background vector, or intensity clipping.

For each readout, divide by its fixed positive-intensity histogram divisor
and its learned cosine divisor. Decode the resulting unit intensity vector
against the unit codebook. A pixel must pass both the distance and minimum
magnitude cutoffs; the maximum magnitude is unrestricted.

| Setting | Default |
| --- | ---: |
| Histogram quantile | 0.9 |
| Training magnitude | 1.0 |
| Training distance | 0.5176 |
| Training XY component area | 5–12 pixels |
| Training sample limit | 100,000 pixels per plane |
| Entropy penalty | 2.0 |
| L2 penalty | 0.01 |
| Maximum fitting iterations | 10 |
| Final magnitude | 0.75 |
| Final distance | 0.5176 |

Training uses accepted XY components, including blank codewords, independently
of Cellpose segmentation and final 2D or 3D extraction. CuPy evaluates the
positive-intensity histograms, training traces, regularized objective and
analytic gradient. A bounded, projected BFGS solver fits the positive readout
divisors on the GPU without SciPy optimization. Pixel assignment and component
measurements also run on the GPU. The decoder reuses the existing CUDA worker
allocation and RLGC memory budget, retaining registered tiles and intermediate
arrays on the GPU when memory permits. Host-backed processing is retained for
larger tiles. Select the final extraction mode
with `--decode-mode auto|2d|3d`. Auto follows the microscope type; the
default minimum component sizes remain seven pixels in 2D and sixteen
voxels in 3D.

```python
from merfish3danalysis.PixelDecoder import (
    CosineOptimizationConfig,
    PixelDecoder,
)

decoder = PixelDecoder(
    datastore=datastore,
    cosine_config=CosineOptimizationConfig(),
    estimate_chromatic_affines=True,
)
with decoder.gpu_worker_session():
    decoder.optimize_normalization_by_decoding(n_random_tiles=20, n_iterations=10)
    decoder.decode_all_tiles(magnitude_threshold=0.75, distance_threshold=0.5176)
```

The CLI also shares this session across normalization and decoding. Keep the
preprocessed images and round registration fixed within a session; changes to
the chromatic correction invalidate the cached warps automatically. Standalone
normalization and all-tile decoding calls manage their own sessions. Fitting
stops before the maximum iteration count only when consecutive training pixel
selections and codeword assignments agree, chromatic transforms are unchanged,
and further fitting meets the existing solver tolerances.

The optional GPU chromatic fit matches decoded on bits to native U-FISH peak
positions and refines them using masked-intensity weighted centroids. The
constrained RNA RANSAC fit estimates a shared radial XY scale and ZYX
translations relative to the shortest emission wavelength. Residuals are
fitted in native-round physical coordinates and composed with the cumulative
chromatic correction. A single-plane acquisition has no axial information.

```bash
uv run qi2lab-decode /path/to/experiment --estimate-chromatic-affines
```

Use `--fit-magnitude-threshold`, `--fit-min-area`, `--fit-max-area`,
`--histogram-quantile`, `--penalty-entropy`, and `--penalty-l2` to change
normalization settings. The final magnitude and distance cutoffs are separate.
Use `--skip-optimization` to reuse a completed cosine fit; normalization from
the previous decoder must be recomputed. Reprocessing saved local transcripts
with `--reprocess-existing` does not refit or decode pixels.

Within-tile and neighboring-tile duplicates are collapsed before the selected
transcript filter, `--filter-method blank_fraction|lr`. The default
blank-fraction gross misidentification target remains 0.05.

## Cellpose segmentation

`qi2lab-segment` defaults to the `cpsam_v2` model and leaves diameter unset.
Use `--min-cell-area-um2` to exclude small outlines from the global Cellpose
boundaries. This is separate from `--min-size`, the minimum mask size in pixels.

```bash
uv run qi2lab-segment /path/to/experiment --min-cell-area-um2 20
```

To change the cutoff without rerunning Cellpose:

```bash
uv run qi2lab-segment /path/to/experiment --outlines-only --min-cell-area-um2 20
```

This recreates `cell_boundaries/cell_rois.zip` from the saved pixel ROIs. Cell
IDs may change when the retained outlines change. Reload the viewer and rerun
transcript filtering with cell assignment if assignments need to reflect the
updated outlines. Use `--roi-workers` to set the number of ROI workers or
`--no-roi-multiprocessing` to use one worker.

## Viewer

```bash
uv run viewer /path/to/experiment
```

See the [viewer guide](viewer.md) for the available views and overlays.

## Tile export

Export corrected fiducial rounds and readout bits, registered images, and local
decoded spots annotated with their global filtering results:

```bash
uv run qi2lab-export-tile /path/to/experiment --tile-id tile0000
```

The default output is `tile_exports/tile0000/` beside the datastore. Registered
images use the first round's local grid and the stored affine and SOFIMA
transforms; nonidentity warps require CUDA. Chromatic correction is applied
during decoding. The CSV contains `passes_global_filter` and columns from the
global table. Its local coordinates overlay the registered images. The local
and global decoding outputs must belong to the same run.

Use `--output-dir` to select an output directory outside the datastore and
`--overwrite` to replace existing exports.
