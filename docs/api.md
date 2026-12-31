# Current API notes

See the [API reference](reference/index.md) for full signatures and the
[workflow](workflow.md) for the processing commands.

## Open an acquisition

Use `istDatastore` for image and metadata access and `istPreprocess` for
registration and feature prediction. The constructor takes the datastore
directory. If a path may also point to the experiment, use the same lookup
as the [ist3d commands](installation.md#command-line-tools).

```python
from ist3d import istDatastore
from ist3d.utils.dataio import resolve_datastore_path

datastore = istDatastore(resolve_datastore_path("/path/to/experiment"))
print(datastore.tile_ids, datastore.round_ids, datastore.bit_ids)
```

`resolve_datastore_path` looks for `datastore_state/state.json` at the given
path and then in its `istdatastore/` child. It raises `FileNotFoundError`
when neither exists. For [new acquisitions](datastore.md#general-use), pass
a fresh directory directly to `istDatastore`.

## U-FISH predictions

Readout preprocessing and bead calibration use the default weights bundled
with U-FISH. Both decoders use the same saved readout predictions. Regenerate
predictions if a previous run used other weights.

## RLGC deconvolution and PSFs

```python
from ist3d.utils.rlgc import chunked_rlgc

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

For independent XY reconstruction of a multichannel Z stack, use the
in-focus PSF for each optical channel.

```python
from ist3d.utils.rlgc import chunked_rlgc_2d

deconvolved = chunked_rlgc_2d(images=images_czyx, psfs=channel_psfs)
```

For a multi-plane image, `istPreprocess` selects independent XY
reconstructions when the stored PSF is YX or a single Z plane. A volumetric
PSF selects 3D deconvolution. The explicit `chunked_rlgc_2d` wrapper
processes channels and XY planes serially and reuses the GPU caches.
The center Z slice of a volumetric PSF is normalized for the XY convolution.
The native shared split-KL iteration budget applies to lateral chunks within
each plane.

Supply camera-calibrated counts and a centered PSF on the same voxel grid. The
solver normalizes the PSF by default. Optional `read_noise` is RMS in the same
units as the image. Optional `detector_response` is a positive YX sensitivity
map for images that have yet to be flat-field corrected. The qi2lab
converter generates a 3D PSF for each channel. Other converters may
provide single-plane PSFs for independent XY reconstruction.

## Preprocessing

Pass a calibrated [istDatastore](datastore.md) to
[istPreprocess](reference/classes/istPreprocess.md). This example uses the
`ist3d-preprocess` defaults for a complete run.

```python
from ist3d import istDatastore, istPreprocess

datastore = istDatastore("/path/to/experiment/istdatastore")
processor = istPreprocess(
    datastore,
    decon_readout=True,
    overwrite_outputs=True,
    global_registration=True,
)
processor.register_all_tiles()
```

The Python constructor enables fiducial deconvolution and SOFIMA by default.
It uses corrected readouts, reuses saved local results and leaves global
registration off unless requested. Pass options after `crop_yx_decon` by
keyword. Use `register_one_tile(0)` for one tile or
`register_all_tiles(process_readouts=False)` for fiducials alone.

`register_all_tiles()` sets `LocalRegistered` after all tiles, readouts and
any requested global fusion finish. Single-tile and fiducial-only calls leave
that flag unchanged. With `overwrite_outputs=False`, the reference affine
marks a tile's completed fiducial registration. Readout predictions are
reused when their recorded input matches the selected corrected or
deconvolved image.

Set `num_gpus` or `--num-gpus` to distribute moving rounds and readouts.
Each stage uses one spawned process per active GPU in the order set by
`CUDA_VISIBLE_DEVICES`, or starting at GPU 0 when unset. Each process sees
only its assigned GPU as CUDA device 0. Reference deconvolution finishes
on the first visible GPU before the moving rounds start.

`ist3d-preprocess --fiducial-decon-only` uses corrected readouts.
`--no-decon` disables deconvolution for all channels. `ist3d-sim-preprocess`
disables SOFIMA and deconvolves both fiducials and readouts. The simulation
converter supplies a volumetric PSF for axial steps up to 1 µm and a
single-plane PSF for coarser sampling.

### Repeat a processing stage

Choose one mode per invocation of `ist3d-preprocess`. The Python equivalents
use the processor configured above.

| Option | Python call | Work performed |
| --- | --- | --- |
| `--fiducial-registration-only` | `processor.register_all_tiles(process_readouts=False)` | Register fiducials locally and globally and fuse the fiducial alone |
| `--global-registration-only` | `processor.global_register()` | Fit tile placements again and fuse fiducials and configured stains |
| `--global-fusion-only` | `processor.fuse_global_registered()` | Fuse using saved placements, fitting them first if absent |

With `--fiducial-decon-only`, a full run still predicts readout features
on corrected images. `--fiducial-registration-only` skips readouts and
dedicated stains.
Each fusion replaces the projection and clears its labels and cell outlines.

The CLI recomputes local outputs by default. Use `--no-overwrite` to reuse
completed local work. Match the original deconvolution settings when
repeating a stage. For example, to fuse corrected fiducials again, run

```bash
uv run ist3d-preprocess /path/to/experiment --global-fusion-only --no-decon
```

## Bead calibration

For a separate bead calibration, supply the multichannel image. The
optional `--datastore` argument saves the calibration in the existing
acquisition as well as writing the JSON file.

```bash
uv run ist3d-chromatic-calibration /path/to/beads.ome.tif \
  --datastore /path/to/experiment --output chromatic_calibration.json
```

## Cellpose segmentation

Configure optional `datastore.segmentation_sources` before acquisition Scene
initialization. The `qi2lab-convert` command accepts `--nucleus-source ROUND CHANNEL`
and `--cell-source ROUND CHANNEL` (zero-based). See
[segmentation sources](datastore.md#segmentation-sources) for the datastore API.
Dedicated stains follow readout RLGC settings and are not decoded or processed
by U-FISH. `ist3d-segment` uses the registered cell and nuclear maximum
projections, retaining the original 2D segmentation and ROI coordinate grid.

`ist3d-segment` defaults to the `cpsam_v2` model and leaves diameter unset.
Use `--min-cell-area-um2` to exclude small outlines from the global Cellpose
boundaries. This is separate from `--min-size`, the minimum mask size in pixels.

```bash
uv run ist3d-segment /path/to/experiment --min-cell-area-um2 20
```

To change the cutoff without rerunning Cellpose:

```bash
uv run ist3d-segment /path/to/experiment --outlines-only --min-cell-area-um2 20
```

This recreates `cell_boundaries/cell_rois.zip` from the saved pixel ROIs. Cell
IDs may change when the retained outlines change. Reload the viewer and rerun
transcript filtering with cell assignment if assignments need to reflect the
updated outlines. Use `--roi-workers` to set the number of ROI workers or
`--no-roi-multiprocessing` to use one worker.

## Viewer

```bash
uv run ist3d-viewer /path/to/experiment
```

See the [viewer guide](viewer.md) for the available views and overlays.

## Tile export

Export corrected fiducial rounds and readout bits, registered images, and local
decoded spots annotated with their global filtering results:

```bash
uv run ist3d-export-tile /path/to/experiment --tile-id tile0000
```

The default output is `tile_exports/tile0000/` beside the datastore. Registered
images use the first round's local grid and the stored affine and SOFIMA
transforms; nonidentity warps require CUDA. Chromatic correction is applied
during decoding. The CSV contains `passes_global_filter` and columns from the
global table. Its local coordinates overlay the registered images. The local
and global decoding outputs must belong to the same run.

Use `--output-dir` to select an output directory outside the datastore and
`--overwrite` to replace existing exports.
