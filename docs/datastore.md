# istDatastore overview

`istDatastore` stores MERFISH images and their spatial relationships in
[OME-NGFF v0.6](https://ngff.openmicroscopy.org/latest/) Scenes. The datastore
uses [yaozarrs](https://imaging-formats.github.io/yaozarrs/) for metadata,
TensorStore for array I/O and [Parquet](https://parquet.apache.org/) for tables.

## Datastore version

Regenerate earlier datastores from the original acquisition data, including
development stores created before the 0.16.0 channel metadata layout changed.
For qi2lab microscopes, run `uv run ist-datastore /path/to/experiment` with
a fresh output directory. The default is `/path/to/experiment/istdatastore/`.

ist3d records its version at creation in `datastore_state/state.json`.
Opening the datastore checks `Version` against the installed package version
and reads the processing flags and acquisition metadata. Each Scene declares
OME-NGFF version `0.6`. yaozarrs reads its metadata on first use.

The codebook, images, PSFs and processing results are read on demand. Each
product has one path. Saving it again overwrites it and leaves other products
unchanged. After an interrupted run or a change to input pixels or registration
settings, rerun preprocessing with `overwrite_outputs=True` or
`qi2lab-preprocess --overwrite`.

## Selecting images

Pass a zero-based index or a stored identifier for each tile, round, or bit.
For example, `tile=0, round=0` and `tile="tile0000", round="round001"`
select the same acquisition. Native image readers return `None` for empty
optical channels and products that have yet to be written. Both
`local_image_path` and `fused_image_path` return `None` until the Scene
records the image.

## Important considerations

To create an `istDatastore`, collect the following metadata.

- the effective xy pixel size and z step
- the objective numerical aperture
- the immersion media refractive index
- the global stage zyx position at each tile
- the camera orientation with respect to the stage orientation
- the direction of stage motion with respect the camera view
- the bits that were collected in each round
- the acquisition order in each tile (channel,z) or (z,channel)
- the excitation and emission wavelengths for each channel

Camera pixels are square. Set `voxel_size_zyx_um` to `[z_step, pixel_size, pixel_size]`
before saving images. The datastore records spacing to 0.001 µm. Fiducial
fusion downsamples both lateral axes by the same factor toward the Z step.

Most of these are straightforward to obtain. The camera orientation and stage direction can be the trickiest. In our experience, one way to figure this out is to load a few tiles in the NDV datastore viewer and compare the image orientation with the recorded stage direction.

Because there are so many different microscopes and microscope acquisition software, we rely on the user to provide the images in the correct orientation such that a positive displacement in the global stage coordinates corresponds to a positive displacement in the image and vice-versa. In the [Zhuang lab examples](examples/zhuang_lab_mouse_brain.md), we show how to determine the camera and stage orientations when the metadata is not available.

## Codebook and Experiment Order files

For iterative multiplexing, we need to know the codebook, which connects genes and codewords, and the experiment order, which connects rounds and bits.

We expect these to be in `.csv` or `.tsv` format. 

For example, a 16-bit codebook `codebook.tsv` should have the following structure:

| codeword | bit01 | bit02 | bit03 | bit04 | bit05 | bit06 | bit07 | bit08 | bit09 | bit10 | bit11 | bit12 | bit13 | bit14 | bit15 | bit16 |
| ---- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| word 1 | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| word 2 | 0 | 0 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 1 |
| word 3 | 1 | 0 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| word 4 | 0 | 0 | 1 | 0 | 1 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
|  --------  | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| word N | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 1 | 0 | 0 |

`exp_order` should have N columns. The first column is the round, starting from `1`. The remaining columns are the readout bits in the codebook, in order of acquisition. **Important: we assume that each tile has a fiducial channel. If there is not, this software package will not work for your experiment.**

For a 16-bit codebook, where we acquire the bits in sequential order within rounds and across rounds, the `exp_order.tsv` will look like:

| round | readout 1 | readout 2 |
| ----- | --------- | --------- |
|   1   |     1     |     2     |
|   2   |     3     |     4     |
|   3   |     5     |     6     |
|   4   |     7     |     8     |
|   5   |     9     |     10    |
|   6   |     11    |     12    |
|   7   |     13    |     14    |
|   8   |     15    |     16    |

## Segmentation sources

Nuclear and cell stains may reuse existing fiducials or readouts, or be acquired
as separate nonbarcoded channels. Define their source pairs after the experiment
order and before calling `initialize_acquisition()`. Both indices are zero-based; optical
channel 0 is the fiducial.

For an eight-round, 16-bit acquisition with both stains in an additional round,
append the row [9, 0, 0] to the experiment order and set:

```python
datastore.segmentation_sources = {"nucleus": (8, 1), "cell": (8, 2)}
```

Keep the codebook unchanged. Save native ZYX stacks and wavelengths through
the same API as the fiducial and barcode images, using the zero-based optical
channel selector:

```python
datastore.save_local_corrected_image(
    nucleus_zyx,
    tile=tile_idx,
    round=8,
    channel=1,
    psf_idx=1,
    shading_correction=True,
)
datastore.save_local_wavelengths_um((0.561, 0.590), tile=tile_idx, round=8, channel=1)
```

Use the corresponding channel 2 and wavelengths for the cell stain.
A stain that is also the first-round fiducial instead uses
`{"nucleus": (0, 0)}`. A positive bit slot reuses the corresponding readout.
Unreferenced zero-bit slots represent absent images. Supply just one role for
single-channel segmentation, or omit both roles and skip Cellpose when
segmentation is unavailable.

Preprocessing registers all acquisition rounds and deconvolves dedicated stains
according to the readout setting, without U-FISH. Global fusion places the
configured segmentation volumes on the downsampled fiducial world grid.
Fusing only the fiducial
replaces the grid and removes links to stains from the previous fusion.
Access the full 3D volumes with
`datastore.load_global_fused_image("nucleus", return_future=None)` and
`datastore.load_global_fused_image("cell", return_future=None)`.
Cellpose consumes only their YX maximum projections.

## General use

Here, we use a hypothetical dataset that only has one round with two bits. We assume the data is already gain, offset, and hot pixel corrected.

Tiles, rounds, and bits are indexed from `0` in the Python API. Datastore IDs are zero-padded strings: tiles start at `tile0000`, rounds at `round001`, and bits at `bit001`.

Set the acquisition and camera properties on one datastore instance, then call
`initialize_acquisition()` to save them before opening the store in other workers.
Later property changes are saved immediately.

```python
from pathlib import Path

import numpy as np
import pandas as pd
from tifffile import imread

from ist3d import istDatastore

# define the datastore directory and create the datastore
root_path = Path(r"/path/to/dataset/")
raw_path = root_path / "raw_data"
datastore = istDatastore(root_path / "istdatastore")

# The experiment order determines the round and bit counts.
datastore.channels_in_data = ["alexa488", "alexa561", "alexa647"]
datastore.codebook = pd.read_csv(raw_path / "codebook.csv")
datastore.experiment_order = pd.read_csv(raw_path / "exp_order.csv").to_numpy()
datastore.num_tiles = 1
datastore.microscope_type = "3D"
datastore.tile_overlap = 0.2
datastore.e_per_ADU = 0.51
datastore.na = 1.35
datastore.ri = 1.51
datastore.binning = 1
datastore.noise_map = np.zeros((2048, 2048), dtype=np.uint16)
datastore.voxel_size_zyx_um = [0.31, 0.098, 0.098]
datastore.channel_psfs = channel_psfs  # One ZYX array per channel.

# Connect all tiles, rounds, and channels and mark calibrations complete.
datastore.initialize_acquisition()
tile_idx = 0

# code to read image tile here
# Assume the images are of shape [n_channels, nz, ny, nx]
fiducial_data = imread(raw_path / "tile001" / "image.tif")[0, :]

# save image data for tile = 0, round = 0, fiducial
datastore.save_local_corrected_image(
    fiducial_data,
    tile=0,
    psf_idx=0,
    gain_correction=True,
    hotpixel_correction=True,
    shading_correction=False,
    round=0,
)

# save stage position for tile = 0, round = 0, fiducial
datastore.save_local_stage_position_zyx_um(
    [1000.0, 200.0, 500.0],
    np.eye(4, dtype=np.float32),
    tile=0,
    round=0,
)

# save excitation and emission wavelengths for tile = 0, round = 0, fiducial
# this position is used for any bits linked to this round
datastore.save_local_wavelengths_um(
    (0.488, 0.520),
    tile=0,
    round=0,
)

# code to read image tile here
# Assume the images are of shape [n_channels, nz, ny, nx]
bit001_data = imread(raw_path / "tile001" / "image.tif")[1, :]

# save first readout channel for tile = 0, bit = 0 (bit001)
datastore.save_local_corrected_image(
    bit001_data,
    tile=0,
    psf_idx=1,
    gain_correction=True,
    hotpixel_correction=True,
    shading_correction=False,
    bit=0,
)

# save excitation and emission wavelengths for tile = 0, bit = 0
datastore.save_local_wavelengths_um(
    (0.561, 0.590),
    tile=0,
    bit=0,
)

# code to read image tile here
# Assume the images are of shape [n_channels, nz, ny, nx]
bit002_data = imread(raw_path / "tile001" / "image.tif")[2, :]

# save second readout channel for tile = 0, bit = 1 (bit002)
datastore.save_local_corrected_image(
    bit002_data,
    tile=0,
    psf_idx=2,
    gain_correction=True,
    hotpixel_correction=True,
    shading_correction=False,
    bit=1,
)

# save excitation and emission wavelengths for tile = 0, bit = 1
datastore.save_local_wavelengths_um(
    (0.635, 0.670),
    tile=0,
    bit=1,
)

# Mark corrected data complete
datastore.datastore_state = {"Corrected": True}
```

## Flatfield estimation

BaSiCPy tunes flatfield smoothness separately for each optical channel
using maximum-Z projections.

Use `datastore.flatfield_tile_ids` to read all tiles that passed the first-round
fiducial signal screen, including eligible tiles omitted by subsampling.
The datastore stores fitted or supplied maps in `datastore.channel_shading_maps`
in CYX order. The optional `illuminations.ome.tif` export can be reused for
other acquisitions. Applying a flatfield preserves the native image layout,
camera corrections, and PSF association.

## SOFIMA deformable registration convention

When deformable local registration is enabled, preprocessing estimates a SOFIMA
residual flow field after affine registration to the first round. The field is
stored as a displacement image in the acquisition Scene.

The array has shape `(3, z, y, x)`, with `X, Y, Z` displacement channels and
`Z, Y, X` spatial axes. Values are relative displacements in reference-image
pixels. Adding the interpolated field to a first-round reference coordinate gives
the coordinate in the affine-initialized moving image.

The datastore reads the spatial and vector axis orders from the NGFF coordinate
systems. The dataset scale gives the sample spacing (`map_stride_zyx_px`) and
its translation gives the first sample's location (`map_box_start_xyz_px`).
SOFIMA vectors are patch-centered, so the first sample is normally at half
the patch size. The field also records the lattice extent
(`map_box_size_xyz_px`) and the output grid shape (`reference_shape_zyx_px`).

## Datastore structure

The datastore root is a directory containing separate NGFF v0.6 Scenes and
associated product folders. Each image has a fixed path. Saving it again
overwrites the same image. Reopen any lazy readers after a write.

```text
/experiment
├── raw_data/
└── istdatastore/
    ├── tiles.ome.zarr/                  # acquisition Scene, images and transforms
    │   ├── image_tile0000_round001_corrected_data.ome.zarr/
    │   ├── image_tile0000_bit001_decon_data.ome.zarr/
    │   ├── image_tile0000_channel009_001_corrected_data.ome.zarr/
    │   └── coordinateTransformations/field_tile0000_round002/
    ├── fiducial_fusion.ome.zarr/        # downsampled 3D fiducial and segmentation fusion Scene
    ├── fiducial_projection.ome.zarr/    # projection Scene and Cellpose labels
    ├── fused.ome.zarr/                  # optional full-resolution fusion Scene
    ├── camera/
    │   ├── camera_noise.ome.zarr/
    │   └── camera_metadata/camera.json
    ├── shading/
    │   ├── shading_maps.ome.zarr/
    │   └── shading_metadata/flatfield_tile_ids.json
    ├── psfs/
    │   ├── images/psf_000.ome.zarr/
    │   └── psf_metadata/manifest.json
    ├── acquisition/
    │   ├── acquisition_metadata/acquisition.json
    │   ├── experiment_order/experiment_order.parquet
    │   └── codebook/codebook.parquet
    ├── datastore_state/state.json
    ├── ufish/localizations/<tile>/<bit>.parquet
    ├── codewords/
    │   ├── tiles/
    │   ├── global_filtered/
    │   └── normalization/
    ├── cell_boundaries/
    │   ├── cell_rois.zip
    │   └── pixel_rois.zip
    ├── fiducial_projection_tiff/        # optional TIFF export
    ├── fused_tiff/                      # optional per-channel TIFF exports
    ├── proseg/3D/                       # optional native Proseg output
    └── baysor/3D/                       # optional native Baysor output
```

The projection Scene is created during fiducial fusion and holds the Cellpose
labels. Replacing the projection clears its labels, outlines and ROI files.
ImageJ ROIs are stored under `cell_boundaries/` in global and pixel
coordinates. Per-tile and filtered global codewords are stored under
`codewords/`; named decode runs use `runs/<run>/` within those folders.

## Metadata conventions

- Each tile, round, and channel image has a Scene relationship to the common
  world coordinate system. Acquisition rounds are separate images, not time
  points. Later rounds register to their tile's first round; stage, camera, and
  global transforms place the first round in the shared world.
- Native fiducial and readout arrays remain in their acquisition frame. Decoding
  applies the stored local affine, applicable optimizer chromatic correction,
  and SOFIMA field; registration and fusion retain their existing behavior.
- Readout corrected images are expected after conversion. Deconvolved and
  feature-predictor images are produced when their corresponding processing
  stages run. Use `local_image_path` and the datastore readers to access them.
- Calibration arrays are NGFF v0.6 images. The `images` list in
  `psfs/psf_metadata/manifest.json` names the files in `psfs/images/` in channel
  order. Each corrected image's `psf_idx` indexes that list. `channel_psfs`
  returns the float32 arrays in that order, even when their shapes differ.

## Datastore API

The [istDatastore reference](reference/classes/istDatastore.md) lists the
acquisition properties and methods for reading and writing data.

Read the codebook as a pandas DataFrame. The first column contains gene
identifiers and the remaining columns contain the bits in numeric order.

```python
codebook = datastore.codebook
genes = codebook["gene_id"].to_numpy()
bits = codebook.iloc[:, 1:].to_numpy(dtype=int)
```

Use `round=` for a fiducial and `bit=` for a readout when calling
`load_local_deconvolved_image` or `save_local_deconvolved_image`. For the
fiducial, `load_local_fiducial_image` prefers a saved deconvolution.
`load_local_readout_image` uses the corrected or deconvolved input recorded by
U-FISH. Without a recorded input it also prefers the deconvolution.
Use `load_local_decode_images` to open the readout and its prediction together.
Both use the native image grid.

```python
readout, prediction = datastore.load_local_decode_images(0, 0, return_future=None)
intensity_plane = readout[0].read().result()
prediction_plane = prediction[0].read().result()
```

Each decoder saves one pair of normalization vectors per method and run.
Refitting replaces that pair. Iterative workers use temporary transcript
tables during fitting. The third return value contains the fit settings
when available. Refit normalization after changing the codebook.

```python
foreground, background, metadata = datastore.load_decode_normalization_vectors(
    None, "global"
)
```

Reading `datastore.datastore_state` returns a copy. Assign a dictionary such
as `datastore.datastore_state = {"Corrected": True}` to update the specified
flags. The datastore version is fixed at creation.

Each Scene's `zarr.json` stores image paths in the inputs of named NGFF
coordinate transformations. For example, `fusion_type="all_channels"` selects
`fused/all_channels` in `fused.ome.zarr`. The transform output identifies the
image's target frame. An identity transform marks a pending registration.
A fitted identity is stored as an affine.

Set `experiment_order` before calling `initialize_acquisition()`. The datastore
uses this table to assign each readout to a round for every tile.
`datastore.channel_rounds[bit_id]` gives the first round for that bit.
The Scene stores channel wavelengths under `ist3d.entity_metadata`.
The key matches the image transform
prefix, such as `tile0000/bit001`. Only the corrected image stores the camera
corrections and PSF index. By default, `load_local_image_metadata` reads these
settings and the channel fields. Pass `image_name="feature_predictor_data"`
to read the U-FISH input name (`source_image`) with the channel fields, or
`image_name=None` for channel fields alone.

Use `with datastore.edit_tile_scene():` to group related writes under one lock.
Serial imports write native pixels directly through TensorStore and update
the tile Scene once per round or field. Global registration saves all tile
transforms together. Parallel workers lock only the shared Scene metadata.
Replacing native pixels on the same grid reuses the existing image link.

U-FISH saves one Parquet spot table per tile and bit in `ufish/localizations/`.

## Image access and coordinates

Use `load_global_fused_image` and `save_global_fused_image` for fused volumes.
The default `fusion_type="fiducial"` selects the downsampled fiducial.
`"nucleus"` and `"cell"` select the configured segmentation volumes.
`"all_channels"` selects the optional full-resolution fusion.

```python
product = datastore.load_global_fused_image(return_future=None)
if product is not None:
    volume, metadata = product
    first_plane = volume[0].read().result()
    origin = metadata["origin_zyx_um"]
    spacing = metadata["spacing_zyx_um"]
```

The fused fiducial image and its maximum projection share the downsampled
segmentation grid. Pass the YX label array to
`datastore.save_global_cellpose_segmentation_image(masks)`. Labels inherit
the projection's coordinates. ImageJ ROIs map to world coordinates using
the fused image metadata and pixel Z=10. An optional TIFF can be exported
for the Cellpose GUI at `datastore.fiducial_projection_tiff_path`.

Processing commands accept either an experiment directory containing
`istdatastore` or the datastore directory itself.

Image readers accept `return_future=True` for a TensorStore read future,
`False` for a NumPy array, or `None` for a lazy TensorStore handle.
Slice the handle before calling `.read().result()` to load just the selected region.
Native image, calibration, label and displacement field writes use the
yaozarrs TensorStore writer. Multiview-stitcher writes the unsharded fused
images and pyramid levels directly to Zarr.

For multiview-stitcher, `load_local_fusion_image(tile)` stacks the first
fiducial and all readouts in bit order along the channel axis. Pass `round=`
or `bit=` to open one image. TensorStore reads the requested regions lazily
even when the channels have different chunk and shard layouts.
