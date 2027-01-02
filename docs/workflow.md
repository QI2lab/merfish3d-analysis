# ist3d workflow

Choose a converter for the acquisition format. Both decoders work with the
resulting [istDatastore](datastore.md). For an existing datastore, start at
[preprocessing](#local-registration-and-feature-prediction).

## Initialize datastore

```mermaid
flowchart LR
    optics["Microscope and camera calibrations"] --> store[("istDatastore")]
    order["Codebook and experiment order"] --> store
    tiles["Tiles, rounds and optical channels"] --> store
    stains["Optional segmentation sources"] -.-> store
    store --> scene["Initialize tiles.ome.zarr"]
```

The codebook maps genes to bits. The experiment order maps rounds and optical
channels to those bits. Optional [segmentation sources](datastore.md#segmentation-sources)
can reuse acquired images or refer to dedicated stains.

## Populate datastore

```mermaid
flowchart TD
    raw["Raw image stacks"] --> camera["Camera correction"]
    camera --> flat["Apply illumination profiles when enabled"]
    flat --> native["Corrected fiducial, readout and stain images"]
    native --> scene[("tiles.ome.zarr")]
    position["Stage positions and camera orientation"] --> maps["Tile-to-world transforms"]
    maps --> scene
```

For qi2lab microscope data, run `uv run qi2lab-convert /path/to/experiment`.
The [other converters](installation.md#command-line-tools) use the same
datastore API. Each stack stays on its native grid. Stage positions, camera
orientation and voxel spacing determine its initial placement in the world.

## Local registration and feature prediction

Run the shared preprocessing workflow on the converted datastore. This
command includes global registration and fiducial fusion.

```bash
uv run ist3d-preprocess /path/to/experiment/istdatastore
```

The [Python equivalent](api.md#preprocessing) passes the open datastore to
`istPreprocess` and calls `register_all_tiles()`.

```mermaid
flowchart TD
    fid["Corrected fiducials"] --> fd["Optional fiducial RLGC"]
    fd --> affine["Align each round to round 1"]
    affine --> flow["Optional SOFIMA refinement"]
    flow --> transforms["Save affine and accepted residual transforms"]
    bits["Corrected readouts"] --> rd["Optional readout RLGC"]
    rd --> uf["U-FISH prediction on native readouts"]
    uf --> save["Save predictions and spot coordinates"]
```

`ist3d-preprocess` deconvolves fiducials and readouts by default.
Use `--fiducial-decon-only` for fiducial RLGC alone or `--no-decon` to skip
both. Dedicated segmentation stains follow the readout deconvolution setting
and skip U-FISH. A single-plane PSF selects [independent XY deconvolution](api.md#rlgc-deconvolution-and-psfs).

Each tile uses its own first round as the local reference. SOFIMA residual
fields are saved when they improve alignment. Decoding resamples readouts
onto this reference grid using the stored transforms.

## Global registration and fusion of first fiducial round

```mermaid
flowchart TD
    fid["First-round fiducials"] --> stitch["Global registration with multiview-stitcher"]
    stage["Initial tile placements"] --> stitch
    stitch --> world["Refined tile-to-world transforms"]
    world --> fusion["Fuse registered volumes on the world grid"]
    sources["Optional nuclear or cell stains"] -.-> fusion
    fusion --> fused[("fiducial_fusion.ome.zarr")]
    fused --> mip["Maximum projection along Z"]
    mip --> projection[("fiducial_projection.ome.zarr")]
    mip -.-> cp["Optional 2D Cellpose segmentation"]
    cp --> labels["Labels and global cell outlines"]
```

Fiducial fusion preserves Z spacing and downsamples each lateral axis by
`round(z_spacing / lateral_spacing, 1)`. Nuclear and cell stain volumes use
the same world grid. Cellpose uses the configured stain projections or the
fiducial projection when no sources are set. It stores labels in the projection
Scene and saves cell outlines in pixel and world coordinates.

To repeat global registration and fusion using existing local transforms, run

```bash
uv run ist3d-preprocess /path/to/experiment --global-registration-only --overwrite
```

Use `--global-fusion-only` to reuse saved tile placements. Replacing the
projection clears its segmentation and ROI files. For cell assignment, run
segmentation after the last fusion of the fiducials.

```bash
uv run ist3d-segment /path/to/experiment
```

## Fuse all channels

Once local and global registrations are complete, create one multichannel
OME-NGFF v0.6 image in `istdatastore/fused.ome.zarr`:

```bash
uv run ist3d-fuseall /path/to/experiment \
  --output-chunk-zyx 32 2048 2048 \
  --fusion-workers 30 \
  --compression blosc-lz4 \
  --compression-level 1
```

Channel 0 is the first-round fiducial; remaining channels are the codebook bits
in numeric order. Fusion applies local and global affine registration; chromatic
correction is applied during decoding, and SOFIMA fields are not used in fusion.
Add `--write-ome-tiffs` to export each channel under `istdatastore/fused_tiff/`.

Fusion uses lossless Blosc-Zstd compression by default. The command also accepts
`blosc-lz4` and `zstd`, with compression levels from 1 to 9. Choose
`--output-chunk-zyx` and `--fusion-workers` for the available CPU and memory;
larger chunks require more memory per worker. Rerunning fusion overwrites
the fused image and its pyramid levels.

## Pixel decoding

Select `--decoder iterative` (default) or `--decoder cosid` in
`ist3d-decode` or `ist3d-sim-decode`. See [decoder settings](reference/classes/istDecode.md)
for the corresponding `istDecode` parameters.

```bash
uv run ist3d-decode /path/to/experiment --decoder iterative
```

Both decoders keep the original intensity where the U-FISH probability exceeds
0.125 and set it to zero elsewhere. They fit normalization without probability
weighting or smoothing. Both use 10 fitting rounds by default, with early
stopping for CoSiD.

| Stage | Minimum L2 magnitude | Maximum unit-vector distance | Component size |
| --- | ---: | ---: | --- |
| Normalization | 0.75 | 0.5177 | 5–12 pixels per XY plane |
| Iterative decoding | 0.20 | 0.5177 | At least 3 pixels in 2D or 3 voxels in 3D |
| CoSiD decoding | 0.40 | 0.5177 | At least 3 pixels in 2D or 3 voxels in 3D |

On one GPU, both methods reserve working memory and use the remaining VRAM
to cache registered fields as dense or sparse arrays. They clear the cache
when chromatic transforms change. When a field exceeds the available VRAM,
both stage it in host memory and decode one XY plane at a time. CoSiD also
reuses training batches in VRAM when they fit.

```mermaid
flowchart TD
    native["Readouts and U-FISH predictions"] --> mask["Keep intensity where U-FISH exceeds the threshold"]
    mask --> warp["Warp to round 1"]
    warp --> training["Fit on XY components"]
    training --> choice{"Decoder"}
    choice -->|ist3d-iterative| iter["Refine per-bit background and foreground from decoded spots"]
    choice -->|ist3d-cosid| cosine["Prescale positive intensities and fit cosine divisors"]
    iter --> scaled["Scale and clip each bit to the unit interval"]
    cosine --> divided["Divide by both sets of fitted factors"]
    scaled --> calls["Assign pixels by magnitude and codeword distance"]
    divided --> calls
    calls --> components["Extract XY or ZYX connected components"]
    components --> positions["Calculate magnitude-weighted transcript centroids"]
```

Both decoders can refine chromatic correction during fitting with
`--estimate-chromatic-affines`. The shared estimator matches decoded on bits
to native U-FISH peaks, refines centroids in masked intensities and uses
3D RANSAC to fit a radial XY scale and ZYX translation. The cumulative
transform applies during readout resampling. The native images are unchanged.

## Transcript filtering and cell assignment

```mermaid
flowchart TD
    spots["Local components"] --> mode{"Extraction mode"}
    mode -->|2D| axial["Collapse same-gene axial duplicates"]
    axial --> overlap["Resolve duplicates in overlapping tiles"]
    mode -->|3D| overlap
    overlap --> filter["Apply the blank-fraction filter"]
    filter --> assign["Optionally assign transcripts to cells"]
    outlines["Cellpose outlines"] -.-> assign
    assign --> output[("Filtered transcript table")]
```

World coordinates include the tile position, camera calibration, voxel spacing
and global registration. The default blank-fraction filter targets a gross
misidentification rate of 5%. Use `--no-assign-to-cells` with `ist3d-decode`
to skip cell assignment.

## Viewer inspection

Open `uv run ist3d-viewer /path/to/experiment` to inspect registered images,
transcripts and cell boundaries. The [viewer](viewer.md) can display local
affine and SOFIMA warps.

## 3D segmentation based on decoded RNA

```mermaid
flowchart TD
    calls["Cell-assigned transcripts"] --> proseg["Optional Proseg refinement"]
    proseg --> cells["3D cell boundaries"]
    proseg --> assigned["Updated RNA assignments"]
```

Proseg uses the filtered transcript table and initial cell assignments.
The viewer can display its results alongside the original Cellpose outlines.
