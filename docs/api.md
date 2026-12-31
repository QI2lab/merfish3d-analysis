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

## Pixel decoding

Use the same preprocessed datastore for either decoder. The package has one
`istDecode` API and a `--decoder iterative|cosid` option in both
`ist3d-decode` and `ist3d-sim-decode`. The default is `iterative`.
Run the two commands below on a preprocessed acquisition to compare the decoders.
A distinct `--decode-run-key` keeps each fit and its transcript tables separate.
The acquisition's chromatic transforms are shared.

```bash
uv run ist3d-decode /path/to/experiment --decoder iterative --decode-run-key iterative
uv run ist3d-decode /path/to/experiment --decoder cosid --decode-run-key cosid
```

| CLI default | `ist3d-decode` | `ist3d-sim-decode` |
| --- | ---: | ---: |
| Training tiles (`--normalization-tiles`) | 20 | 1 |
| Fit iterations (`--normalization-iterations`) | 10 | 10 |
| Assign to segmented cells (`--assign-to-cells`) | on | off |

Both commands use all datastore bits unless you set `--merfish-bits`.
The Python constructor defaults to 16. Choose a count from 1 through
`datastore.num_bits` that includes the full barcode and excludes any
additional readouts. The examples below assume a preprocessed
`istDatastore` named `datastore` with one bit per barcode column.

To inspect a fitted run, pass its key and the same decoding settings.
`z_range=(start, stop)` selects a half-open interval of source planes.
Fitting, single-tile decoding and batch decoding all use the selected
planes. Transcript Z coordinates remain relative to the full source stack.

```python
from ist3d import istDecode

decoder = istDecode(
    datastore, merfish_bits=datastore.num_bits, decode_run_key="iterative"
)
readouts, scaled, magnitude, distance, labels = decoder.decode_one_tile(
    tile_idx=0, return_results=True
)
transcripts = decoder.decoded_barcodes
```

The two readout arrays use bit, Z, Y, X order. The other arrays use
Z, Y, X order. Rejected pixels have label `-1`. Set `display_results=True`
to open the channels in NDV.

Both decoders keep a readout's native intensity where the U-FISH probability
is strictly greater than `--ufish-threshold` (default 0.05) and set all other
pixels to zero before registration. The initial estimates, every refinement
pass and final decoding use these intensities without probability weighting
or Gaussian smoothing. Refit normalization when changing the cutoff or
switching from a previously weighted or smoothed run.

### Matched fitting and decoding

Both methods sample signal-containing fields without replacement using
`--fit-seed` (default 0). The optimizers use XY components even for a final
3D decode. A 12-pixel area limit on one plane would exclude many valid
transcripts if applied to a whole 3D volume. Training and final limits are
independent and inclusive.

| Quantity | Training | Final calls |
| --- | --- | --- |
| Trace magnitude | `--fit-magnitude-threshold` 1.0 | `--magnitude-threshold` 0.75 |
| Unit-codeword distance | `--fit-distance-threshold` 0.5177 | `--distance-threshold` 0.5177 |
| Smallest component | `--fit-min-area` 5 XY pixels | `--minimum-pixels-per-RNA` 5 pixels or voxels |
| Largest component | `--fit-max-area` 12 XY pixels | `--maximum-pixels-per-RNA` unset |

The simulation command lowers the final magnitude minimum to 0.20 at
1.5 µm axial spacing. With four on-bits, a trace missing one of them and
having three equal nonzero intensities is at distance
`sqrt(2 - sqrt(3)) ≈ 0.517638` from its unit codeword. The default rounds
this value up. Pixel assignment compares the unrounded distance once.

Both commands now take one value for `--magnitude-threshold`. Use it for
either method. The Python API also accepts a pair for an inclusive magnitude
interval. Pass the same keyword arguments to the two decoders to compare
their normalization on identical fields.

```python
from ist3d import istDecode

for method in ("iterative", "cosid"):
    decoder = istDecode(
        datastore, merfish_bits=datastore.num_bits, decoder=method, decode_run_key=method
    )
    decoder.optimize_normalization_by_decoding(
        tile_indices=[0], minimum_pixels=5, maximum_pixels=12, n_iterations=10
    )
    decoder.decode_all_tiles(minimum_pixels=5, magnitude_threshold=0.75)
```

Use a new run key or refit profiles generated with the former defaults.
After fitting, `--skip-optimization` allows a sweep over final thresholds
with fixed normalization. Cell assignment after decoding is independent of
the training population.

Both methods report the centroid of each connected component weighted by
the pixel traces' L2 magnitudes after scaling. The centroid is transformed
from tile coordinates to world micrometers. The component mask determines
its area and inertia. The transcript table includes `distance_min` and
`distance_mean`, with the mean computed from unrounded pixel distances.

On one GPU, both decoders reuse registered fields across fitting passes. They
keep dense arrays in VRAM while allowing room to process the next field.
For additional fields, they store nonzero intensities and their positions
in compressed sparse row (CSR) format when they fit. The next pass
reconstructs sparse fields at full float32 precision and reloads uncached
fields from the datastore. A chromatic transform update clears the cache,
as does the end of the fit. Multi-GPU fitting and final decoding use an
isolated worker per assigned GPU.

Each decoder checks available device memory before allocating the registered
readouts and again before allocating the decoded images. A stack that
exceeds the budget stays in system RAM. Pixel assignment runs on one XY
plane across all bits at a time. The GPU still needs room for readout
resampling, the plane's distance matrix and field-wide component labeling.

### ist3d-iterative

Initial background and foreground estimates are the medians of
per-tile lower and upper intensity deciles pooled across sampled tiles, with
background subtraction before foreground estimation. Each normalization round
updates the bit-wise estimates using median off-bit and on-bit mean
intensities from accepted nonblank transcripts.

For decoding, each bit is scaled as `(I - background) / foreground` and
clipped to [0, 1]. The decoder matches L2-normalized traces
to unit-normalized codewords by Euclidean distance, subject to magnitude
and distance cutoffs. Before updating the medians, the iterative fit
collapses adjacent-plane copies of a gene within one X pixel laterally
and one Z step axially.

Both methods use the whole field by default. Set `--normalization-features cells`
to restrict iterative fitting to Cellpose outlines when available.
Codeword exclusions apply only during fitting.

```python
from ist3d import istDecode

decoder = istDecode(
    datastore,
    merfish_bits=datastore.num_bits,
    decoder="iterative",
    normalization_features="all",
    decode_run_key="iterative",
    estimate_chromatic_affines=True,
)
decoder.optimize_normalization_by_decoding(n_random_tiles=5, n_iterations=3)
decoder.decode_all_tiles()
```

Iterative decoding supports `--normalization-method global` to use the
initial estimates and `--normalization-method none` to skip scaling.
Both commands accept
`--optimization-exclusions-file` for iterative fitting. Supply one
case-sensitive gene ID per line. Relative paths start in the datastore.
Blank lines and lines beginning with `#` are ignored.

### ist3d-cosid

This decoder independently implements the mathematical method of
[CoSiD](https://doi.org/10.1093/bioinformatics/btag707).

Divide each readout by its positive-intensity histogram divisor and learned
cosine divisor, then compare unit pixel vectors with the unit codebook.

| CoSiD option | Default | Applies to |
| --- | ---: | --- |
| `--histogram-quantile` | 0.90 | Positive-intensity prescaling |
| `--fit-max-pixels-per-plane` | 100,000 | Training pixel sample limit per plane |
| `--penalty-l2` | 0.01 | Squared deviation of divisors from one |
| `--penalty-entropy` | 2.0 | Negative entropy of relative divisors |

Training includes accepted blank codewords and does not depend on Cellpose
segmentation. CuPy evaluates the objective and gradient, with both
regularization terms weighted by the training-pixel count. A bounded projected
BFGS solver learns positive divisors. GPU 0 keeps the training samples
in VRAM for repeated objective evaluations when the samples and solver
workspace fit together. Otherwise, it transfers one field's samples per
batch.

```python
from ist3d import istDecode
from ist3d.utils.cosine import CosineOptimizationConfig

decoder = istDecode(
    datastore,
    merfish_bits=datastore.num_bits,
    decoder="cosid",
    cosine_config=CosineOptimizationConfig(),
    decode_run_key="cosid",
    estimate_chromatic_affines=True,
)
decoder.optimize_normalization_by_decoding(n_random_tiles=20, n_iterations=10)
decoder.decode_all_tiles()
```

Set the fitting options in [`CosineOptimizationConfig`](reference/classes/istDecode.md#cosine-optimization).
Explicit training limits in `optimize_normalization_by_decoding` override
that configuration for one fit. Fitting exits early only when
consecutive assignments and training pixels agree, the chromatic transform
is unchanged, and the solver's existing convergence criteria are met.

### Shared chromatic estimation and postprocessing

Both methods use the same optional U-FISH centroid chromatic estimator.
Decoded nonblank on bits are matched to native U-FISH peaks and refined using
masked intensities. RANSAC estimates ZYX translation and a shared radial XY
scale relative to the shortest emission wavelength. The decoder composes
each residual with the current physical correction. A single-plane acquisition has no
axial information. The returned affine must be finite with positive lateral
scale, and its final inliers must meet the configured count and lateral-rank
requirement. Invalid fits or compositions retain the previous correction.
Enable fitting with `--estimate-chromatic-affines` and adjust the estimator
in Python with `ChromaticAffineEstimationConfig`.

For a separate bead calibration, supply the multichannel image. The
optional `--datastore` argument saves the calibration in the existing
acquisition as well as writing the JSON file.

```bash
uv run ist3d-chromatic-calibration /path/to/beads.ome.tif \
  --datastore /path/to/experiment --output chromatic_calibration.json
```

Both methods support `--decode-mode auto|2d|3d`. Auto follows the microscope
type. Default minimum sizes are seven pixels (2D) and sixteen voxels (3D).
Within-tile axial duplicates in 2D decoding and neighboring-tile overlaps
are collapsed before the shared blank-fraction filter and optional cell assignment. The default
gross misidentification target is 0.05, using the ratio of calls per blank
codeword to calls per codeword. Filtering uses magnitude, component area,
and minimum codeword distance.

With `--assign-to-cells`, assignment uses world X and Y in micrometers.
A transcript strictly inside several Cellpose outlines gets the first
matching ROI in the archive. IDs start at one. A point outside all
interiors gets zero. The value stays at -1 when assignment is disabled
or no outlines are available.

`--decode-run-key` isolates local and filtered outputs and learned vectors
without copying the preprocessed acquisition. The unqualified default output
can be replaced by either decoder. `ist3d-iterative` profiles use the
`global` and `iterative` kinds. CoSiD uses `cosid`. A single read returns
both vectors and their metadata from the normalization file.

```python
histogram, divisors, metadata = datastore.load_decode_normalization_vectors(
    "cosid", "cosid"
)
```

Use `--skip-optimization` with an existing profile, or
`--reprocess-existing` to collapse and filter existing local transcripts.

### Single-field comparison with matched defaults

The following runs used one TITAN RTX (24 GiB) and the same preprocessed
field for both methods. Times in seconds are means of two fresh processes,
including readout loading, worker startup, filtering and saving. Neither run
estimated new chromatic corrections or assigned cells. The timing excludes
preprocessing and scoring.

| Field | Method | Fit | Decode and filter | Filtered calls | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| StatPhysBio uniform, 0.315 µm, 3D | Iterative | 5.27 | 7.21 | 1,190 | 0.9962 |
| StatPhysBio uniform, 0.315 µm, 3D | CoSiD | 6.16 | 7.24 | 1,198 | 0.9996 |
| 4T1 tissue field 45, 2D | Iterative | 20.46 | 23.48 | 22,257 | — |
| 4T1 tissue field 45, 2D | CoSiD | 21.79 | 23.56 | 22,021 | — |

The simulation contained 1,199 emitters and was also used to explore size
cutoffs. Both methods had zero false positives at a 1 µm matching radius.
The tissue field has no ground truth. One-to-one matching by gene within
1 µm found 16,779 shared filtered calls. The two methods called similar
numbers of transcripts but differed in which transcripts they retained.
Reducing the matching radius to 0.2 µm still gave 16,682 matches.

### Five-field normalization on one GPU

On the same GPU, both methods fitted the same five 4T1 tissue fields
(`45, 11, 18, 10, 23`) for three rounds. Each field contained 16 readouts
of 28 × 1,608 × 1,608 voxels in ZYX order. These are single runs including
loading and registration of the readouts. Peak device use was sampled every
50 ms and includes 684 MiB in use before fitting.

| Method | Fit time | Peak device use |
| --- | ---: | ---: |
| Iterative | 83.02 s | 23.88 GiB |
| CoSiD | 68.38 s | 20.26 GiB |

Both fits completed without allocation retries. CoSiD had yet to converge
after three rounds. These measurements compare a fixed number of rounds
and exclude final decoding.

### Published 4T1 tissue settings

The published comparison used the shared RLGC-ON datastore, generic U-FISH,
rigid registration (SOFIMA off), and 2D extraction with a three-pixel minimum.
It used training tiles `[45, 11, 18, 10, 23]` and the historical settings below.
For a new comparison with matched parameters, use the shared defaults above.

| Setting | ist3d-iterative | ist3d-cosid |
| --- | --- | --- |
| Fit iterations | 3 | 10 |
| Training population | All features | Native CoSiD |
| Final magnitude | 0.7–10.0 | At least 0.75 |
| L2 / entropy | Not applicable | 0.01 / 0.1 |
| Final distance | 0.5176 | 0.5176 |

Use the archived calls for the original figures. A fresh fit uses the shared
chromatic estimator, binary gate and component measurements, so results
can differ from the historical runs.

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
