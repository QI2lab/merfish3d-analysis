# ist3d

_WARNING: under active development._ Please expect breaking changes.

`ist3d` processes 2D and 3D barcoded RNA-FISH data on Linux with NVIDIA GPUs.
The [documentation](https://qi2lab.github.io/ist3d/) covers acquisition,
registration, decoding and transcript filtering.

**Breaking change in 0.16.0.** Regenerate datastores from acquisition data.
Use the converter for your acquisition format. Once the datastore exists,
the shared `ist3d-*` commands accept its path or the experiment directory
containing `istdatastore/`. In Python, open the datastore directory with
`ist3d.istDatastore(path)` and pass that object to `ist3d.istPreprocess`.
See the [datastore guide](docs/datastore.md) and
[preprocessing example](docs/api.md#preprocessing).

## Associated preprint publication
[GPU-accelerated, self-optimizing processing for 3D multiplexed iterative RNA-FISH experiments](https://www.biorxiv.org/content/10.1101/2025.10.10.681751v1).

## Try it without installation
You can try out the package in the cloud on simulated data using a [Google Colab notebook](https://colab.research.google.com/github/qi2lab/ist3d/blob/main/docs/examples/Simulation_example.ipynb) that demonstrates data preprocessing and decoding.

## Sample data

The [paper examples](examples/paper/README.md) include data sources and a
single command for the StatPhysBio, FISHsim, 4T1 cell culture, 4T1 tissue
and Zhuang motor cortex analyses.

The GPU integration test workflow uses the StatPhysBio MERFISH simulations archived
on Zenodo. Download the
[simulation test data](https://zenodo.org/records/17274305/files/merfish3d_analysis-simulation.zip?download=1)
or follow the complete [synthetic-data example](https://qi2lab.github.io/ist3d/examples/statphysbio_synthetic/)
for checksum verification, extraction, model setup, and test commands.

## Installation

This project uses one `uv` environment based on CUDA 12.9 runtime/toolkit. You need a compatible NVIDIA driver installed on the machine.

Install `uv` if needed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone the repository and enter it:

```bash
git clone https://github.com/qi2lab/ist3d
cd ist3d
```

Create and sync the environment:

```bash
uv sync
```

For development tools, include the `dev` group:

```bash
uv sync --group dev
```

For documentation tools, include the `docs` group:

```bash
uv sync --group docs
```

## Convert and preprocess

For a qi2lab microscope acquisition, pass the directory containing
`scan_metadata.csv`, the codebook, the bit order and the raw NDTiff folders.
The converter creates `istdatastore/` there by default.

```bash
uv run qi2lab-convert /path/to/experiment
```

For any converted acquisition, register the rounds and tiles, generate U-FISH
predictions and fuse the first-round fiducials. Run Cellpose before decoding
if you want transcripts assigned to cells.

```bash
uv run ist3d-preprocess /path/to/experiment/istdatastore
uv run ist3d-segment /path/to/experiment/istdatastore
```

Use `--no-assign-to-cells` with `ist3d-decode` if you skip segmentation.
See the [command reference](docs/installation.md#command-line-tools) for
calibration, export, viewing and simulation commands.

## Choose a decoder

Both decoders retain native intensities where U-FISH exceeds 0.05 by default.
Fitting and decoding use these intensities without smoothing or probability
weighting. **ist3d-iterative** (default) refines per-bit background and
foreground estimates. **ist3d-cosid** fits per-bit divisors with a regularized
cosine objective.

Both fit on XY components of 5–12 pixels. Final calls require at least five
pixels in 2D or five voxels in 3D. Both use a maximum codeword distance of
0.5177 and report magnitude-weighted transcript centroids.

```bash
uv run ist3d-decode /path/to/experiment --decoder iterative --decode-run-key iterative
uv run ist3d-decode /path/to/experiment --decoder cosid --decode-run-key cosid
```

Use distinct run keys to keep both sets of learned vectors and transcripts.
The same `--decoder` choices are available in `ist3d-sim-decode` and through
`istDecode(datastore, decoder="cosid")`. Both methods share optional
chromatic correction, duplicate removal and blank-fraction filtering.
See [decoder settings and Python examples](docs/api.md#pixel-decoding).

## Registration conventions

`istPreprocess` registers later rounds to the first round of each tile on
the GPU. It estimates an XY shift on maximum-Z projections, refines it in
ZYX and optionally fits a SOFIMA residual field. Multiview-stitcher registers
the first-round tiles in world coordinates and fuses them directly to Zarr
on the CPU.

## Fuse all channels

After local and global registration, fuse the first-round fiducial and codebook
bits into a multichannel image in `istdatastore/fused.ome.zarr`:

```bash
uv run ist3d-fuseall /path/to/experiment \
  --output-chunk-zyx 32 2048 2048 \
  --fusion-workers 30 \
  --compression blosc-lz4 \
  --compression-level 1
```

Fusion uses lossless compression. The default is `blosc-zstd` with bitshuffle
at level 1; `blosc-lz4` and `zstd` are also available at levels 1 through 9.

The output is an OME-NGFF v0.6 image, with the fiducial first and then bits in
numeric codebook order. The command uses stored local-round, stage and global
transforms; chromatic correction is applied during decoding and SOFIMA is
omitted from fusion.
See the [fusion workflow](https://qi2lab.github.io/ist3d/workflow/#fuse-all-channels)
for resource settings and restart behavior.

## View an ist3d datastore

The standard `uv sync` install includes the NDV, VisPy, and PyQt dependencies
for the view-only datastore GUI.

Open an experiment root:

```bash
uv run ist3d-viewer /path/to/experiment
```

or open a datastore directly:

```bash
uv run ist3d-viewer /path/to/experiment/istdatastore
```

The viewer displays native and registered tiles, fused images, transcripts, and
cell boundaries. It can display transcripts and boundaries from the datastore,
Proseg, or Baysor.

See the [viewer guide with screenshots](https://qi2lab.github.io/ist3d/viewer/)
and [API notes](https://qi2lab.github.io/ist3d/api/) for the processing defaults.

## Proseg segmentation optimization

Follow the installation instructions at [proseg](https://github.com/dcjones/proseg).

The commands below use the default filtered transcript table. For a named
decode run such as `iterative`, use
`istdatastore/codewords/global_filtered/runs/iterative/decoded_features.csv.gz`.

2D segmentation optimization (ignore z coordinate)
```bash
mkdir -p /path/to/data/istdatastore/proseg/2D

/path/to/proseg --gene-column gene_id -x global_x -y global_y -z global_z --fov-column tile_idx --cell-id-column cell_id --cell-id-unassigned 0 --excluded-genes ^[Bb]lank.*$ --ignore-z-coord --density-bins 1 --burnin-samples 1000 --samples 2000 --voxel-size 1.0 --burnin-voxel-size 4.0 --enforce-connectivity --diffusion-probability 0.0 --output-spatialdata /path/to/data/istdatastore/proseg/2D/spatialdata_2D.zarr --output-counts /path/to/data/istdatastore/proseg/2D/counts_2D.mtx.gz --output-cell-polygons /path/to/data/istdatastore/proseg/2D/cell_polygons_2D.geojson.gz --output-transcript-metadata /path/to/data/istdatastore/proseg/2D/transcript_metadata_2D.csv.gz /path/to/data/istdatastore/codewords/global_filtered/decoded_features.csv.gz
```

3D segmentation optimization. Here `--voxel-layers` should be roughly set to the height of the imaged volume in microns. For example, a 15 micron thick sample should have `--voxel-layers 15`.
```bash
mkdir -p /path/to/data/istdatastore/proseg/3D

/path/to/proseg --gene-column gene_id -x global_x -y global_y -z global_z --fov-column tile_idx --cell-id-column cell_id --cell-id-unassigned 0 --excluded-genes ^[Bb]lank.*$ --voxel-layers 15 --density-bins 1 --burnin-samples 1000 --samples 2000 --voxel-size 1.0 --burnin-voxel-size 4.0 --enforce-connectivity --diffusion-probability 0.0 --output-spatialdata /path/to/data/istdatastore/proseg/3D/spatialdata_3D.zarr --output-counts /path/to/data/istdatastore/proseg/3D/counts_3D.mtx.gz --output-cell-polygons-layers /path/to/data/istdatastore/proseg/3D/cell_polygons_3D.geojson.gz --output-transcript-metadata /path/to/data/istdatastore/proseg/3D/transcript_metadata_3D.csv.gz /path/to/data/istdatastore/codewords/global_filtered/decoded_features.csv.gz
```

## Documentation

To build the documentation, install using `uv sync --group docs`.
Then execute `uv run mkdocs build --clean` or `uv run mkdocs serve`. The
documentation is available in your web browser at `http://127.0.0.1:8000/`.

The `Documentation` GitHub Actions workflow checks documentation changes on
pull requests and deploys the site after relevant pushes to `main`. Set the
repository's Pages source to **GitHub Actions**.

## Testing

The suite consists of unit tests and integration tests. Every test has exactly
one of these markers. Run either category with:

```bash
uv run pytest -m unit
uv run pytest -m integration
```

See the [testing guidelines](docs/contributing.md#testing) for the required
assertions and how to classify tests.

Run the standalone registration integration test on an NVIDIA GPU with
`uv run pytest tests/test_preprocess_integration.py -v`. It builds a calibrated
two-tile datastore locally, runs `istPreprocess.register_all_tiles()`, and checks
the saved transforms, readouts, and fused volumes. The two-GPU case runs when
both devices are available.

The simulation tests require an NVIDIA GPU and the extracted Zenodo sample data.
Pass the dataset directory with `--simulation-data-root`. See the
[synthetic-data example](https://qi2lab.github.io/ist3d/examples/statphysbio_synthetic/)
for setup instructions.

Standard simulation matrix:

```bash
uv run pytest tests/test_simulation_example_pipeline.py -vv \
  --simulation-data-root simulation-data/ist3d-simulation
```

Full repository suite, including the exhaustive simulation matrix:

```bash
uv run pytest -vv --run-simulation-exhaustive \
  --simulation-data-root simulation-data/ist3d-simulation
```
