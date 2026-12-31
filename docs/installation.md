# Install ist3d

This project uses a single `uv` environment. Clone the repository in your
location of choice and enter the directory.

```bash
git clone https://github.com/qi2lab/ist3d
cd ist3d
```

Install the CUDA 12.9 dependencies into the project environment.

```bash
uv sync
```

For development tools, include the `dev` group.

```bash
uv sync --group dev
```

## Command-line tools

Run `uv sync` after updating an existing checkout to refresh the installed
commands. Use `uv run ist3d-preprocess --help` to see the available options.

Choose the converter for the raw input. For [qi2lab NDTiff
acquisitions](examples/qi2lab_human_olfactory_bulb.md), run
`uv run qi2lab-convert /path/to/experiment`. For [StatPhysBio
simulations](examples/statphysbio_synthetic.md), use `sim-convert` followed
by `sim-datastore`. Other acquisition formats can populate an
[`istDatastore`](datastore.md#general-use) in Python.

After conversion, the same commands process any ist3d datastore.
Pass the datastore directory itself or its parent if the directory is
named `istdatastore`.

| Command | Purpose |
| --- | --- |
| `ist3d-preprocess` | Register rounds, predict readout features, place tiles and fuse fiducials |
| `ist3d-segment` | Segment the registered projections and export cell outlines |
| `ist3d-decode` | Decode, filter and optionally assign transcripts to cells |
| `ist3d-fuseall` | Fuse the first fiducial and all barcode readouts at full resolution |
| `ist3d-export-tile` | Export one tile's images and decoded spots |
| `ist3d-viewer` | Inspect images, transforms, transcripts and cell outlines |
| `ist3d-view-fused` | Open the saved fused images in NDV |

`ist3d-chromatic-calibration` takes a multichannel bead image and can update
an existing datastore with `--datastore PATH`. `ist3d-bulkseq-correlation`
compares exported transcript tables to an RNA-seq table.

The StatPhysBio example provides `ist3d-sim-preprocess` and
`ist3d-sim-decode` with single-field processing and decoding presets.
`ist3d-sim-f1score` and `ist3d-sim-sweep` take a condition directory with
ground truth. `ist3d-sim-buildfigure` takes the root of the simulation release.

## (Optional) Installing Proseg

Please follow the [Proseg documentation](https://github.com/dcjones/proseg) to
install the command line tool used for downstream RNA-based segmentation
refinement.
