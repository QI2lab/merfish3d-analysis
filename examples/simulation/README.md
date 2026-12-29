# StatPhysBio simulation comparison

## Install

Run from the root of the ist3d checkout with Git and uv installed.
The `examples` group installs ist3d and [Serval from the Roth Lab GitHub repository](https://github.com/Roth-Lab/serval/tree/6a41b1f1bfac7ce5ddd188e18afe8915b1c796a3).

```bash
uv sync --group examples
```

## Download

Download the [StatPhysBio simulation archive](https://zenodo.org/records/17274305) into a writable directory.

```bash
mkdir -p simulation-data
curl -fL -C - "https://zenodo.org/records/17274305/files/merfish3d_analysis-simulation.zip?download=1" \
    -o simulation-data/ist3d-simulation.zip
echo "3c415493ca37bd19af14464badc45fae  simulation-data/ist3d-simulation.zip" | md5sum --check -
unzip -n simulation-data/ist3d-simulation.zip -d simulation-data
mv simulation-data/merfish3d_analysis-simulation simulation-data/ist3d-simulation
root="$PWD/simulation-data/ist3d-simulation"
```

Each `example_16bit_cells` and `example_16bit_flat` directory contains `0.315`, `1.0` and `1.5`. Each case needs `aligned_1.tiff`, `GT_spots.csv`, `codebook.csv`, `bit_order.csv` and `scan_metadata.csv`. Use a fresh extraction for conversion.

## Run the comparison

The StatPhysBio simulations use an 80× objective with NA 1.4. The converter sets NA to 1.4 for the RLGC PSFs, matching `/experiment/Microscope/NA` in the original `experiment_and_GT.h5` files. Reconvert existing acquisitions and repeat preprocessing before decoding with the updated PSFs.

Each run creates one datastore shared by ist3d-iterative and ist3d-CoSiD. Both use standard u-fish and rigid registration. RLGC deconvolves fiducials and readouts in 3D at 0.315 and 1.0 µm. At 1.5 µm, RLGC processes each XY plane independently with its channel's in-focus PSF. The minimum component size is nine voxels in 3D at 0.315 µm and three pixels in 2D at 1.0 and 1.5 µm. CoSiD fits at a minimum magnitude of 1.0. Its final magnitude cutoff is 0.75 at 0.315 and 1.0 µm and 0.20 at 1.5 µm.

```bash
for distribution in cells flat; do
    for dz in 0.315 1.0 1.5; do
        case_dir="$root/example_16bit_$distribution/$dz"
        uv run --group examples python examples/simulation/run_decoders.py "$case_dir"
        for profile in default synthetic culture; do
            uv run --group examples python examples/comparison/run_serval.py simulation \
                "$case_dir" "$case_dir" --profile "$profile" --published
        done
    done
done
uv run --group examples python examples/simulation/figures.py "$root"
```

To try one case first, use just `cells` and `1.5` in the loops. The plotting script accepts a subset of completed cases. Skip completed conversions when extending a run.

Serval reads the original aligned TIFF, applies plane-wise Richardson–Lucy deconvolution at every spacing and trains on all planes. Its three profiles are the native decoder defaults, the published synthetic settings (L2 0.001, entropy 0.01, training area 2–12) and the published 4T1 culture settings (L2 0.01, entropy 2, training area 5–12). The `--published` option applies the same two objective corrections to each profile. The profile and objective are independent choices.

## Unmodified upstream Serval

For a separate check of the original decoder, omit `--published`. For example, after processing the 1.5 µm cell simulation, run the following from the repository root.

```bash
case_dir="$root/example_16bit_cells/1.5"
uv run --group examples python examples/comparison/run_serval.py simulation "$case_dir" "$case_dir" --profile synthetic
uv run --group examples python examples/simulation/figures.py "$root" --upstream
```

## Figures and scoring

`figures.py` filters Serval predictions to at least three pixels, collapses axial duplicates and stores the registered calls under separate run names. All methods use the ist3d same-gene, one-to-one ground-truth matcher. The search radius is 1 µm for the first two spacings and 1.5 µm at the largest spacing. The comparison covers the full axial voxel support and includes spurious calls as false positives.

`recovery.csv` reports precision, recall, F1 and the underlying true-positive, false-positive and false-negative counts. `recovery.pdf` plots each score against Z spacing for the cellular and uniform distributions. The unmodified objective uses `recovery-upstream.csv` and `recovery-upstream.pdf`. Laminar analyses in this example collection use the experimental samples.
