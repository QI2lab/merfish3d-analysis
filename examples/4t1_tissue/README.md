# 4T1 tumor tissue

## Download

Download the raw image archive and acquisition tables from [Zenodo record 15678603](https://zenodo.org/records/15678603). Preserve the extracted subdirectories. The comparison used the [XP2474 4T1 culture bulk RNA-seq table](https://dataverse.harvard.edu/api/access/datafile/12555508?format=original) as an independent reference for the shared 134 genes. The tissue release contains no matched bulk table.

```bash
raw=/data/4t1-tissue
out=/data/results/4t1-tissue
bulk="$raw/XP2474_4T1_C1E1_new_bulk.csv"
mkdir -p "$raw"
for file in codebook.csv dataorganization.csv microscope.json positions.csv MERFISH_Tissue_raw_unaligned_images.zip; do
    curl -fL -C - "https://zenodo.org/records/15678603/files/$file?download=1" -o "$raw/$file"
done
unzip -n "$raw/MERFISH_Tissue_raw_unaligned_images.zip" -d "$raw"
curl -fL "https://dataverse.harvard.edu/api/access/datafile/12555508?format=original" -o "$bulk"
```

If Dataverse blocks the command-line download, save the original CSV through the [culture dataset page](https://doi.org/10.7910/DVN/NE0WOP) at `$bulk`. An existing culture CSV can also be passed as the third argument to `run.sh`.

The 54 fields each contain 28 planes at 1 µm spacing. TIFFs run from `merFISH_merged_01_000.tiff` through `merFISH_merged_09_053.tiff` under `MERFISH_Tissue_raw_unaligned_images/merlin_data/`. Eight rounds encode 16 readouts. Round nine supplies a fiducial, a nuclear stain and a cell stain. The two stains remain 3D volumes outside the codebook. Nuclear insets use the registered round-nine nuclear channel.

## Run the comparison

Follow the [ist3d and Serval installation instructions](../comparison/README.md) to set `SERVAL_PYTHON`. Run from the repository root with a fresh output directory.

```bash
bash examples/4t1_tissue/run.sh "$raw" "$out" "$bulk"
```

`run.sh` converts the acquisition, applies illumination correction, runs RLGC and U-FISH, and places the edge-to-edge fields using the released stage coordinates. U-FISH operates on the readouts. Both ist3d decoders fit on five fields. Serval-CoSiD processes the source TIFFs. All methods use a three-pixel minimum. The L2 and entropy coefficients are 0.01 and 0.1 for ist3d-CoSiD and 0.002 and 1 for Serval-CoSiD. The comparison PDF, PNG and tables are in `$out/area3`. Run individual lines from the script to resume a stage.

## Unmodified upstream Serval

Use the pinned decoder without the objective corrections on the same fields. These results are saved separately.

```bash
"$SERVAL_PYTHON" examples/comparison/run_serval.py tissue "$raw" "$out"
uv run python examples/comparison/sweep.py tissue "$out" "$bulk" --upstream
uv run python examples/comparison/figures.py "$out/area3-upstream"
```

## Optional analyses

To refit the 20 penalty pairs and score them on five separate fields, run the search after preprocessing.

```bash
uv run python examples/comparison/penalties.py tissue "$out" "$bulk"
```

After [installing Laminar](../comparison/README.md#optional-laminar-maps-and-spatial-correlations), generate the full maps, two native-resolution nuclear insets, the Serval count difference and the spatial correlations.

```bash
uv run python examples/comparison/prepare_laminar.py tissue "$raw" "$out"
bash examples/comparison/run_laminar.sh "$out/laminar/4T1-tissue"
```
