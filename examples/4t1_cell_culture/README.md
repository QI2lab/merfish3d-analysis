# 4T1 cell culture

## Download

Download the complete [4T1 cell-culture release from Harvard Dataverse](https://doi.org/10.7910/DVN/NE0WOP) in **Original File Format**. Extract the archive and set `raw` to the directory containing the TIFFs and CSVs. If the site supplies converted tabular files, download the original CSVs. The comparison uses the [XP2474 bulk RNA-seq table](https://dataverse.harvard.edu/api/access/datafile/12555508?format=original) in this release.

```text
4t1-culture/
├── codebook_0_C1E1_codebook.csv
├── dataorganization.csv
├── microscope_parameters.json
├── positions.csv
├── XP2474_4T1_C1E1_new_bulk.csv
└── merFISH_merged_01_000.tiff … merFISH_merged_09_014.tiff
```

The 15 fields each contain 15 planes at 1 µm spacing. The first eight rounds encode 16 readouts. The converter uses 0.174129 µm XY sampling in place of the listed 0.024 µm. `stage.json` contains the fitted field origins and camera orientation. Both flips are encoded in the stage transform. The TIFF arrays retain their acquired orientation.

## Run the comparison

Follow the [ist3d and Serval installation instructions](../comparison/README.md) to set `SERVAL_PYTHON`. From the repository root, set paths to the release and a fresh output directory.

```bash
raw=/data/4t1-culture
out=/data/results/4t1-culture
bulk="$raw/XP2474_4T1_C1E1_new_bulk.csv"
bash examples/4t1_cell_culture/run.sh "$raw" "$out"
```

`run.sh` converts the release, applies illumination correction, performs RLGC on fiducials and readouts, runs U-FISH and registers overlapping fields. It fits both ist3d decoders on five fields and runs Serval-CoSiD directly on the source images. All methods use a three-pixel minimum. The L2 and entropy coefficients are 0.001 and 1 for ist3d-CoSiD and 0.01 and 2 for Serval-CoSiD. The script writes the comparison PDF, PNG and tables to `$out/area3`. Run individual lines from the script to resume a stage.

## Unmodified upstream Serval

After the two ist3d runs, execute the following commands to compare with the pinned decoder without the two objective corrections. These outputs are separate from the comparison run.

```bash
"$SERVAL_PYTHON" examples/comparison/run_serval.py culture "$raw" "$out"
uv run python examples/comparison/sweep.py culture "$out" "$bulk" --upstream
uv run python examples/comparison/figures.py "$out/area3-upstream"
```

## Optional analyses

To refit the 20 penalty pairs and score them on five different fields, run the search separately. It writes the new validation grid under `$out/area3`.

```bash
uv run python examples/comparison/penalties.py culture "$out" "$bulk"
```

After [installing Laminar](../comparison/README.md#optional-laminar-maps-and-spatial-correlations), generate the native fields, maps and spatial correlations.

```bash
uv run python examples/comparison/prepare_laminar.py culture "$raw" "$out"
bash examples/comparison/run_laminar.sh "$out/laminar/4T1-cell-culture"
```
