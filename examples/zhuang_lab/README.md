# Zhuang motor cortex comparison

## Download

Download mouse 1, sample 1 from the [Brain Image Library](https://download.brainimagelibrary.org/cf/1c/cf1c1a431ef8d021/) ([dataset DOI](https://doi.org/10.35077/g.21)). Keep the extracted paths below. Allow about 760 GB for the images plus space for the datastore, per-field calls and maps.

```text
zhuang-data/
└── mop/mouse_sample1_raw/
    ├── additional_files/
    │   ├── codebook.csv
    │   ├── data_organization_raw.csv
    │   ├── microscope.json
    │   └── fov_positions/mouse1_sample1.txt
    ├── mouse1_sample1_raw/aligned_images0.tif … aligned_images447.tif
    └── zhuang_decoded_codewords/spots_mouse1sample1.csv
```

The independent motor-cortex RNA-seq reference is [Fang et al., Figure 2 source data 1](https://cdn.elifesciences.org/articles/90029/elife-90029-fig2-data1-v1.xlsx). The comparison uses FPKM from sheet `Figure 2d` for 232 matched genes. The sequencing and MERFISH measurements came from different specimens. Keep the workbook in its original XLSX format.

```bash
out=/data/zhuang-data
raw="$out/mop/mouse_sample1_raw"
bulk="$out/elife-90029-fig2-data1-v1.xlsx"
curl -fL "https://cdn.elifesciences.org/articles/90029/elife-90029-fig2-data1-v1.xlsx" -o "$bulk"
```

## Convert and preprocess

Set up [ist3d and Serval](../comparison/README.md) and run from the repository root. Start with a fresh `$out/qi2labdatastore` location. The TIFFs contain 22 barcode readouts, 16 sequential FISH channels, polyT and DAPI. The converter uses the released page and dye assignments. It preserves the aligned TIFF orientation, reads the stage file in XY order and retains 0.1085 µm lateral sampling through the camera affine.

```bash
uv run python examples/zhuang_lab/01_convert_to_qi2lab.py "$raw"
uv run python examples/zhuang_lab/02_register_and_deconvolve.py "$out" --decon-readouts
uv run python examples/zhuang_lab/03_cellpose_segmentation.py "$out"
```

The 1.5 µm Z spacing is retained. The comparison runs independent XY RLGC on readouts with in-focus PSFs, followed by generic U-FISH. Fiducial RLGC and SOFIMA are off. The Cellpose step segments the maximum projection of the fused polyT reference. Iterative normalization uses cells. The training and validation lists each contain 20 signal-containing FOVs. The same signal screen supplies the eligible Serval fields.

## Decode and compare

The two area thresholds have separate ist3d runs. The fit and final magnitude cutoffs for ist3d-CoSiD are both 0.25. The iterative magnitude range is 0.25 to 10. The L2 and entropy coefficients are 0.001 and 0.01 for ist3d-CoSiD and 0.002 and 1 for Serval-CoSiD. Serval processes the aligned release independently. Its native components are extracted once for both area cutoffs.

```bash
for area in 3 2; do
    uv run python examples/comparison/decode.py zhuang "$out" iterative --area "$area"
    uv run python examples/comparison/decode.py zhuang "$out" cosid --area "$area"
done
"$SERVAL_PYTHON" examples/comparison/run_serval.py zhuang "$raw" "$out" --published
merlin="$raw/zhuang_decoded_codewords/spots_mouse1sample1.csv"
for area in 3 2; do
    uv run --with openpyxl python examples/comparison/sweep.py zhuang "$out" "$bulk" \
        --area "$area" --merlin "$merlin"
    uv run python examples/comparison/figures.py "$out/area$area" \
        --penalties "examples/zhuang_lab/area$area-penalties.tsv"
done
```

The PDF and PNG figures are in `area3` and `area2`. The same deposited two-pixel MERlin result appears as a black × in both comparisons. Its table has no component areas or distances. MERlin is excluded from the size distribution and parameter search.

To compare the unmodified upstream objective, rerun the Serval command without `--published`. Add `--upstream` to the sweep and pass `"$out/area$area-upstream"` to `figures.py`. The ist3d calls are shared.

## Optional analyses

Repeat the [penalty search](../comparison/README.md#optional-cosid-penalty-search) separately from the final runs.

```bash
for area in 3 2; do
    uv run --with openpyxl python examples/comparison/penalties.py zhuang "$out" "$bulk" --area "$area"
done
```

After completing **both** area sweeps and [installing Laminar](../comparison/README.md#optional-laminar-maps-and-spatial-correlations), register the MERlin coordinates, embed the calls, and generate the spatial comparisons. The two figures share the registered two-pixel MERlin field. The lower-middle section includes a 200 µm inset on the native DAPI projection from field 278.

```bash
uv run python examples/comparison/prepare_laminar.py zhuang "$raw" "$out"
bash examples/comparison/run_laminar.sh "$out/laminar/Zhuang-MOp"
```

In the two-pixel Serval comparison, no tested distance reached 5% estimated FDR. The minimum was 8.00% at 0.30. The script selects the lowest observed FDR in this case and records its actual value in `index.csv`.
