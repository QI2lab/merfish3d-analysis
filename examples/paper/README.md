# Paper analyses

`examples/paper/run.py` processes the five datasets in order from raw inputs.
It writes simulation tables to `/results/tables/`. Each experimental specimen
has print-resolution PNGs and PDFs in `/results/figures/2pixels/` and
`/results/figures/3pixels/`.

## Environment

Use Linux, Git, uv and pdfLaTeX with `siunitx` and `graphicx`. The raw
analyses also require an NVIDIA GPU with a
CUDA 12.9 compatible driver. Install the shared environment from the repository
root.

```bash
uv sync --group examples
```

The group includes ist3d, [Serval](https://github.com/Roth-Lab/serval/tree/6a41b1f1bfac7ce5ddd188e18afe8915b1c796a3),
[FISHsim](https://github.com/Roth-Lab/FISHsim/tree/c0d2096e40cc57acc3223d66cd9f65ff1c49a050)
and [Laminar](https://github.com/gerstung-lab/laminar). Model weights for
[U-FISH](https://huggingface.co/GangCaoLab/U-FISH) and
[Laminar-B](https://huggingface.co/Elihei/laminar-b) may require network
access on first use.

The figures use Arial regular, bold, italic and bold italic. If the paper's
TrueType files are not installed, pass their directory with `--fonts` or
set `IST3D_FIGURE_FONTS`. Different editions can change the lettering.

## Local data

Use the extracted releases in the layout below. The runner checks the
required local files for all selected examples before processing begins.

```text
/data/
├── merfish3d_analysis-simulation/
│   ├── example_16bit_cells/{0.315,1.0,1.5}/
│   └── example_16bit_flat/{0.315,1.0,1.5}/
├── 4t1-culture/
│   ├── XP2474_4T1_C1E1_new_bulk.csv
│   └── merFISH_merged_01_000.tiff … merFISH_merged_09_014.tiff
├── 4t1-tissue/
│   └── MERFISH_Tissue_raw_unaligned_images/merlin_data/
└── zhuang-data/
    ├── elife-90029-fig2-data1-v1.xlsx
    └── mop/mouse_sample1_raw/
        ├── additional_files/
        ├── mouse1_sample1_raw/
        └── zhuang_decoded_codewords/spots_mouse1sample1.csv
```

### StatPhysBio

Use the [StatPhysBio simulation archive](https://zenodo.org/records/17274305).
Each spacing directory needs `aligned_1.tiff`, `GT_spots.csv`, `codebook.csv`,
`bit_order.csv` and `scan_metadata.csv`. The converter reads these files through
links in the results directory and creates a new acquisition and datastore
for each of the six conditions.

### FISHsim

The runner downloads `codebook.tsv`, `data_org.tsv` and the ten scenario YAML
files from the [pinned benchmark revision](https://github.com/Roth-Lab/serval-fishsim-smk/tree/0ef6d604e3a70c28038f8629119f8a007561ce56/config).
It reuses any files already in `/data/fishsim/config/` and saves the complete
set in `/results/fishsim/config/`. Both PSF windows use this copy. To run
offline, place the two TSV files in `/data/fishsim/config/` and
`scenario1.yaml` through `scenario10.yaml` in its `runs/paper/` subdirectory.
The runner applies the camera correction to a temporary copy of FISHsim
and shifts the PSF only for the focused fields.

| Window | Sampled PSF planes | RLGC plane |
| --- | ---: | ---: |
| Defocused | 494–507 | 500 |
| Focused | 628–641 | 634 |

Plane indices start at zero. The runner simulates ten scenarios per window
with seed 0. It uses the bundled U-FISH model and saves one datastore per
scenario under each window's `ufish/` directory.

Transcript scores use one-to-one same-gene matches within one XY pixel.
The defocused fields are scored independently and excluded from tuning.
If there is insufficient signal to fit normalization, the table reports
`N/A`. A successful decode with no matches scores zero.

The camera patch limits collected charge to 80,000 electrons per pixel
and clips the digital signal before conversion to `uint16`. The converter subtracts 100 ADU
and uses 1.33 electrons/ADU and nominal XY sampling of 11/60 µm per pixel.
See `docs/examples/paper/camera_saturation.md` for the effect on scenario 4.

### 4T1 cell culture

Use the [Harvard Dataverse release](https://doi.org/10.7910/DVN/NE0WOP)
in original file format. Keep `codebook_0_C1E1_codebook.csv`,
`dataorganization.csv`, `microscope_parameters.json`, `positions.csv` and the
[XP2474 bulk RNA-seq CSV](https://dataverse.harvard.edu/api/access/datafile/12555508?format=original)
beside the 135 TIFFs.

### 4T1 tissue

Use the [Zenodo tissue release](https://zenodo.org/records/15678603).
Keep `codebook.csv`, `dataorganization.csv`, `microscope.json` and
`positions.csv` at the root of `4t1-tissue/`. Keep the 486 TIFFs in the
extracted `merlin_data/` directory. The tissue analysis also needs the
XP2474 culture CSV above as an independent sequencing reference.

### Zhuang motor cortex

Use mouse 1, sample 1 from the [Brain Image Library](https://download.brainimagelibrary.org/cf/1c/cf1c1a431ef8d021/)
([dataset DOI](https://doi.org/10.35077/g.21)). Keep `aligned_images0.tif`
through `aligned_images447.tif` and the deposited MERlin calls.
`additional_files/` must contain `codebook.csv`, `data_organization_raw.csv`,
`microscope.json` and `fov_positions/mouse1_sample1.txt`. Use the original
[Fang et al. RNA-seq workbook](https://cdn.elifesciences.org/articles/90029/elife-90029-fig2-data1-v1.xlsx).

## Run from raw data

Choose a results directory separate from the raw datasets. Change `--jobs`
to set the number of concurrent CPU workers for FISHsim generation and
experimental Serval fields. Each worker holds an entire plane stack. The
runner finishes one dataset before it starts the next.

```bash
uv run --group examples python examples/paper/run.py /data /results --jobs 4
```

Use `--only` with one of the names below to run a single example.
Add `--dry-run` to print the commands without processing data.

```bash
uv run --group examples python examples/paper/run.py /data /results --only statphysbio
```

| Example and results directory | Outputs |
| --- | --- |
| `statphysbio` | StatPhysBio F₁, full scores with processing times, and ist3d tuning |
| `fishsim` | Paired defocused and focused F₁ and full scores, and focused ist3d tuning |
| `4t1_cell_culture` | Culture datastore, decoder comparison, penalty search and Laminar maps |
| `4t1_tissue` | Tissue datastore, decoder comparison, penalty search, Laminar maps and nuclear insets |
| `zhuang_lab` | Motor cortex datastore, decoder comparison, penalty search, Laminar maps and DAPI insets |

Each selected example requires a new results subdirectory. For a repeat,
choose a different results root. The workflows use the native Serval
pipeline for each plane with the corrected implementation of the CoSiD objective published
by [Tsui et al. (2026)](https://doi.org/10.1093/bioinformatics/btag707).
The experimental workflows also save gene counts, component sizes, distance
sweeps and pairwise correlations.

For each specimen, the ist3d-CoSiD sweep scores 20 L₂ and entropy pairs
on held-out fields with the default three-pixel minimum. The grid uses
common histogram scales and chromatic transforms. The selection uses
withheld readouts, supported spot counts and blank rates. RNA-seq is
reported separately and does not determine the selection.

Both ist3d methods fit normalization and estimate chromatic transforms
on the same training fields. CoSiD fits from scratch with the selected
pair. Training uses 5–12 pixels per XY component. Each method decodes
with the default three-pixel minimum, then reuses the same fit for the
two-pixel comparison. Both figure directories show the same selection
grid. The primary comparison uses three pixels for 4T1 and two for
motor cortex.

All decoders use a pixel distance threshold of 0.5177. For Serval, the
L₂ and entropy penalties follow [Supplementary Note 3](https://doi.org/10.1093/bioinformatics/btag707)
for 4T1 culture (0.01, 2) and tissue (0.002, 1). Motor cortex uses the
tissue settings.

### Simulation tables

The main tables report F₁ for the installed ist3d defaults and corrected
Serval-CoSiD. Both ist3d methods use the same U-FISH gate and training
cutoffs. The minimum final magnitude is 0.20 for iterative decoding and
0.40 for CoSiD. The minimum final component size is three
pixels in XY or three voxels in 3D. Serval uses a three-pixel minimum
in each XY plane. StatPhysBio matches
within the larger of 1 µm and one axial step. Processing times include
shared preprocessing for each ist3d method and exclude conversion and scoring.

The tuning supplements vary one parameter at a time around the defaults
and evaluate the two CoSiD penalties jointly. Every simulation contributes
equally to its family's mean F₁. The main results are independent of the
best settings in these tables. Each table has LaTeX, PDF, Markdown and CSV
outputs. The tuning CSV includes every parameter value and field score.

### Laminar maps

Each specimen has one shared Leiden partition across both minimum areas.
For each area, the graph includes
ist3d-iterative, ist3d-CoSiD and both the full and reduced Serval-CoSiD
call sets. The reduced Serval set contributes to the joint graph only.
Both motor cortex comparisons use the same deposited MERlin reference.
The bin side is 8 µm for 4T1 and 16 µm for motor cortex. Each plotted
square has the Leiden color of one bin.

The workflow centers the 1,024 Laminar-B components within each call set,
separately for each of the six Zhuang sections. It normalizes each vector
to unit length and builds a 15-neighbor cosine graph. Scanpy uses eight
workers for 4T1 and sixteen for Zhuang to preserve the paper's neighbor
search order. The weighted, undirected igraph Leiden partition uses
resolution 0.3 and two iterations. Both steps use seed 0.

The specimen palette assigns colors in descending order of cluster abundance
across all call sets. Empty bins are black. The `laminar/<specimen>/` directory
contains the call-set order in `index.csv`, cluster colors and occupancies in
`<specimen>_clusters.csv`, and the registered cluster and count grids in
`cells.npz`, `tissue.npz` or `z.npz`.

To recluster an existing culture run and redraw its maps, reuse the saved
Laminar fields and `index.csv`.

```bash
sample=/results/4t1_cell_culture/laminar/4T1-cell-culture
uv run --group examples python examples/paper/shared/cluster_laminar.py "$sample"
uv run --group examples python examples/paper/shared/plot_laminar.py "$sample" --output /results/figures
```

The 4T1 tissue insets show two 240 µm nuclear crops from fields 30 and 53
with 25 µm scale bars. The Zhuang inset uses a 512 µm DAPI
mosaic from fields 320–323 and 335–339 with a 50 µm scale bar. The PDFs
preserve 16-bit nuclear images and vector transcript markers.
