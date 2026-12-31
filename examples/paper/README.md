# Paper analyses

`examples/paper/run.py` can redraw the paper from its source data or run
all five analyses from the raw acquisitions. Both paths save print-resolution
ONGs and PDFs in `/results/figures/`, named by dataset and plot type.

## Environment

Use Linux, Git and uv. The raw analyses also require an NVIDIA GPU with a
CUDA 12.9 compatible driver. Install the shared environment from the repository
root.

```bash
uv sync --group examples
```

The group includes ist3d, [Serval](https://github.com/Roth-Lab/serval/tree/6a41b1f1bfac7ce5ddd188e18afe8915b1c796a3),
[FISHsim](https://github.com/Roth-Lab/FISHsim/tree/c0d2096e40cc57acc3223d66cd9f65ff1c49a050)
and [Laminar](https://github.com/gerstung-lab/laminar). Model weights for
[U-FISH](https://huggingface.co/GangCaoLab/U-FISH), Cellpose and
[Laminar-B](https://huggingface.co/Elihei/laminar-b) may require network
access on first use.

The figures use Arial regular, bold, italic and bold italic. If the paper's
TrueType files are not installed, pass their directory with `--fonts` or
set `IST3D_FIGURE_FONTS`. Different editions can change the lettering.

## Reproduce the paper figures

Use the December 29 manuscript's `Source_data.zip` to render the published
measurements on the CPU. The first argument can also be the directory
containing this archive. Choose a new results directory.

```bash
uv run --group examples python examples/paper/run.py /data/Source_data.zip /results \
    --figures-only --fonts /path/to/arial
```

This command reads the measured PSF, count tables, spatial summaries, penalty
grids, joint Leiden assignments, palettes, nuclear crops and registered
transcript coordinates. It draws the maps from the cluster IDs and colors
each transcript by its containing bin. It needs neither the finished figures
nor the original GPU models. To recompute the embeddings and Leiden partitions,
run the raw analyses below.

| Filename prefix | Plots |
| --- | --- |
| `FISHsim_PSF` | Point spread function and five individual panels |
| `4T1_cells` | Recovery, Leiden maps, Serval cutoff comparison and both U-FISH penalty grids |
| `4T1_tissue` | Recovery, Leiden maps, nuclear insets, Serval cutoff comparison and penalty grid |
| `Zhuang` | Recovery, Leiden maps, section enlargements, DAPI insets, Serval cutoff comparison and penalty grids for both pixel minima |
| `spatial` | Decoder agreement, the Serval cutoff effect and comparison with MERlin |

The paper reports StatPhysBio results in tables. The raw example also
saves a recovery plot.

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

Plane indices start at zero. Each window uses ten validation fields
(seed 0) and 100 training fields (seeds 1–10). The runner trains a separate
U-FISH model per window, builds independent validation datastores for
standard and fine-tuned U-FISH, and selects decoder settings for each model
using only the focused fields.
All three decoders use a three-pixel minimum. The two ist3d methods share
the selected U-FISH cutoff, training magnitude and final magnitude minimum
of 0.20. Transcript scores use one-to-one same-gene
matches within one XY pixel.

The camera patch limits collected charge to 80,000 electrons per pixel
and clips the digital signal before conversion to `uint16`. It also saves
the emitted bits for U-FISH training. The converter subtracts 100 ADU
and uses 1.33 electrons/ADU and nominal XY sampling of 11/60 µm per pixel.
See `docs/examples/paper/camera_saturation.md` for the effect on scenario 4.

Each window's `ufish/` directory holds the trained model, readout scores
and validation data. For a separate defocused run, `preprocess.py` accepts
`ufish-fine-tuned --weights examples/paper/fishsim/ufish-fishsim.pth`
to use the archived checkpoint. The runner always trains each window's
model from its own simulations.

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
to set the number of concurrent FISHsim simulations.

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
| `statphysbio` | Six datastores, decoder scores, `recovery.csv` and `recovery.png` |
| `fishsim` | Paired simulations, U-FISH models, validation datastores, tuning results and `recovery.csv` |
| `4t1_cell_culture` | Culture datastore, decoder comparison, penalty search and Laminar maps |
| `4t1_tissue` | Tissue datastore, decoder comparison, penalty search, Laminar maps and nuclear insets |
| `zhuang_lab` | Motor cortex datastore, segmentation, two- and three-pixel comparisons, penalty searches, Laminar maps and DAPI insets |

Each selected example requires a new results subdirectory. For a repeat,
choose a different results root. The workflows share the serial Serval
pipeline with the corrected implementation of the CoSiD objective published
by [Tsui et al. (2026)](https://doi.org/10.1093/bioinformatics/btag707).
The experimental workflows also save gene counts, component sizes, distance
sweeps and spatial correlations. The spatial agreement and cutoff plots
combine all three samples. With `--only`, the runner adds the selected
sample's name to these plots. The fine-tuned culture penalty grid uses the
separate focused U-FISH transfer measurements in
`4t1_cell_culture/fine-tuned-penalties.tsv`.

### Laminar maps

Each specimen has one shared Leiden partition. The graph includes
ist3d-iterative, ist3d-CoSiD and both the full and reduced Serval-CoSiD
call sets. Zhuang includes both pixel minima and a single copy of the
deposited two-pixel MERlin reference.

| Specimen | Bin side | Call sets | Occupied bins in the paper | Leiden clusters |
| --- | ---: | ---: | ---: | ---: |
| 4T1 cell culture | 8 µm | 4 | 59,942 | 13 |
| 4T1 tissue | 8 µm | 4 | 245,100 | 8 |
| Zhuang motor cortex | 16 µm | 9 | 599,197 | 23 |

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
`cells.npz`, `tissue.npz` or `z.npz`. The signed difference panels subtract
reduced-cutoff counts from full Serval counts.

To recluster an existing culture run and redraw its maps, reuse the saved
Laminar fields and `index.csv`.

```bash
sample=/results/4t1_cell_culture/laminar/4T1-cell-culture
uv run --group examples python examples/paper/shared/cluster_laminar.py "$sample"
uv run --group examples python examples/paper/shared/plot_laminar.py "$sample" --output /results/figures
```

The 4T1 tissue insets show two 240 µm nuclear crops from fields 30 and 53
with 25 µm scale bars. Both Zhuang comparisons use the same 512 µm DAPI
mosaic from fields 320–323 and 335–339 with a 50 µm scale bar. The PDFs
preserve 16-bit nuclear images and vector transcript markers.
