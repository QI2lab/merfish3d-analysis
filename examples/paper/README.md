# Paper analyses

Run all five analyses with `examples/paper/run.py`. The runner reads local
raw data and builds new ist3d datastores under the results directory.
The FISHsim workflow downloads its configurations automatically.

## Environment

Use Linux, Git, uv and an NVIDIA GPU with a CUDA 12.9 compatible driver.
From the repository root, install the shared environment.

```bash
uv sync --group examples
```

The group includes ist3d, [Serval](https://github.com/Roth-Lab/serval/tree/6a41b1f1bfac7ce5ddd188e18afe8915b1c796a3),
[FISHsim](https://github.com/Roth-Lab/FISHsim/tree/c0d2096e40cc57acc3223d66cd9f65ff1c49a050)
and [Laminar](https://github.com/gerstung-lab/laminar). Model weights for
[U-FISH](https://huggingface.co/GangCaoLab/U-FISH), Cellpose and
[Laminar-B](https://huggingface.co/Elihei/laminar-b) may require network
access on first use.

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
standard and fine-tuned U-FISH, and optimizes ist3d-CoSiD for each model.
All three decoders use a three-pixel minimum. The final ist3d-CoSiD
magnitude cutoff is 0.20. Transcript scores use one-to-one same-gene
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

## Run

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
Figures are saved as PNG files. The experimental workflows also save
gene counts, component sizes, distance sweeps and spatial correlations.
