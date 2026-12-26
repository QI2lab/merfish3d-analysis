# Comparing ist3d and Serval-CoSiD

Run the examples from the root of the ist3d checkout. Use a separate writable location for each sample. The experimental examples share the converter, decoders and plotting scripts in `examples/comparison`. Each simulation has its own ground truth.

## Environments

Use Linux, an NVIDIA GPU with a CUDA 12.9 compatible driver, Git and uv. The commands below keep Serval and Laminar out of the ist3d environment. Run them in the same shell as the dataset example. The checkout and both environments can be reused.

```bash
uv sync
export MPLBACKEND=Agg
export EXAMPLE_ENVS="$HOME/.local/share/ist3d-examples"
mkdir -p "$EXAMPLE_ENVS"
git clone https://github.com/Roth-Lab/serval.git "$EXAMPLE_ENVS/serval-src"
git -C "$EXAMPLE_ENVS/serval-src" checkout --detach 6a41b1f1bfac7ce5ddd188e18afe8915b1c796a3
uv venv --python 3.12 "$EXAMPLE_ENVS/serval"
export SERVAL_PYTHON="$EXAMPLE_ENVS/serval/bin/python"
uv pip install --python "$SERVAL_PYTHON" "$EXAMPLE_ENVS/serval-src" \
    dask opencv-python-headless "scikit-image==0.26.0" scikit-learn imagecodecs tifffile
"$SERVAL_PYTHON" -c "from serval.decode.pixel import CosineOptimizedPixelDecoder"
```

See the [Serval repository and license](https://github.com/Roth-Lab/serval/tree/6a41b1f1bfac7ce5ddd188e18afe8915b1c796a3), the [upstream example](https://github.com/Roth-Lab/serval/blob/6a41b1f1bfac7ce5ddd188e18afe8915b1c796a3/examples/standard_run.py) and [Tsui et al.](https://doi.org/10.1093/bioinformatics/btag707). The example runner supplies the acquisition-specific readout order and streams one plane at a time through Serval's serial pipeline. It reads source TIFFs independently of ist3d image processing. Use the complete experimental acquisition for fitting. Small crops can lack enough cross-channel spots to estimate the chromatic transform.

| Serval normalization | Runner option | Sweep option | Output |
| --- | --- | --- | --- |
| Unmodified pinned decoder | omit `--published` | `--upstream` | `serval-upstream/` and `area3-upstream/` |
| Objective used in the comparison | `--published` | omit `--upstream` | `serval/` and `area3/` |

The optional `published_cosine.py` subclass scales the regularization terms by the number of selected training pixels relative to the summed cosine similarity and differentiates entropy through the normalization of the readout divisors. Both paths use Serval's component selection, preprocessing and pixel assignment. Neither edits the upstream checkout. The profile selects the regularization coefficients independently of this switch.

## Experimental comparisons

Run conversion and preprocessing once. Run the two ist3d decoders sequentially because the datastore has one active chromatic calibration. Each fit starts from identity, saves its calibration beside the datastore and restores the previous one. Normalization vectors and decoded tables use separate run names. The examples use generic U-FISH, disable SOFIMA and keep the pixel cutoff at 0.5176. The iterative example records unrounded per-pixel distances to obtain the component mean.

`sweep.py` varies the maximum component **mean** distance over 0.25, 0.30, 0.35, 0.40, 0.45, 0.50 and the full cutoff. Each ist3d result includes axial and neighboring-field duplicate collapse before 5% blank-fraction filtering. Serval uses axial collapse, plus overlap collapse for Zhuang. Its estimated FDR is reported without ist3d blank filtering. For each area the script writes `sweep.csv`, `counts.csv` and `sizes.csv`. Total calls include blanks. Estimated FDR in percent equals 100 times the fraction of calls assigned to blanks divided by the fraction of blank codewords.

`figures.py` writes `comparison.pdf`, `comparison.png` and `pairwise.csv`. The top row shows Pearson correlation with the sequencing reference, estimated FDR and the component-size distribution. Lower panels compare nonblank gene counts at the full cutoff, with a linear fit and Pearson correlation on log10 counts positive in both methods. Reference correlations use untransformed counts including zeros. Zhuang includes the deposited MERlin point and pairwise comparisons. The deposit has no component-size or distance measurements.

## Optional CoSiD penalty search

The default commands use the selected coefficients. `penalties.py` separately fits the 20 combinations of L2 (0.001, 0.002, 0.005, 0.01) and entropy (0.01, 0.1, 0.5, 1, 2). It holds the control chromatic calibration and histogram divisors fixed. Training and validation use disjoint signal-containing FOVs. Each held-out readout is predicted from the other readouts. Its AUC measures how well the withheld intensities discriminate predicted on and off states.

The search retains fits within one field-level standard error of the best mean AUC that predict both states for every bit. It maximizes blank-adjusted calls supported by U-FISH peaks with at most one missing or extra bit. It first requires estimated FDR below 5% after collapse, then uses the filtered results if none qualify. Pearson correlation is evaluated independently. The search writes `penalties.tsv` and `optimization.pdf` under the area directory and leaves the final runs unchanged.

Each supplied TSV contains the measured validation grid from the comparison. Use `figures.py --penalties` with that table to redraw the grid directly, or use the new TSV after a fresh search. The three numbers in each box give filtered blank-adjusted supported calls, estimated FDR (%) and Pearson correlation. The heavy outline marks the selection.

## Optional Laminar maps and spatial correlations

For the experimental samples, install [Laminar](https://github.com/gerstung-lab/laminar) once. The first embedding downloads [Laminar-B](https://huggingface.co/Elihei/laminar-b). Allow additional disk space for registered calls, fields, 16 µm queries and high-resolution figures. Run one sample at a time.

```bash
uv venv --python 3.12 "$EXAMPLE_ENVS/laminar"
export LAMINAR_PYTHON="$EXAMPLE_ENVS/laminar/bin/python"
uv pip install --python "$LAMINAR_PYTHON" --index https://download.pytorch.org/whl/cu129 \
    "torch==2.13.0+cu129"
uv pip install --python "$LAMINAR_PYTHON" "laminar-bio[plot]==1.0.1" "pypdf==7.1.1"
```

Use the sample's `prepare_laminar.py` command after the sweeps. The optional `--upstream` flag selects the upstream comparison and writes `laminar-upstream/`. All methods use the registered XY coordinates in micrometers. Only nonblank calls enter Laminar. Serval's `full` directory uses all accepted components. The `cutoff` directory uses the largest nonblank count at or below 5% estimated FDR, or the lowest observed FDR if none qualify. `index.csv` records the actual counts, cutoff and FDR.

`run_laminar.sh` embeds each set, writes `field.npz` and `bins.h5ad`, and renders the full and cutoff maps. It also writes `spatial/summary.csv` and `spatial/per_gene.csv` and plots the comparisons. Reuse the same directory only for unchanged calls. Use a new output directory when changing inputs.

Maps share a color basis within each sample. White bars represent 200 µm for 4T1, 2 mm for Zhuang, 500 µm for the enlarged brain section and 25 µm for nuclear insets. The Serval panels show full, cutoff and full minus cutoff counts per 8 µm square. Nuclear insets use native-resolution grayscale projections under individual colored transcripts.

Spatial comparisons use 8, 16, 32, 64 and 128 µm XY bins. The main scores compare the same occupied sites across methods. They report the correlation of column-centered Laminar vectors, the median spatial Pearson correlation across individual genes and the Pearson correlation of total counts. The cutoff control uses the shared footprint including the cutoff field. The supplementary pairwise union uses zero counts in empty bins and omits the embedding score. To combine several samples, pass their Laminar directories to `plot_laminar_spatial.py` followed by `--output /path/to/figures`.
