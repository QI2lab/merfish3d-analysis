# FISHsim paper simulations

Generate scenarios 1–10 from [Supplementary Table 1 of the Serval paper](https://pmc-oa-opendata.s3.amazonaws.com/PMC13648210.1/btag707_supplementary_data.pdf#page=6). Each field has 16 single-plane readouts and 10,000 emitters. The [upstream manifest](https://github.com/Roth-Lab/serval-fishsim-smk/blob/0ef6d604e3a70c28038f8629119f8a007561ce56/config/paper.yaml) also lists scenario 11, which falls outside the primary benchmark. The decoder benchmark uses the corrected seed-0 fields. The U-FISH example reserves these fields for validation and trains on seeds 1–10. The paper evaluated 100 replicates per scenario.

## Install

Run from the ist3d repository root with Bash, curl, tar, patch, uv and a CUDA-capable NVIDIA GPU. Use a fresh root when replacing simulations from the unpatched example. The simulator skips existing TIFF and emitter pairs.

The example applies `fishsim.patch` to an isolated copy of the [authors' FISHsim revision](https://github.com/Roth-Lab/serval-fishsim-smk/blob/0ef6d604e3a70c28038f8629119f8a007561ce56/envs/fishsim.yaml). The patch enforces the full-well and digitizer limits and writes the emitted bits into the ground-truth table. It reuses each cell’s spatial profile across readouts while applying the original per-round intensities and noise. See [Camera saturation in FISHsim](camera_saturation.md).

```bash
set -eo pipefail
uv sync
example=examples/fishsim
root="$PWD/simulation-data/fishsim"
rev=c0d2096e40cc57acc3223d66cd9f65ff1c49a050
mkdir -p "$root/FISHsim"
curl -fsSL "https://github.com/Roth-Lab/FISHsim/archive/$rev.tar.gz" |
    tar -xz -C "$root/FISHsim" --strip-components=1
patch -p1 -d "$root/FISHsim" < "$example/fishsim.patch"
uv venv --python 3.12 "$root/.venv"
uv pip install --python "$root/.venv/bin/python" "$root/FISHsim" "numpy>=2" tifffile
```

## Generate the paper fields

Run these commands in the same shell. Adjust `--jobs` for the number of concurrent CPU simulations. The first run downloads the [paper inputs](https://github.com/Roth-Lab/serval-fishsim-smk/tree/0ef6d604e3a70c28038f8629119f8a007561ce56/config/runs/paper). To use the saved checkpoint, continue to [Decode with the fine-tuned U-FISH model](#decode-with-the-fine-tuned-u-fish-model). To train U-FISH, continue to [Prepare U-FISH training and validation data](#prepare-u-fish-training-and-validation-data) after generating these fields.

```bash
"$root/.venv/bin/python" "$example/01_simulate.py" "$root" --jobs 4
```

## Preprocess for decoding

```bash
for i in {1..10}; do
    uv run python "$example/02_preprocess.py" "$root/scenario$i"
done
```

Each field contains `spot_img.tif`, `emitters.tsv.gz` and a shared `qi2labdatastore`. The converter follows `data_org.tsv` for bit order and channel assignment. It subtracts 100 ADU, multiplies by 1.33 electrons per ADU and clips to the uint16 range.

The images and PSF use **nominal XY sampling of 0.1833 µm/pixel**. The [original FISHsim configuration](https://github.com/Roth-Lab/FISHsim/blob/89c45008ccab78c09e2212d58673d265f5efb870/fishsim/resources/config_serval_experiment_randomdist_noisy_scenario4.yml#L35-L64) specifies a 60× objective and a [Prime 95B with 11 µm pixels](https://www.photometrics.com/wp-content/uploads/2022/06/Prime-95B-25mm-Datasheet-06062022.pdf#page=3). The paper inputs omit a measured calibration. ist3d stores 11/60 µm at its standard precision of 0.183 µm. Each bit has one XY plane, so the singleton Z scale is unused. If you previously used unit XY spacing, move the old `qi2labdatastore` out of each scenario folder and rerun preprocessing and decoding.

FISHsim provides aligned images without fiducials. The datastore uses identity transforms. Zero denotes an unspecified wavelength. Both decoders use 2D RLGC with the central plane of FISHsim's PSF followed by generic U-FISH by default. The maximum U-FISH response across each round's two readouts fills the reference channel for ist3d's signal check. The workflow skips registration, SOFIMA, illumination fitting and chromatic estimation.

## Decode and score

Each method learns normalization independently on its own field. Both retain components as small as one pixel and use a fixed pixel-assignment distance cutoff of 0.5176. The iterative decoder uses three normalization rounds and a magnitude range of 1.5–10. CoSiD uses the [synthetic settings](https://github.com/Roth-Lab/serval-fishsim-smk/blob/0ef6d604e3a70c28038f8629119f8a007561ce56/scripts/run_serval.py) with L2 penalty 0.001, entropy penalty 0.01, training area 2–12 pixels and minimum training and decoding magnitude 1.0. The 134-gene codebook contains no blanks.

```bash
for i in {1..10}; do
    uv run python "$example/03_decode.py" "$root/scenario$i" --paper
done
uv run python "$example/04_score.py" "$root" --paper
```

All runs use ist3d's closest-first, one-to-one matching over the entire field. Each call can match one emitter of the same gene within one XY pixel. FISHsim's emitter `x` is the TIFF row and `y` is the column. Its `z` selects a PSF plane and is excluded from XY scoring. The `--paper` option changes the decoding settings and distance sweep only.

`paper/thresholds.parquet` contains precision, recall, F1 and counts at every distinct component mean distance. Calls at or below each threshold are retained. Following [Supplementary Text §8](https://pmc-oa-opendata.s3.amazonaws.com/PMC13648210.1/btag707_supplementary_data.pdf#page=8), `paper/recovery.csv` reports the maximum F1 for each scenario and decoder (`best`), alongside all accepted calls (`full`). The distance column gives the largest observed mean distance retained. Ties use the least restrictive cutoff.

## Optional CoSiD penalty search

```bash
uv run python "$example/05_tune.py" "$root"
```

The search reuses each field's positive-intensity histogram and refits CoSiD from unit divisors for every combination of L2 (0.001, 0.002, 0.005, 0.01) and entropy (0.01, 0.1, 0.5, 1, 2). All other settings stay fixed. `paper/penalties.csv` records full and best operating points. `paper/penalty_summary.csv` ranks combinations by mean F1 across the ten scenarios, giving each scenario equal weight. This exploratory search uses the same emitters for selection and scoring. The [published synthetic benchmark](https://pmc-oa-opendata.s3.amazonaws.com/PMC13648210.1/btag707_supplementary_data.pdf#page=16) used a fixed penalty pair.

## Optional three-pixel baseline

Omit `--paper` from both decoding and scoring commands to fit separate runs with three-pixel minima. The three-pixel FISHsim workflow uses a final CoSiD magnitude cutoff of 0.20. The default fit uses a minimum magnitude of 1.0, training areas of 5–12 pixels, L2 penalty 0.01 and entropy penalty 2. The baseline writes `recovery.csv` at the simulation root using all accepted calls.

## Decode with the fine-tuned U-FISH model

After generating the seed-0 fields, run the following commands to use `examples/fishsim/ufish-fishsim.pth`. The checkpoint was fine-tuned on seeds 1–10 and selected by validation loss on seed 0 after five epochs. These fields therefore give validation results. No retraining is required.

```bash
for i in {1..10}; do
    uv run python "$example/02_preprocess.py" "$root/scenario$i" --fine-tuned
    uv run python "$example/03_decode.py" "$root/scenario$i"
done
uv run python "$example/04_score.py" "$root"
```

Each decoder fits normalization independently per field. Both use a three-pixel minimum and the full per-pixel codeword distance cutoff of 0.5176, with no component mean-distance filter. Step 04 writes one-to-one precision, recall and F1 to `$root/recovery.csv`. Switching models replaces the predictions in each datastore. Rerun steps 03 and 04 to replace the corresponding calls and scores.

### Optimize three-pixel CoSiD by transcript F1

Run after step 02 with either U-FISH model. Steps 03 and 04 are optional for this search. Keep the same predictions for all three commands. Move `$root/cosid-tuning` before repeating the search with another model.

```bash
uv run python "$example/05_tune.py" "$root" --three-pixel
uv run python "$example/05_tune.py" "$root" --magnitudes
uv run python "$example/05_tune.py" "$root" --ufish
```

Each stage selects one setting across all ten scenarios by maximizing their equally weighted mean one-to-one transcript F1. The search scores all calls of at least three pixels at the full pixel distance cutoff of 0.5176. There is no component mean-distance filter. These are validation scores because the same fields determine the settings.

1. Fit the 20 L2 and entropy pairs above with the default training and decoding magnitudes and U-FISH response > 0.05.
2. At the selected penalties, refit at five training magnitudes (0.5–1.5) and decode at nine magnitudes (0–2), both in steps of 0.25. Ties favor the higher decoding magnitude.
3. At the selected penalties and magnitudes, refit the positive-intensity histogram and cosine divisors for each of 13 U-FISH response thresholds from 0.001 to 0.5. Only thresholds that support fitting on all ten scenarios enter the ranking.

`cosid-tuning/` contains per-scenario scores in `penalties.csv`, `magnitudes.csv` and `ufish_thresholds.csv`. The corresponding rankings are `penalty_summary.csv`, `magnitude_summary.csv` and `ufish_summary.csv`. Use the top row in `ufish_summary.csv` for the fit settings.

### Decode with selected settings and a fixed magnitude

For each PSF window and u-fish model, use the corresponding ranked summary.
Step 03 reads the L2 and entropy penalties, training magnitude and u-fish
threshold from its first row. It applies the same final magnitude cutoff of
0.20 to all ten fields. The distance cutoff is 0.5176 and the minimum area
is three pixels.

```bash
for i in {1..10}; do
    uv run python "$example/03_decode.py" "$root/scenario$i" \
        --cosid-only --cosid-settings "$root/cosid-tuning/ufish_summary.csv"
done
uv run python "$example/04_score.py" "$root"
```

Use `--cosid-only` when iterative calls for the same u-fish model already
exist. To reuse a fitted normalization on the same images and predictions,
add `--normalization-run` with its run name. Otherwise, step 03 fits each
field independently. Set `--cosid-magnitude-threshold` to override the
final cutoff. The one-pixel `--paper` workflow retains its own settings.

## Prepare U-FISH training and validation data

Generate ten additional realizations of each scenario. Step 06 applies the same camera correction and 2D RLGC as the decoder workflow. It processes one field at a time without building datastores or running a decoder.

```bash
"$root/.venv/bin/python" "$example/01_simulate.py" "$root" --seeds {1..10} --jobs 4
uv run python "$example/06_prepare_ufish.py" "$root"
```

| Split | Seeds | Fields | Readout planes |
| --- | --- | ---: | ---: |
| `ufish/train` | 1–10 | 100 | 1,600 |
| `ufish/validation` | 0 | 10 | 160 |

Following the [U-FISH training guide](https://u-fish.readthedocs.io/en/latest/user_guide.html#preparing-training-data), each split pairs a single-channel `uint16` plane in `images/` with a same-stem CSV in `labels/`. The only training labels are the positions of spots present in that readout. The CSV gives zero-based TIFF rows and columns as `y,x` and repeats them under the `axis-0,axis-1` names required by the [installed U-FISH reader](https://github.com/QI2lab/U-FISH/blob/12081e34dbcb782d92a49dec20820acc8cabd73f/ufish/data.py#L19-L30).

## Fine-tune and validate U-FISH

```bash
uv run python "$example/07_train_ufish.py" "$root" --epochs 5 --batch-size 4 --learning-rate 1e-4
uv run python "$example/08_evaluate_ufish.py" "$root"
```

Step 07 starts from the [generic U-FISH weights](https://huggingface.co/GangCaoLab/U-FISH/blob/main/v1.0-alldata-ufish_c32.pth). The native trainer uses Gaussian spot targets, Dice–RMSE loss and training-only augmentation. It logs training and validation loss to `ufish/runs/` and saves the checkpoint with the lowest validation loss as `ufish/models/best_model.pth`. Training leaves the checkpoint distributed with this example unchanged.

Step 08 scores the generic model and the selected checkpoint on the same 160 validation planes. These are validation scores because the same fields determined the checkpoint.

- `ufish/ufish_by_readout.csv` reports soft Dice, RMSE and spot recovery for each readout. U-FISH matches each simulated spot to its nearest predicted peak within one XY pixel and counts each matched peak once.
- `ufish/ufish_scores.csv` averages the image metrics over each scenario's 16 planes and computes precision, recall and F1 from pooled spot counts.
