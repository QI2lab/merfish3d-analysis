# FISHsim paper simulations

Generate scenarios 1–10 from [Supplementary Table 1 of the Serval paper](https://pmc-oa-opendata.s3.amazonaws.com/PMC13648210.1/btag707_supplementary_data.pdf#page=6). Each field has 16 single-plane readouts and 10,000 emitters. The [upstream manifest](https://github.com/Roth-Lab/serval-fishsim-smk/blob/0ef6d604e3a70c28038f8629119f8a007561ce56/config/paper.yaml) also lists scenario 11, which falls outside the primary benchmark. The decoder benchmark uses seed 0. The optional U-FISH example trains on seed 0 and evaluates on seed 1. The paper evaluated 100 replicates per scenario.

## Install

Run from the ist3d repository root on Linux with Git, uv and a CUDA-capable NVIDIA GPU. The simulation step uses the [authors' FISHsim revision](https://github.com/Roth-Lab/serval-fishsim-smk/blob/0ef6d604e3a70c28038f8629119f8a007561ce56/envs/fishsim.yaml) in a separate environment. All remaining steps use ist3d.

```bash
uv sync
root="$PWD/simulation-data/fishsim"
fishsim="git+https://github.com/Roth-Lab/FISHsim.git@c0d2096e40cc57acc3223d66cd9f65ff1c49a050"
mkdir -p "$root"
uv venv --python 3.12 "$root/.venv"
uv pip install --python "$root/.venv/bin/python" "$fishsim" "numpy>=2" tifffile
```

## Generate and preprocess

Run these commands in the same shell. Adjust `--jobs` for the number of concurrent CPU simulations. GPU processing runs one field at a time. The first run downloads the [paper inputs](https://github.com/Roth-Lab/serval-fishsim-smk/tree/0ef6d604e3a70c28038f8629119f8a007561ce56/config/runs/paper) as needed. The simulator seeds both NumPy random generators and skips existing image and emitter pairs.

```bash
set -e
example=examples/fishsim
"$root/.venv/bin/python" "$example/01_simulate.py" "$root" --jobs 4
for i in {1..10}; do
    uv run python "$example/02_preprocess.py" "$root/scenario$i"
done
```

Each field contains `spot_img.tif`, `emitters.tsv.gz` and a shared `qi2labdatastore`. The converter follows `data_org.tsv` for bit order and channel assignment. It subtracts 100 ADU, multiplies by 1.33 electrons per ADU and clips to the uint16 range. High background in scenario 4 can push corrected intensities above 65,535. The source TIFFs remain unchanged.

The images and PSF use **nominal XY sampling of 0.1833 µm/pixel**. The [original FISHsim configuration](https://github.com/Roth-Lab/FISHsim/blob/89c45008ccab78c09e2212d58673d265f5efb870/fishsim/resources/config_serval_experiment_randomdist_noisy_scenario4.yml#L35-L64) specifies a 60× objective and a [Prime 95B with 11 µm pixels](https://www.photometrics.com/wp-content/uploads/2022/06/Prime-95B-25mm-Datasheet-06062022.pdf#page=3). The paper inputs omit a measured calibration. ist3d stores 11/60 µm at its standard precision of 0.183 µm. Each bit has one XY plane, so the singleton Z scale is unused. If you previously used unit XY spacing, move the old `qi2labdatastore` out of each scenario folder and rerun preprocessing and decoding.

FISHsim provides aligned images without fiducials. The datastore uses identity transforms. Zero denotes an unspecified wavelength. Both decoders use 2D RLGC with the central plane of FISHsim's PSF followed by the default model bundled with U-FISH. The maximum U-FISH response across each round's two readouts fills the reference channel for ist3d's signal check. The workflow skips registration, SOFIMA, illumination fitting and chromatic estimation.

## Decode and score

Each method learns normalization independently on its own field. Both retain components as small as one pixel and use a fixed pixel-assignment distance cutoff of 0.5176. The iterative decoder uses three normalization rounds and a magnitude range of 1.5–10. CoSiD uses the [synthetic settings](https://github.com/Roth-Lab/serval-fishsim-smk/blob/0ef6d604e3a70c28038f8629119f8a007561ce56/scripts/run_serval.py) with L2 penalty 0.001, entropy penalty 0.01, training area 2–12 pixels and minimum training and decoding magnitude 1.0. The 134-gene codebook contains no blanks.

```bash
for i in {1..10}; do
    uv run python "$example/03_decode.py" "$root/scenario$i" --paper
done
uv run python "$example/04_score.py" "$root" --paper
```

Both matchers require the same gene within one XY pixel over the entire field. FISHsim's emitter `x` is the TIFF row and `y` is the column. Its `z` selects a PSF plane and is excluded from XY scoring.

- `one-to-one` uses ist3d's closest-first rule. Each emitter and each call can be used once.
- `paper` follows the [authors' exact-gene scoring](https://github.com/Roth-Lab/serval-fishsim-smk/blob/0ef6d604e3a70c28038f8629119f8a007561ce56/scripts/compute_emitter_metrics.py). Each matching prediction counts as a true positive, even if another prediction matches the same emitter. Each unmatched emitter counts as a false negative.

`paper/thresholds.parquet` contains precision, recall, F1 and counts at every distinct component mean distance. Calls at or below each threshold are retained. Following [Supplementary Text §8](https://pmc-oa-opendata.s3.amazonaws.com/PMC13648210.1/btag707_supplementary_data.pdf#page=8), `paper/recovery.csv` reports the maximum F1 for each scenario, decoder and matcher (`best`), alongside all accepted calls (`full`). The distance column gives the largest observed mean distance retained. Ties use the least restrictive cutoff.

## Optional CoSiD penalty search

```bash
uv run python "$example/05_tune.py" "$root"
```

The search reuses each field's positive-intensity histogram and refits CoSiD from unit divisors for every combination of L2 (0.001, 0.002, 0.005, 0.01) and entropy (0.01, 0.1, 0.5, 1, 2). All other settings stay fixed. `paper/penalties.csv` records full and best operating points. `paper/penalty_summary.csv` ranks combinations by mean F1 across the ten scenarios, giving each scenario equal weight. This exploratory search uses the same emitters for selection and scoring. The [published synthetic benchmark](https://pmc-oa-opendata.s3.amazonaws.com/PMC13648210.1/btag707_supplementary_data.pdf#page=16) used a fixed penalty pair.

## Optional three-pixel baseline

Omit `--paper` from both decoding and scoring commands to fit separate runs with three-pixel minima. These use ist3d defaults, including CoSiD training area 5–12 pixels, L2 penalty 0.01, entropy penalty 2 and final minimum magnitude 0.75. The baseline writes `recovery.csv` at the simulation root using all accepted calls.

## Optional U-FISH fine-tuning

After steps 01 and 02, fine-tune the [generic U-FISH weights](https://huggingface.co/GangCaoLab/U-FISH/blob/main/v1.0-alldata-ufish_c32.pth) on all 160 RLGC readout planes from scenarios 1–10. Each epoch uses each full plane once, in shuffled order. Decoding and the CoSiD penalty search are independent of this step.

```bash
uv run --no-sync --with "$fishsim" python "$example/06_train_ufish.py" "$root" \
    --epochs 5 --learning-rate 1e-4
```

FISHsim records which emitters gained or lost a bit but omits the affected readout. The script replays seed-zero probe generation, checks the positions, targets and bit changes against each emitter table, and uses the resulting spot positions for each plane. U-FISH supplies the image scaling, Gaussian spot targets and Dice–RMSE loss.

The script saves `$root/ufish-fishsim.pth` separately. The decoder benchmark continues to use the bundled generic weights.

## Evaluate spot enhancement on new simulations

Generate one independent field per paper scenario and run the usual preprocessing. A nonzero seed writes to its own directory and shares only the paper configuration with the training fields. The evaluation uses the same RLGC planes for both models and runs no decoder.

```bash
seed=1
"$root/.venv/bin/python" "$example/01_simulate.py" "$root" --seed "$seed" --jobs 4
for i in {1..10}; do
    uv run python "$example/02_preprocess.py" "$root/seed-$seed/scenario$i"
done
uv run --no-sync --with "$fishsim" python "$example/07_evaluate_ufish.py" "$root" --seed "$seed"
```

`seed-1/ufish_by_readout.csv` compares each enhancement map with the Gaussian spot target using soft Dice and root-mean-square error (RMSE). U-FISH calls peaks with its default settings. For each simulated spot, its nearest peak within one XY pixel is eligible, and each peak counts at most once within that readout.

`seed-1/ufish_scores.csv` reports each model and scenario separately. It averages the map scores over the 16 readouts and computes precision, recall and F1 from their pooled spot counts.
