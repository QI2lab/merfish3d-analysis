# FISHsim simulations

## Inputs

Use the local [FISHsim benchmark configurations](https://github.com/Roth-Lab/serval-fishsim-smk/tree/0ef6d604e3a70c28038f8629119f8a007561ce56/config).

```text
config/
├── codebook.tsv
├── data_org.tsv
└── runs/paper/
    ├── scenario1.yaml
    ├── …
    └── scenario10.yaml
```

## Regenerate the simulations

Run from the ist3d repository root with Git and uv installed. Choose an output
directory with no existing `defocused` or `focused` subdirectory.

```bash
uv sync --group examples
config=/data/fishsim/config
out=/data/results/fishsim
uv run --group examples python examples/fishsim/run.py "$config" "$out" --jobs 4
```

The command generates ten validation fields per PSF window using seed 0.
Add `--include-training` to generate seeds 1–10 for U-FISH training in the
same run. Set `--jobs` to the number of concurrent CPU simulations.

The runner applies `fishsim.patch` to a temporary copy of the
[pinned FISHsim package](https://github.com/Roth-Lab/FISHsim/tree/c0d2096e40cc57acc3223d66cd9f65ff1c49a050).
Both windows use the camera limits and save the emitted bits for each RNA.
`focus.patch` shifts the PSF sampling window for the focused fields while
preserving emitter coordinates.

| Output directory | PSF planes sampled | Plane saved for RLGC |
| --- | ---: | ---: |
| `defocused/` | 494–507 | 500 |
| `focused/` | 628–641 | 634 |

Plane indices start at zero. Each directory contains `psf_yx.npy`, a link to
the local `config/` directory and `scenario1/` through `scenario10/`. Each
scenario contains the 16 readouts in `spot_img.tif` and 10,000 emitters in
`emitters.tsv.gz`. Training fields follow the same layout under `seed-1/`
through `seed-10/`.
