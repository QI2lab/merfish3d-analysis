#!/usr/bin/env bash
# Run from the ist3d checkout after prepare_laminar.py.
set -euo pipefail
root=${1:?Supply the sample directory containing index.csv}
: "${LAMINAR_PYTHON:?Set LAMINAR_PYTHON as described in the comparison README}"
export MPLBACKEND=Agg
for script in embed_laminar plot_laminar laminar_spatial plot_laminar_spatial; do
    "$LAMINAR_PYTHON" "examples/comparison/$script.py" "$root"
done
