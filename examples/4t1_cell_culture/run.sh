#!/usr/bin/env bash
# Run the three-pixel culture comparison from the ist3d checkout.
set -euo pipefail
raw=${1:?Supply the extracted 4T1 culture directory}
out=${2:?Supply a fresh results directory}
bulk="$raw/XP2474_4T1_C1E1_new_bulk.csv"
: "${SERVAL_PYTHON:?Install Serval as described in examples/comparison/README.md}"
test -f "$bulk" || { echo "Missing bulk CSV at $bulk" >&2; exit 1; }
test -x "$SERVAL_PYTHON" || { echo "Cannot execute $SERVAL_PYTHON" >&2; exit 1; }

uv run python examples/comparison/convert_4t1.py culture "$raw" "$out"
uv run python examples/comparison/preprocess_4t1.py "$out"
uv run python examples/comparison/decode.py culture "$out" iterative
uv run python examples/comparison/decode.py culture "$out" cosid
"$SERVAL_PYTHON" examples/comparison/run_serval.py culture "$raw" "$out" --published
uv run python examples/comparison/sweep.py culture "$out" "$bulk"
uv run python examples/comparison/figures.py "$out/area3" --penalties examples/4t1_cell_culture/penalties.tsv
