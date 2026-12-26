#!/usr/bin/env bash
# Run the three-pixel tissue comparison from the ist3d checkout.
set -euo pipefail
raw=${1:?Supply the extracted 4T1 tissue directory}
out=${2:?Supply a fresh results directory}
bulk=${3:?Supply the XP2474 bulk CSV}
: "${SERVAL_PYTHON:?Install Serval as described in examples/comparison/README.md}"
test -f "$bulk" || { echo "Missing bulk CSV at $bulk" >&2; exit 1; }
test -x "$SERVAL_PYTHON" || { echo "Cannot execute $SERVAL_PYTHON" >&2; exit 1; }

uv run python examples/comparison/convert_4t1.py tissue "$raw" "$out"
uv run python examples/comparison/preprocess_4t1.py "$out"
uv run python examples/comparison/decode.py tissue "$out" iterative
uv run python examples/comparison/decode.py tissue "$out" cosid
"$SERVAL_PYTHON" examples/comparison/run_serval.py tissue "$raw" "$out" --published
uv run python examples/comparison/sweep.py tissue "$out" "$bulk"
uv run python examples/comparison/figures.py "$out/area3" --penalties examples/4t1_tissue/penalties.tsv
