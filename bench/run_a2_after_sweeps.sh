#!/bin/bash
# Waits for the night-2 sweeps to finish, then runs the A2 correctness + benchmark (GPU must be free for timings).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
until grep -q "ALL DONE" "$ROOT/results/night2_sweeps_console.log" 2>/dev/null; do sleep 60; done
export PATH="$ROOT/.cache/uv-bootstrap/bin:$PATH" UV_CACHE_DIR="$ROOT/.cache/uv" UV_PYTHON_INSTALL_DIR="$ROOT/.cache/python"
export HF_HOME="$ROOT/.cache/huggingface" TMPDIR="$ROOT/.cache/tmp" PYTHONDONTWRITEBYTECODE=1
caffeinate -is -w $$ &
cd "$ROOT/FreeToken-metal"
for job in "14:40 skip" "29:29 skip" "14:40 zero"; do
  set -- $job; spec=$1; mode=$2
  echo "== A2 $spec $mode start $(date +%T)"
  uv run --with coremltools python "$ROOT/bench/a2_bench.py" "$ROOT/models/gemma-4-26b-a4b-it-4bit" \
    "$ROOT/results/a2/${mode}_L${spec/:/_E}" --a2 "$spec" --mode "$mode" --reps 5 --new 64 2>&1 | grep -v "Running MIL\|PyTorch"
  echo "== A2 $spec $mode end $(date +%T) exit ${PIPESTATUS[0]}"
done
echo "A2 ALL DONE $(date +%T)"
