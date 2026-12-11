#!/bin/bash
# C (concurrent prefill on ANE + decode on GPU) with a given optimization. Usage: bench/run_c.sh OUT_NAME MODULE ARG
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="$ROOT/.cache/uv-bootstrap/bin:$PATH" UV_CACHE_DIR="$ROOT/.cache/uv" UV_PYTHON_INSTALL_DIR="$ROOT/.cache/python"
export HF_HOME="$ROOT/.cache/huggingface" TMPDIR="$ROOT/.cache/tmp" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT/optimizations"
cd "$ROOT/FreeToken-metal"
echo "== C $1 ($2 $3) start $(date +%T)"
perl -e 'alarm 1800; exec @ARGV' uv run --with coremltools python "$ROOT/bench/c_interference.py" "$ROOT/models/gemma-4-26b-a4b-it-4bit" \
  "$ROOT/results/opt/$1" --opt "$2" --arg "$3" 2>&1 | grep --line-buffered -v "Running MIL\|PyTorch\|CommandGraph\|^\s*$"
rm -rf "$ROOT/.cache/bfused_models" "$ROOT/.cache/b_models"
echo "== C $1 done $(date +%T)"
