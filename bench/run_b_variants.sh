#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="$ROOT/.cache/uv-bootstrap/bin:$PATH" UV_CACHE_DIR="$ROOT/.cache/uv" UV_PYTHON_INSTALL_DIR="$ROOT/.cache/python"
export HF_HOME="$ROOT/.cache/huggingface" TMPDIR="$ROOT/.cache/tmp" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT/optimizations"
cd "$ROOT/FreeToken-metal"
for v in ${VARIANTS:-"14:16:fine" "14:16:overlap" "14:16:overlap:fine"}; do
  echo "== B $v start $(date +%T)"
  perl -e 'alarm 1500; exec @ARGV' uv run --with coremltools python "$ROOT/bench/opt_bench.py" "$ROOT/models/gemma-4-26b-a4b-it-4bit" \
    "$ROOT/results/opt/b_L${v//:/_}${SUFFIX:-}" --opt b_prefill_experts --arg "$v" --engine resident 2>&1 | grep --line-buffered -v "Running MIL\|PyTorch\|CommandGraph\|^\s*$"
  rm -rf "$ROOT/.cache/b_models"
done
echo "B ALL DONE $(date +%T)"
