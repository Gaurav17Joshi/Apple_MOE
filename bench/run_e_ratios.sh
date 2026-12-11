#!/bin/bash
# E2: output-dim partition ratios for layer 14 o_proj, 6 smallest workloads, 1 run each, default B0 engine.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="$ROOT/.cache/uv-bootstrap/bin:$PATH" UV_CACHE_DIR="$ROOT/.cache/uv" UV_PYTHON_INSTALL_DIR="$ROOT/.cache/python"
export HF_HOME="$ROOT/.cache/huggingface" TMPDIR="$ROOT/.cache/tmp" PYTHONDONTWRITEBYTECODE=1
cd "$ROOT/FreeToken-metal"
for r in ${RATIOS:-0.1 0.25 0.5 0.75 0.9 1.0}; do
  echo "== E ratio $r start $(date +%T)"
  perl -e 'alarm 900; exec @ARGV' uv run --with coremltools python "$ROOT/bench/opt_bench.py" "$ROOT/models/gemma-4-26b-a4b-it-4bit" \
    "$ROOT/results/opt/e_L14_r${r}${SUFFIX:-}" --opt e_partition --arg "${LAYERS:-14};$r" --engine default 2>&1 | grep -v "Running MIL\|PyTorch\|CommandGraph\|^\s*$"
  rm -rf "$ROOT/.cache/e_models"
done
echo "E ALL DONE $(date +%T)"
