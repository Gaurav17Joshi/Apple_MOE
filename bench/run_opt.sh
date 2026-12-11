#!/bin/bash
# Run one optimization config on the 6 workloads. Usage: bench/run_opt.sh OUT_NAME MODULE ARG ENGINE [ALARM_S]
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="$ROOT/.cache/uv-bootstrap/bin:$PATH" UV_CACHE_DIR="$ROOT/.cache/uv" UV_PYTHON_INSTALL_DIR="$ROOT/.cache/python"
export HF_HOME="$ROOT/.cache/huggingface" TMPDIR="$ROOT/.cache/tmp" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT/optimizations"
cd "$ROOT/FreeToken-metal"
[ -n "$COOL" ] && sleep "$COOL"  # COOL=seconds idle before the run (thermal recovery on the fanless M5)
echo "== $1 ($2 $3 $4) start $(date +%T)"
perl -e "alarm ${5:-1800}; exec @ARGV" uv run --with coremltools ${UV_EXTRA} python "$ROOT/bench/opt_bench.py" "$ROOT/models/gemma-4-26b-a4b-it-4bit" \
  "$ROOT/results/opt/$1" --opt "$2" --arg "$3" --engine "$4" 2>&1 | grep --line-buffered -v "Running MIL\|PyTorch\|CommandGraph\|^\s*$"
echo "== $1 done $(date +%T)"
