#!/bin/bash
# Night 2: corrected B0 (attention_backend=mlx) at concurrency 1, 2, 4, 8. Resumable.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="$ROOT/.cache/uv-bootstrap/bin:$PATH" UV_CACHE_DIR="$ROOT/.cache/uv" UV_PYTHON_INSTALL_DIR="$ROOT/.cache/python"
export HF_HOME="$ROOT/.cache/huggingface" TMPDIR="$ROOT/.cache/tmp" PYTHONDONTWRITEBYTECODE=1
M="$ROOT/models/gemma-4-26b-a4b-it-4bit"
caffeinate -is -w $$ &
cd "$ROOT/FreeToken-metal"
run() {  # conc reps hours [extra]
  local OUT="$ROOT/results/baseline_b0_mlx/c$1"; mkdir -p "$OUT"
  echo "== c$1 start $(date +%T)" | tee -a "$OUT/sweep.log"
  for attempt in 1 2 3; do
    uv run python "$ROOT/bench/sweep2.py" "$M" --out "$OUT" --attn mlx --concurrency "$1" --reps "$2" --hours "$3" 2>&1 | tee -a "$OUT/sweep.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] && break
    echo "restart after error (attempt $attempt)" | tee -a "$OUT/sweep.log"; sleep 30
  done
  echo "== c$1 end $(date +%T)" | tee -a "$OUT/sweep.log"
}
run 1 30 3.5
run 2 5 1.5
run 4 5 2.0
run 8 3 1.0
echo "ALL DONE $(date +%T)"
