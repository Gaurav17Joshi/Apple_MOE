#!/bin/bash
# Build the team package ane_project_<DATE>.zip (~11 MB) in the project root, same layout as the Dec 9 package plus
# day 3 / night 3. Run from anywhere: bench/make_zip.sh [DATE]   (default: today)
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATE=${1:-$(date +%F)}
if [ -e "$ROOT/ane_project_$DATE.zip" ] && [ -z "$FORCE" ]; then echo "ane_project_$DATE.zip exists; pass another DATE or FORCE=1"; exit 1; fi
STAGE="$ROOT/.cache/zipstage"; rm -rf "$STAGE"; P="$STAGE/ane_project"; mkdir -p "$P"/{code,results,reports}
cd "$ROOT"
cp -R reports/team_summary.md reports/report.md reports/make_figures.py reports/make_figures_day3.py reports/figures "$P/reports/"
cp results/night2_log.md results/day3_log.md "$P/results/"
# opt runs: summaries only (runs.jsonl is large)
for d in results/opt/*/; do n=$(basename "$d"); [ -f "$d/summary.json" ] && mkdir -p "$P/results/opt/$n" && cp "$d/summary.json" "$P/results/opt/$n/"; done
cp -R results/ane results/d results/ref results/routing "$P/results/"
cp -R results/baseline_b0_mlx results/phase0 results/fused_check "$P/results/"   # baseline_b0 is INVALID (see its README); left out
cp results/prompts_sweep2.json results/overnight_checks.md results/*.log "$P/results/"
cp results/opt/*.log "$P/results/opt/"; cp results/day3/*.log "$P/results/day3/" 2>/dev/null || true
mkdir -p "$P/results/day3"; find results/day3 -maxdepth 1 -type f \( -name "*.json" -o -name "*.md" -o -name "*.npy" \) -exec cp {} "$P/results/day3/" \;
mkdir -p "$P/code/optimizations" "$P/code/ane/swift" "$P/code/bench" "$P/code/tests"
cp optimizations/*.py "$P/code/optimizations/"; cp ane/*.py "$P/code/ane/"; cp ane/swift/*.swift "$P/code/ane/swift/"
mkdir -p "$P/code/optimizations/ane_handoff"; cp optimizations/ane_handoff/*.mm optimizations/ane_handoff/*.sh "$P/code/optimizations/ane_handoff/"
mkdir -p "$P/code/ane/pingpong" "$P/results/day4"; cp ane/pingpong/*.mm ane/pingpong/*.m "$P/code/ane/pingpong/" 2>/dev/null || true
cp results/day4/*.json results/day4/*.jsonl results/day4/*.log "$P/results/day4/" 2>/dev/null || true
cp bench/*.py bench/*.sh "$P/code/bench/"; cp -R tests/ane "$P/code/tests/" 2>/dev/null || true
cp handoff_to_claude.md "$P/"
cat > "$P/README.md" <<'EOF'
# Gemma 4 26B-A4B + Apple Neural Engine: results package

Start here:
1. `reports/team_summary.md`: short version (bottom line, best results, per optimization, day 3 update).
2. `reports/report.md`: detailed report.
3. `reports/figures/`: figures 1 to 7 (`make_figures.py`) and 8 to 12 (`make_figures_day3.py`), all from raw files.
   Night 3 (Dec 10) results: report section 10 and Fig. 11 (`d_night3_e2e.png`).
   Day 4 (Dec 10, team request: ANEForge + GPU-ANE event sync): report section 11 and Fig. 12 (`d4_aneforge_pingpong.png`).
4. `results/night2_log.md` (nights 1 to 2) and `results/day3_log.md` (day 3 and night 3): every number and its file.

Contents:
- `results/opt/<run>/summary.json`: in-engine experiments (B0 vs optimization, 6 workloads; night 3 runs are n3_*).
- `results/day4/`: ANEForge vs Core ML (`aneforge_bench.json`, `aneforge_conc_rep2.json`), ping-pong
  (`pingpong.jsonl`), one-layer FreeToken test (`ftsplit_layer_*.json`), engine console log; in-engine runs are
  `results/opt/n4_*`. Code: `code/ane/aneforge_bench.py`, `code/ane/pingpong/pingpong.mm`, `code/optimizations/b_ftsplit.py`
  (AFFlex, AFEvent), `code/optimizations/ane_handoff/` (MLX C++ extension: event sync inside FreeToken),
  `code/ane/mlx_handoff_check.py` (its standalone check).
- `results/day3/`: day 3 microbenchmarks, the ANE drafter, FTSplit, speculative-decoding runs (n3_d_*), and
  `night3_summary.md` (tables made by `code/bench/summarize_night3.py`).
- `code/optimizations/`: A (a2_ane_expert.py), B (b_prefill_experts.py, b_fused.py, b_ftsplit.py), E (e_partition.py),
  D drafter on the ANE (ane_drafter.py), native ANE wrapper (ane_native.py), controls.
- `code/ane/`: ANE microbenchmarks and `swift/anebridge.swift` (native Core ML bridge, multi-input call).
- `code/bench/`: harnesses (opt_bench.py, run_opt.sh, night3_queue.sh), D (d_*.py incl. d_ft_verify.py: speculative
  decoding inside FreeToken), summaries.
- `results/baseline_b0_mlx/`: the FreeToken baseline (B0) on the 6 workloads; `results/prompts_sweep2.json`: the prompts.
- `results/**/*console*.log`: raw console output of every queue (night 3: `results/opt/night3_console.log`).
Not included: model weights, FreeToken-metal checkout, powermetrics raw traces (51 MB and 1 GB), Core ML caches,
`results/baseline_b0` (an early baseline marked INVALID), `results/routing_INVALID_metal_attn`.
EOF
cd "$STAGE" && zip -qr "$ROOT/ane_project_$DATE.zip" ane_project
rm -rf "$STAGE"
ls -la "$ROOT/ane_project_$DATE.zip"
