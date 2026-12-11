# Apple_MOE: the Apple Neural Engine for Mixture-of-Experts inference

CSE 291A project (Phase 2). Can the Apple Neural Engine (ANE) speed up **Gemma 4 26B-A4B** inference in
[FreeToken-metal](https://github.com/FlashML-org/FreeToken-metal) (commit `46185bb`, unmodified) on a fanless
**M5 MacBook Air (24 GB)**?

**Report:** [`reports/team_report/ANE_Research_Report_6pages.pdf`](reports/team_report/ANE_Research_Report_6pages.pdf)
(detailed notes: [`reports/report.md`](reports/report.md), short version: [`reports/team_summary.md`](reports/team_summary.md)).

## Findings in brief
- **Isolated experts:** GPU + ANE together give up to **+76%** more expert throughput than the GPU alone (16 layer-14
  experts, 128 to 256 tokens per expert, ANE driven through ANEForge; Core ML +50 to 53%). A sustained run of fixed work
  finishes **1.53x** faster with **30.5%** less GPU+ANE energy.
- **GPU -> ANE -> GPU without CPU waits:** Metal shared events drive the ANE's runtime directly; round trips are
  **9 to 24%** faster (2,520 of 2,520 rounds correct). Built standalone and inside FreeToken (MLX C++ extension).
- **Inside FreeToken:** every integration (Core ML, ANEForge, event sync) leaves TTFT **3 to 7% worse** and decode within
  noise. The ANE's share of the work (one layer's top 6 experts, at most ~0.6% of prefill) is too small to pay for
  keep-alive and GPU contention; more layers need fp16 weight copies that swap on 24 GB.
- **Speculative decoding (extra, see `reports/report.md` sec. 10):** a Gemma 3 270M drafter built to run fully on the
  ANE (one Core ML call per step, 2.7 to 2.9 ms) beats the same drafter on the GPU in the same loop (0.93 to 1.17x vs
  0.87 to 1.06x decode).

## Layout
| Path | What |
|---|---|
| `optimizations/` | Runtime wrappers around FreeToken (no FreeToken file is modified). A: `a2_ane_expert.py`; B: `b_prefill_experts.py`, `b_fused.py`, `b_ftsplit.py` (split of FreeToken's own MoE kernels; Core ML, ANEForge (`AFFlex`) and event-sync (`AFEvent`) tails); E: `e_partition.py`; D: `ane_drafter.py`; native Core ML bridge `ane_native.py`; controls `null_opt.py`, `sync_control.py`, `prof_no_experts.py` |
| `optimizations/ane_handoff/` | MLX C++ extension: a custom MLX op that hands an array to the ANE and back on MLX's own command buffer (Metal shared events + Apple's e5rt runtime). `build.sh` builds it |
| `ane/` | Microbenchmarks: crossover, fused experts, GPU+ANE concurrency (`hw_concurrency.py`, `sustained_split.py`), idle/wake (`idle_cpu_vs_ane.py`), ANEForge vs Core ML (`aneforge_bench.py`), the ANE drafter (`draft_ane_gemma3.py`), `mlx_handoff_check.py` |
| `ane/swift/anebridge.swift` | Native Core ML bridge (zero copy, GIL released) |
| `ane/pingpong/pingpong.mm` | Standalone GPU <-> ANE ping-pong on Metal shared events |
| `bench/` | Harnesses: `opt_bench.py` + `run_opt.sh` (6 workloads, paired baseline vs optimization in one process), sweeps, speculative decoding (`d_*.py`, `d_ft_verify.py` runs it inside FreeToken), queue scripts, summaries |
| `reports/` | Report sources, figures (`figures/`, regenerated from raw results by `make_figures.py` and `make_figures_day3.py`) |
| `results/` | Raw results: `opt/<run>/summary.json` (in-engine runs), `ane/`, `d/`, `day3/`, `day4/`, routing statistics, logs (`night2_log.md`, `day3_log.md` list every number with its file) |
| `tests/` | Correctness tests for the expert splits |

## Setup
Apple Silicon Mac, macOS with Xcode command line tools. Everything runs from a FreeToken-metal checkout next to this
code; local paths in logs are written as `<repo>`.
```bash
git clone https://github.com/FlashML-org/FreeToken-metal.git && git -C FreeToken-metal checkout 46185bb
# models (Hugging Face): mlx-community/gemma-4-26b-a4b-it-4bit -> models/gemma-4-26b-a4b-it-4bit
#                        Gemma 3 270M instruct (bf16)        -> models/gemma-3-270m-it-bf16 (drafter, D only)
source bench/day3_env.sh          # uv, caches and PYTHONPATH inside the repo; MODEL points at the 26B model
cd FreeToken-metal && uv sync
```
FreeToken's default Metal attention gave wrong results on this machine; all runs use `attention_backend="mlx"`.

## Running
From `FreeToken-metal/` after `source ../bench/day3_env.sh`:
```bash
bench/run_opt.sh NAME null_opt x resident                              # baseline vs baseline (noise)
COOL=300 bench/run_opt.sh NAME b_ftsplit "14:6:8:keepalive" resident   # B, Core ML tail
UV_EXTRA="--with aneforge" bench/run_opt.sh NAME b_ftsplit "14:6:8:keepalive:aneforge" resident
UV_EXTRA="--with aneforge" bench/run_opt.sh NAME b_ftsplit "14:6:8:keepalive:event" resident   # needs the extension
uv run --with coremltools python ../ane/hw_concurrency.py $MODEL OUT_DIR
uv run --with coremltools --with aneforge python ../ane/aneforge_bench.py $MODEL OUT.json
```
ANEForge (`pip install aneforge`) needs `ANEFORGE_CACHE` and `ANEFORGE_CACHE_DIR` set (the scripts check they are inside
the repo). The MLX extension: `optimizations/ane_handoff/build.sh NANOBIND_DIR PYTHON_INCLUDE MLX_PACKAGE_DIR` with
nanobind 3.0.0 (its internals ABI matches MLX 0.32.3). The ping-pong:
`xcrun clang++ -O2 -std=c++17 -fobjc-arc -framework Foundation -framework Metal -framework IOSurface ane/pingpong/pingpong.mm`.

## Notes
- FreeToken-metal and MLX are not modified; all changes are runtime wrappers or extensions.
- ANEForge and the ping-pong / event-sync code use undocumented Apple interfaces (Espresso e5rt); they may break with
  other macOS versions. The e5rt setup in `pingpong.mm` and `ane_handoff.mm` follows ANEForge's MIT-licensed dispatch
  code (https://arxiv.org/abs/2606.17090).
- Results are from one machine; most configurations were run once (team decision), with paired, cooled baselines.
