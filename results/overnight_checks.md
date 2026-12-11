# Overnight run checks (B0 baseline, started 02:09 on 2026-12-08, HOURS=6)

## Decisions made while the user slept
- 02:2x: Engine auto-selected MoE OFFLOAD (experts served from an in-memory slot cache backed by SSD).
  Cause, from engine/engine.py resolve_moe_strategy + cache_budget.py: the sweep reserves 8720 tokens of KV;
  all weights (~14 GiB) + activations + that KV do not fit the budget (Metal working set 19.07 GB less headroom).
  This is FreeToken's own default for this 24 GB machine, not a crash. Spec 6.3 says keep the offload policy
  identical across experiments and measure storage activity, so the sweep was left running.
  Consequence: B0 numbers are "FreeToken default (auto -> offload) on 24 GB M5", not "all experts resident".
  Added a per-minute disk I/O + swap logger: results/baseline_b0/disk_io.log (iostat 1 s sample, light).
- Swap at preflight: ~1.0-1.1 GB used of 2 GB.

## Phase0 smoke (repo's own benchmarks, random tokens, best of 3)
- prefill: 128 -> 192.8 tok/s, 512 -> 628.1, 2048 -> 636.9 tok/s
- decode depth 512: 46.7 tok/s (21.4 ms/step)
- sweep preflight: in128/out128 decode 48.0 tok/s; in8192/out512 prefill 547.7, decode 44.0 tok/s

## Periodic checks
- 02:17 first disk sample: ~883 MB/s reads from disk0 during a run, so the SSD is actively serving experts (not just a few cold misses).
- 02:23 OK. Warm-up rep -1 in progress (48 warm-up runs ok, 0 failed; measured reps not started). Reps take ~4-5 min, so 30 reps fit in the 6 h budget. Swap 1.41 GB (up from 1.04), memory free 10%, AC power, no thermal warning. Disk reads now near 0 between runs. No action.
- 02:53 OK. Measured reps 0-4 done (100 measured runs, 154 total ok, 0 failed, 0 restarts), ~5 min/rep. Swap 1.28 GB (steady/down), memory free 9%, AC power, no thermal or performance warning. Disk reads bursty (1.7 GB/s sample during a run): SSD offload active. No action.
- 03:23 OK. Reps 0-10 done (212 measured, 266 total ok, 0 failed, 0 restarts), rep time steady 4.8 min. Swap 1.71 GB (pool grew to 3 GB), memory free 12%. Swap rising but rep times not slowing, so no action; watching. AC power, no thermal/perf warning.
- 03:53 OK. Reps 0-17 done (325 measured, 379 total ok, 0 failed, 0 restarts), 4.7-4.8 min/rep. Swap back down to 1.18 GB, memory free 13%, AC power, no thermal/perf warning. No action. ETA ~05:00.
- 04:23 OK. Reps 0-23 done (440 measured, 494 total ok, 0 failed, 0 restarts), 4.6 min/rep. Swap 1.17 GB, memory free 12%, AC power, no thermal/perf warning. No action. ETA ~04:55.

## Finished 04:48 (wrapper exit 0)
- 30 measured reps x 18 workloads = 540 measured runs + 54 warm-ups, 0 failed, 0 restarts. Concurrency 1 only.
- Greedy output identical across all 30 reps for every workload (summary.md "same tokens" = True).
- Medians (results/baseline_b0/summary.md): TTFT 732 ms @128 in -> 22.1 s @8192 in; prefill peaks ~418 tok/s @2048;
  decode 37.0 tok/s @128 in -> ~30 tok/s @8192 in. Peak MLX memory 14.8-15.5 GB. MoE offload active throughout.
- Observation to investigate (not explained yet): the preflight and first warm-up ran faster than steady state
  (8192/512: decode 44.0 and 40.9 tok/s, prefill 548 and 471 tok/s) than every later run (decode ~29-32, prefill ~345-384).
  Measured decode also drifts up ~9% from early to late reps (8192/512: ~29.6 -> ~32.3; 128/128: ~36.3 -> ~38.5).
  Hypothesis only: the offload expert cache churns when workloads are interleaved, and its LRFU state adapts slowly.
  Check with the engine's cache hit stats before relying on it. This matters for B0 vs B1 comparisons (interleave both).
- Disk I/O logger: results/baseline_b0/disk_io.log. Its loop never exited on its own (its pgrep matched itself);
  stopped manually at 04:49. Health checks cron deleted.
