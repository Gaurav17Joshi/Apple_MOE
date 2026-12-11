# Day 3 log (2026-12-09, daytime; user is using the machine, so GPU timings are noisier than night runs)

Rules followed: no full-model load before 22:00; one layer's weights or synthetic tensors only; temp Core ML models
in `.cache/` deleted after each script. All numbers below ran; file paths given per entry. Times are PST.

## 0. Start (12:54)
Read day3_brief.md, handoff_to_claude.md, reports/team_summary.md, night2_log sections 13 to 24, report sections
4, 5B, 7, and the code (ane_native.py, anebridge.swift, b_fused.py, b_prefill_experts.py, a2_ane_expert.py,
hw_concurrency.py, fused_bench.py, q4_bench.py, run_opt.sh, opt_bench.py, FreeToken layers/moe.py,
layers/quantization/moe.py, models/gemma4/model.py). Machine at start: 84% memory free, swap 1.24 GB used of 2 GB
(left over from the night). Environment helper: `source bench/day3_env.sh`.

## 1. Stopped by the user (about 13:10)
No experiment ran today; there are no new numbers. State when stopped:
- Added `build_fused_conv`, `rows_to_cf`, `cf_to_rows` to `optimizations/ane_native.py` (item 1: channels-first,
  1x1 conv form of the fused expert model). NOT yet run or tested: it has never been converted, planned or timed.
- Added `bench/day3_env.sh` (environment helper) and empty folders `results/day3/`, `patches/`.
- Not started: the conv microbenchmark, items 2 to 7, night scripts, `bench/night3_queue.sh`, handoff "Day 3" section.
- FreeToken-metal untouched (still 46185bb, clean). No temp Core ML models created. Nothing left running.

## 2. Taken over by the Opus session in the Claude app (13:30). Item 1: ANE-friendly conv layout (13:35 to 13:55)
Script ane/conv_layout_bench.py (uses ane_native.build_fused_conv written by the previous session); layer 14 top-16
prefill experts, native calls (NativeModel), medians of 40 calls; all variants planned fully on the ANE; error vs exact
float64 identical for all (rel RMS 0.00107 to 0.00108). Daytime run (user's apps open).
results/day3/conv_layout.json (1 rep, n = 32/64/128/256), call ms:
  matmul 3.10 / 3.35 / 3.92 / 7.38; cf_group 2.96 / 3.22 / 3.68 / 7.58; cf_slice 2.95 / 3.18 / 3.65 / 5.58;
  cf_merge 2.95 / 3.11 / 3.63 / 7.45; rows_group 3.09 / 3.35 / 3.99 / 8.19; batch_group 94 / 188 / 378 (unusable).
  Host conversion rows <-> channels-first (numpy) for cf variants: 1.1 / 2.5 to 2.7 / 5.4 to 5.8 / 15 ms.
results/day3/conv_layout_256_512.json (2 interleaved reps): n=256: matmul 7.54, 7.88; cf_slice 5.64, 5.53 (-27%);
  rows_slice 6.36, 6.51 (-15%, no host conversion); cf_group 7.33, 7.40. n=512: matmul 14.09, 13.93; cf_group 11.81,
  12.60; cf_slice 12.54, 12.31 (-12%); rows_slice 14.06, 14.15.
Reading: below 128 rows the layout barely matters (3% to 7%), consistent with weight-bandwidth bound. At 256 rows
per-expert 1x1 convs on channel slices are 27% faster (15% when the transpose is done inside the model). The
channels-first input must be produced on the GPU (item 4) to keep the full gain; numpy conversion costs more.

## 3. Item 2: compressed weights on the ANE (14:00 to 14:45)
All on layer 14 top-16 experts, native calls, rel RMS vs exact float64 expert outputs. Daytime run.
- coremltools post-training compression (ane/compressed_weights_bench.py, results/day3/compressed_weights.json),
  call ms at 64 / 128 / 256 rows (error):
  matmul form: fp16 3.54 / 3.95 / 7.45 (0.11%); pal4_tensor, pal4_group, int8_channel, int4_block all within
  +/-5% of fp16 speed (errors 18%, 17%, 2.2%, 31%). The matmul form gets NO speedup from compressed weights.
  conv form (rows_slice): fp16 3.37 / 3.99 / 6.35 (0.11%); pal4_tensor 1.41 / 2.34 / 4.66 (17.5%);
  pal4_group(16 rows) 1.58 / 2.64 / 5.30 (16.3%); int8_channel 2.06 / 2.69 / 5.16 (1.46%);
  int4_block 5.93 / 10.63 / 19.43 (21%, NOT all on the ANE).
  => In the conv form the ANE reads palettized / int8 weights directly (up to 2.4x faster than fp16), but the
  accurate formats are not the fast ones.
- Exact 4-bit via block lookup tables (ane_native.mlx_q4_lut / build_fused_conv_lut; one 16-entry table per output
  row and 64-input group = the checkpoint's own format; ane/lut_exact_bench.py, results/day3/lut_exact.json):
  reconstructed weights equal dense fp16 dequantization exactly (0 mismatching elements in gate/up/down). But Core
  ML plans the convs on the CPU (tables varying along the input axis are not ANE-supported): 16x256 rows 17.1 ms vs
  6.39 fp16 conv; error 1.1% (CPU fp16 path). Not usable.
- Own per-output-row tables (ane_native.rowlut / build_fused_conv_rowlut; 8/6/4 bits, 1-D k-means;
  ane/rowlut_bench.py, results/day3/rowlut.json): on the ANE but slower than fp16 (64 rows: 4.26 / 4.17 / 4.17 vs
  3.40 ms; 256 rows: 20.7 vs 6.41 ms) and inaccurate (3.8% / 9.5% / 22.6%).
Reading: the ANE has a fast path for compressed weights only with coarse tables (per tensor or large channel
groups) or int8 per channel, in the conv form. No accurate (< ~1%) compressed format was faster than fp16 except
int8 per channel at 1.5% error (-39% at 64 rows, -19% at 256). The weight-bandwidth limit stays for exact weights.
- int8 variants, conv form (results/day3/compressed_int8.json), 64 / 256 rows: int8_channel 2.14 / 5.47 ms (1.46%);
  int8_channel_asym 2.06 / 5.23 (1.37%); int8_block64 5.91 / 20.0 (1.52%, off the ANE); int8_block256 4.94 / 14.8
  (1.44%, off the ANE). Finer blocks leave the ANE and do not reduce error: the ~1.4% looks like the ANE's int8
  execution path, not the weight grouping. Item 2 closed.

## 4. Item 3: B through FreeToken's own MoE path (FTSplit) (about 14:00 to 14:30)
- optimizations/b_ftsplit.py: FTSplit re-ranks expert ids so ANE experts sort last, runs FreeToken's moe_align
  once, one host sync (offsets + sorted token indices), GPU computes the head (FreeToken sorted gather, unchanged
  kernels) while a thread runs the ANE tail (fused fp16 model), then moe_combine. No rebuilt GPU path.
- One real layer (layer 14, bench/ftsplit_layer_test.py, results/day3/ftsplit_layer.json): ANE output error
  0.27 to 0.45% relative RMS. But the GPU head is about as slow as FreeToken's full forward at 128 / 256 tokens
  (example: top 16 experts moved, T=128, 50% of rows moved: head 4.48 ms vs full 4.54 ms). Split total 4.9 to
  7.8 ms vs 4.2 to 6.2 ms full: slower.
- Why: at small chunks the GPU expert time is weight-read bound, so it scales with experts touched, not rows.
  Moving the hottest experts (most rows, few weights) saves almost nothing.
- Scaling test (bench/ftsplit_scaling.py; FreeToken full forward vs GPU head with the top N experts removed;
  3 interleaved repeats x 31 reps, medians; results/day3/ftsplit_scaling_rep3.json), ms:
    T     full   N=4    N=16   N=32   N=64
    128   4.29   3.95   8.50*  4.98   1.28
    256   5.96   5.31   4.04   8.18*  2.37
    512   9.25   7.80   5.45   3.77   4.03
    2048  24.27  19.03  14.23  8.31   3.16
  Removed row fraction about 0.19 / 0.52 / 0.75 / 0.94 for N = 4 / 16 / 32 / 64.
  (*) reproducible in all 3 repeats, so not noise: some row/expert-count combinations hit a slower FreeToken
  kernel path (likely a dispatch threshold). Not chased further.
- Reading: offloading saves real GPU time only at larger chunks. At T=2048, removing the top 16 experts saves
  10 ms (24.3 -> 14.2), but the ANE must then do those 16 experts x ~1000 rows, which at ~6-7 ms per 16x256 is
  ~25 ms: still a loss. At T=512 / N=16 the saving is 3.8 ms vs ~2 x 6.5 ms ANE work. Break-even needs the ANE
  tail to be cheaper than the GPU saving, which none of the measured points reach with fp16 weights. int8
  conv weights (-19% at 256 rows) do not close the gap. Conclusion: B at the layer level stays a loss for
  this model on this chip unless the GPU is otherwise saturated (the sustained-run case from night 2).
- CORRECTION to the last paragraph above: the ANE tail runs in parallel with the GPU head, so the right
  comparison is max(head, tail) + overhead, not head + tail. Measured directly below.
- Larger chunks, one slot per expert (TOPNS=8,16,32, T=512..2048; results/day3/ftsplit_layer_bigT.json):
  split always slower (top 8: T=512 13.2 vs 9.2 ms; T=2048 46.4 vs 24.7). The ANE tail was the long pole
  (top 8 T=2048: 40 ms tail vs 18.8 ms GPU head). ANE error 0.36 to 0.54%.
- Tail profile, no GPU work (bench/ftsplit_tail_profile.py, results/day3/ftsplit_tail_profile.json): host
  packing is small (0.7 / 1.4 / 3.1 ms at T=512/1024/2048). The cost is padding: every expert is padded to the
  hottest one (12288 computed rows for 5900 real at T=2048). Even full 8x256 calls only reach ~400 rows/ms on
  the ANE vs ~670 rows/ms for FreeToken's 4-bit GPU path on this M5.
- Fix: balanced slots (b_ftsplit.slot_plan; hot experts get several slots with duplicated weights in the fused
  model, their rows split evenly). Top 8 in 16 slots (results/day3/ftsplit_layer_slots16.json): T=512 split
  10.4 vs FT 9.8 (was 13.2); T=2048 36.0 vs 25.8 (was 46.4). Better, still slower.
- Contention (OVERLAP=0, results/day3/ftsplit_layer_slots16_seq.json): uncontended ANE tail 5.85 ms (T=512) and
  21.6 ms (T=2048) vs 8.3 / 30.7 overlapped (+40%); GPU head 7.2 vs 8.6 overlapped (+20%). So on paper
  max(GPU alone, ANE alone) at T=512 is 7.2 vs 9.2 ms, but running both at once eats the gain.
- Sweep at realistic chunk sizes (results/day3/ftsplit_sweep_n*_s*.json), ms, FreeToken vs split (GPU head / ANE tail):
    experts:slots  T=256                        T=512
    2:4   (11%)    5.94 vs 6.61 (5.84 / 1.79)   9.03 vs 9.74 (8.50 / 3.11)
    4:8   (19%)    5.98 vs 6.84 (5.98 / 3.49)   9.10 vs 9.76 (8.45 / 6.33)
    6:8   (26%)    5.97 vs 6.58 (5.70 / 3.63)   9.15 vs 9.50 (8.08 / 6.88)
    8:12  (32%)    5.99 vs 6.73 (5.80 / 5.34)   9.16 vs 12.17 (8.20 / 10.39)
    12:16 (43%)    6.15 vs 9.33 (5.93 / 7.92)   9.37 vs 16.09 (7.57 / 13.96)
  (% = share of rows sent to the ANE at T=512.) Every point is slower. Best: 6:8 at T=512, +3.8%.
- Conclusion for item 3: even with FreeToken's own kernels and no rebuilt GPU path, moving 11 to 43% of rows to
  the ANE removes only 0.5 to 1.8 ms of GPU time (the GPU expert cost is mostly per expert weight read, and the
  overlapped GPU runs slower), while sync + combine + contention add ~0.6 ms or more. Layer-level B does not beat
  FreeToken at the team's chunk sizes. Not wiring FTSplit into opt_bench for a night run: the layer test already
  bounds it below parity, and an end-to-end run would only add the full-model overheads.

## 5. Wiring, night queue, what-if model (14:35 to 14:45)
- b_ftsplit.setup(): opt_bench module, arg "LAYERS:topn:slots[:keepalive]" (e.g. 14:6:8:keepalive), reuses
  b_fused.KeepAlive / ArmHook. Import-checked only (no full model during the day).
- bench/night3_queue.sh (NOT started; start after 22:00 with
  nohup bench/night3_queue.sh > results/opt/night3_console.log 2>&1 &): A/A null c256, FTSplit L14 6:8 keepalive
  c256, null + FTSplit at CHUNK 512 (SWA 4, MEMRATIO 0.99), FTSplit L14 2:4, FTSplit 3 layers (14,17,20) 4:8,
  A/A null again. COOL=240 each, ~1.5 h, runs caffeinate itself, deletes temp Core ML models after each run.
- What-if (bench/ftsplit_whatif.py, results/day3/ftsplit_whatif.json): split = max(GPU head, ANE tail) +
  overhead; the overhead beyond the max is 1.28 ms median (0.77 to 2.13: sync, combine, thread). At 9 of 10
  sweep points the overlapped GPU head + overhead ALREADY exceeds FreeToken's full layer time, so no ANE speedup
  could help; the one exception (12 experts, T=512) needs a 1.73x faster ANE just for parity. The limit is the
  GPU side: removing experts makes it only slightly cheaper (weight-read bound), the overlap slows it 10 to 20%,
  and the split adds ~1.3 ms. For B to win at this granularity, FreeToken's GPU expert cost would have to scale
  with rows (larger chunks), and the split overhead would have to fall well below 1 ms.

## 6. ANE tail formats inside FTSplit, and the overhead floor (14:38 to 14:45)
- TAILKIND in bench/ftsplit_layer_test.py; top 6 experts in 8 slots (results/day3/ftsplit_tail_{matmul,conv,conv_int8}.json), ms:
    tail       T=256: FT / split (GPU head, ANE tail)   T=512: FT / split (GPU head, ANE tail)   layer error
    matmul     6.34 / 6.98 (5.92, 4.30)                9.41 / 9.81 (8.08, 7.22)                 0.32%
    conv fp16  6.05 / 6.92 (5.98, 3.33)                9.63 / 9.86 (8.15, 6.61)                 0.32%
    conv int8  5.94 / 6.40 (5.51, 2.73)                9.08 / 9.29 (7.83, 6.08)                 0.75%
  int8 conv halves the ANE's weight traffic: the ANE tail is 37% / 16% faster and the overlapped GPU head is less
  slowed. Best B so far at the layer level: +2.3% (T=512), still slower than FreeToken.
- Overhead floor (tail="zeros": the same split with NO ANE work, tail rows zero; 4 runs, results/day3/ftsplit_overhead*.json):
  zeros vs FreeToken, T=256: 5.96/6.06, 6.27/6.20, 5.91/6.11, 5.74/5.95; T=512: 10.30/9.22, 9.18/9.70,
  10.28/9.60, 8.69/9.19. So even a free, infinitely fast ANE gives about -3% to +7% (median about -2%): the
  layer-level ceiling of this B design is a few percent, and the measured int8 split sits +2 to +8% above FT
  (split_ane in the same runs: 10.38/9.70, 10.11/9.60, 9.36/9.19 at T=512; 6.62/6.20, 6.68/6.11, 6.25/5.95 at T=256).
- b_ftsplit.setup gains ":int8"; night queue gets two int8 runs (L14 6:8 keepalive int8 at chunk 256 and 512).
  Expected outcome: parity to a few % slower end-to-end. Queue now 9 runs, ~1.9 h, still NOT started.

## 7. D: a truncated-vocabulary drafter head fits the ANE (14:50 to 15:20)
- ane/draft_head_trunc.py (results/day3/draft_head_trunc.json): drafter LM head restricted to the top V tokens,
  8 padded rows. Linear form is planned on the CPU; 1x1 conv form runs on the ANE. Conv, ms (fp16 / int8 per channel):
  V=4096 0.21 / 0.18; 8192 0.31 / 0.22; 16384 0.50 / 0.34; 32768 0.83 / 0.52; 65536 3.98 / 0.89.
  (Full 262144 head: 4.3 ms on the CPU, night2_log.)
- bench/d_trunc_acceptance.py (results/day3/d_trunc_acceptance.json): drafter argmax restricted to the top V tokens by
  frequency in a local corpus that excludes the targets (Python stdlib sources + project .md, 9.6M tokens, 34k distinct).
  Tokens per verify at k=1 / k=8, full vs top 32768:
    short_explain 1.50 / 2.05 vs 1.50 / 2.03; short_code 1.71 / 3.28 vs 1.71 / 3.28;
    doc_summarize 1.50 / 2.15 vs 1.48 / 2.08; doc_questions 1.57 / 2.51 vs 1.57 / 2.42.
  top 8192 loses more (doc_questions k=8 2.00); adding the request's own prompt tokens recovers part of it.
- bench/d_model_ane.py (results/day3/d_model_ane.json): predicted decode speedup, best k (k=1 everywhere), with an
  ANE drafter = body lower bound 2.91 ms (no attention) + top-32k int8 head 0.52 ms = 3.43 ms/token:
    short_explain 0.95x (GPU drafter) -> 1.00x (ANE drafter) vs 1.10x free; short_code 1.08 -> 1.13 vs 1.26;
    doc_summarize 0.94 -> 0.98 vs 1.10; doc_questions 0.99 -> 1.04 vs 1.16.
  Run serially. The ANE drafter could also draft the next token while the GPU verifies (hidden when the draft is
  accepted), which would move these toward the "free" column. The body figure is a lower bound: next step is a
  real Gemma 3 270M decode step (attention + KV cache) on the ANE.

## 8. D: a real Gemma 3 270M drafter running fully on the ANE (15:20 to 16:30)
- ane/swift/anebridge.swift: new ane_predict_multi (several named fp16 inputs/outputs, zero-copy inputs, outputs into
  caller buffers, stride-aware fallback copy); Python ane_native.MultiModel. dylib now rebuilds when the .swift is newer.
- ane/draft_ane_gemma3.py: one Core ML call per drafted token = full Gemma 3 270M decode step: 18 layers with
  q/k norms, RoPE (local 1e4 / global 1e6), sliding (512) and full attention over a host-owned KV cache (18 x C x 256,
  passed zero-copy; the host writes the step's new k/v rows), MLP, final norm, LM head over the top 32k tokens
  (1x1 conv). All 1638 ops planned on the ANE.
- Two fp16 problems found and fixed. (1) Gemma's residual stream reaches ~1e5 (> fp16 max 65504) from layer 7: the
  stream is carried divided by 8 (embedding and post-norm weights scaled; RMSNorm is scale-invariant).
  (2) RMSNorm squares of small values fall into fp16 subnormals (the ANE flushes them): first attempt gave 55 to 70%
  argmax agreement with mlx_lm; max-normalizing before squaring fixed it (96 to 97%). Same graph on the CPU has the
  same error level, so the remaining logit error (~20% rel. RMS) is fp16 arithmetic, not the ANE.
- Results (teacher-forced over chat targets; results/day3/draft_ane_gemma3_*.json), on the target part:
    variant            argmax = bf16 drafter   draft == true next token (bf16 drafter, same subset)   ms/token
    fp16, C=1024, N=8  0.969 / 0.949           0.738 (0.719) / 0.578 (0.590)                          4.58
    int8, C=1024, N=8  0.957 / 0.946           0.734 (0.719) / 0.570 (0.590)                          2.88
    fp16, C=512        (short_code only)       same                                                    4.12
    fp16, N=1          same; one transpose on the CPU                                                  4.49
    fp16, N=16         same                                                                            4.69
  (short_code / doc_questions.) The int8 ANE drafter predicts as well as the bf16 GPU drafter and costs 2.88 ms per
  token vs 5.2 to 5.5 ms for the GPU drafter (and below the old 3.43 ms "lower bound"). 16 rows cost the same as 8,
  so multi-candidate (tree) drafts would be nearly free.
- Predicted decode speedup, k=1 (bench/d_model_ane.py with ANE_MS=2.88, results/day3/d_model_ane_measured_int8.json,
  d_model_ane_pipelined.json): GPU drafter 0.94 to 1.08x; ANE drafter serial 1.00 to 1.15x; ANE drafter pipelined
  (drafts the next token while the GPU verifies; visible only after a rejection) 1.04 to 1.23x; free drafter
  1.10 to 1.26x. Caveats: verify cost is the mlx_lm stand-in (FreeToken has no multi-token verify), and GPU/ANE
  contention during the overlap is not yet measured (night script below).
- CORRECTION to the "pipelined" column above: with k=1 the next draft needs the target's bonus token, known only
  after the verify, so hiding the draft also requires the drafter to guess that token (probability ~p^2, not p).
  The 1.04 to 1.23x "pipelined" figures are optimistic; use the serial 1.00 to 1.15x as the prediction.

## 9. D end-to-end harness (16:30 to 17:10)
- optimizations/ane_drafter.py: AneDrafter (prefill N=16 tokens per call with causal masks among the new rows;
  next(tok); truncate(n) after rejections). bench/d_e2e_ane.py: greedy speculative decoding, k drafts, one target
  forward over k+1 positions, accept the matching prefix, trim target and drafter caches. DRAFTER=gpu runs the same
  drafter on the GPU through mlx_lm (reference). FORCE_REJECT=1 control.
- Day logic test with the 270M as its own target (results/day3/d_e2e_selftest.json, NEW=128): k=1 1.98 tokens per
  verify (max 2), k=2 2.89, so acceptance/bookkeeping is right. ANE drafter 3.1 ms per call in the loop vs 5.3 ms
  for the GPU drafter. Outputs diverge from plain greedy after 9 to 18 tokens; the FORCE_REJECT control (no draft
  ever accepted, only the 2-token verify forward differs) diverges at the same positions, so this is bf16 numerics
  of the multi-token target forward, not the speculation logic. (Speed here is meaningless: target = drafter size.)
- Night queue: d_e2e with the 26B-A4B target, ANE drafter k=1,2,3 and GPU drafter k=1,2 (~20 min each).
- Cheaper drafter attempts (results/day3/draft_ane_gemma3_{pal8u,pal6u}_V32768.json, int8_V16384.json), target part,
  short_code / doc_questions:
    int8 V=32k (best, from above)  match 0.734 / 0.570   2.88 ms
    pal8 uniform per tensor        match 0.703 / 0.559   2.91 ms (no faster, less accurate)
    pal6 uniform per tensor        match 0.445 / 0.371   2.50 ms (too inaccurate)
    int8 V=16k                     match 0.730 / 0.543   2.78 ms (saves 0.1 ms, loses matches on docs)
  int8 with a 32k head stays the best drafter. At 2.88 ms for ~120 MB of int8 weights the step reads ~42 GB/s,
  close to the ANE's weight bandwidth, so the remaining lever would be accurate 4-bit, which the ANE lacks.

## 10. The "ANE idle slowdown" is mostly the CPU side (16:00 to 16:40)
- Drafter (bench/d_drafter_idle.py; results/day3/d_drafter_idle*.json), int8 drafter step, ms after a gap of
  0 / 5 / 10 / 20 / 30 / 50 ms:
    sleep gap                         3.05 / 10.19 / 10.30 / 10.39 / 10.69 / 10.11   (model call itself 3.0 -> ~10)
    keep-alive pings during the gap   ~6 to 10.6 (no help; also waits for in-flight pings)
    thread QoS user-interactive       3.08 / 6.93 / 8.77 / 8.96 / 9.36 / 10.74       (no help)
    busy-wait gap (CPU hot)           3.22 / 3.10 / 3.09 / 3.10 / 3.11 / 3.11
    sleep + another process spinning one core
                                      3.07 / 3.05 / 3.09 / 3.08 / 3.11 / 3.16
- B's fused expert call (8 experts x 128 rows, layer 14; ane/idle_cpu_vs_ane.py, results/day3/idle_cpu_vs_ane.json),
  gap 0 / 5 / 20 / 50 / 200 / 1000 ms: sleep 2.12 / 3.26 / 3.78 / 5.30 / 4.84 / 5.97; with a spinner process
  1.96 / 2.01 / 2.02 / 2.12 / 2.22 / 2.40.
- Reading: when the calling CPU cluster goes idle, the next Core ML prediction is 1.5x to 3.3x slower even though the
  ANE work is the same; keeping one CPU core busy (any process) removes nearly all of it (a small residue at 1 s idle
  may be the ANE itself). This revises night2_log sec. 14/20/24: the "ANE wake-up" cost is mainly CPU power state,
  which also explains why keep-alive pings on the same model helped (they keep a core busy) and pings of a tiny model
  did not (too little CPU work). Not yet re-tested in the engine: night 3 queue now has B (b_fused L14 top4, FTSplit
  int8) and D (e2e ANE drafter) with a spinner process, plus a null run with a spinner to see whether it slows the GPU.
  Cost: one CPU core busy (power/heat on the fanless machine), so it is a diagnostic, not a free fix.
- Cheaper variants that did NOT work (results/day3/d_drafter_idle_prespin.json, d_drafter_idle_duty.json), drafter
  call after a 10 / 20 / 50 ms sleep gap: spinning only the last 0.5 / 1 / 2 / 5 ms before the call (GIL-free
  spin_us in the Swift bridge): 8.3 to 10.4 ms (5 ms pre-spin after a 5 ms sleep: 3.13, i.e. the whole gap busy);
  a spinner process with duty cycles 1/1, 1/3, 1/9, 2/18 ms on/off: 7.3 to 10.6 ms. Only a continuously busy core
  (busy-wait gap, or a process spinning nonstop) keeps calls at 3.1 ms. Whatever drops during idle (CPU cluster or
  SoC power state; powermetrics would be needed to tell) takes > 5 ms to come back. So the fix costs one core
  continuously during ANE use; worth it only if the in-engine runs tonight show a real gain.
- In the speculative loop the gap is a GPU wait, not a sleep (bench/d_drafter_after_gpu.py,
  results/day3/d_drafter_after_gpu.json; bf16 matmul job, main thread blocked in mx.eval): drafter call after a
  0 / 11 / 33 ms GPU job: 3.06 / 3.53 / 3.33 ms (p90 4.1); with a spinner process 3.01 / 3.10 / 3.11. So the D loop
  pays only ~0.3 to 0.5 ms of idle cost per draft; GPU activity keeps most of the system awake. (One spinner row
  had a slower GPU job, 16.1 vs 11.3 ms at the 10 ms size; 30 ms size unchanged; single runs, unclear.)
- Drafter running concurrently with GPU work (bench/d_drafter_concurrent.py, results/day3/d_drafter_concurrent.json;
  ~30 ms bf16 matmul jobs, drafter stepping nonstop in a thread): GPU job 31.65 -> 33.72 ms (4096 matmuls) and
  28.6 -> 29.87 ms (2048), i.e. +4.5% to +6.5%; drafter 3.06 -> 5.65 / 5.22 ms (1.8x). Hiding the draft behind the
  verify would trade ~3 ms of draft for ~1.3 to 2 ms of GPU slowdown (more for the memory-bound MoE verify), so the
  pipelined variant is not worth it; serial drafting (~3.3 ms after a GPU wait) is the realistic D configuration.

## 11. Drafter ring cache for the sliding layers (16:10 to 16:20)
- 15 of the drafter's 18 layers use a 512-token window, but every call streamed a 1024-slot cache for all layers.
  AneDrafter(ring=True): sliding layers keep a ring of 512 + N slots (the N spare slots make rollbacks of up to N
  rejected tokens safe), global layers keep the flat cache. bench/d_drafter_ring_check.py
  (results/day3/d_drafter_ring_check.json; teacher-forced, with 1 to 3 token rollbacks every 7 steps):
  draft step 3.08 -> 2.66 ms (short_code) and 3.04 -> 2.65 ms (doc_questions, crosses the window), -13%;
  identical drafts on 100% / 99.1% of steps. Now the default in bench/d_e2e_ane.py (DRING=1).
- E2E self-test with the ring drafter (results/day3/d_e2e_selftest_ring.json): same tokens per verify as before
  (1.72 at k=1, 2.35 at k=2), drafter 2.7 ms per call in the loop. Prediction with 2.66 ms
  (results/day3/d_model_ane_measured_int8_ring.json), k=1 serial: see below.
    short_explain  gpu_draft_full k=1 0.95x  ane_draft_top32k k=1 1.02x  free_draft_full k=1 1.10x
    short_code     gpu_draft_full k=1 1.08x  ane_draft_top32k k=1 1.16x  free_draft_full k=1 1.26x
    doc_summarize  gpu_draft_full k=1 0.94x  ane_draft_top32k k=1 1.01x  free_draft_full k=1 1.10x
    doc_questions  gpu_draft_full k=1 0.99x  ane_draft_top32k k=1 1.07x  free_draft_full k=1 1.16x

## 12. One drafter call per step, and confidence-gated speculation (16:20 to 16:35)
- The loop used an extra drafter call after every accepted draft (to feed the accepted token). Since 2 rows cost
  the same as 1 on the ANE, AneDrafter.step(toks) now feeds the backlog plus the new token in ONE call and returns
  (draft, confidence). Self-test (270M target, doc_questions, NEW=128): drafter calls 127 -> 74 at k=1; speculation
  now 1.03x (k=1) / 1.08x (k=2) even against a target as small as the drafter.
- Gate (env TAU): speculate only when the drafter's softmax confidence >= TAU, otherwise a plain 1-token target step.
  Self-test TAU=0.8: 1.12x (k=1) / 1.14x (k=2). (tokens_per_verify in that JSON counts verify steps only.)
- Model for the 26B target (bench/d_gated_model.py; teacher-forced drafter confidence and hits on all 4 chat prompts,
  results/day3/draft_ane_gemma3_int8_conf.json; ring drafter 2.66 ms; mlx_lm verify costs; one drafter call per
  step; results/day3/d_gated_model.json), k=1:
    ungated:        short_explain 1.04x, short_code 1.18x, doc_summarize 1.01x, doc_questions 1.06x
    best gate:      1.07x (tau 0.3), 1.19x (0.7), 1.06x (0.9), 1.10x (0.8)
  (with the old extra call per accept: ungated 1.00 / 1.11 / 0.97 / 1.01, d_gated_model_extra.json).
  The gate thresholds were picked on the same data (optimistic); tau 0.8 is fixed in advance for the night run.
- Night queue: added d_e2e ane_tau08 (ANE drafter, k=1,2, TAU=0.8); the other d_e2e runs use the merged feed too.
- Draft length with the cheap drafter (results/day3/d_model_k_ring_merged.json; truncated-vocab acceptance, 2.66 ms
  per draft, one call per drafted token): k=1 1.02 / 1.16 / 1.01 / 1.07x, k=2 0.85 / 1.09 / 0.85 / 0.95x,
  k=3 0.71 / 0.98 / 0.71 / 0.81x (short_explain / short_code / doc_summarize / doc_questions). k=1 stays best: each
  extra verified token costs ~8 ms on this MoE. Night run trimmed to k=1,2.

## 13. D inside FreeToken itself (code ready, needs the full model: night) (16:35 to 17:00)
- The D blocker was "FreeToken has no multi-position logits and no KV rollback". Both can be added at runtime
  without modifying FreeToken (bench/d_ft_verify.py):
  * verify = a 2-token "prefill"-phase Batch for the running request (positions c, c+1 = last token, draft),
    built with FreeToken's own prepare_batch, through Gemma4ForCausalLM's model, with logits for every row (same
    lm_head / softcap as its forward, minus select_last_rows);
  * rollback = set cached_len back and write the target's token into the token pool at that position (KV is
    positional; the stale row is recomputed next step); SWA slots freed with FreeToken's free_swa_out_of_window.
  Per prompt it measures FreeToken's normal decode (graph replay), the same wrapper without drafts ("plain-eager",
  isolates eager-vs-replay cost) and k=1 speculation with the ANE ring drafter; checks token equality vs FreeToken.
  Syntax/imports checked; NOT yet run (needs the 26B model).
- Night queue reordered, most promising first: null, d_ft tau0 / tau0.8, d_e2e ane / gpu / tau0.8, then the B
  confirmations, spinner tests, A with/without spinner, null. ~4.5 h.
- Drafter prompt prefill on the ANE (16 tokens per call; results/day3/d_drafter_prefill.json): 30-token prompts
  5.4 to 5.6 ms, 599 / 634 tokens 104.5 / 108.5 ms. d_ft_verify.py now runs it in a thread overlapped with
  FreeToken's prefill and records target prefill, drafter prefill and the combined wall time.
- Comparison with a model-free drafter (prompt lookup: the token that followed the last earlier occurrence of the
  last 3/2/1 tokens; bench/d_prompt_lookup.py, results/day3/d_prompt_lookup.json), k=1 hit rate / predicted speedup:
    short_explain  lookup 0.20 / 0.99x   ANE drafter 0.53 / 1.04x
    short_code     lookup 0.26 / 1.01x   ANE drafter 0.74 / 1.18x
    doc_summarize  lookup 0.25 / 0.97x   ANE drafter 0.54 / 1.01x
    doc_questions  lookup 0.30 / 1.00x   ANE drafter 0.57 / 1.06x
  (lookup speculates only when it has a match, at zero draft cost). The ANE drafter is clearly the better source;
  taking either one's draft would raise the hit rate by only 1 to 4 points.

## 14. Drafter energy, ANE vs GPU (16:50 to 17:00)
- bench/d_drafter_energy.py (results/day3/d_drafter_energy.json): 15 s windows of nonstop drafting (doc_questions
  context) joined to the running powermetrics log (500 ms samples, user's sudo session from night 2), idle windows
  before/between/after (idle 442 mW combined; daytime, machine in use):
    ANE drafter (int8, ring): 2.73 ms/token; CPU 2580, GPU 97, ANE 1921, combined 4600 mW -> 11.4 mJ/token above idle
    GPU drafter (mlx bf16):   5.32 ms/token; CPU 3073, GPU 3774, ANE 0,   combined 6848 mW -> 34.1 mJ/token above idle
  The ANE drafter is 1.95x faster and uses 3.0x less energy per drafted token, and leaves the GPU free. Most of the
  ANE case's remaining power is CPU (Python host work + Core ML dispatch), a target for a native host loop.
- Note: results/powermetrics_overnight_2.txt is still being written by the user's powermetrics (614 MB at 16:46).
- Where the ANE case's CPU power goes: per drafter step 2.70 ms total, of which the Core ML call is 2.62 ms and our
  Python host work (masks, embedding, ring writes, argmax) only 0.08 ms. So the ~2.6 W CPU is spent inside Core ML's
  prediction call (dispatch / completion wait), not in our code; a native host loop would not remove it.
- Morning helper: bench/summarize_night3.py prints (and writes results/day3/night3_summary.md) markdown tables of
  all n3_* opt_bench runs (paired TTFT / decode change, token equality) and the d_ft / d_e2e decode results.
  Checked against last night's ka_* runs (matches night2_log sec. 24) and a copy of the e2e self-test JSON.

## 15. D inside FreeToken: wrapper tested on a 6-layer cut of the real model (16:55 to 17:05)
- To test bench/d_ft_verify.py without the full model: .cache/tiny26b_6L = the 26B checkpoint's config with 6
  layers (5 sliding + 1 full attention; weight files symlinked) and bench/tiny_model_patch.py (env TINY_LAYERS=6:
  drops checkpoint tensors of language-model layers >= 6 at load time, in the test process only). ~3 GB. Output text
  is meaningless (6 of 30 layers), but every self-check still applies.
- Results (NEW=48, short_code / doc_questions; .cache/tmp/d_ft_tiny*.json, test files):
  * plain-eager (the wrapper's own 1-token extend steps): tokens IDENTICAL to FreeToken's normal decode on both
    prompts; 142 vs 150 and 130 vs 140 tok/s (wrapper overhead ~6%; FreeToken decodes eagerly too with the mlx
    attention backend, "CommandGraph needs a capturable attention backend").
  * row-0 check (CHECK=40): logits of `last` from the 2-token verify vs from a 1-token step: argmax equal 40/40
    after rejected drafts (so rollback is right), relative RMS 2.4% (batched kernels).
  * accept path (ORACLE=1, drafts = FreeToken's own tokens): accepted until the batched-numerics divergence
    (doc_questions 22/26 accepted, 1.10x vs the plain wrapper even on this 6-layer target); tokens diverge at
    8 / 18 in all speculative runs, the same effect as the mlx_lm FORCE_REJECT control (bf16 multi-token forward).
  * fixes found by the test: drain the scheduler's events for the wrapper's request (run_one crashed on them).
- So the night run d_ft is expected to work; the real ANE drafter will show the actual acceptance and speed.
- Smoke test of tonight's B runs on the 6-layer cut (opt_bench now imports tiny_model_patch; no effect unless
  TINY_LAYERS is set): b_ftsplit "3:6:8:keepalive:int8" and "3:2:4:keepalive" run all 6 workloads in the engine
  without errors (setup ~5 s). Timings on 6 layers are not meaningful and are not reported.

## 16. Spinner inside the engine: harmful (6-layer cut, 17:10 to 17:25)
- b_fused "3:4:overlap" on the 6-layer cut, with and without a process spinning one core, two rounds in opposite
  order (daytime, machine in use and warming up; summary files deleted after reading):
    round 1  no spinner: ANE call median 6.1 ms; B0 TTFT 38/40/41/126/121/131 ms
             spinner:    ANE call median 19.7 ms; B0 TTFT 40/52/63/180/191/394 ms
    round 2  spinner:    ANE 15.1 ms; B0 TTFT 45/105/102/352/569/262 ms
             no spinner: ANE 12.0 ms; B0 TTFT 50/84/78/237/237/235 ms (whole machine slower in round 2)
  In the engine the spinner makes both the baseline and B slower (it competes with FreeToken's own CPU work and
  the fanless chip's power budget), unlike the isolated microbenchmarks of sec. 10. Night queue trimmed to the
  spinner null run (measures the harm on the full model) and one B run; ~3.8 h total.

## 17. Re-checks and the team's 6 workloads (17:15 to 17:25)
- D prediction on the 6 benchmark workloads (bench/d_model_6workloads.py, results/day3/d_model_6workloads.json;
  acceptance of the 270M drafter on the raw benchmark prompts vs the 26B's B0 outputs, k=1, mlx_lm verify costs at
  context 128 / 512): draft match 0.84 to 0.95, tokens per verify 1.83 to 1.90; speedup GPU drafter 1.16 to 1.21x,
  ANE drafter (2.66 ms) 1.26 to 1.31x, free drafter 1.38 to 1.43x. CAVEAT: on these raw prompts the IT model's
  output is repetitive (results/ref), which inflates acceptance; the chat-prompt numbers (1.01 to 1.16x) are the
  realistic ones. Acceptance here is from the full-vocabulary GPU drafter.
- d_ft_verify.py gained SET=bench (the 6 workloads, output length per workload); night queue adds d_ft bench_tau0.
- Cooled-machine repeat (4 min idle first; results/day3/draft_ane_gemma3_int8_rep2.json, d_drafter_ring_check_rep2.json,
  d_drafter_energy_rep2.json): draft match 0.734 / 0.570 (identical to the first run), argmax = bf16 drafter
  0.957 / 0.946; flat-cache call 2.90 ms; ring 2.66 / 2.63 ms vs flat 3.07 / 3.04 ms, same drafts 100% / 99.1%;
  energy ANE drafter 2.68 ms, 9.65 mJ/token vs GPU drafter 5.48 ms, 36.1 mJ/token above idle (first run 11.4 vs
  34.1). Repeatable: ~2x faster, 3.0x to 3.7x less energy per drafted token.
- OPEN (17:50): d_ft_verify SET=bench on the 6-layer cut finished in128_out128/256/512 (plain-eager tokens identical
  to FreeToken; spec works) but then stalled in in512_out128 until its 20 min limit; the same workload alone
  (ONLY=in512_out128) finishes in seconds and passes. A full rerun with progress prints was stopped when the user
  needed the machine. To check before the night run: rerun SET=bench on the 6-layer cut and see where it stalls
  (progress lines "workload ... / mode ..." now printed). The chat-prompt d_ft runs do not depend on this.

## 18. Night 3 start (Dec 10, 01:05)
- Stall in d_ft_verify SET=bench (4th workload) found and fixed: the spec loop never appended generated tokens to the
  request's host list (req.append_host), so FreeToken's finish freed only the prompt KV and leaked ~510 SWA window slots
  per workload until the SWA pool (3072 slots on the 6-layer cut) ran dry and the scheduler waited forever.
  After the fix, free pages and SWA slots are identical before every workload; plain-eager still equals FreeToken.
- caffeinate -dims -t 36000 started 00:28. Night queue started ~01:05.
- Night queue finished 02:42 (1 h 39 min), no errors. Results in results/day3/night3_summary.md; report section 10 and
  team_summary filled. Headline: D inside FreeToken 1.05 to 1.15x on the 6 workloads (optimistic, repetitive output),
  0.87 to 1.03x on chat prompts; ANE drafter beats GPU drafter on every prompt (k=1, mlx_lm target); B within noise.

## 19. Day 4 (Dec 10): ANEForge and GPU-ANE event sync (team request: Tejus, Dec 9 13:14 and 13:31)
Request: run experts on the ANE through ANEForge (direct ANE interface, no Core ML; listed in initial_prompt.md line 41
with Orion) and test GPU<->ANE synchronization without the CPU ("ANE-Metal ping-pong"; no published method by that
name was found, the mechanism tested is Metal shared events driving the ANE's e5rt runtime).
Setup: aneforge 0.5.0 from PyPI (MIT; installed in .cache/uv, ~30 MB). All its caches redirected into .cache
(ANEFORGE_CACHE, ANEFORGE_CACHE_DIR; ~/.cache/aneforge and ~/Models/.aneforge-cache checked absent after runs).
Same work as Fig. 1: 16 most-routed experts of layer 14, fp16, gate/up -> gelu(tanh) * up -> down.

19a. ANEForge vs Core ML (our Swift bridge), ANE alone (`ane/aneforge_bench.py`, results/day4/aneforge_bench.json):
  rows/expert  1      8      32     64     128    256    512
  Core ML ms   2.88   2.98   3.14   3.42   3.86   7.34   13.75
  ANEForge ms  2.82   2.80   2.96   3.23   3.90   7.09   13.54
  ANEForge 0 to 6% faster (1% slower at 128); max error vs fp32 0.04 to 0.07% (Core ML 0.06 to 0.16%).
  Both on the ANE: powermetrics (500 ms) during 3 to 5 s windows at 64 rows: ANE 4.1 W (Core ML) / 3.6 W (ANEForge),
  GPU idle (68 mW). Per call cost is dominated by streaming the 190 MB of fp16 weights, not by dispatch.
  Tiny-program floor: ANEForge 0.06 ms; the tiny Core ML model ran on the CPU (0.02 ms, the known silent fallback).
19b. GPU + ANE at the same time (GPU: FreeToken's gather_qmm on the same 16 experts, 4-bit; 5 s windows):
  combined expert-rows/s vs GPU alone: Core ML +5% / +30% / +50% / +53% at 32 / 64 / 128 / 256 rows;
  ANEForge +27% / +39% / +74% / +76%. Repeat (results/day4/aneforge_conc_rep2.json): Core ML -11% / +31% / +50% /
  +53%, ANEForge -10% / +50% / +74% / +76%. So 32 rows is noise for both (Fig. 1 also had -11% there); from 64 rows
  ANEForge adds 9 to 24 points over Core ML. ANEForge keeps 91 to 97% of its alone-throughput while the GPU runs
  (64+ rows), Core ML 69 to 82%.
19c. Ping-pong: GPU -> ANE -> GPU with no CPU in the loop (`ane/pingpong/pingpong.mm`, results/day4/pingpong.jsonl).
  Found in Espresso's e5rt C API: e5rt_async_event_create_from_iosurface_shared_event(out, name, event) and
  bind_dependent_events / bind_completion_event; a Metal MTLSharedEvent is an IOSurfaceSharedEvent subclass at
  runtime, so the GPU's own event drives the ANE. ANE ports only accept e5rt host buffers (type 0; MTLBuffer-backed
  ones are refused: "BufferType = 2 not supported"), so the e5rt buffers are wrapped as Metal buffers with
  newBufferWithBytesNoCopy: zero copies both ways.
  Round = GPU writes the ANE input, ANE runs 16 experts x R rows, GPU reads the output.
  cpu-mediated (commit+wait, ANE execute_sync, commit+wait) vs event (ANE submitted async first; one GPU command
  buffer: produce, signal, wait for ANE, consume), 200 rounds x 3 repeats:
    R=1   3.70-3.89 -> 3.33-3.39 ms (-11%)    R=8   3.72-3.82 -> 3.40-3.41 ms (-9%)
    R=32  4.33-4.47 -> 3.65 ms (-16%)          R=128 6.44-6.60 -> 4.94-4.95 ms (-23%)
  All 2520 event rounds correct (inputs alternate between two sources; outputs equal the cpu-mode result exactly).
  Not done: driving this from inside FreeToken. MLX's Python API has no event/fence functions. Correction (later the
  same day): MLX's installed C++ headers (mlx/backend/metal/device.h, event.h) expose the stream's command buffer and
  MTLSharedEvent-based events, so an MLX C++ extension (a custom operation; MLX ships headers exposing each stream's Metal command buffer and its MTLSharedEvent-based events) could encode the signal/wait between FreeToken's kernels without modifying MLX or FreeToken; not built. Also the GPU side here is a copy kernel, not FreeToken's routing/gather.
19d. ANEForge experts inside FreeToken. One layer (`bench/ftsplit_layer_test.py TAILKIND=aneforge`, results/day4/
  ftsplit_layer_*.json, layer 14, 6 experts / 8 slots): FreeToken 6.01 to 6.05 ms (256 tok) / 9.09 to 9.26 ms (512);
  split with Core ML tail 6.71 / 9.83 (+11% / +6%), with ANEForge tail 6.55 / 9.43 (+9% / +4%); ANE time 3.64 -> 2.91 ms
  and 7.09 -> 5.26 ms; ANE rel. RMS error 0.32% -> 0.26%. Code: AFFlex in optimizations/b_ftsplit.py (arg ":aneforge").
  End to end, 6 workloads, B 14:6:8:keepalive, chunk 256, paired B0 vs B in one process, 5 min idle before each:
    ANEForge  TTFT +4 +4 +6 +6 +5 -3 %, decode -3 +1 -4 +0 +1 +3 %  (n4_ftsplit_L14_6s8_ka_aneforge_c256_cool)
    Core ML   TTFT +5 +5 +5 +6 +5 +0 %, decode -2 +1 -4 -1 +1 +1 %  (n4_ftsplit_L14_6s8_ka_c256_cool)
  A first pair run hot right after the benchmarks (n4_* without _cool) had baseline TTFT 1.0 to 1.3 s at 512/512
  (0.6 s cool): too noisy, kept but not used.
19e. Event sync INSIDE MLX/FreeToken (user asked to try, 4 h limit, started 12:30). MLX extension
  `optimizations/ane_handoff/ane_handoff.mm` (build: `optimizations/ane_handoff/build.sh`; nanobind 3.0.0 = MLX 0.32.3's
  nanobind internals ABI v22, NB_DOMAIN=mlx; links the installed libmlx; MLX and FreeToken unmodified). One custom
  primitive AneCall; its eval_gpu ends MLX's compute encoder and adds to MLX's own command buffer: barrier (shared
  event signal+wait), blit x -> ANE input buffer, signal g2a=v, wait a2g=v, (blit ANE output -> result, or the result
  array points at the ANE output buffer: zero_copy_out), barrier; and submits the e5rt op async at encode time
  (dependent g2a=v, completion a2g=v). The CPU never waits for the GPU or the ANE.
  Standalone (`ane/mlx_handoff_check.py`, layer-14 top-16 experts, real weights, one MLX stream): output bit-exact vs
  ANEForge run directly (max abs 0.0), 40/40 chained rounds correct. Round GPU producer -> ANE -> GPU consumer:
    8 rows: event 3.72 ms vs CPU-mediated 3.46 (blit out) / event 3.53 vs 3.49 (zero_copy_out)
    128 rows: event 5.74-5.80 vs 6.16-6.23 (blit out) / event 5.56-5.58 vs 6.22-6.23 (zero_copy_out, -10%)
  e5rt "enable_low_latency_async_events" stream option: process traps (exit 133; argument guess likely wrong); not used.
  Second MLX stream (for overlap) vs same stream, 8 rows: 3.75 vs 3.72 ms (no difference standalone).
  FTSplit tail="event" (AFEvent in b_ftsplit.py: GPU packs the tail rows with mx.take, AneCall on its own GPU stream so
  FreeToken's GPU experts overlap, tail un-packed with mx.take; the CPU only reads the expert offsets once, as before).
  One layer (`bench/ftsplit_layer_test.py TAILKIND=event`, results/day4/ftsplit_layer_event.json, layer 14, 6/8):
    256 tok: FreeToken 5.94-5.97 ms; ANEForge CPU-handoff 6.39-6.50 (+7 to 9%); event 6.17 (+3.5%)
    512 tok: FreeToken 9.01-9.02 ms; ANEForge CPU-handoff 9.17-9.20 (+2%); event 8.96 (-0.6%)
    event output == CPU-handoff output (max abs 0.0); rel. RMS vs FreeToken 0.26 to 0.27% (fp16 on the ANE).
  End to end, 6 workloads, B 14:6:8:keepalive, paired B0 vs B in one process, 5 min idle before each run
  (results/day4/engine_event_console.log; TTFT change per workload 128/128 .. 512/512, decode change):
    chunk 256  event (cool2)       TTFT +5 +5 +7 +5 +7 +3 %, decode -2 +1 -3 +0 +2 +0 %
               ANEForge CPU (b)    TTFT +3 +3 +7 +5 +7 +1 %, decode -2 -1 -3 +0 +2 +0 %
    chunk 512  event               TTFT +5 +3 +7 +7 +7 +3 %, decode -2 -4 -2 +0 -1 +0 %
               ANEForge CPU        TTFT +7 +0 +4 +7 +5 +1 %, decode -2 -3 -3 +0 +0 +0 %
  First event chunk-256 run (n4_..._event_c256_cool) had TTFT 1400 ms at 512/128: the ANE program for a new bucket
  was compiled inside that request (handles were created lazily). Fixed with AFEvent.prewarm() at setup; rerun is
  _cool2. Its other cells (-1 +1 +3 . +8 +2 %) were within noise of the rerun.
  Result: end to end, event sync = CPU handoff = Core ML (all ~+5% TTFT, decode in noise). The event sync saves
  0.2 to 0.3 ms per layer forward (one-layer test), ~0.1% of a 180 to 600 ms request.
  Attribution (chunk 256, 5 min idle each; results/day4/engine_attrib_console.log):
    split with NO ANE work (tail rows zero, no keep-alive): TTFT +1 -1 +2 +1 +1 -1 %  -> the one routing read is ~free
    event sync WITHOUT keep-alive:                           TTFT +2 -1 +11 +3 +4 +3 % -> keep-alive costs ~2 points
    event sync with keep-alive (above):                      TTFT +5 +5 +7 +5 +7 +3 %
  Remaining ~2 to 3 points: the ANE running beside the GPU slows the GPU (19b: GPU keeps 88 to 93% of its speed).
  Upper bound of the gain with this placement: layer 14's top 6 experts take 29% of that layer's routed rows; experts
  are ~65% of prefill and 1 of 30 layers, so at most ~0.6% of prefill time. Below the costs and below the noise.
  Conclusion for the team request: both fixes (direct ANE interface, CPU-free event sync) were built and work inside
  FreeToken (bit-exact vs the CPU-handoff path), but they cannot produce an end-to-end gain here because the ANE's
  share of the work is too small to pay for keep-alive and GPU contention; the handoff itself was not the bottleneck
  end to end (the one-layer saving is 0.2 to 0.3 ms per forward).
