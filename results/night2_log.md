# Night 2 log (2026-12-08 evening to 2026-12-09 09:00)

powermetrics (cpu_power, gpu_power incl. ANE power, 500 ms) -> results/powermetrics_overnight_2.txt from 19:17.
Earlier partial log (250 ms, 17:30 to 18:27): results/powermetrics_overnight.txt.

## 1. All experts resident (moe_strategy="fused"): does not fit (19:30)
FreeToken refuses at load (results/fused_check/console.log):
budget 16.76 GiB; weights 14.29, swa window 2.93, activations 5.25, encoder 0.35, graphs 0.01 -> kv pages -6.07 GiB.
Fitting it would need non-default engine settings (smaller prefill chunks, smaller SWA pool), i.e. a different
baseline. Decision: B0 stays FreeToken default (auto -> offload), as spec 6.3 requires.

## 2. Thermal throttling explains the fast-early / slow-steady gap (19:31 to 19:34)
Machine is a fanless MacBook Air (Mac17,3). auto/offload rerun, 2 workloads alternating, 6 passes
(results/fused_check/runs_auto.jsonl): decode 8192/512 went 43.9 -> 44.4 -> 44.0 -> 43.0 -> 37.2 -> 31.6 tok/s.
powermetrics over the same 3.5 min at ~100% GPU busy: GPU clock 1532 MHz / 18.5 W at 19:31:00 ->
~1310 MHz / ~13 W at 19:32:30 -> ~830 MHz / ~3.8 W at 19:34:10. `pmset -g therm` reported no warning throughout.
Consequence: last night's B0 sweep is mostly the throttled steady state ("sustained performance, fanless M5 Air").
All comparisons must interleave configurations under the same sustained load or use a fixed cool-down, and record
GPU clock with each measurement (from powermetrics timestamps).

## 3. Go/no-go: exact Core ML / ANE representation of MLX affine 4-bit weights (19:40)
Script: ane/gonogo_quant.py, raw: results/ane/gonogo_quant.json. 117,506,048 real weights checked
(layers 0, 14, 29; expert gate/up/down for experts 0, 37, 101; dense MLP gate; attention q_proj).
Reference = scale*q + bias in float64 (what MLX's quantized matmul computes per group, in fp32).

| Representation | Inexact elements | Max abs error |
|---|---|---|
| dense fp32 | 0 | 0 |
| dense fp16 (what the ANE computes in) | 1,548 (0.0013%) | 1.22e-4 |
| Core ML 4-bit constexpr_blockwise_shift_scale, fp16 offset = -bias/scale | 29,194,638 (24.8%) | 4.88e-4 |
| (for reference) MLX's own dequantize to bf16 | 26,482,968 (22.5%) | 1.95e-3 |
Scales and biases convert bf16 -> fp16 exactly in all checked matrices.

Verdict: NO exact ANE path. Core ML's 4-bit format cannot represent MLX's affine float bias (offset must be
-bias/scale, which rounds). Dense fp32 is exact but the ANE computes in fp16; dense fp16 rounds 0.0013% of weights.
Per spec 3.2, the ANE implementations are therefore excluded from the primary experiment.
Continuing as a clearly labeled secondary experiment: dense fp16 weights (4x the memory of 4-bit) on the ANE,
with a matched GPU control on the same fp16 dense weights, so processor effect is separated from representation.

## 4. ANE vs GPU matmul crossover on real weights (19:47 to 19:51), Tasks 3.2 / 3.5 (secondary: fp16 dense on ANE)
Script ane/matmul_crossover.py; raw results/ane/crossover_runs.jsonl (99 cases, 0 failed; 100 timed calls each after
10 warm-up, backend order shuffled per case); placement results/ane/crossover_placement.json (ane/placement_evidence.py).
Matrices: expert gate/up/down [704x2816 / 2816x704] from L0 e37, L14 e101, L29 e0; dense MLP gate [2112x2816];
attention q_proj [4096x2816], all layer 14 unless noted. Median per-call latency, synchronous.

Placement (planned vs observed):
- Core ML (CPU_AND_NE) planned the CPU, not the ANE, for N = 1 and 2 for every matrix, and for expert down_proj at
  N = 4 to 32 and 128. Planned ANE everywhere else.
- powermetrics agrees in all 99 cases: planned-ANE windows show ANE power 1.0 to 4.6 W in every sample; planned-CPU
  windows show 0 to 2 mW. So: observed ANE execution where planned, and silent CPU fallback where planned CPU.
Latency (ms, median), expert gate L14 e101: gpu_q4 / gpu_fp16 / ane
  N=4: 0.202 / 0.217 / 0.174   N=64: 0.299 / 0.240 / 0.231   N=256: 0.525 / 0.291 / 0.437
  N=512: 0.388 / 0.367 / 0.923  N=1024: 0.627 / 0.550 / 1.627
- Kernel-only view: verified-ANE beats the 4-bit GPU path for expert gate/up at N=4..256 by ~10-20%, but never beats
  the matched fp16 GPU control by more than ~0.03 ms, and loses by >2x at N>=512. For the larger dense MLP and q_proj
  matrices the ANE is slower than gpu_q4 at nearly every N.
- Conversion cost: MLX array -> numpy (needed to feed Core ML) median 0.25 to 0.56 ms per call, larger than every
  ANE gain observed. Including it, NO crossover point exists in 1..1024 for any tested matrix.
- Caveat: GPU numbers are one isolated op per sync (~0.2 ms floor = launch + sync). Inside FreeToken many ops share one
  command buffer, so the per-op GPU cost in the real engine is lower and an ANE call would add a sync. Not measured yet.
Numerics vs exact float64 (rel RMS): ANE fp16 2.2e-4 to 2.9e-4; gpu_fp16 ~2e-4; gpu_q4 1.6e-3 to 5e-3 (bf16 in/out
rounding). Core ML CPU fallback (fp16) 1.3e-3 to 7.9e-3. ANE output is NOT bit-identical to FreeToken's gpu_q4 output
(ane_vs_gpu_q4 in the raw file), as expected from the go/no-go.

## 5. CRITICAL: FreeToken's default Metal attention computes wrong results on this machine (19:53 to 20:25)
Symptom: every generated text in last night's B0 sweep and in the routing run is gibberish ("| | | |", "s_s_s_",
"- much- much-"); with a proper chat template the model says the prompt looks "scrambled" / "word salad".
Isolation (bench/sanity_gen.py, chat template via FreeToken's own TokenizeManager, greedy):
- Tokenizer: `tokenizers` IDs == FreeToken TokenizeManager IDs (same). Not the cause.
- Command graph off: still scrambled. Not the cause.
- All experts resident (fused; correctness-only config max_extend_tokens=256, swa_windows=3): still scrambled.
  So MoE offload is not the cause.
- mlx-lm 0.31.3 (FreeToken's pinned version) on the same checkpoint: coherent ("The capital of France is Paris.").
  So the checkpoint is fine.
- FreeToken's own tests: `pytest tests/attention tests/kernel/attention` -> many failures in
  tests/attention/test_full_attn_metal.py and tests/kernel/attention/mha/test_mha_prefill.py
  (e.g. max row error 1.146 vs tolerance 0.0078). Metal prefill attention kernels are wrong on
  M5 (applegpu_g17g) / macOS 27.0 / MLX 0.32.3. The checkpoint is FreeToken's documented one (docs/models.md).
- FreeToken with attention_backend="mlx" (existing option, `--attn mlx`): coherent output
  ("The capital of France is Paris."; a correct Python answer). Command graph cannot capture this backend,
  so decode runs eagerly (slower).
Decision: B0 is redefined as unmodified FreeToken with attention_backend="mlx" (default otherwise: auto -> offload).
Last night's sweep (results/baseline_b0/) is kept but marked INVALID as a model baseline: it times a kernel that
computes wrong attention. Routing stats from 19:52 are invalid and are rerun. Go/no-go and matmul crossover
(sections 3 and 4) do not involve attention and stand.

## 6. Expert routing statistics, Task A1 (20:15 to 20:16; attention_backend="mlx", chat template, greedy, 128 new tokens)
Script bench/routing_stats.py; raw results/routing/routing_<domain>.npz (ids + weights per layer, prefill and decode),
prompts results/routing/routing_prompts.json, meta (incl. generated text, all coherent) routing_meta.json.
Domains: code (2013 tok), english_docs (2013), math (239), summarize (1189), long_context (7826; answered correctly).
These are development prompts from the repo's own docs/code plus a hand-written math set, not an evaluation set.
- Skew: top 8 / 16 / 32 of 128 experts per layer take 42% / 61% / 79% of prefill routing slots, 31% / 49% / 71% of
  decode slots (mean over 30 layers). Unused experts per layer: 6.0 in prefill, 23.4 in decode.
- Domain dependence: top-16 overlap between domains (Jaccard, mean over layers): prefill 0.41 (0.22 to 0.77),
  decode 0.26 (0.09 to 0.51). A fixed "hot" expert set does not carry across domains well.
- Prefill vs decode: only 45% of the top-16 experts per layer are shared.
- Tokens per expert in one 2013-token prefill (code, layer 14): median 28, max 1346 (expert 40), 47 of 128 experts
  get >= 64 tokens. In decode at concurrency 1 every selected expert gets exactly 1 token.
- Link to section 4: at 1 to 2 tokens Core ML does not even place the matmul on the ANE (CPU fallback), so at
  concurrency 1 decode the ANE cannot take expert work at all; only prefill offers multi-token expert batches.
Hot / cold experts chosen for Task 3.3 (prefill+decode counts): L14 e40 (hottest, 9624) and e125 (rarely used),
L0 e39 (hot) and e43 (rare), L29 e29 (hot) and e8 (rare).

## 7. One complete expert on the ANE, Task 3.3 (20:16 to 20:19; secondary: fp16 dense weights)
Script ane/expert_ane.py; raw results/ane/expert_runs.jsonl (66 cases, 0 failed, 100 timed calls each);
placement results/ane/expert_placement.json. Experts: L14 e40 (hottest) / e125 (rare), L0 e39 / e43, L29 e29 / e8.
Core ML graph: linear(gate), linear(up), gelu(TANH_APPROXIMATION) * up, linear(down): the same operations as
FreeToken's expert (gelu_tanh_mul over quantized matmuls); the routing weight is applied outside in both.
- Placement: whole expert planned and OBSERVED on the ANE for N >= 2 (every sample 0.96 to 3.7 W); N = 1 planned CPU
  and observed ANE idle (silent CPU fallback) for all 6 experts.
- Latency (ms, median, L14 e40) gpu_q4 / gpu_fp16 / ane:
  N=2 0.499/0.292/0.331, N=64 0.450/0.351/0.414, N=256 1.056/0.552/0.747, N=512 1.000/0.888/1.661, N=1024 1.418/1.537/3.023.
- vs FreeToken's 4-bit GPU path: ANE faster at N = 64 to 256 (up to ~29% at 256); 1.7x to 2.1x slower at 512 and 1024.
- vs matched fp16 GPU control: ANE is not faster at any N beyond run-to-run noise. The 64 to 256 advantage over gpu_q4
  is a weight-representation effect (dense fp16 vs 4-bit kernel), not a processor effect.
- Adding MLX -> numpy conversion (0.25 to 0.56 ms per call, section 4) removes every ANE advantage.
- Hot vs rare experts: no latency difference (identical shapes). Selection frequency can only matter through caching
  and scheduling, not per-call speed.
- Numerics vs exact float64 (rel RMS): ANE 1.1e-3 to 1.6e-3 (N>=2), CPU fallback ~1.1e-2 (N=1), gpu_q4 3e-3 to 8e-3
  (bf16 intermediates). ANE vs FreeToken gpu_q4: 3.3e-3 to 7.9e-3 rel RMS: not equal, consistent with the go/no-go.

## 8. GPU only vs ANE only vs both concurrently, Task 3.4 (20:33 to 20:36)
Script ane/gpu_ane_concurrency.py; raw results/ane/concurrent_runs.json. GPU: FreeToken-style 4-bit expert, 8 tokens
per call, main thread. ANE: same expert as fp16 Core ML program, 128 tokens per call, worker thread. 8 s per config,
each config twice, interleaved; reuse = one expert repeatedly, noreuse = cycle over 16 layer-14 experts.
| mode | config | GPU calls/s | ANE calls/s | GPU W / MHz | ANE W |
|---|---|---|---|---|---|
| reuse | gpu_only | 3507, 3499 | - | 5.6 / 1578 | 0.002 |
| reuse | ane_only | - | 1955, 1955 | 0.04 / 338 | 2.84 |
| reuse | both | 723, 708 | 754, 736 | 0.66, 0.37 / 411, 338 | 0.45, 0.33 |
| noreuse | gpu_only | 3571, 3550 | - | 5.7 / 1578 | 0.002 |
| noreuse | ane_only | - | 2002, 1936 | 0.04 / 338 | 2.85 |
| noreuse | both | 670, 679 | 685, 705 | 0.37 / 338 | 0.33 |
(power and clock: powermetrics means over each window)
- Concurrent execution from one Python process cut GPU throughput by ~80% and ANE throughput by ~63%; combined work
  done is less than either processor alone.
- Both processors are mostly IDLE during "both" (GPU at its lowest clock, ANE at ~12% of its solo power). So the
  loss is host-side serialization (Python GIL / per-call dispatch of two sub-millisecond call streams), not memory
  contention between processors. This harness therefore cannot measure hardware-level GPU/ANE overlap or shared
  memory bandwidth. BLOCKER: needs a native (Swift/Obj-C) driver with both submission paths off the Python
  interpreter; not attempted for lack of time.
- Weight reuse vs no reuse made no measurable difference alone (logical weight throughput ~12 GB/s GPU, ~23 GB/s ANE,
  both far below DRAM bandwidth): at these call sizes both paths are dispatch/latency bound, not bandwidth bound.
- Practical consequence for FreeToken (a Python-driven engine): driving the ANE from the same Python process as the
  GPU decode loop is expected to slow the GPU, unless the ANE submission moves off the interpreter.

## Overnight checks
- 21:26 OK. c1: reps 0-3 done (79 measured, 133 total ok, 0 failed), 5.3 min/rep; swap 1.55 GB, memory free 11%, AC, runner and powermetrics running. No action.
- 21:55 A2 (optimizations/a2_ane_expert.py, bench/a2_bench.py) written; CPU unit tests tests/ane/test_a2_split.py
  3 passed (exact split, chunking, padding, no-row case). Real-model run queued: bench/run_a2_after_sweeps.sh waits for
  "ALL DONE", then runs A2 for L14 e40 and L29 e29 (correctness: token equality + per-forward layer diffs vs FreeToken's
  own routed output; performance: interleaved B0/A2, 5 reps x 3 prompts, 64 new tokens). v1 limitation: the GPU kernel
  still computes the offloaded expert with weight 0, so no GPU time can be saved in this version.
- 22:07 A2 skip mode added (GPU computes only the 7 non-E pairs per token, built from FreeToken's own MoE method pieces; resident experts only, so it runs with fused + max_extend_tokens=256 + swa_windows=3, against B0 in the same config). CPU unit test added (4 passed). Queue: 14:40 skip, 29:29 skip, 14:40 zero (offload) after the sweeps.
- 22:16 Team decision: reduce workloads to ~6 and spend the time implementing and testing A, then B (no combinations). c1 sweep paused after 14 measured reps x 18 workloads (253 measured runs, 0 failed, tokens identical across reps). Resumable (sweep2.py skips finished reps). A2 waiter stopped; A2 will be run directly.

## 9. Team decision + Optimization A tested (22:25 to 22:40)
Team: 6 smallest workloads (in 128/512 x out 128/256/512), concurrency 1, 1 run each, each optimization alone.
Harness bench/opt_bench.py (B0 and optimization in the same process/engine config, order alternated per workload).
A2 skip, L14 e40, engine "resident" (fused, max_extend_tokens 256, swa_windows 3, attn mlx): results/opt/a2_skip_L14E40.
  TTFT ms B0->A2: 128/128 174->179, 128/512 178->245, 512/128 563->592, 512/512 600->637.
  Decode tok/s B0->A2: 51.0->46.9, 47.0->44.0, 45.7->41.9, 45.7->41.7, 44.9->36.2, 41.8->38.0. Slower everywhere.
  Tokens equal to B0 only for 128/128; first divergence at token 147 (in 128) and 2 (in 512).
Control skipgpu (same split, E on the GPU with FreeToken's kernel): also diverges (token 71 / 2).
Layer diffs (bench/a2_layer_diff.py, results/opt/a2_layer_diff.json), prefill rel RMS: skipgpu 0.0021-0.0033,
  skip (ANE) 0.0024-0.0036, zero 0.0027-0.0044; max abs 0.004-0.03; decode rel RMS 0.004-0.0066.
  Conclusion: divergence comes from changed summation order/precision (rounding level), not a bug, and only slightly
  more from the ANE. Exact token equality (spec 13.3) is unreachable for any A variant. Open question for the team.
Note: B0 in the resident config is much faster than default offload B0 (TTFT 174 vs 833 ms at in 128; decode ~51 vs ~32).

## 10. Optimization E tested (22:55 to 23:12), B written (not run)
E: optimizations/e_partition.py, layer 14 o_proj output-dim split, ratios 0.1/0.25/0.5/0.75/0.9/1.0 on ANE, default
B0 engine, 6 workloads x 1 run: results/opt/e_L14_r*/summary.json. Tokens never equal B0. Mostly slower; B0 varies
24 to 48 tok/s across runs (thermal), so only paired same-run differences mean anything with 1 run.
B partial (prefill-only, top-N experts of one layer on ANE, skip on GPU): optimizations/b_prefill_experts.py,
tests/ane/test_b_prefill_split.py passes; not yet run on the model. Runs stopped at user request 23:13.
- 23:53 User asleep until ~9am; autonomous work. Permissions: draft model download for D (1-5 GB, models/) and temp Core ML files up to ~5 GB in .cache (deleted after). caffeinate running.

## 11. Optimization B partial run (23:54), results/opt/b_L14_top16
Layer 14, 16 most-used prefill experts on ANE during prefill (54.7% of that layer's prefill routing slots in the
routing stats), decode untouched on GPU; engine resident. Compile 21.4 s (16 experts x 4 buckets, 727 MB temp).
TTFT ms B0->B: 175->199, 178->199, 179->231, 557->666, 562->613, 589->652 (+9% to +29%).
Decode tok/s unchanged (49.6->49.7 ... 41.9->42.3), as designed. Tokens equal only at 128/128; first divergence 149
(in 128) and 2 (in 512): prefill numerics differ (fp16 experts, fp32 combine), decode identical path.
B variants (00:00 to 00:12), layer 14, prefill-only, results/opt/b_L14_*:
- fine buckets [4..256 x2]: padding 896 -> 248 rows (128 in), 2473 -> 1049 (512 in); TTFT still +9% to +25%.
- overlap (ANE predictions in a worker thread while the main thread evaluates the GPU pairs): real overlap; per
  prefill forward wall ~= max(GPU, ANE), e.g. 16 experts, 512 in: GPU 12-27 ms, ANE 64-89 ms, wall 72-96 ms.
  With 16 experts the ANE side is 2x to 8x slower than the GPU's remaining pairs, so the GPU waits.
- balanced (top 4 experts, overlap, fine): 128 in: GPU 3.5-3.8 ms vs ANE 4.2-4.6 ms, wall 5.1-5.3 ms;
  TTFT B0->B 177->180, 178->182 (+2%); 512 in: 625->655, 627->724, 747->745. Near parity at best, never faster.
  Tokens equal B0 for 128/128 and 512/128 with top 4.
- top 2: B0 itself drifted (TTFT 178 -> 356 ms between runs, thermal), so this run is not interpretable.
Reading: per-layer host round trip (eval to read routing, numpy conversion) plus one Core ML call per expert caps
B at break-even even with perfect overlap. Spreading to all 30 layers multiplies the round trips.
D: official drafter google/gemma-4-26B-A4B-it-assistant (config only downloaded, models/gemma-4-26b-a4b-it-assistant):
Gemma4AssistantForCausalLM, 4 layers, hidden 1024, consumes target hidden states (backbone_hidden_size 2816),
shares the target's KV (num_kv_shared_layers 4), centroid LM head (2048 centroids, top 32). Needs FreeToken to expose
hidden states, multi-position logits, shared paged-KV access and rollback: none exist. Google notes limited
speedup for this MoE drafter at batch size 1.

## 12. Optimization C, Task C4 interference (00:22), results/opt/c_interference_b4/c_results.json
bench/c_interference.py: req1 (in 128, 256 new) decoding; after 32 tokens req2 (in 512, 128 new) arrives;
max_running_req 2; engine resident with max_extend_tokens 128, swa_windows 5, memory_ratio 0.96 (needed to fit two
requests with resident experts; same for both configs). Opt = B balanced (layer 14, top 4 experts, overlap, fine).
Order B0, opt, opt, B0 (balanced against thermal drift):
  req2 TTFT ms: B0 823.8, 1088.9 | opt 972.2, 1049.7   (means 956 vs 1011, +6%)
  req1 max ITL during req2 prefill ms: B0 161.8, 198.3 | opt 175.2, 186.1 (means 180 vs 181)
  aggregate tok/s: B0 41.4, 33.1 | opt 36.4, 33.8 (means 37.2 vs 35.1, -6%)
  B0 tokens identical run to run; opt tokens differ from B0 for both requests.
Reading: ANE-assisted prefill does not reduce interference with an ongoing decode, and slows prefill slightly.
True C (ANE prefill fully asynchronous from GPU decode) needs whole-layer prefill independent of the GPU
(attention + KV on the ANE: blocked as for full B) and a driver off the Python interpreter (section 8).
Swap rose to 2.8 GB during this test (memory_ratio 0.96).

## 13. Silent CPU fallback found in A and E decode; fixed (00:15)
powermetrics over every optimization run (500 ms samples): ANE power at noise level (mean 0 to 13 mW) for A and E.
Cause: decode calls have 1 row, and Core ML plans 1-row (and some 2-row) graphs on the CPU (section 4). So A/E decode
"ANE" work in sections 9 and 10 actually ran on the CPU. B prefill work is short (5 to 100 ms per run) and below what
500 ms sampling resolves; its graph shapes were verified on the ANE in section 7 with sustained loops.
Fix: optimizations now check Core ML's compute plan for every bucket at setup and drop any bucket not planned fully on
the ANE (ane_only_buckets); smaller inputs are padded up to the smallest ANE bucket (padding counted).
A2 skip L14 e40 rerun with no CPU fallback (results/opt/a2_skip_L14E40_aneonly): 1-row decode inputs padded to 2 rows
(1164 ANE calls, 3117 rows, 1239 padding rows). TTFT 175->184, 179->184, 179->207, 595->611, 603->630, 636->623 ms;
decode tok/s 49.9->45.1, 48.2->44.4, 46.5->42.1, 44.1->39.9, 43.1->39.0, 39.6->37.8 (4% to 10% slower).
Tokens equal B0 for 512/128; others diverge (first diff 71 or 160).
E rerun with ANE-only buckets started (ratios 0.5, 1.0, 0.25): results/opt/e_L14_r*_aneonly.
E rerun with ANE-only buckets (layer 14 o_proj, default/offload engine), done 00:27. TTFT ms / decode tok/s, B0 -> E:
- ratio 0.25: 779->801/34.9->32.5, 820->810/34.2->32.8, 815->833/32.8->29.2, 1456->1511/32.1->29.2, 1455->1482/31.7->30.4, 1477->1484/31.9->29.7
- ratio 0.5: 761->768/39.0->37.3, 777->772/39.0->37.2, 784->832/36.2->32.0, 1529->1575/29.7->28.4, 1586->1658/28.8->25.5, 1666->1632/28.0->26.2
- ratio 1.0: 784->821/30.8->29.3, 839->825/30.6->29.8, 818->835/29.5->26.9, 1525->1757/30.2->21.8, 1529->1529/30.8->29.2, 1486->1503/31.4->29.1
Decode 2% to 12% slower at every ratio (one outlier 28%); TTFT within noise. Tokens never equal B0 (first diff at token 34 for in128, 2 for in512).
B ANE-only rerun started 00:43 (14:4:overlap:fine, 14:16:overlap:fine): results/opt/b_*_aneonly.

## 14. Native ANE path and fused experts (01:00 to 04:10)
New code: ane/swift/anebridge.swift (C ABI over Core ML; zero-copy fp16 input, output into caller buffer, GIL released
because ctypes drops it), optimizations/ane_native.py (NativeModel, FlexModel, build_fused, build_fused_q4),
optimizations/b_fused.py (B with one fused Core ML call per layer, enumerated row buckets, native call, many layers).
- Per-call cost (results/ane/overhead): one expert on the ANE has a ~0.27 ms floor even from native Swift. Python
  coremltools adds ~0.03 ms at 2 rows and ~0.4 ms at 256 rows (0.76 vs 0.35 ms). A trivial y=x*1 model is planned on
  the CPU and takes 0.02 to 0.05 ms, so the floor is ANE dispatch, not Core ML bookkeeping.
- Fused experts (results/ane/fused, results/ane/q4): one call for E experts. 16 experts x 16 rows 3.0 ms; x 64 rows
  3.4 ms; x 128 rows 3.85 ms. ~0.19 ms per expert at small row counts = fp16 weight streaming at ~63 GB/s:
  the ANE is weight-bandwidth bound.
- 4-bit weights on the ANE (Core ML constexpr_blockwise_shift_scale, offset=-bias/scale in fp16): same speed as fp16
  (Core ML seems to expand weights at load), error vs exact 0.13% (fp16 weights 0.11%, GPU bf16 path 0.4 to 0.7%).
  So no bandwidth saving from 4-bit on this stack.
- Fair GPU baseline (results/ane/q4/gpu_gather_fair.json): gather_qmm sorted, one dispatch per projection:
  16 experts x 64 rows 1.97 ms, x 128 rows 3.30 ms; 128 experts x 16 rows (one 256-token chunk layer) 5.6 ms.
  MLX's sorted fast path only engages at larger sizes (4 x 64 rows: 4.2 ms both ways). ANE fused never beats it.
  (The first fused_bench gather_qmm numbers at 16 experts used unsorted ids with sorted_indices=True: invalid.)
- Hardware concurrency, native path (results/ane/hw_concurrency): GPU layer-chunk loop 5.42 ms/call alone, 6.97 ms
  with ANE running; ANE 16x64 fused 3.30 ms alone, 4.78 ms with GPU running (both reps identical). GPU keeps 78%,
  ANE 71% of solo throughput: 1.49x combined work. Section 8's loss was host-side (Python), not hardware.
- ANE idle wake-up (results/ane/idle_wake.json): 8x128 fused call 2.0 ms back-to-back, ~5.4 ms after >= 50 ms idle;
  pinging another model first does not help.
- Model switching (results/ane/model_switch.json): round-robin over 1..10 resident ANE models: 1.56 to 1.59 ms each,
  no switching cost when nothing else runs.
- B-fused in FreeToken, layer 14, overlap (results/opt/bfused_L14_top{16,8,4}_overlap_w, _t): ANE side per prefill
  chunk 10 to 28 ms vs GPU remainder 3 to 8 ms; ANE call time in-engine varies 4.3 to 31 ms for the same shape
  (first chunk of each request slowest). TTFT: top16 +3% to +19%, top8 +0% to +11%, top4 -1% to +11%; decode
  unchanged (+/-2%). Never faster than B0.
- B-fused over 10 layers x 6 experts (~0.7 GB fp16 on the ANE): TTFT 11 to 37 s (B0 0.18 to 0.56 s); single ANE calls
  150 to 1490 ms; swap 1.97 GB used. Standalone switching is free, so this is memory pressure (resident engine + ANE
  weights on 24 GB). Test with 10 layers x 2 experts running.
- 10 layers x 2 experts (results/opt/bfused_10L_top2_overlap): no collapse (ANE call median 3.3 ms, max 50 ms) but
  TTFT 178->205, 179->203, 179->329, 577->741, 580->709, 600->714 ms; decode unchanged. Confirms the 10x6 collapse
  is memory, and that B still loses: the GPU time removed per layer (~1 ms) is smaller than what is added (host
  packing/combine, join on the slower ANE side, ANE wake-up after idle).

## 15. Benchmark prompts make the model degenerate; D feasibility measured (04:10 to 04:36)
- The 6 benchmark prompts are raw document text (results/prompts_sweep2.json, no chat template). On them the
  instruction-tuned model produces repetitive / degenerate text, e.g. in512 B0 output "|-ization-ization-...".
  mlx_lm's own Gemma 4 implementation does the same on the same prompts (results/ref/mlx_lm_greedy.json; first
  tokens "|- most little-" match FreeToken's offload-engine B0), and answers normally with the chat template. So it is
  model behaviour on raw text, not a FreeToken bug. Timing is unaffected (ignore_eos, fixed lengths), but any
  token-content metric (D acceptance) must not use these outputs.
- D drafter: Gemma 3 270M-it (mlx-community/gemma-3-270m-it-bf16, 872 MB in models/). Same vocab ids for all text
  tokens (255,938 of 262,144 ids identical; turn markers 105/106 identical; 19 special ids differ).
- Acceptance, greedy exact simulation (bench/d_acceptance.py). On the degenerate benchmark outputs: first draft token
  matches 91%, 6.0 tokens per verify at k=8 (inflated by repetition; results/d/d_acceptance_rawprompts_runs.json).
  On 4 chat-formatted requests, target outputs from mlx_lm (stand-in, results/d/chat_targets.json):
  first-token match 52%, 72%, 54%, 61%; tokens per verify at k=1: 1.50, 1.71, 1.50, 1.57; at k=4: 1.91, 2.75, 1.98, 2.29.
- Verify cost grows ~linearly with tokens (MoE: T tokens touch up to 8T experts). mlx_lm stand-in, context 512:
  T=1 23.2 ms, 2 31.5, 3 40.8, 4 52.6, 5 63.1, 9 98.5 (results/d/verify_cost_mlx_lm.json). Context 128 similar.
- Drafter cost: GPU (MLX) 5.2 to 5.5 ms per token. ANE proxy (ane/draft_proxy_ane.py, weights of the 270M shape,
  no attention so a lower bound): body 2.9 ms at 8 or 16 padded rows on the ANE; LM head (640x262144) is planned on
  the CPU, 4.3 ms. So an ANE drafter costs >= 7.2 ms per token, slower than the GPU drafter.
- Predicted decode speedup (bench/d_model.py, results/d/d_model.json), best k for each request is k=1:
  GPU drafter serial 0.95x, 1.08x, 0.94x, 0.99x; free fully hidden drafter (upper bound) 1.10x, 1.26x, 1.10x, 1.16x.
- Conclusion for D: even a free drafter gives at most ~1.1 to 1.26x, because verifying k+1 tokens on this MoE costs
  ~(1 + 0.35k) decode steps; an ANE drafter is slower than a GPU one (LM head falls to CPU). End-to-end speculative
  decoding in FreeToken remains blocked (no multi-position logits / KV rollback), so these are predictions from
  measured parts, not a measured end-to-end result.

## 16. C with native fused B; energy; matched GPU vs ANE work (04:36 to 05:05)
- C4 with b_fused (results/opt/c_bfused_L14_top4, _top8; order B0, opt, opt, B0): req2 TTFT B0 672/676 ms vs
  top4 744/735, top8 B0 676/713 vs 756/766; aggregate tok/s 44.8/44.7 vs 41.4/41.2 (top4), 44.9/44.2 vs 40.7/40.7
  (top8); req1 max ITL during req2 prefill 140/142 vs 148/146 (top4). Worse than B0, like the Python version.
- Energy (ane/energy_join.py; powermetrics GPU Power / ANE Power, 500 ms samples fully inside each window, rails only,
  DRAM not included). Matched work = same 16 layer-14 experts, same rows, GPU 4-bit sorted gather_qmm vs ANE fp16 fused:
  16x64 rows: GPU 1.96 ms/call 13.3 to 13.5 W, 25.8 to 26.6 mJ per 1k expert-rows; ANE 3.30 ms/call 4.1 W, 13.5 to 13.6.
  16x128 rows: GPU 3.29 ms/call 16.5 to 16.7 W, 26.9 to 27.4 mJ/1k; ANE 3.81 ms/call 5.4 W, 10.3 mJ/1k.
  Both together, same shapes: 16x64 GPU 448k + ANE 230k = 678k expert-rows/s vs 515k GPU alone (+32%);
  16x128 GPU 557k + ANE 372k = 929k vs 613k GPU alone (+52%). Results: results/ane/hw_concurrency_matched_{64,128}.
- So at kernel level the ANE is ~2 to 2.6x more energy-efficient for expert FFNs and adds 32 to 52% throughput when
  run beside the GPU. Inside FreeToken this did not turn into speed (sections 14, 15): host packing/combining,
  join waiting for the slower side, ANE wake-up after idle, memory pressure, and only one layer (or few experts) moved.

## 17. Sustained split, prefill expert share, cold start (05:00 to 05:15)
- Sustained fixed work (ane/sustained_split.py; 50,000 units of 16 layer-14 experts x 128 rows; order GPU, split, GPU,
  150 s idle between; results/ane/sustained/): GPU only 176.0 s and 179.1 s (284.1, 279.1 units/s); GPU + ANE pulling
  from one queue 115.8 s (431.8 units/s; GPU 29,191 units, ANE 20,809): 1.53x throughput, 35% less wall time.
  GPU+ANE rail energy (powermetrics, 500 ms samples): 52.6 and 51.8 mJ/unit GPU only vs 36.3 mJ/unit split (-30%).
  GPU clock first third -> last third: 1373 -> 1233 MHz and 1366 -> 1199 (GPU only), 1356 -> 1102 (split).
- Share of prefill spent in routed experts (optimizations/prof_no_experts.py: experts return zeros during prefill;
  PROFILING ONLY, output invalid; results/opt/prof_no_experts_prefill): TTFT 191->69, 195->68, 191->70 ms (in128),
  692->261, 703->271, 820->283 ms (in512): routed experts are 63% to 65% of TTFT. Amdahl bound for B with the
  measured 1.53x combined expert throughput: TTFT x 0.77 (1.29x faster), if integration were free.
- Cold start inside FreeToken: serial B-fused (results/opt/bfused_L14_top4_serial) shows the first ANE call of each
  request takes 13.5 to 30.9 ms while warm calls take 2.3 to 7 ms (GPU idle during the call). Prewarm hook (layer 0
  starts a background small call on every fused model at the start of each prefill; results/opt/
  bfused_L14_top4_overlap_prewarm): spikes gone (warm-up 7.7 to 24.7 ms in the background), TTFT 175->189, 177->187,
  178->190, 580->607, 584->616, 601->634 ms (+5% to +8%, was up to +11% without). Still slower than B0: during overlap
  each ANE call takes 10.4 to 15.8 ms in-engine vs 4.5 ms for 4x the work in the standalone concurrency test, so the
  remaining loss is ANE+GPU interaction inside the engine (cause not isolated: candidates are GIL re-acquire after the
  call while the main thread runs Python, and heavier GPU memory traffic in the real forward).

## 18. Split crossover by rows per expert (08:06 to 08:10)
Matched GPU vs ANE work, 16 layer-14 experts, results/ane/hw_concurrency_matched_{32,256} (plus 64, 128 from sec. 16).
Expert-rows/s, GPU alone -> GPU + ANE together (sum), 2 reps:
- 32 rows: 394k / 380k -> 222k + 127k = 348k / 212k + 126k = 338k (-12%: GPU loses ~45% while the ANE runs).
  ANE alone 167k; energy GPU 30.1 to 31.5, ANE 17.3 to 17.7 mJ per 1k expert-rows.
- 64 rows: +32%; 128 rows: +52% (section 16).
- 256 rows: 671k / 666k -> 622k + 413k = 1035k (+54%, both reps). ANE alone 547k; energy GPU 25.3 to 26.4, ANE 10.0 to 10.3.
Rule: splitting expert FFN work between GPU and ANE pays only at >= 64 rows per expert per call; at 32 rows it
loses throughput even though the ANE is still ~1.7x more energy-efficient.

## 19. Larger prefill chunks (08:20)
CHUNK=512 needs SWA 4 and memory_ratio 0.99 (0.96/0.98 fail the budget check: activations 2.02 GiB at 512 chunks).
results/opt/bfused_L14_top8_prewarm_chunk512: B0 itself gets faster with 512 chunks (in512 TTFT 499, 492, 520 ms vs
~580 to 600 ms with 256 chunks in earlier runs). B-fused top8 prewarm: TTFT 174->244, 181->195, 176->214, 499->542,
492->731, 520->559 ms. Under this memory squeeze host packing took 13 to 19 ms and ANE calls 25 to 84 ms per
512-token forward (rows 7086, padding 9298). Larger chunks did not rescue B.

## 20. Root cause of slow in-engine ANE calls, and a fix (08:25 to 10:18)
Ruled out (ANE call stays 2.6 to 4.8 ms standalone in each case): 15 GB resident MLX memory
(results/ane/hw_concurrency_matched_128_hog15), 15 GB + mx.set_wired_limit(16.8 GB) like FreeToken
(results/ane/gap_pattern_hog15_wired.json), gaps filled with GPU work up to 50 ms (results/ane/gap_pattern.json),
persistent worker thread instead of a new thread per call (results/opt/bfused_L14_top8_prewarm_persist: no change),
switching enumerated shapes (results/ane/flex_alternate.json), fresh vs reused input buffers
(results/ane/input_buffer_reuse.json). Inside the FreeToken process with FreeToken's own layer-14 expert kernel
(optimizations/probe_ftgpu.py, results/ane/probe_ftgpu.json): GPU 6.0 -> 7.2 ms, ANE 1.98 -> 3.7 ms when concurrent,
i.e. normal overlap. Sleep gaps of 20 to 50 ms do slow the ANE (8.4 ms vs 3.8 ms).
Conclusion: in real prefill the layer-14 ANE model gets one call per forward, 100 to 300 ms apart, and pays the
wake-up cost each time. Fix "jitwarm": layer L-2's expert block starts a small call on layer L's ANE model just
before it is needed (results/opt/bfused_L14_top8_jitwarm, with prewarm too): ANE call per forward 3.8 to 8.0 ms
(was 14 to 26 ms), TTFT 171->179, 173->176, 174->182, 543->568, 543->562, 559->560 ms (+0.2% to +5%, best B so far),
decode unchanged. Still not faster: the ANE side (4.4 to 11.5 ms) is longer than the GPU remainder (3.4 to 6.8 ms),
so top-8 is too much work for the ANE; next step would be top-4/top-6 with jitwarm, and more layers with jitwarm.

## 21. Balanced B with jitwarm, multi-layer, and a sync-only control (10:28 to 10:41)
(Machine increasingly throttled after ~10:30: B0 in128 TTFT drifted 171 -> 210 to 225 -> 299 to 385 ms.)
- Layer 14, jitwarm + prewarm (results/opt/bfused_L14_top{4,6}_jitwarm). top4: per-forward GPU 5.98 ms, ANE 4.38,
  wall 6.97 (ANE side now shorter than GPU side); TTFT 171->176, 174->176, 174->179, 542->554, 543->557, 577->559 ms
  (-3% to +3%: parity). top6: GPU 6.15, ANE 6.13, wall 7.81; TTFT 177->181, 182->181, 190->195, 614->635, 626->634,
  673->680. Decode unchanged in both.
- 3 layers (14,17,20) x 4 experts: TTFT 210->234, 211->249, 792->845, 818->872, 895->930 (+4% to +18%); ANE per forward
  median 13.4 ms (max 22.5). 6 layers (5..20 step 3) x 4: 218->260, 225->258, 222->355, 834->921, 884->963, 1018->1005;
  ANE median 9.8 ms (max 96); swap 2.2 GB.
- Control (optimizations/sync_control.py: B's wrapping and host syncs, zero experts moved, all on GPU):
  6 layers: TTFT 221->238, 211->230, 212->239, 829->886, 855->958, 1055->984 ms (+8% to +12% on 5 of 6).
  1 layer: 385->305, 299->299, 305->317, 935->1063, 943->1055, 932->959 (too throttled/noisy to read).
  So much of B's multi-layer loss is the per-layer host synchronization (routing ids and hidden state to the CPU
  drain MLX's lazy GPU pipeline), not the ANE. A B that wins needs the ANE inputs without a host round trip
  (e.g. GPU-side gather into a shared buffer), which Core ML's API does not offer here.

## 22. Gather combine, per-request energy, A/A noise test (11:09 to 11:25)
- Gather-based combine (B_GATHER=1: table [GPU rows; ANE rows; 0] gathered to (T,k,D), weighted sum; no scatter-add).
  Control 6 layers rebuild+gather (results/opt/sync_rebuild_gather_6L): TTFT 174->190, 175->190, 177->200, 559->643,
  562->656, 587->655 (+9% to +17%); tokens now EQUAL B0 on all 6 workloads (combine order matches FreeToken's).
  B-fused 6L top4 jitwarm gather: 179->217, 182->217, 189->254, 706->818, 721->881, 866->962. L14 top4 jitwarm gather
  (machine hot, B0 in128 293 ms): 178->292 (warm-up artefact), 293->291, 294->300, 898->1012, 909->972, 916->945.
  Not better than scatter-add. Separate control (sync_only_6L, FreeToken's own kernel + same host round trips):
  TTFT 172->180, 175->178, 175->184, 547->569, 546->567, 566->572 (+2% to +5%), vs rebuild path +3% to +14%
  (sync_rebuild_6L_b). So B's rebuilt GPU path (method.gather on sorted pairs) costs more than the syncs.
- Per-request GPU+ANE rail energy (bench/request_energy.py, results/opt/request_energy.json): paired differences
  -9% to +22% with no consistent sign, ANE power unresolvable at 500 ms sampling (0.00 to 0.03 W). Inconclusive.
- A/A noise test (optimizations/null_opt.py, results/opt/null_aa_{1,2,3}; B0 vs B0, same harness): run 1 (cool, B0
  in128 173 ms): all TTFT and decode differences within +/-1%. Runs 2 and 3 (hot, in128 203 to 311 ms): TTFT -5.3% to
  +16.1% (in512/128: +13%, +16%), decode -4.9% to +5.2%. Over all 18 pairs: |TTFT diff| p90 12.8%, |decode| p90 2.7%.
  Consequence: single paired differences below ~13% TTFT / ~3% decode measured while hot are not distinguishable from
  noise; cool-machine runs resolve ~1 to 2%. Runs in sections 14, 21 and 22 after ~10:30 were partly hot.

## 23. Cooled reruns (4 min idle before each run; 11:31 to 11:56; results/opt/cool_*)
- A/A (cool_null_aa): TTFT 172->173, 175->174, 176->176, 557->554, 559->566, 584->574; decode within +/-1%.
  Cool noise floor: TTFT +/-1.7%, decode +/-1%.
- B-fused L14 top4 prewarm+jitwarm: TTFT 173->178, 176->179, 177->182, 574->598, 581->602, 621->600
  (+2% to +4% on 5 of 6, -3% on 1); decode within noise. Slightly slower than B0, just above the noise floor.
- Sync-only control, 6 layers: 173->178, 191->179, 186->193, 584->622, 587->628, 599->611 (+3% to +7% on 5 of 6).
- B-fused 3 layers top4 prewarm+jitwarm: 175->206, 179->204, 178->208, 588->695, 590->682, 625->701 (+12% to +18%):
  clearly worse, beyond noise.
- A2 skip L14 e40 (ANE-only buckets): decode 51.3->46.9, 50.0->46.2, 48.2->44.6, 46.4->42.5, 45.4->41.6, 43.3->40.3
  (-7% to -9%), TTFT +0% to +14%. Confirms A is slower, beyond noise.

## 24. Keep-alive (teammate's suggestion: keep the ANE active), cool machine (11:59 to 12:19; results/opt/ka_*)
b_fused "keepalive": a daemon thread pings the layer's fused ANE models (smallest bucket) every 3 ms while armed;
layer 0 re-arms it for 0.6 s on every prefill forward, so it stops during decode. "keepalive_tiny": pings a tiny
separate ANE model instead. 4 min idle before each run. Per prefill forward medians (GPU remainder / ANE side /
ANE call / wall), and TTFT B0 -> opt:
- L14 top4 keepalive: 6.76 / 5.16 / 4.22 / 7.92 ms (966 pings); TTFT 176->180, 175->179, 175->182, 564->589,
  569->608, 588->597 (+2% to +7%).
- L14 top4 keepalive_tiny: 6.61 / 10.14 / 7.96 / 12.21 ms; TTFT 174->179, 177->179, 178->199, 558->590, 560->593,
  584->606. Pinging a different model does not keep the real model warm (consistent with log §14).
- 3 layers top4 keepalive: 6.81 / 6.47 / 4.72 / 8.81 ms; TTFT 175->211, 178->187, 179->203, 558->620, 561->619,
  585->637 (+5% to +21%). Compare jit warm-up on 3 layers (cool_bfused_3L_top4_jitwarm): ANE call 12.43 ms,
  TTFT +12% to +18%. Keep-alive keeps every layer's ANE call at warm speed.
- 6 layers top4 keepalive: 6.43 / 6.18 / 4.66 / 8.38 ms; TTFT 176->225, 178->195, 179->301, 569->674, 571->671,
  603->675 (+10% to +68%).
Reading: keep-alive solves the ANE-side latency (warm calls on all layers; ANE side no longer longer than the GPU
side), but TTFT still rises with the number of layers touched, matching the controls (host syncs + rebuilt GPU path,
log §21 to §23). Decode unchanged throughout. Keep-alive costs ANE power while prefill runs (not measured per request).
