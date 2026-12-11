# Can the Apple Neural Engine speed up Gemma 4 26B-A4B inference? (CSE 291A project report)

Date: 2026-12-10 (night 3 and day 4 results added). Machine: MacBook Air (fanless), Apple M5 (Mac17,3), 24 GB, macOS 27.0, MLX 0.32.3, Xcode CLT.
Engine: FreeToken-metal at commit 46185bb, unmodified; all our code wraps it at runtime from `optimizations/`.
Model: `gemma-4-26b-a4b-it-4bit` (MLX affine 4-bit, group 64; 30 layers, 128 experts, top-8 routing, hidden 2816,
expert FFN 704). Every number below comes from a file under `results/`; the running log with all raw numbers and
timestamps is `results/night2_log.md` (sections are cited as "log §N"). Figures: `reports/figures/`
(regenerate with `uv run --with matplotlib python reports/make_figures.py`).

## 1. Executive summary
- **At the kernel level the ANE helps.** On identical expert-FFN work (16 experts of layer 14), running the GPU
  (4-bit) and the ANE (fp16, all experts fused into one Core ML call) at the same time gives **+32% to +55%**
  more expert work per second than the GPU alone when each expert gets >= 64 rows; with 32 rows it **loses 11%**.
  The ANE uses **1.7x to 2.6x less energy** per expert-row. A 3-minute sustained run of fixed work finishes
  **1.53x faster with 30% less GPU+ANE energy** (Fig. 1, 2; log §16 to §18).
- **Inside FreeToken none of the five optimizations made a request faster.** The closest is B (prefill experts on
  the ANE): at parity to +4% TTFT on one layer on a cool machine; worse on more layers. Decode-side ideas (A, E) are
  7% to 12% slower; C makes the second request's TTFT 6% to 13% worse.
- **D (speculative decoding with an ANE drafter) is the one place the ANE measurably helps end to end** (night 3,
  section 10, Fig. 11). We built Gemma 3 270M as a single Core ML call that runs fully on the ANE (2.7 to 2.9 ms per
  step int8, same draft match as bf16, about a third of the GPU drafter's energy). In the same speculative loop on
  the real 26B model (k=1), the ANE drafter beats a GPU drafter on every prompt: **0.93x to 1.17x vs 0.87x to 1.06x**.
  Inside FreeToken it gives **1.05x to 1.15x decode on the team's 6 workloads** (optimistic: raw-text prompts give
  repetitive output, 83% to 98% of drafts accepted; tokens not identical to FreeToken's), but only **0.87x to 1.03x
  on chat prompts**, because our eager decode loop is 12% to 16% slower than FreeToken's own overlapped loop.
  k=2 and a confidence gate are worse than k=1.
- **Day 4 (team request): a lower-level ANE interface and CPU-free GPU-ANE sync both work in isolation** (section 11,
  Fig. 12). Through ANEForge (direct ANE dispatch, no Core ML) the same experts run 0 to 6% faster alone, and GPU + ANE
  together give **+74% to +76%** more expert work than the GPU alone at 128 to 256 rows (Core ML: +50% to +53%). We
  also built the GPU -> ANE -> GPU handoff on Metal shared events with no CPU in the loop: **9% to 23% less time per
  handoff**, all outputs correct. Inside FreeToken the ANE part of one layer gets 20% to 26% faster, but the layer is
  still 4% to 9% slower than FreeToken alone. We then wired the event sync into FreeToken with an MLX C++ extension
  (MLX and FreeToken unmodified): one split layer reaches parity with FreeToken, but end to end TTFT stays ~5% worse
  with every variant, because the ANE's share is too small to pay for keep-alive and GPU contention.
- **Why, measured:** (1) decode gives each expert 1 token, below the ANE's useful size, and Core ML silently runs
  1 to 2 row inputs on the CPU; (2) each ANE call costs >= 0.27 ms; (3) the ANE slows down ~2.5x after idling, which
  hit every in-engine call until we added warm-up / keep-alive calls (they fix it); (4) every layer we touch forces a host synchronization that
  drains MLX's GPU pipeline (+2% to +7% TTFT on 6 layers with no ANE work at all); (5) re-building the GPU part of
  the experts outside FreeToken's fused kernel costs more than the ANE saves; (6) fp16 copies of weights on a 24 GB
  machine cause swapping beyond ~0.7 GB.
- **Ceiling:** routed experts are 63% to 65% of prefill time; with the measured 1.53x combined expert throughput,
  a perfect integration would bound TTFT at ~1.29x faster.

Figures (`reports/figures/`): Fig. 1 `split_vs_rows.png` (GPU vs ANE vs both by rows per expert);
Fig. 2 `sustained_split.png` (3-min fixed work); Fig. 3 `d_speedup.png`; Fig. 4 `verify_cost.png`;
Fig. 5 `ane_gap.png` (ANE wake-up); Fig. 6 `in_engine_results.png` (all cool in-engine runs vs the A/A noise band);
Fig. 7 `prefill_expert_share.png` (B's ceiling). Day 3 (`reports/make_figures_day3.py`): Fig. 8 `b_ftsplit_sweep.png`
(B on FreeToken's own kernels, one layer); Fig. 9 `d_drafter_cost.png` (drafter on GPU vs ANE); Fig. 10
`idle_cpu_side.png` (the post-idle slowdown is the CPU side; revises Fig. 5's reading); Fig. 11 `d_night3_e2e.png`
(night 3: ANE vs GPU drafter, and the ANE drafter inside FreeToken); Fig. 12 `d4_aneforge_pingpong.png` (day 4: ANEForge vs
Core ML beside the GPU, and the event ping-pong).

## 2. Objectives and team decisions
Spec: `initial_prompt.md`. Five ideas: A experts on the ANE, B prefill on the ANE / decode on GPU, C ANE prefill of
one request concurrent with GPU decode of another, D speculative decoding with an ANE draft model, E splitting one
matmul between GPU and ANE. Team decisions (override the spec): only the 6 smallest workloads (input 128 or 512 x
output 128, 256, 512), concurrency 1, 1 run per configuration, each optimization alone, no combinations.

## 3. Environment, baseline and harness
- **FreeToken's default Metal attention is wrong on this M5** (its own attention tests fail; max row error 1.15 vs
  tolerance 0.0078; output is gibberish). mlx-lm on the same checkpoint is correct. All valid runs use
  `EngineConfig(attention_backend="mlx")` (log §5).
- **Thermal throttling:** fanless; GPU 1532 MHz to ~830 MHz within ~3.5 min of full load (log §2).
- **Two engine configurations.** Default ("offload": experts streamed from SSD, the only config that fits the default
  memory budget): in128 TTFT ~0.83 s, decode ~32 tok/s (`results/baseline_b0_mlx/c1/summary.md`, 14 reps).
  "Resident" (fused experts, prefill chunks 256, SWA pool 3): in128 TTFT ~0.17 s, in512 ~0.55 to 0.6 s, decode
  ~42 to 51 tok/s. A, B, C use resident (they need resident expert banks); E uses default. Every comparison is
  B0 vs optimization in the same process and engine config, order alternated per workload (`bench/opt_bench.py`).
- **Noise (A/A test, B0 vs B0, log §22, §23):** on a cool machine paired TTFT differences are within +/-1.7% and
  decode within +/-1%; on a hot machine TTFT differences reach +16% and decode +/-5%. Final comparisons (log §23)
  were rerun after 4 minutes of idle each.
- **Benchmark prompts** are raw document text; the instruction-tuned model produces repetitive text on them (mlx-lm
  does the same, log §15). Timing is unaffected (fixed output lengths); content metrics (D) use chat prompts instead.

## 4. What the ANE is like (measured on this M5)
| Question | Answer | Evidence |
|---|---|---|
| Can Core ML represent MLX 4-bit weights exactly? | No: Core ML 4-bit rounds 24.8% of weights; fp16 dense rounds 0.0013%. All ANE work uses fp16 (secondary experiment). | log §3 |
| Where does Core ML run small inputs? | On the CPU for 1 to 2 rows (and some 4 to 32 row down_proj shapes), silently. Must check the compute plan per shape. | log §4, §13 |
| Fixed cost of one ANE call | ~0.27 ms even from native Swift; Python coremltools adds up to 0.4 ms at 256 rows | log §14 |
| What limits ANE expert throughput | fp16 weight bandwidth (~63 GB/s); 4-bit Core ML weights are no faster | log §14 |
| Does fusing many experts into one call help? | Yes: 16 experts x 16 rows in one call 3.0 ms vs ~4.4 ms as 16 calls | `results/ane/fused` |
| Do GPU and ANE overlap in hardware? | Yes with a native driver: each keeps 71% to 78% (prefill-size work); Python-only driving showed no overlap because of the GIL | log §8, §14 |
| Combined throughput vs rows per expert | 32 rows -11%, 64 +32%, 128 +53%, 256 +55% (Fig. 1) | log §16, §18 |
| Energy per expert-row | ANE 10 to 18 mJ per 1k rows vs GPU 25 to 31 | log §16, §18 |
| Idle behaviour | 2.2x to 2.7x slower call after >= 20 to 50 ms idle; gaps filled with GPU work do not hurt (Fig. 5). Day 3: this is mostly the CPU side, since keeping one CPU core busy removes it in isolation (Fig. 10); inside the engine a spinning core made everything slower, so it is an explanation, not a fix | log §14, §20; day3_log §10 |
| Model switching | 1 to 10 loaded models round-robin: no cost | log §14 |
| Faster layout? (day 3) | 1x1 conv with per-expert channel slices: -15% to -27% at 256 rows (rows-first input, transposed inside the model) | `results/day3/conv_layout*.json` |
| Compressed weights? (day 3) | Read directly by the ANE only in the conv form. int8 per channel: -19% to -39%, 1.46% error; coarse 4-bit LUT faster but 17% error; exact 4-bit block LUT is planned on the CPU | `results/day3/compressed_*.json`, `lut_exact.json` |
| Memory | fp16 weight copies compete with the 4-bit model on 24 GB; 10 layers x 6 experts (~0.7 GB) caused 11 to 37 s TTFT | log §14 |

## 5. The optimizations
### A. Experts on the ANE (decode and prefill), `optimizations/a2_ane_expert.py`
One expert of one layer (L14 e40, the hottest) runs on the ANE; the GPU computes the other 7 of 8 pairs per token
from FreeToken's own MoE pieces ("skip" mode). Only shapes the compute plan puts fully on the ANE are kept
(1-row decode inputs padded to 2). Cooled result (log §23): decode **-7% to -9%** on all 6 workloads, TTFT +0% to
+14%. A GPU-only control with the same split also changes tokens, so the token drift is summation order, not the ANE
(layer outputs agree to 0.2% to 0.6% rel RMS, log §9). Reason it loses: at decode each expert gets 1 token, below
the ANE's useful size; every call costs >= 0.27 ms plus host transfer, more than the GPU work removed.

### B. Prefill experts on the ANE, decode on the GPU (partial), `optimizations/b_prefill_experts.py`, `b_fused.py`
Attention and KV stay on the GPU (moving them is the documented blocker for full B); during prefill the top-N experts
of chosen layers run on the ANE and are removed from the GPU work. Iterations (log §11, §14, §17, §20, §21, §23):
1. Python, one Core ML call per expert: TTFT +9% to +29%.
2. Native Swift bridge + all experts of a layer fused into one call + overlap with the GPU: TTFT 0% to +19%.
3. Prewarm on each request: removes 13 to 31 ms cold starts; +5% to +8%.
4. Just-in-time warm-up two layers before use: in-engine ANE call 14 to 26 ms -> 3.8 to 8 ms; best result,
   cool machine, layer 14, top-4 experts: **TTFT +2% to +4% (one workload -3%), decode unchanged**.
5. Keep-alive (team suggestion): a background thread pings each layer's ANE model every 3 ms during prefill.
   ANE calls stay at warm speed on every layer (3 layers: 4.7 ms vs 12.4 ms with the jit warm-up), and the ANE side
   is no longer the slower side. Pinging a tiny separate model does not work (warmth is per model). TTFT: 1 layer
   +2% to +7%, 3 layers +5% to +21% (jit warm-up: +12% to +18%), 6 layers +10% to +68% (log §24).
6. More layers in general: 3 layers +12% to +18% (jit warm-up); 6 layers worse. Controls show why: host syncs alone on 6 layers +3% to +7%;
   the rebuilt GPU path +3% to +17%. A gather-based combine (no scatter-add) did not help, but makes the control's
   tokens identical to B0.
7. Larger prefill chunks (512): B0 itself gets faster (in512 TTFT ~500 vs ~580 ms) but needs memory_ratio 0.99 and
   B gets worse under the memory squeeze (log §19).
8. Day 3, "FTSplit" (`optimizations/b_ftsplit.py`, results/day3_log.md §4 to §6): removes the rebuilt GPU path
   entirely. Experts are re-ranked so the ANE's experts sort last, FreeToken's own moe_align / sorted gather /
   moe_combine run unchanged on the GPU head, and the ANE fills the tail rows. Hot experts get several slots in the
   fused ANE model so calls are not padded to the hottest expert (padding had doubled the ANE work). One-layer
   tests (layer 14, real weights, 256 and 512 token chunks): never faster than FreeToken; best is top 6 experts
   in 8 slots with int8 conv weights, +2.3% at 512 tokens (layer error 0.75%). The same split with NO ANE work
   (tail rows zero) is only about 2% faster than FreeToken, so this design's ceiling is a few percent. Reasons:
   GPU expert time drops little when hot experts are removed (moving 26% of rows saves ~1 ms of 9), GPU and ANE
   slow each other by 10% to 20% (GPU) and ~40% (ANE) when overlapped, and the split adds ~1.3 ms per layer.
   End-to-end runs are queued for night 3 (`bench/night3_queue.sh`). Fig. 8.
Ceiling (log §17): routed experts are 63% to 65% of TTFT, so at the measured kernel-level speedup B could reach
~1.29x faster TTFT only if synchronization and the rebuilt GPU path cost nothing.

### C. ANE prefill of request 2 while request 1 decodes on the GPU, `bench/c_interference.py`
Request 2 (in512) arrives while request 1 (in128, 256 new) is decoding; request 2's prefill experts use B.
Python B: request 2 TTFT 1011 vs 956 ms (+6%), request 1's worst stall unchanged (181 vs 180 ms). Native fused B:
TTFT +9% to +13%, aggregate tok/s -7% to -9% (log §16). Full C (a complete prefill on the ANE independent of the GPU)
is blocked like full B.

### D. Speculative decoding, `bench/d_acceptance.py`, `d_verify_cost.py`, `d_model.py`
FreeToken has no speculative decoding, and adding it needs multi-position logits and KV rollback (blocker). Google's
official drafter for this model needs the target's hidden states and shared KV (blocker). We measured the pieces
instead, with Gemma 3 270M as drafter (same token ids as Gemma 4 for every text token):
- Acceptance on 4 chat prompts: first draft token correct 52% to 72%; tokens per verify step 1.5 to 1.7 at k=1,
  1.9 to 2.75 at k=4 (Fig. 3).
- Verify cost grows ~linearly with tokens because each extra token routes to up to 8 more experts: 1 token 23.2 ms,
  2 31.5, 5 63.1, 9 98.5 (mlx-lm stand-in; Fig. 4).
- Drafter: 5.3 ms/token on the GPU; on the ANE >= 7.2 ms/token (body 2.9 ms; the 262k-vocab LM head is placed on
  the CPU, 4.3 ms).
- Predicted speedup: 0.94x to 1.08x with the GPU drafter, at most 1.10x to 1.26x with a free drafter (k=1 best).
- Day 3 update (results/day3_log.md §7 to §9): the LM head problem is solved by truncating the drafter's vocabulary
  to the 32k most frequent tokens (frequency from a local corpus that excludes the test prompts) and writing it as a
  1x1 conv, the only form the ANE accepts (0.52 ms int8). We then built a complete Gemma 3 270M decode step on the
  ANE (`optimizations/ane_drafter.py`: attention, sliding/full masks, host KV cache passed zero-copy through a new
  multi-input Swift bridge call). Two fp16 fixes were needed: the residual stream exceeds fp16's range (carried / 8)
  and RMSNorm must be max-normalized (subnormal squares are flushed). Result: **2.88 ms per drafted token, fully on
  the ANE, with the same draft match rate as the bf16 GPU drafter** (0.73 / 0.57 vs 0.72 / 0.59 on two prompts),
  vs 5.3 ms for the GPU drafter (Fig. 9). Predicted decode speedup with it (serial, k=1): 1.00x to 1.15x (GPU drafter 0.94x
  to 1.08x); with a ring KV cache for the sliding layers the step is 2.66 ms and the prediction 1.01x to 1.16x. Feeding the
  accepted token and the next one in a single ANE call (2 rows cost the same as 1) and speculating only when the
  drafter is confident raise the prediction to 1.06x to 1.19x (gate tuned on the same data, so optimistic;
  day3_log §12). An end-to-end speculative decoding harness (mlx_lm target as stand-in, ANE or GPU drafter,
  `bench/d_e2e_ane.py`) passed a logic test and ran on night 3 with the 26B target (results below). The FreeToken blocker
  (no multi-position logits, no KV rollback) is lifted at runtime without modifying FreeToken
  (`bench/d_ft_verify.py`): tested on a 6-layer cut of the real checkpoint, its plain path reproduces FreeToken's
  decode tokens exactly and rollback is correct; it ran on the full model on night 3.
Conclusion: for this MoE at batch 1, D's ceiling is small (verify cost grows with draft length), but the ANE is the
better place for the drafter: about 1.8x to 2x faster than the GPU drafter, 3x to 3.7x less energy per drafted token
(11.4 vs 34.1 mJ and 9.7 vs 36.1 mJ in two runs, powermetrics; day3_log §14, §17), and off the GPU.
Measured on the full model (night 3, section 10, Fig. 11): ANE drafter 0.93x to 1.17x vs GPU drafter 0.87x to 1.06x in
the same loop (k=1); inside FreeToken 1.05x to 1.15x on the team's 6 workloads (optimistic) and 0.87x to 1.03x on chat
prompts. The mlx_lm-loop numbers are close to the day 3 prediction (1.00x to 1.15x), mostly a few points lower.

### E. Split one matmul between GPU and ANE, `optimizations/e_partition.py`
Layer 14 attention output projection, ratios 0.1 to 1.0 of output rows on the ANE: decode 2% to 12% slower at every
ratio (ANE-only buckets, log §13); tokens never equal B0. Same reasons as A: decode rows are tiny.

## 6. Correctness
- Unit tests (CPU, no model): `tests/ane/` 5 pass (`PYTHONPATH=optimizations uv run python -m pytest tests/ane`).
- Exact token equality with B0 (spec 13.3) is not reachable for any ANE variant: the ANE computes in fp16 and the
  split changes summation order; a GPU-only control with the same split also diverges. Layer outputs agree to
  0.1% to 0.6% relative RMS. Tokens are reported per run (`tokens_equal`, `first_divergence` in each summary).
  Team decision still open: accept rounding-level agreement or treat all ANE results as secondary.

## 7. Practical rules (each backed by a measurement above)
1. Do not send work with fewer than ~64 rows per expert (or per matrix) to the ANE: below that it loses, and at
   1 to 2 rows Core ML does not even use the ANE.
2. Fuse: put many experts in one Core ML call; the ~0.27 ms per-call floor otherwise dominates.
3. Drive the ANE from native code (or at least release the GIL); Python-driven GPU+ANE has no overlap.
4. Keep the ANE warm, per model: a call after >= 20 to 50 ms idle costs ~2.5x; pinging the same model (keep-alive)
   or a warm-up call just before use fixes it; pinging a different model does not.
5. Count every host synchronization: each layer whose data must reach the CPU drains the GPU pipeline.
6. Budget memory: fp16 copies for the ANE are 4x the 4-bit size; on 24 GB more than ~0.7 GB caused swapping.
7. The ANE is the more energy-efficient processor for expert FFNs (1.7x to 2.6x); if energy or sustained
   (thermally limited) throughput matters more than single-request latency, offloading large batches pays.
8. For MoE models speculative decoding gains little, because verified tokens pull in extra experts.
9. For GPU + ANE at the same time, prefer a direct ANE interface (ANEForge) over Core ML: same speed alone, but it
   keeps 91 to 97% of its throughput beside the GPU (Core ML 69 to 82%). Hand work between them with shared events,
   not CPU waits (9% to 23% per handoff, section 11).

## 8. Failed approaches and limitations
- Full B / full C (attention + KV on the ANE): blocked (no ANE attention/KV transfer); documented, not built.
  End-to-end D in FreeToken was built on day 3 (runtime wrapper, `bench/d_ft_verify.py`) and run on night 3 (section 10).
- Nights 1 to 3 used Core ML for all ANE work. ANEForge was tested on day 4 (section 11); Orion was not tested.
- GPU-ANE event sync was built standalone and inside FreeToken (MLX C++ extension, section 11). It depends on Apple's
  private e5rt runtime and a nanobind version matched to the installed MLX; the e5rt low-latency event option crashed
  and is not used. FreeToken's routing still needs one CPU read of the expert offsets per split layer.
- ANEForge was tried with fp16 weights only (no int8 / compressed weights), on one layer (14) end to end.
- 4-bit weights on the ANE: no speedup (Core ML expands them).
- Multi-layer B: host syncs + rebuilt GPU path + memory pressure outweigh the ANE's help.
- One run per configuration (team decision); differences under ~2% (cool) or ~13% (hot) are not distinguishable.
- Power numbers are GPU and ANE rails from powermetrics at 500 ms; DRAM and CPU are not included.
- Results are for one M5 MacBook Air; other chips may differ.

## 9. Reproduction
From `FreeToken-metal/` with the env in `handoff_to_claude.md` (uv in `.cache/uv-bootstrap/bin`):
- Any optimization on the 6 workloads: `bench/run_opt.sh NAME MODULE "ARG" resident` (set `COOL=240` to idle first).
  Examples: `b_fused "14:4:overlap:prewarm:jitwarm"`, `a2_ane_expert "skip;14:40"`, `null_opt x` (A/A test).
- Kernel-level split: `MATCHED=1 ROWS_ANE=128 uv run --with coremltools python ../ane/hw_concurrency.py MODEL OUT`.
- Sustained split: `uv run --with coremltools python ../ane/sustained_split.py MODEL OUT`.
- Native bridge: `swiftc -O -emit-library ane/swift/anebridge.swift -o .cache/libanebridge.dylib` (built on demand).
- Day 3: ANE drafter / speculative decoding: `optimizations/ane_drafter.py`, `bench/d_e2e_ane.py` (mlx_lm target),
  `bench/d_ft_verify.py` (inside FreeToken; `SET=bench` for the 6 workloads); B on FreeToken's kernels:
  `bench/run_opt.sh NAME b_ftsplit "14:6:8:keepalive:int8" resident`; night 3 queue `bench/night3_queue.sh`,
  summary tables `python3 bench/summarize_night3.py`, figures `reports/make_figures_day3.py`.
- Day 4 (needs `--with aneforge` and ANEFORGE_CACHE / ANEFORGE_CACHE_DIR set inside `.cache`):
  `uv run --with coremltools --with aneforge python ../ane/aneforge_bench.py MODEL OUT.json`;
  ping-pong: build `ane/pingpong/pingpong.mm` with `xcrun clang++ -O2 -std=c++17 -fobjc-arc -framework Foundation
  -framework Metal -framework IOSurface`, run `pingpong PROGRAM_DIR R ROUNDS` on a program emitted by ANEForge;
  engine: `UV_EXTRA="--with aneforge" bench/run_opt.sh NAME b_ftsplit "14:6:8:keepalive:aneforge" resident`.

## 10. Night 3 results (Dec 10, 01:03 to 02:42; full tables in `results/day3/night3_summary.md`)
| Question | Run(s) | Result |
|---|---|---|
| Does speculative decoding with the ANE drafter speed up FreeToken's decode (chat prompts)? | `n3_d_ft_tau0`, `n3_d_ft_tau08` | No. Spec vs FreeToken 0.88, 1.03, 0.93, 0.93x (ungated) and 0.87 to 1.01x (TAU 0.8). Spec is 1.02 to 1.19x faster than our own eager loop, but that loop is 12 to 16% slower than FreeToken's overlapped loop (plain-eager tokens equal FreeToken's in every run). |
| Same on the team's 6 workloads | `n3_d_ft_bench_tau0` | Yes, 1.05 to 1.15x vs FreeToken (49.0 to 51.5 at 128/128, 42.0 to 48.4 at 512/512). Optimistic: the raw corpus prompts make the output repetitive, so 83 to 98% of drafts are accepted. Spec tokens are not identical to FreeToken's (first diff at token 2 to 72; the 2-token verify rounds bf16 differently). |
| ANE drafter vs GPU drafter, same loop (mlx_lm target) | `n3_d_e2e_ane`, `n3_d_e2e_gpu`, `n3_d_e2e_ane_tau08` | The ANE drafter beats the GPU drafter on every prompt. k=1: ANE 0.99, 1.17, 0.96, 0.93x vs GPU 0.91, 1.06, 0.87, 0.90x. Draft cost 2.8 to 3.3 ms per call (ANE) vs 5.7 to 6.6 ms (GPU, sharing the GPU with the target). k=2 is worse everywhere (ANE 0.83 to 0.96x). The TAU 0.8 gate did not help (0.89 to 1.11x). |
| B on FreeToken's own kernels, end to end (chunk 256 / 512, int8 tail) | `n3_ftsplit_*`, `n3_null_c512` | No gain. Decode change within -3% to +2% of B0 in every variant (one +7% cell in int8 c512 is inside the null runs' -4% to +5% spread); TTFT 2 to 9% worse. Chunk 512 alone (null) lowers 512-token TTFT from about 590 to about 510 ms with equal tokens; that is a FreeToken setting, not an ANE effect. |
| Does a spinning CPU core change FreeToken / B? | `n3_null_c256_spin`, `n3_bfused_L14_top4_spin` | No. Both inside the null noise band (decode -5% to +3%). |
| Measurement noise at start / end | `n3_null_c256_a`, `n3_null_c256_b` | Paired B0 vs B0 decode differences of -4% to +5% per workload, tokens equal 6/6 in both. Any single-cell change under about 5% is noise. |

## 11. Day 4: ANEForge and GPU-ANE event sync (team request, Dec 10; log §19, Fig. 12)
The team's reading of our results (Dec 9): in isolation GPU + ANE give up to ~50% more expert throughput and a 3 ms
keep-alive cuts the ANE wake-up from ~12 ms to ~4 ms (both in sections 4 and 5); inside FreeToken the integration
loses because FreeToken normally queues GPU work without waiting, and our ANE path makes the CPU wait for the GPU's
routing, prepare the ANE's input and dispatch it (cause 4 in section 1). Proposed fix: prepare the ANE's inputs on the
GPU in shared memory, with no CPU in the handoff, through a lower-level ANE interface than Core ML (ANEForge or
Orion, listed in the spec), with GPU-ANE synchronization of the "ping-pong" kind. We tested each part.

| Question | Result |
|---|---|
| Does ANEForge (direct e5rt dispatch, no Core ML) run our fused experts faster than Core ML, ANE alone? | Slightly: 0 to 6% faster at 1 to 512 rows per expert (1% slower at 128), and half the numerical error (0.04 to 0.07% vs 0.06 to 0.16%). Both verified on the ANE by powermetrics (ANE 3.6 to 4.1 W, GPU idle). The call is dominated by streaming 190 MB of fp16 weights, not by dispatch, so a lower-level interface cannot gain much here. |
| GPU and ANE at the same time (the Fig. 1 test), Core ML vs ANEForge | ANEForge clearly better: combined expert work vs GPU alone +39 to 50% / +74% / +76% at 64 / 128 / 256 rows (Core ML +30 to 31% / +50% / +53%), two runs each. ANEForge keeps 91 to 97% of its own throughput while the GPU runs, Core ML 69 to 82%. At 32 rows both are noise (-11% to +27%). |
| Can the GPU hand work to the ANE and back with no CPU in the loop? | Yes, built and measured (`ane/pingpong/pingpong.mm`). A Metal shared event is, at runtime, an IOSurfaceSharedEvent, which Apple's private e5rt runtime (the one ANEForge uses) accepts as an ANE op's dependent and completion event; the ANE's buffers are wrapped as Metal buffers with no copy. One GPU command buffer writes the ANE input, signals, waits for the ANE, and reads the output. Round time vs the CPU-mediated handoff (wait, call, wait): -9 to -11% at 1 to 8 rows, -16% at 32, -23% at 128 (3.76 -> 3.36 ms ... 6.47 -> 4.95 ms); 2520 of 2520 rounds correct. |
| ANEForge experts inside FreeToken, one real layer (layer 14, 6 experts, FTSplit) | The ANE part is 20 to 26% faster (3.64 -> 2.91 ms at 256 tokens, 7.09 -> 5.26 ms at 512) and more accurate (rel. RMS 0.26% vs 0.32%), but the layer is still slower than FreeToken alone: +9% at 256 tokens, +4% at 512 (Core ML: +11%, +6%). The ANE work already overlaps the GPU; what remains is the CPU-mediated handoff (sync, copy into the ANE buffer, copy back into MLX). |
| End to end, 6 workloads | No gain, and ANEForge = Core ML end to end. Cool paired runs (`n4_ftsplit_L14_6s8_ka_aneforge_c256_cool` vs `n4_ftsplit_L14_6s8_ka_c256_cool`, 5 min idle before each): TTFT +4% to +6% worse than FreeToken on 5 of 6 workloads (-3% at 512/512) with ANEForge, +5% to +6% (0% at 512/512) with Core ML; decode -4% to +3% for both (noise band -4% to +5%). A first pair on a hot machine (`n4_*` without `_cool`) was too noisy to use (baseline TTFT at 512/512 1.0 to 1.3 s vs 0.6 s cool). The faster ANE part does not show end to end because one layer's experts are a small share and the CPU handoff stays. |
| Event sync inside FreeToken (built on day 4 after review) | Built and working: an MLX C++ extension (`optimizations/ane_handoff/`, nanobind 3.0.0 matching MLX 0.32.3; MLX and FreeToken unmodified) adds one custom MLX op whose GPU code, on MLX's own command buffer, copies the tail rows into the ANE's buffer, signals the ANE, waits for its completion event and hands the ANE's output buffer back as an MLX array. The CPU never waits for the GPU or the ANE (it still reads the expert offsets once per layer, as FreeToken's routing needs). Standalone: bit-exact vs ANEForge run directly; -10% per round at 128 rows. One layer (layer 14, 6 experts): 6.17 ms vs 6.39 ms with the CPU handoff and 5.94 ms for FreeToken at 256 tokens; 8.96 vs 9.17 vs 9.01 ms at 512 tokens (parity with FreeToken), outputs identical to the CPU-handoff path. |
| End to end with event sync | No gain. TTFT +3% to +7% at chunk 256 and 512, decode within noise: the same as the CPU handoff and Core ML (`n4_*_cool`, `n4_*_cool2`). Attribution runs: the split with no ANE work at all costs -1% to +2% (the one routing read is cheap); dropping keep-alive brings the event version to about +3%; the rest is the GPU slowing while the ANE runs beside it. With one layer's top 6 experts on the ANE (29% of that layer's rows) the best case is ~0.6% of prefill time, smaller than these costs. A first event run had a 1.4 s outlier because an ANE program compiled inside a timed request; fixed (compile at setup) and rerun. |

Conclusion: the team's diagnosis is right, and both proposed parts work: standalone and inside FreeToken. A direct ANE interface makes the
GPU + ANE split hold up much better under concurrency (+74 to 76% vs +50 to 53% at 128 to 256 rows), and event sync
removes 9 to 23% of each GPU-ANE handoff; inside FreeToken it brings one split layer to parity with FreeToken at 512
tokens. End to end it changes nothing, because the handoff was not what made B lose: the ANE's share of the work is
too small (best case ~0.6% of prefill with one layer) to pay for keep-alive and for the GPU slowing beside the ANE.
More layers would raise the ceiling (~1.29x for all experts, section 1) but need fp16 copies of more experts, which
swapped on this 24 GB machine (section 8). Decode stays at 1 token per expert, below the size where the ANE helps.
