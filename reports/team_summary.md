# Gemma 4 26B-A4B on the Apple Neural Engine: overnight results (Dec 8 to 9)

Machine: fanless MacBook Air, Apple M5, 24 GB, macOS 27.0, MLX 0.32.3, FreeToken-metal at 46185bb (unmodified;
all our code wraps it at runtime). Workloads: input 128/512 x output 128/256/512, concurrency 1, 1 run each, B0 and
the optimization run in the same process. Full numbers and file paths: `results/night2_log.md` (sections 1 to 17).

## Bottom line
- At the kernel level the ANE is useful: same expert work, ANE uses 2 to 2.6x less energy than the GPU, and
  GPU + ANE together do 32% to 52% more expert work per second than the GPU alone (real hardware overlap).
- Inside FreeToken none of A to E made a request faster. Integration costs (host packing, waiting for the slower side,
  ANE cold start, memory pressure on 24 GB) eat the gain. This is a valid negative result with measured causes.

## Best results
| Result | Numbers | Where |
|---|---|---|
| GPU + ANE split of expert FFN work, sustained ~3 min | 1.53x throughput (115.8 s vs 176.0 / 179.1 s for the same 50,000 units), 30% less GPU+ANE energy (36.3 vs 52.6 / 51.8 mJ per unit) | `results/ane/sustained/` |
| Same work, GPU vs ANE alone, 16 experts x 128 rows | GPU 3.29 ms, 27 mJ per 1k expert-rows; ANE 3.81 ms, 10.3 mJ; both at once +52% throughput | `results/ane/hw_concurrency_matched_128/` |
| Split pays only with enough rows per expert | 16 experts: 32 rows -12%, 64 rows +32%, 128 rows +52%, 256 rows +54% combined throughput vs GPU alone | `results/ane/hw_concurrency_matched_*` |
| Routed experts share of prefill | 63% to 65% of TTFT, so B's ideal ceiling is ~1.29x faster TTFT | `results/opt/prof_no_experts_prefill/` |
| D ceiling | even a free drafter gives at most 1.10x to 1.26x decode speed on this MoE | `results/d/` |

## Per optimization
- **A (one expert per layer on the ANE, decode):** 4% to 10% slower decode. Decode gives each expert 1 token, and
  Core ML runs 1-row graphs on the CPU (silent fallback, found via compute plans and powermetrics; now blocked in
  our code by keeping only ANE-planned shapes). Each ANE call costs at least ~0.27 ms, more than the GPU work it replaces.
- **B (prefill experts on the ANE, decode on GPU; partial, attention stays on GPU):** best version (native Swift
  bridge, all chosen experts in one fused Core ML call, overlap with GPU, "just-in-time" warm-up call from two layers
  earlier) is +0.2% to +5% TTFT, decode unchanged. The warm-up fixed the main in-engine problem: the ANE gets one call
  per 100 to 300 ms and pays a wake-up cost each time (calls 14 to 26 ms -> 3.8 to 8 ms). Remaining gap: the ANE side
  is still a bit longer than the GPU side, so fewer experts per layer (top-4/6) plus more layers is the next test. Ten layers at once collapses (TTFT 11 to 37 s) from memory pressure. Full B (attention + KV on the ANE)
  is a documented blocker.
- **C (request 2 prefill on ANE while request 1 decodes on GPU):** request 2 TTFT +6% (Python version) and +9% to
  +13% (native fused); request 1 stalls unchanged or slightly worse; aggregate tok/s 7% to 9% lower.
- **D (speculative decoding):** feasibility study with Gemma 3 270M as drafter (same token ids as Gemma 4 for all
  text). On chat prompts the first draft token matches 52% to 72%. Verifying k+1 tokens costs ~linear in k on this
  MoE (1 token 23.2 ms, 2 tokens 31.5, 5 tokens 63.1). Predicted speedup with a GPU drafter 0.94x to 1.08x. An ANE
  drafter is slower (>= 7.2 ms/token; the 262k-vocab LM head falls to the CPU). End-to-end in FreeToken is blocked
  (no multi-position logits / KV rollback). Verify cost measured with mlx_lm as a stand-in.
- **E (split one matmul, layer 14 o_proj, GPU rows + ANE rows):** decode 2% to 12% slower at every ratio.

## What we learned about the ANE (all measured on this M5)
1. Fixed cost per ANE call ~0.27 ms even from native code; Python adds up to 0.4 ms more at 256 rows.
2. Core ML silently uses the CPU for 1 to 2 row inputs; always check the compute plan per shape.
3. ANE expert FFNs are fp16 weight-bandwidth bound (~63 GB/s). Core ML 4-bit weights were not faster than fp16.
4. Fusing many experts into one call amortizes the fixed cost; that is what makes the ANE competitive.
   Splitting expert work with the GPU pays only at >= 64 rows per expert per call (32 rows: -12%). Decode (1 row)
   and most experts in a 256-token prefill chunk (~16 rows) are below that line.
5. GPU and ANE do overlap in hardware (each keeps 71% to 78% of solo speed). Earlier "no overlap" was Python's GIL.
6. The ANE is slow after idling: ~2.2 to 2.7x latency after >= 20 to 50 ms idle; in-engine (one call per 100 to
   300 ms) this was the main cost. A small warm-up call just before the real one removes most of it.
7. On 24 GB the ANE's fp16 copies of weights compete with the 4-bit model for memory; > ~0.7 GB causes swapping.
8. Speculative decoding helps MoE models much less than dense ones because extra verified tokens pull in extra experts.

## Why B loses inside FreeToken (measured breakdown)
- Host synchronization: every wrapped layer must pull routing ids and hidden states to the CPU, which drains MLX's
  lazy GPU pipeline. Control with FreeToken's own kernel + these syncs on 6 layers: +2% to +5% TTFT.
- Rebuilt GPU path: to skip the ANE's experts the GPU work is rebuilt from FreeToken's pieces, which is slower than
  its fused kernel. Control with that path on 6 layers and no ANE work: +3% to +17% TTFT.
- ANE wake-up: one call per layer every 100 to 300 ms pays the wake-up cost. Fixed by keeping the ANE active
  (teammate's idea): a thread pinging each layer's ANE model every 3 ms during prefill keeps every call warm
  (3 layers: 4.7 ms vs 12.4 ms per call). Pinging a tiny different model does not work: warmth is per model.
  Even fully warm, TTFT is +2% to +7% (1 layer), +5% to +21% (3 layers), because of the two costs above.
- Ruled out by direct tests: memory residency, wired memory, thread creation, shape switching, buffer mapping, and
  FreeToken's GPU kernels (in-process probe: normal overlap).

## Day 3 update (Dec 9 afternoon; `results/day3_log.md`)
- ANE kernels: a 1x1 conv layout is 15% to 27% faster than matmul at 256 rows; int8 per-channel weights are read
  directly by the ANE in that form (-19% to -39%, 1.46% error). Exact 4-bit weights cannot run on the ANE.
- B rebuilt on FreeToken's own MoE kernels ("FTSplit", no rebuilt GPU path, balanced ANE slots): still never
  faster on one real layer. Best +2.3% slower (512-token chunks, int8 ANE weights). With the ANE doing no work at
  all the same split is only ~2% faster than FreeToken, so this approach's ceiling is a few percent: the GPU
  expert time barely drops when hot experts move, and GPU and ANE slow each other when overlapped.
- D: a full Gemma 3 270M drafter step (attention + KV cache + LM head truncated to the top 32k tokens) now runs
  entirely on the ANE in 2.88 ms per token (int8), with the same draft match rate as the GPU drafter (5.3 ms).
  Predicted decode speedup 1.00x to 1.15x (GPU drafter: 0.94x to 1.08x); 2.66 ms and 1.01x to 1.16x with a ring KV
  cache for the sliding-window layers; up to 1.06x to 1.19x with one drafter call per step and a confidence gate
  (gate tuned on the same data, optimistic). Energy: 9.7 to 11.4 mJ per drafted token on the ANE vs 34 to 36 mJ on
  the GPU (3x to 3.7x less, two runs). End-to-end numbers come tonight. Fixes needed: residual stream / 8 (exceeds
  fp16), max-normalized RMSNorm (ANE flushes subnormals). End-to-end speculative run with the 26B target queued.
- End-to-end confirmation runs are queued for tonight (`bench/night3_queue.sh`): speculative decoding inside
  FreeToken with the ANE drafter (chat prompts and the 6 workloads), ANE vs GPU drafter, B end to end.
  Night 3 results (measured, report section 10):
  - D inside FreeToken on our 6 workloads: 1.05 to 1.15x decode vs FreeToken (optimistic: raw-text prompts give repetitive output, 83 to 98% drafts accepted; tokens not identical to FreeToken's).
  - D inside FreeToken on chat prompts: 0.87 to 1.03x (our eager loop is 12 to 16% slower than FreeToken's own loop, which eats the gain).
  - ANE vs GPU drafter, same mlx_lm loop, k=1: ANE 0.93 to 1.17x vs GPU 0.87 to 1.06x. The ANE drafter wins on every prompt.
  - Figure: reports/figures/d_night3_e2e.png (Fig. 11).
  - B end to end: within noise (decode -3% to +2%, TTFT 2 to 9% worse). Spinner: no effect. Noise between identical runs: -4% to +5%.

## Measurement noise (A/A test: B0 vs B0)
- Cool machine: paired TTFT and decode differences within +/-1%.
- Hot machine (after ~1 h of runs): TTFT differences up to +16%, decode up to +/-5%. Compare only cool runs or
  differences larger than that.

## Day 4 update (Dec 10): Tejus's requests (ANEForge + GPU-ANE "ping-pong" sync)
All measured today; report section 11, Fig. 12 (`reports/figures/d4_aneforge_pingpong.png`), log §19.
- **ANEForge** (direct ANE interface, no Core ML; spec line 41) installed and run on the same 16 layer-14 experts.
  ANE alone: 0 to 6% faster than our Core ML path, half the numerical error. Both checked on the ANE with powermetrics.
- **GPU + ANE at once:** ANEForge gives +74% to +76% more expert work than the GPU alone at 128 to 256 rows per expert
  (Core ML: +50% to +53%), +39 to 50% at 64 rows (Core ML +30%). Two runs each. 32 rows is noise for both.
- **Ping-pong built:** a Metal shared event is, underneath, the event type Apple's ANE runtime accepts, so the GPU
  can start the ANE and the ANE can wake the GPU with no CPU in between (shared buffers, no copies). Per GPU -> ANE ->
  GPU handoff: -9% to -23% time vs the CPU-mediated way (3.76 -> 3.36 ms at 1 row ... 6.47 -> 4.95 ms at 128 rows).
  2520 of 2520 rounds gave correct outputs.
- **Inside FreeToken, one layer:** the ANE part is 20% to 26% faster with ANEForge, but the layer is still +4% to +9%
  slower than FreeToken alone (Core ML: +6% to +11%), because the CPU handoff remains.
- **End to end (6 workloads):** no gain, and ANEForge = Core ML: TTFT about +5% worse than FreeToken on 5 of 6 workloads, decode within noise (cool paired runs `results/opt/n4_*_cool`). The faster ANE part doesn't show because the CPU handoff stays.
- **Event sync inside FreeToken: built** (after a second pass the same day). An MLX C++ extension
  (`optimizations/ane_handoff/`, MLX and FreeToken unmodified) puts the GPU -> ANE -> GPU handoff on MLX's own command
  buffer; the CPU never waits. Outputs are identical to the CPU-handoff path. One layer at 512 tokens: 8.96 ms vs
  FreeToken 9.01 ms (parity; CPU handoff 9.17 ms).
- **End to end with event sync: no gain.** TTFT +3% to +7%, decode in noise, the same as every other B variant.
  Attribution runs: the routing read alone costs ~0%; keep-alive ~2 points; the rest is the GPU slowing while the ANE
  runs beside it. With one layer's top 6 experts on the ANE the best possible gain is ~0.6% of prefill time.
- Not tried: ANEForge int8/compressed weights, more than one layer end to end (fp16 copies swapped before), energy.
- Bottom line: Tejus's diagnosis is right and both fixes work, standalone and inside FreeToken. They don't produce an
  end-to-end gain because the handoff wasn't the limiting cost: the ANE's share is too small here, and decode has
  1 token per expert. B's ceiling with all experts would be ~1.29x, but that needs more fp16 memory than 24 GB allows.

## Caveats
- The 6 benchmark prompts are raw text; the instruction-tuned model produces repetitive text on them (mlx_lm too).
  Timing is still valid (fixed lengths), but don't judge output quality from them.
- Tokens from A/B/E are not bit-identical to B0 (fp16 on the ANE, different summation order); even a GPU-only
  control diverges. Layer outputs agree to 0.1% to 0.6% relative RMS. Team decision still open.
- FreeToken's default Metal attention is wrong on this machine; all valid runs use `attention_backend="mlx"`.
- Fanless machine throttles (GPU 1532 to ~1100 to 1200 MHz in minutes); 1 run per config, compare paired runs only.

## Code
`optimizations/` (a2_ane_expert, b_prefill_experts, b_fused, e_partition, ane_native, prof_no_experts),
`ane/swift/anebridge.swift` (native Core ML bridge), `ane/` (microbenchmarks; day 4: `aneforge_bench.py`,
`pingpong/pingpong.mm`), `bench/` (opt_bench.py, run_opt.sh,
c_interference.py, d_*.py). Run any optimization: `bench/run_opt.sh NAME MODULE ARG resident`.
