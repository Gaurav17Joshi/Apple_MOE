"""Task 3.4: GPU only vs ANE only vs GPU and ANE concurrently, on real Gemma 4 expert weights.

GPU work: FreeToken-style 4-bit expert (quantized gate/up, gelu_tanh_mul, quantized down) on the GPU.
ANE work: the same experts as Core ML fp16 programs (as in expert_ane.py), CPU_AND_NE, N tokens.
Two weight-reuse modes:
  reuse     one expert called repeatedly (weights can stay in caches)
  noreuse   cycle through 16 different experts of layer 14 (16 x 3 matrices; ~95 MB fp16 on ANE, ~24 MB 4-bit on GPU)
Each config runs for DURATION s; GPU and ANE loops run in two threads (MLX eval and Core ML predict release the GIL).
Reports calls/s per processor, latency per call, and logical bytes/s (weight bytes per call x calls/s; this is
effective throughput from logical data volume, NOT measured DRAM bandwidth). Windows are timestamped for powermetrics.
Usage: uv run --with coremltools python ane/gpu_ane_concurrency.py MODEL OUT_DIR
"""
import json, shutil, statistics, sys, threading, time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from expert_ane import load_expert, build  # noqa: E402
from matmul_crossover import TMP  # noqa: E402
from ftmetal.layers.activation import gelu_tanh_mul

DURATION, L = 8.0, 14
EXPERTS = [40, 100, 119, 125, 3, 17, 29, 51, 64, 77, 88, 92, 101, 110, 117, 127]
N_GPU, N_ANE = 8, 128  # GPU: decode-like small batch; ANE: prefill-like chunk (inside its measured ANE range)


def main():
    model, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True); TMP.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2)
    ex = {e: load_expert(model, L, e) for e in EXPERTS}
    K = ex[EXPERTS[0]]["gate_proj"]["true"].shape[1]
    q = lambda x, t, p: mx.quantized_matmul(x, t[p]["weight"], t[p]["scales"], t[p]["biases"], transpose=True, group_size=64, bits=4)
    xg = mx.array((rng.integers(-128, 128, size=(N_GPU, K)) / 64).astype(np.float16)).astype(mx.bfloat16)
    xa = {"x": (rng.integers(-128, 128, size=(N_ANE, K)) / 64).astype(np.float16)}
    models = {}
    for e in EXPERTS:
        path = TMP / f"conc_L{L}_E{e}_n{N_ANE}.mlpackage"
        models[e] = build(ex[e], N_ANE, path)[0]
    gpu_bytes = sum(int(ex[EXPERTS[0]][p][k].nbytes) for p in ("gate_proj", "up_proj", "down_proj") for k in ("weight", "scales", "biases"))
    ane_bytes = sum(ex[EXPERTS[0]][p]["true"].size * 2 for p in ("gate_proj", "up_proj", "down_proj"))

    def gpu_loop(experts, stop, res):
        lat, i = [], 0
        while not stop.is_set():
            t = ex[experts[i % len(experts)]]; i += 1
            s = time.perf_counter()
            y = q(gelu_tanh_mul(q(xg, t, "gate_proj"), q(xg, t, "up_proj")), t, "down_proj"); mx.eval(y)
            lat.append(time.perf_counter() - s)
        res["gpu"] = lat

    def ane_loop(experts, stop, res):
        lat, i = [], 0
        while not stop.is_set():
            m = models[experts[i % len(experts)]]; i += 1
            s = time.perf_counter(); m.predict(xa); lat.append(time.perf_counter() - s)
        res["ane"] = lat

    results = []
    for mode, experts in (("reuse", EXPERTS[:1]), ("noreuse", EXPERTS)):
        for cfg in ("gpu_only", "ane_only", "both", "gpu_only", "ane_only", "both"):  # each config twice, interleaved
            use_gpu, use_ane = cfg in ("gpu_only", "both"), cfg in ("ane_only", "both")
            # warm-up (MLX GPU streams belong to the main thread, so the GPU loop always runs there)
            if use_ane:
                st = threading.Event(); r = {}; th = threading.Thread(target=ane_loop, args=(experts, st, r)); th.start()
                time.sleep(0.5); st.set(); th.join()
            if use_gpu:
                st = threading.Event(); threading.Timer(0.5, st.set).start(); gpu_loop(experts, st, {})
            stop, res = threading.Event(), {}
            t0e, t0 = time.time(), time.perf_counter()
            th = threading.Thread(target=ane_loop, args=(experts, stop, res)) if use_ane else None
            if th: th.start()
            threading.Timer(DURATION, stop.set).start()
            if use_gpu:
                gpu_loop(experts, stop, res)
            else:
                stop.wait()
            if th: th.join()
            wall = time.perf_counter() - t0
            rec = {"mode": mode, "config": cfg, "start_epoch": t0e, "end_epoch": time.time(), "wall_s": wall,
                   "n_gpu_tokens": N_GPU, "n_ane_tokens": N_ANE}
            for k, b in (("gpu", gpu_bytes), ("ane", ane_bytes)):
                if k in res:
                    lat = res[k]
                    rec[k] = {"calls": len(lat), "calls_per_s": len(lat) / wall, "median_ms": 1000 * statistics.median(lat),
                              "p95_ms": 1000 * sorted(lat)[int(0.95 * (len(lat) - 1))],
                              "logical_weight_GBps": len(lat) * b / wall / 1e9,
                              "tokens_per_s": len(lat) * (N_GPU if k == "gpu" else N_ANE) / wall}
            results.append(rec)
            print(mode, cfg, {k: {kk: round(v, 3) for kk, v in rec[k].items()} for k in ("gpu", "ane") if k in rec}, flush=True)
            time.sleep(3)
    (out / "concurrent_runs.json").write_text(json.dumps(results, indent=1))
    for e in EXPERTS:
        shutil.rmtree(TMP / f"conc_L{L}_E{e}_n{N_ANE}.mlpackage", ignore_errors=True)


if __name__ == "__main__":
    main()
