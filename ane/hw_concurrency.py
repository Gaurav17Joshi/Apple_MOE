"""Task 3.4 redone with the native ANE path (ane_native: Swift bridge, GIL released during Core ML calls).
GPU work (main thread): one prefill-chunk MoE layer, gather_qmm sorted over 128 experts x ROWS_GPU rows (4-bit, bf16),
  the kernel family FreeToken uses. ANE work (worker thread): fused fp16 model of 16 layer-14 experts x ROWS_ANE rows.
Configs gpu_only, ane_only, both; DURATION s each; sequence repeated twice. Reports calls/s and per-call latency,
so slowdown under concurrency = hardware contention (shared memory bandwidth / power) plus remaining host costs.
Windows timestamped for powermetrics. Usage: uv run --with coremltools python ane/hw_concurrency.py MODEL OUT_DIR
"""
import json, shutil, statistics, sys, threading, time
from pathlib import Path
import mlx.core as mx, mlx.nn as nn
import numpy as np
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "ane")); sys.path.insert(0, str(R / "optimizations"))
import a2_ane_expert as a2, ane_native as an  # noqa
import os
DURATION, L, K = float(os.environ.get("DURATION", 6.0)), 14, 2816
ROWS_GPU, ROWS_ANE = int(os.environ.get("ROWS_GPU", 16)), int(os.environ.get("ROWS_ANE", 64))
MATCHED = os.environ.get("MATCHED") == "1"  # GPU does the SAME 16 experts x ROWS_ANE rows as the ANE (fair energy/row)


def main():
    model, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    idx = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    bank = {p: {k: mx.load(str(model / idx[f"language_model.model.layers.{L}.experts.switch_glu.{p}.{k}"]))[f"language_model.model.layers.{L}.experts.switch_glu.{p}.{k}"]
                for k in ("weight", "scales", "biases")} for p in ("gate_proj", "up_proj", "down_proj")}
    rng = np.random.default_rng(0)
    counts = np.load(R / "results/routing/counts_prefill.npy")[L]
    top16 = [int(e) for e in np.argsort(-counts)[:16]]
    gexp, grows = (sorted(top16), ROWS_ANE) if MATCHED else (list(range(128)), ROWS_GPU)
    xg = mx.array((rng.integers(-128, 128, size=(len(gexp) * grows, 1, K)) / 64).astype(np.float16)).astype(mx.bfloat16)
    ids = mx.array(np.repeat(np.array(gexp, dtype=np.uint32), grows))
    q = lambda p, v: mx.gather_qmm(v, bank[p]["weight"], bank[p]["scales"], bank[p]["biases"], rhs_indices=ids,
                                   transpose=True, group_size=64, bits=4, sorted_indices=True)

    def gpu_call():
        mx.eval(q("down_proj", nn.gelu_approx(q("gate_proj", xg)) * q("up_proj", xg)))
    W = [a2._expert_weights(model, L, e) for e in top16]
    d = R / ".cache/hwconc"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    m, _ = an.build_fused(W, ROWS_ANE, d / "f.mlpackage")
    ane = an.NativeModel(an.compiled_path(m), (16, ROWS_ANE, K), (16, ROWS_ANE, K))
    xa = (rng.integers(-128, 128, size=(16, ROWS_ANE, K)) / 64).astype(np.float16)
    hog = None
    if os.environ.get("HOG_GB"):  # resident memory like the engine's weights, to test memory pressure alone
        hog = [mx.ones((int(float(os.environ["HOG_GB"]) * 2**30) // 8 // 4, 4), dtype=mx.float16) for _ in range(4)]
        mx.eval(hog)
        print("hog GB", sum(h.nbytes for h in hog) / 2**30, flush=True)
    for _ in range(20):
        gpu_call(); ane(xa)

    def loop(fn, stop, lat):
        while not stop.is_set():
            t = time.perf_counter(); fn(); lat.append(time.perf_counter() - t)
    res = []
    for rep in range(int(os.environ.get("REPS", 2))):
        for cfg in ("gpu_only", "ane_only", "both"):
            stop, lg, la = threading.Event(), [], []
            th = None
            if cfg in ("ane_only", "both"):
                th = threading.Thread(target=loop, args=(lambda: ane(xa), stop, la)); th.start()
            s = time.time()
            if cfg in ("gpu_only", "both"):
                while time.time() - s < DURATION:
                    t = time.perf_counter(); gpu_call(); lg.append(time.perf_counter() - t)
            else:
                time.sleep(DURATION)
            stop.set(); e = time.time()
            if th: th.join()
            r = {"rep": rep, "config": cfg, "gpu_experts": len(gexp), "gpu_rows_each": grows, "ane_rows_each": ROWS_ANE, "start_epoch": s, "end_epoch": e,
                 "gpu_calls_per_s": len(lg) / (e - s), "ane_calls_per_s": len(la) / (e - s),
                 "gpu_ms_median": 1e3 * statistics.median(lg) if lg else None, "ane_ms_median": 1e3 * statistics.median(la) if la else None}
            res.append(r); print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if "epoch" not in k}), flush=True)
            time.sleep(2)
    (out / "hw_concurrency.json").write_text(json.dumps(res, indent=1)); shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
