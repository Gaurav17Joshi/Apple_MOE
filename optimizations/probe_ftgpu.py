"""PROBE (no optimization): inside the FreeToken process, does FreeToken's own expert GPU kernel slow the ANE more than
MLX gather_qmm does? GPU work = layer 14's real expert forward (inner.forward, resident banks) on a 256-token chunk
with routing ids drawn from the prefill routing counts; ANE work = fused top-8 experts, 8 x 128 rows (native).
Configs gpu_only / ane_only / both, 4 s each, twice. Writes results/ane/probe_ftgpu.json. Returns a no-op optimization.
arg ignored. Needs engine "resident"."""
import json, statistics, threading, time
from pathlib import Path
import mlx.core as mx
import numpy as np
import a2_ane_expert as a2
import ane_native as an

ROOT = Path(__file__).resolve().parent.parent


def setup(sched, model_path, arg):
    L, K, T = 14, 2816, 256
    dec = sched.engine.model.model.layers[L]; inner = dec.experts
    counts = np.load(ROOT / "results/routing/counts_prefill.npy")[L].astype(np.float64)
    rng = np.random.default_rng(0)
    ids = np.stack([rng.choice(128, size=8, replace=False, p=counts / counts.sum()) for _ in range(T)]).astype(np.int32)
    h = mx.array(rng.standard_normal((T, K)).astype(np.float32) * 0.5).astype(mx.bfloat16)
    tw = mx.softmax(mx.array(rng.standard_normal((T, 8)).astype(np.float32)), axis=-1).astype(mx.bfloat16)
    tid = mx.array(ids); mx.eval(h, tw, tid)
    gpu = lambda: mx.eval(inner.forward(h, tw, tid))
    top8 = [int(e) for e in np.argsort(-counts)[:8]]
    d = ROOT / ".cache/probe"; d.mkdir(parents=True, exist_ok=True)
    m, _ = an.build_fused([a2._expert_weights(model_path, L, e) for e in top8], 128, d / "f.mlpackage")
    f = an.NativeModel(an.compiled_path(m), (8, 128, K), (8, 128, K)); xa = np.ones((8, 128, K), np.float16) * 0.01
    for _ in range(10): gpu(); f(xa)
    res = []
    for rep in range(2):
        for cfg in ("gpu_only", "ane_only", "both"):
            stop, lg, la = threading.Event(), [], []

            def aloop():
                while not stop.is_set():
                    t = time.perf_counter(); f(xa); la.append(1e3 * (time.perf_counter() - t))
            th = threading.Thread(target=aloop) if cfg != "gpu_only" else None
            if th: th.start()
            s = time.time()
            while time.time() - s < 4:
                if cfg == "ane_only":
                    time.sleep(0.05); continue
                t = time.perf_counter(); gpu(); lg.append(1e3 * (time.perf_counter() - t))
            stop.set()
            if th: th.join()
            r = {"rep": rep, "config": cfg, "gpu_ms_median": statistics.median(lg) if lg else None,
                 "ane_ms_median": statistics.median(la) if la else None, "gpu_calls": len(lg), "ane_calls": len(la)}
            res.append(r); print("PROBE", json.dumps(r), flush=True)
    (ROOT / "results/ane/probe_ftgpu.json").write_text(json.dumps(res, indent=1))
    return (lambda on: None), (lambda: {}), {"probe": "see results/ane/probe_ftgpu.json"}
