"""Day 3 item 2c: per-output-row lookup-table weights (8/6/4 bits; own 1-D k-means, ane_native.rowlut) in the conv
form on the ANE, vs fp16 conv form. Layer 14 top-16 experts. Usage: ... ane/rowlut_bench.py MODEL OUT_JSON"""
import json, shutil, statistics, sys, time, traceback
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "ane")); sys.path.insert(0, str(R / "optimizations"))
from matmul_crossover import planned_devices  # noqa
import a2_ane_expert as a2, ane_native as an  # noqa
L, K, E = 14, 2816, 16


def gelu64(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def med(fn, reps=30, warm=5):
    for _ in range(warm): fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(1e3 * (time.perf_counter() - t))
    return statistics.median(ts)


model, out = Path(sys.argv[1]), Path(sys.argv[2])
counts = np.load(R / "results/routing/counts_prefill.npy")[L]
W = [a2._expert_weights(model, L, int(e)) for e in np.argsort(-counts)[:E]]
d = R / ".cache/rowlut"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
rng, res = np.random.default_rng(0), []
for n in (64, 256):
    x = (rng.integers(-128, 128, size=(E, n, K)) / 64).astype(np.float16); x64 = x.astype(np.float64)
    ref = np.stack([(gelu64(x64[i] @ w["gate_proj"].T) * (x64[i] @ w["up_proj"].T)) @ w["down_proj"].T for i, w in enumerate(W)])
    for name, bits in (("conv_fp16", None), ("rowlut8", 8), ("rowlut6", 6), ("rowlut4", 4)):
        rec = {"variant": name, "rows_each": n, "experts": E}
        try:
            p = d / f"{name}_{n}.mlpackage"; t0 = time.perf_counter()
            m, cs = an.build_fused_conv(W, n, p, layout="rows", split="slice") if bits is None else an.build_fused_conv_rowlut(W, n, p, bits=bits)
            rec["build_s"] = time.perf_counter() - t0
            rec["planned"] = sorted(set(planned_devices(m))); rec["all_ane"] = all(q.endswith("NeuralEngineComputeDevice") for q in rec["planned"])
            rec["size_mb"] = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6
            nm = an.NativeModel(an.compiled_path(m), (E, n, K), (E, n, K))
            rec["call_ms"] = med(lambda: nm(x))
            dl = nm(x).astype(np.float64) - ref
            rec["rel_rms_vs_exact"] = float(np.sqrt((dl ** 2).mean() / (ref ** 2).mean())); rec["status"] = "ok"
            del nm, m; shutil.rmtree(p, ignore_errors=True)
        except Exception:
            rec["status"] = "failed"; rec["error"] = traceback.format_exc()[-500:]
        res.append(rec)
        print(n, name, rec["status"], round(rec.get("call_ms", 0), 3), round(rec.get("rel_rms_vs_exact", 0), 5), round(rec.get("size_mb", 0), 1),
              rec.get("all_ane"), round(rec.get("build_s", 0), 1), rec.get("error", "")[-200:], flush=True)
        Path(out).write_text(json.dumps(res, indent=1))
shutil.rmtree(d, ignore_errors=True)
