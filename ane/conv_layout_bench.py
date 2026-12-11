"""Day 3 item 1: does the ANE-friendly layout (channels-first, 1x1 conv) beat the current fused matmul expert model?
Layer 14, top-16 prefill experts, rows per expert n in NS. Variants (ane_native.build_fused_conv):
  matmul      current build_fused (x: (E, n, K)), the reference
  cf_group    channels-first input (1, E*K, 1, n), grouped conv per projection
  cf_slice    channels-first, E separate convs on channel slices
  cf_merge    channels-first, grouped conv, gate+up merged into one conv
  rows_group  rows-first input (E, n, K), transposed to channels-first inside the model
  batch_group rows-first input, rows become the batch axis inside
Per variant: compute plan (must be all ANE), native call median (NativeModel, GIL released), host layout conversion
cost for cf variants (rows_to_cf + cf_to_rows), rel RMS error vs exact float64 expert outputs.
Usage: uv run --with coremltools python ane/conv_layout_bench.py MODEL OUT_JSON"""
import json, shutil, statistics, sys, time, traceback
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "ane")); sys.path.insert(0, str(R / "optimizations"))
from matmul_crossover import planned_devices  # noqa
import a2_ane_expert as a2, ane_native as an  # noqa
L, K, E = 14, 2816, 16
import os
NS = [int(v) for v in os.environ.get("NS", "32,64,128,256").split(",")]
VARIANTS = [("matmul", None), ("cf_group", dict(layout="cf", split="group")), ("cf_slice", dict(layout="cf", split="slice")),
            ("cf_merge", dict(layout="cf", split="group", merge_gate_up=True)), ("rows_group", dict(layout="rows", split="group")),
            ("batch_group", dict(layout="batch", split="group")), ("rows_slice", dict(layout="rows", split="slice"))]
if os.environ.get("VARIANTS"):
    VARIANTS = [v for v in VARIANTS if v[0] in os.environ["VARIANTS"].split(",")]
REPEAT = int(os.environ.get("REPEAT", 1))


def gelu64(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def med(fn, reps=40, warm=5):
    for _ in range(warm): fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(1e3 * (time.perf_counter() - t))
    return statistics.median(ts)


def main():
    model, out = Path(sys.argv[1]), Path(sys.argv[2])
    counts = np.load(R / "results/routing/counts_prefill.npy")[L]
    experts = [int(e) for e in np.argsort(-counts)[:E]]
    W = [a2._expert_weights(model, L, e) for e in experts]
    d = R / ".cache/convbench"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    rng = np.random.default_rng(0); res = []
    for n in NS:
        x = (rng.integers(-128, 128, size=(E, n, K)) / 64).astype(np.float16)
        x64 = x.astype(np.float64)
        ref = np.stack([(gelu64(x64[i] @ w["gate_proj"].T) * (x64[i] @ w["up_proj"].T)) @ w["down_proj"].T for i, w in enumerate(W)])
        xcf = an.rows_to_cf(x)
        for name, kw in VARIANTS * REPEAT:
            rec = {"variant": name, "rows_each": n, "experts": E}
            try:
                p = d / f"{name}_{n}.mlpackage"
                m, cs = an.build_fused(W, n, p) if kw is None else an.build_fused_conv(W, n, p, **kw)
                rec["convert_s"] = cs; rec["planned"] = sorted(set(planned_devices(m)))
                cf = kw is not None and kw["layout"] == "cf"
                ishape = (1, E * K, 1, n) if cf else (E, n, K)
                nm = an.NativeModel(an.compiled_path(m), ishape, ishape)
                xin = xcf if cf else x
                rec["call_ms"] = med(lambda: nm(xin))
                y = nm(xin).copy()
                y = an.cf_to_rows(y, E, K) if cf else y
                dlt = y.astype(np.float64) - ref
                rec["rel_rms_vs_exact"] = float(np.sqrt((dlt ** 2).mean() / (ref ** 2).mean()))
                if cf:
                    rec["host_layout_ms"] = med(lambda: (an.rows_to_cf(x), an.cf_to_rows(nm.out, E, K)), 20, 2)
                del nm, m; shutil.rmtree(p, ignore_errors=True)
                rec["status"] = "ok"
            except Exception:
                rec["status"] = "failed"; rec["error"] = traceback.format_exc()[-600:]
            res.append(rec)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k != "error"}),
                  rec.get("error", "")[-200:], flush=True)
            Path(out).write_text(json.dumps(res, indent=1))
    shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
