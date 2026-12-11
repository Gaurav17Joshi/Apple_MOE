"""Does a NEW input buffer per ANE call cost time (zero-copy input must be mapped for the ANE each time)?
8 experts fused, flexible shapes; input either reused, or a fresh np.zeros + fill per call (what b_fused did).
Usage: ... ane/input_buffer_reuse.py MODEL OUT_JSON"""
import json, shutil, statistics, sys, time
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "optimizations"))
import a2_ane_expert as a2, ane_native as an  # noqa
NS = [8, 16, 32, 64, 128, 256]
model = Path(sys.argv[1]); counts = np.load(R / "results/routing/counts_prefill.npy")[14]
W = [a2._expert_weights(model, 14, int(e)) for e in np.argsort(-counts)[:8]]
d = R / ".cache/bufreuse"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
m, _ = an.build_fused(W, None, d / "flex.mlpackage", ns=NS); f = an.FlexModel(an.compiled_path(m))
res = {}
for n in (128, 256):
    X = np.ones((8, n, 2816), np.float16) * 0.01
    for _ in range(5): f(X)
    def reuse():
        t = time.perf_counter(); f(X); return 1e3 * (time.perf_counter() - t)
    def fresh():
        Y = np.zeros((8, n, 2816), np.float16); Y[:, : n // 2] = 0.01
        t = time.perf_counter(); f(Y); return 1e3 * (time.perf_counter() - t)
    for name, fn in (("reuse", reuse), ("fresh", fresh), ("reuse2", reuse), ("fresh2", fresh)):
        ts = [fn() for _ in range(30)]
        res[f"{name}_{n}"] = statistics.median(ts); print(name, n, round(statistics.median(ts), 2), flush=True)
Path(sys.argv[2]).write_text(json.dumps(res, indent=1)); shutil.rmtree(d, ignore_errors=True)
