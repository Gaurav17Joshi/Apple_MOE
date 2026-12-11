"""Does switching input shape on ONE enumerated-shape Core ML model cost time? 8 experts (layer 14 top-8), shapes
(8, n, 2816). Times: same shape repeated vs alternating 128 <-> 256 vs alternating 8 <-> 128 (prewarm pattern).
Fixed-shape models of 128 and 256 alternated as control. Usage: ... ane/flex_alternate.py MODEL OUT_JSON"""
import json, shutil, statistics, sys, time
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "optimizations"))
import a2_ane_expert as a2, ane_native as an  # noqa
NS = [8, 16, 32, 64, 128, 256]
model = Path(sys.argv[1]); counts = np.load(R / "results/routing/counts_prefill.npy")[14]
W = [a2._expert_weights(model, 14, int(e)) for e in np.argsort(-counts)[:8]]
d = R / ".cache/flexalt"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
m, _ = an.build_fused(W, None, d / "flex.mlpackage", ns=NS); f = an.FlexModel(an.compiled_path(m))
fx = {}
for n in (128, 256):
    mm, _ = an.build_fused(W, n, d / f"fix{n}.mlpackage"); fx[n] = an.NativeModel(an.compiled_path(mm), (8, n, 2816), (8, n, 2816))
X = {n: np.ones((8, n, 2816), np.float16) * 0.01 for n in NS}
for n in NS: f(X[n]); f(X[n])
def run(seq, call, reps=20):
    out = {}
    for _ in range(reps):
        for n in seq:
            t = time.perf_counter(); call(n); out.setdefault(n, []).append(1e3 * (time.perf_counter() - t))
    return {n: round(statistics.median(v), 2) for n, v in out.items()}
res = {"flex_same_128": run([128], lambda n: f(X[n])), "flex_same_256": run([256], lambda n: f(X[n])),
       "flex_alt_128_256": run([128, 256], lambda n: f(X[n])), "flex_alt_8_128": run([8, 128], lambda n: f(X[n])),
       "fixed_alt_128_256": run([128, 256], lambda n: fx[n](X[n]))}
for k, v in res.items(): print(k, v, flush=True)
Path(sys.argv[2]).write_text(json.dumps(res, indent=1)); shutil.rmtree(d, ignore_errors=True)
