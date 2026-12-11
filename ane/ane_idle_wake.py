"""ANE wake-up cost: latency of one fused-expert call (8 experts x 128 rows, native path) after the ANE was idle for
IDLE seconds, vs back-to-back. Also whether a tiny 'ping' call shortly before hides the cost.
Usage: uv run --with coremltools python ane/ane_idle_wake.py MODEL OUT_JSON"""
import json, shutil, statistics, sys, time
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "ane")); sys.path.insert(0, str(R / "optimizations"))
import a2_ane_expert as a2, ane_native as an  # noqa
model = Path(sys.argv[1])
counts = np.load(R / "results/routing/counts_prefill.npy")[14]
W = [a2._expert_weights(model, 14, int(e)) for e in np.argsort(-counts)[:8]]
d = R / ".cache/idlewake"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
m, _ = an.build_fused(W, 128, d / "f.mlpackage"); f = an.NativeModel(an.compiled_path(m), (8, 128, 2816), (8, 128, 2816))
mt, _ = an.build_fused(W[:1], 8, d / "t.mlpackage"); tiny = an.NativeModel(an.compiled_path(mt), (1, 8, 2816), (1, 8, 2816))
x = np.ones((8, 128, 2816), np.float16) * 0.01; xt = np.ones((1, 8, 2816), np.float16) * 0.01
for _ in range(20): f(x); tiny(xt)
def t1():
    t = time.perf_counter(); f(x); return 1e3 * (time.perf_counter() - t)
res = {"back_to_back": [t1() for _ in range(20)]}
for idle in (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0):
    xs = []
    for _ in range(5):
        time.sleep(idle); xs.append(t1())
    res[f"idle_{idle}"] = xs
for idle, lead in ((2.0, 0.0), (2.0, 0.005), (2.0, 0.02)):
    xs = []
    for _ in range(5):
        time.sleep(idle); tiny(xt); time.sleep(lead); xs.append(t1())
    res[f"idle_{idle}_ping_lead_{lead}"] = xs
for k, v in res.items():
    print(k, round(statistics.median(v), 2), [round(a, 1) for a in v][:6], flush=True)
Path(sys.argv[2]).write_text(json.dumps(res, indent=1)); shutil.rmtree(d, ignore_errors=True)
