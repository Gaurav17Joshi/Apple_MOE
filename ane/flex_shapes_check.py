"""Per-shape timing of a flexible (enumerated) fused expert model: catches shapes that silently leave the ANE
(compute plan is reported for the default shape only). Usage: ... ane/flex_shapes_check.py MODEL OUT_JSON [E]"""
import json, shutil, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "ane")); sys.path.insert(0, str(R / "optimizations"))
from matmul_crossover import stats, time_calls  # noqa
import a2_ane_expert as a2, ane_native as an  # noqa
model, E = Path(sys.argv[1]), int(sys.argv[3]) if len(sys.argv) > 3 else 16
NS = [8, 16, 32, 64, 128, 256]
counts = np.load(R / "results/routing/counts_prefill.npy")[14]
W = [a2._expert_weights(model, 14, int(e)) for e in np.argsort(-counts)[:E]]
d = R / ".cache/flexcheck"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
res = {"flex": {}, "fixed": {}}
m, _ = an.build_fused(W, None, d / "flex.mlpackage", ns=NS); f = an.FlexModel(an.compiled_path(m))
rng = np.random.default_rng(0)
for n in NS:
    x = (rng.integers(-128, 128, size=(E, n, 2816)) / 64).astype(np.float16)
    res["flex"][n] = stats(time_calls(lambda: f(x), 30, 3))["median_ms"]
for n in (64, 256):
    mf, _ = an.build_fused(W, n, d / f"fix{n}.mlpackage"); ff = an.NativeModel(an.compiled_path(mf), (E, n, 2816), (E, n, 2816))
    x = (rng.integers(-128, 128, size=(E, n, 2816)) / 64).astype(np.float16)
    res["fixed"][n] = stats(time_calls(lambda: ff(x), 30, 3))["median_ms"]
print(res); Path(sys.argv[2]).write_text(json.dumps(res, indent=1)); shutil.rmtree(d, ignore_errors=True)
