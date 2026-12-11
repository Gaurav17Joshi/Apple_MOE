"""ANE model residency: round-robin over M different fused-expert models (each 6 experts x 128 rows, fp16 random
weights of Gemma 4 expert shape, ~71 MB) vs repeatedly calling one. No inference engine running (no GPU memory
pressure). Usage: uv run --with coremltools python ane/ane_model_switch.py OUT_JSON"""
import json, shutil, statistics, sys, time
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "optimizations"))
import ane_native as an  # noqa
K, I, E, N = 2816, 704, 6, 128
d = R / ".cache/switch"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
rng = np.random.default_rng(0)
models = []
for j in range(10):
    W = [{"gate_proj": rng.standard_normal((I, K)) * 0.02, "up_proj": rng.standard_normal((I, K)) * 0.02,
          "down_proj": rng.standard_normal((K, I)) * 0.02} for _ in range(E)]
    m, _ = an.build_fused(W, N, d / f"m{j}.mlpackage")
    models.append(an.NativeModel(an.compiled_path(m), (E, N, K), (E, N, K))); del m
x = np.ones((E, N, K), np.float16) * 0.01
res = {}
for M in (1, 2, 3, 4, 6, 8, 10):
    for j in range(M): models[j](x)
    ts = []
    for it in range(6):
        for j in range(M):
            t = time.perf_counter(); models[j](x); ts.append(1e3 * (time.perf_counter() - t))
    res[M] = {"median_ms": statistics.median(ts), "max_ms": max(ts), "all": ts}
    print(M, round(statistics.median(ts), 2), round(max(ts), 1), flush=True)
Path(sys.argv[1]).write_text(json.dumps(res, indent=1)); shutil.rmtree(d, ignore_errors=True)
