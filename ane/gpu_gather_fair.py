"""Fair GPU baseline for fused ANE experts: one gather_qmm dispatch per projection over E experts x n rows,
expert ids SORTED ascending (sorted_indices=True requires it; the first fused_bench run passed unsorted ids, invalid).
Usage: uv run python ane/gpu_gather_fair.py MODEL OUT_JSON
"""
import json, sys
from pathlib import Path
import mlx.core as mx, mlx.nn as nn
import numpy as np
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "ane"))
from matmul_crossover import stats, time_calls  # noqa: E402
L, K = 14, 2816
model = Path(sys.argv[1])
counts = np.load(R / "results/routing/counts_prefill.npy")[L]
idx = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
bank = {p: {k: mx.load(str(model / idx[f"language_model.model.layers.{L}.experts.switch_glu.{p}.{k}"]))[f"language_model.model.layers.{L}.experts.switch_glu.{p}.{k}"]
            for k in ("weight", "scales", "biases")} for p in ("gate_proj", "up_proj", "down_proj")}
res, rng = [], np.random.default_rng(0)
for E in (4, 16, 128):
    experts = sorted(int(e) for e in np.argsort(-counts)[:E])
    for n in (16, 64, 128):
        x = mx.array((rng.integers(-128, 128, size=(E * n, 1, K)) / 64).astype(np.float16)).astype(mx.bfloat16)
        ids = mx.array(np.repeat(np.array(experts, dtype=np.uint32), n))
        q = lambda p, v, s: mx.gather_qmm(v, bank[p]["weight"], bank[p]["scales"], bank[p]["biases"], rhs_indices=ids,
                                          transpose=True, group_size=64, bits=4, sorted_indices=s)
        out = {}
        for s in (True, False):
            def g():
                y = q("down_proj", nn.gelu_approx(q("gate_proj", x, s)) * q("up_proj", x, s), s); mx.eval(y); return y
            out[s] = (stats(time_calls(g, 50, 5)), np.array(g().astype(mx.float32)))
        d = out[True][1] - out[False][1]
        rec = {"experts": E, "rows_each": n, "gather_sorted": out[True][0], "gather_unsorted": out[False][0],
               "sorted_vs_unsorted_max_abs": float(np.abs(d).max())}
        res.append(rec); print(E, n, round(out[True][0]["median_ms"], 3), round(out[False][0]["median_ms"], 3), rec["sorted_vs_unsorted_max_abs"], flush=True)
Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
