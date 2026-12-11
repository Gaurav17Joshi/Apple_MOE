"""Why are ANE calls slower inside FreeToken? Mimic the engine's pattern: the ANE gets ONE call (16 experts x 128 rows,
native) per 'layer', separated by a gap. Gap filled with (a) GPU work (gather_qmm layer chunks, like other layers'
prefill) or (b) sleep (nothing running). Then measures the ANE call latency, alone and with a concurrent GPU call
(like B's overlap). Gaps 0, 5, 20, 50 ms. Usage: uv run --with coremltools python ane/ane_gap_pattern.py MODEL OUT_JSON"""
import json, shutil, statistics, sys, threading, time
from pathlib import Path
import mlx.core as mx, mlx.nn as nn
import numpy as np
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "optimizations"))
import a2_ane_expert as a2, ane_native as an  # noqa
L, K, N = 14, 2816, 128
model = Path(sys.argv[1])
idx = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
bank = {p: {k: mx.load(str(model / idx[f"language_model.model.layers.{L}.experts.switch_glu.{p}.{k}"]))[f"language_model.model.layers.{L}.experts.switch_glu.{p}.{k}"]
            for k in ("weight", "scales", "biases")} for p in ("gate_proj", "up_proj", "down_proj")}
rng = np.random.default_rng(0)
xg = mx.array((rng.integers(-128, 128, size=(128 * 16, 1, K)) / 64).astype(np.float16)).astype(mx.bfloat16)
ids = mx.array(np.repeat(np.arange(128, dtype=np.uint32), 16))
q = lambda p, v: mx.gather_qmm(v, bank[p]["weight"], bank[p]["scales"], bank[p]["biases"], rhs_indices=ids, transpose=True, group_size=64, bits=4, sorted_indices=True)
gpu = lambda: mx.eval(q("down_proj", nn.gelu_approx(q("gate_proj", xg)) * q("up_proj", xg)))  # ~5.4 ms
counts = np.load(R / "results/routing/counts_prefill.npy")[L]
d = R / ".cache/gappattern"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
m, _ = an.build_fused([a2._expert_weights(model, L, int(e)) for e in np.argsort(-counts)[:16]], N, d / "f.mlpackage")
f = an.NativeModel(an.compiled_path(m), (16, N, K), (16, N, K)); xa = np.ones((16, N, K), np.float16) * 0.01
import os
if os.environ.get("HOG_GB"):  # like FreeToken: big resident MLX allocation + mx.set_wired_limit(budget)
    hog = [mx.ones((int(float(os.environ["HOG_GB"]) * 2**30) // 8 // 4, 4), dtype=mx.float16) for _ in range(4)]; mx.eval(hog)
    if os.environ.get("WIRED_GB"):
        mx.set_wired_limit(int(float(os.environ["WIRED_GB"]) * 2**30))
    print("hog", os.environ["HOG_GB"], "wired", os.environ.get("WIRED_GB"), flush=True)
for _ in range(20): gpu(); f(xa)
res = {}
for fill in ("gpu",):
    for gap in (0, 20):
        for conc in (False, True):
            ts = []
            for _ in range(15):
                if gap:
                    if fill == "sleep":
                        time.sleep(gap / 1e3)
                    else:
                        e = time.perf_counter() + gap / 1e3
                        while time.perf_counter() < e:
                            gpu()
                th = threading.Thread(target=gpu) if conc else None
                if th: th.start()
                t = time.perf_counter(); f(xa); ts.append(1e3 * (time.perf_counter() - t))
                if th: th.join()
            key = f"{fill}_gap{gap}_{'withgpu' if conc else 'alone'}"
            res[key] = {"median_ms": statistics.median(ts), "all": ts}
            print(key, round(statistics.median(ts), 2), flush=True)
Path(sys.argv[2]).write_text(json.dumps(res, indent=1)); shutil.rmtree(d, ignore_errors=True)
