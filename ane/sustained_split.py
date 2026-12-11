"""Sustained (thermal) test on the fanless M5: a fixed amount of expert work (CALLS units of 16 experts x 128 rows,
layer 14 top-16 experts) done by (a) GPU only, (b) GPU + ANE pulling from one shared queue (work stealing: each takes
the next unit when free; native ANE path so the GIL is released). Order A, B, A with COOL s idle between.
Records per-unit completion times for throughput over time; join with powermetrics for GPU MHz / power.
Usage: uv run --with coremltools python ane/sustained_split.py MODEL OUT_DIR"""
import json, os, shutil, sys, threading, time
from pathlib import Path
import mlx.core as mx, mlx.nn as nn
import numpy as np
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "ane")); sys.path.insert(0, str(R / "optimizations"))
import a2_ane_expert as a2, ane_native as an  # noqa
L, K, N = 14, 2816, 128
CALLS, COOL = int(os.environ.get("CALLS", 50000)), float(os.environ.get("COOL", 150))
model, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
idx = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
bank = {p: {k: mx.load(str(model / idx[f"language_model.model.layers.{L}.experts.switch_glu.{p}.{k}"]))[f"language_model.model.layers.{L}.experts.switch_glu.{p}.{k}"]
            for k in ("weight", "scales", "biases")} for p in ("gate_proj", "up_proj", "down_proj")}
counts = np.load(R / "results/routing/counts_prefill.npy")[L]
top16 = [int(e) for e in np.argsort(-counts)[:16]]
rng = np.random.default_rng(0)
xg = mx.array((rng.integers(-128, 128, size=(16 * N, 1, K)) / 64).astype(np.float16)).astype(mx.bfloat16)
ids = mx.array(np.repeat(np.array(sorted(top16), dtype=np.uint32), N))
q = lambda p, v: mx.gather_qmm(v, bank[p]["weight"], bank[p]["scales"], bank[p]["biases"], rhs_indices=ids, transpose=True, group_size=64, bits=4, sorted_indices=True)
gpu = lambda: mx.eval(q("down_proj", nn.gelu_approx(q("gate_proj", xg)) * q("up_proj", xg)))
d = R / ".cache/sustained"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
m, _ = an.build_fused([a2._expert_weights(model, L, e) for e in top16], N, d / "f.mlpackage")
ane_m = an.NativeModel(an.compiled_path(m), (16, N, K), (16, N, K)); xa = (rng.integers(-128, 128, size=(16, N, K)) / 64).astype(np.float16)
ane = lambda: ane_m(xa)
for _ in range(20): gpu(); ane()


def run(cfg):
    lock, state = threading.Lock(), {"left": CALLS}
    done = {"gpu": [], "ane": []}

    def take():
        with lock:
            if state["left"] <= 0: return False
            state["left"] -= 1; return True

    def worker(name, fn):
        while take():
            fn(); done[name].append(time.time())
    s = time.time()
    th = threading.Thread(target=worker, args=("ane", ane)) if cfg == "split" else None
    if th: th.start()
    worker("gpu", gpu)
    if th: th.join()
    e = time.time()
    r = {"config": cfg, "start_epoch": s, "end_epoch": e, "wall_s": e - s, "gpu_units": len(done["gpu"]), "ane_units": len(done["ane"]),
         "units_per_s": CALLS / (e - s), "gpu_done_t": [round(t - s, 3) for t in done["gpu"]], "ane_done_t": [round(t - s, 3) for t in done["ane"]]}
    print(cfg, round(r["wall_s"], 1), "s", r["gpu_units"], r["ane_units"], round(r["units_per_s"], 1), "units/s", flush=True)
    return r


res = []
for i, cfg in enumerate(("gpu_only", "split", "gpu_only")):
    if i: time.sleep(COOL)
    res.append(run(cfg))
(out / "sustained.json").write_text(json.dumps(res)); shutil.rmtree(d, ignore_errors=True)
