"""Is FreeToken's expert time per layer set by weight reads (experts touched) or by rows? One real layer (14).
For T tokens per forward (128..2048): FreeToken's own forward, and FTSplit's GPU head alone with the top-N experts
removed (N = 4, 16, 32, 64), i.e. the GPU time left if the ANE took those experts. Synthetic hidden states, routing
from layer 14's prefill counts. Usage: uv run python bench/ftsplit_scaling.py MODEL OUT_JSON"""
import json, statistics, sys, time
from pathlib import Path
import mlx.core as mx
import numpy as np
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "optimizations"))
from ftmetal.layers.moe import MoELayer
from ftmetal.layers.quantization.moe import ExpertSchemes
from ftmetal.layers.quantization.config import AffineScheme
from ftmetal.kernel.moe.moe_align import moe_align
from mlx.utils import tree_flatten
L, K, I, E = 14, 2816, 704, 128
model, out = Path(sys.argv[1]), Path(sys.argv[2])
idx = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
get = lambda p, k: mx.load(str(model / idx[f"language_model.model.layers.{L}.experts.switch_glu.{p}.{k}"]))[f"language_model.model.layers.{L}.experts.switch_glu.{p}.{k}"]
layer = MoELayer(E, 8, K, I, schemes=ExpertSchemes.uniform(AffineScheme(bits=4, group_size=64)), activation="gelu_tanh")
for k in ("weight", "scales", "biases"):
    for p, v in {"gate_up_proj": mx.concatenate([get("gate_proj", k), get("up_proj", k)], axis=1), "down_proj": get("down_proj", k)}.items():
        getattr(layer, p)[k] = v.astype(mx.bfloat16) if k != "weight" else v
mx.eval(layer.parameters())
method, banks = layer.quant_method, dict(tree_flatten(layer.parameters()))
counts = np.load(R / "results/routing/counts_prefill.npy")[L].astype(np.float64)
rng = np.random.default_rng(0)


def med(fn, reps=31, warm=5):
    for _ in range(warm): fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(1e3 * (time.perf_counter() - t))
    return statistics.median(ts)


res = []
import os
for T in [int(v) for v in os.environ.get("TS", "128,256,512,1024,2048").split(",")] * int(os.environ.get("REPEAT", 1)):
    ids = np.stack([rng.choice(E, 8, replace=False, p=counts / counts.sum()) for _ in range(T)]).astype(np.int32)
    h = mx.array(rng.standard_normal((T, K)).astype(np.float32) * 0.5).astype(mx.bfloat16)
    tw = mx.softmax(mx.array(rng.standard_normal((T, 8)).astype(np.float32)), axis=-1).astype(mx.bfloat16)
    tid = mx.array(ids); mx.eval(h, tw, tid)
    rec = {"tokens": T, "ms_freetoken_full": med(lambda: mx.eval(layer.forward(h, tw, tid))), "head_only": {}}
    for N in (4, 16, 32, 64):
        top = [int(e) for e in np.argsort(-counts)[:N]]
        gpu = sorted(set(range(E)) - set(top)); order = np.array(gpu + top, np.int32)
        rank = np.empty(E, np.int32); rank[order] = np.arange(E, dtype=np.int32)
        al = moe_align(mx.take(mx.array(rank), tid), E); mx.eval(al.expert_offsets)
        nrows = int(np.array(al.expert_offsets)[len(gpu)])
        sx = mx.expand_dims(h, -2)[al.sorted_token_indices[:nrows]]
        hid = mx.take(mx.array(order), al.sorted_expert_ids[:nrows]).astype(mx.uint32); mx.eval(sx, hid)

        def proj(p, x):
            return method.scale_parts(p, banks, method.gather(p, banks, x, hid, True), hid)
        rec["head_only"][N] = {"rows_left_frac": nrows / (T * 8), "ms": med(lambda: mx.eval(method.glu(sx, proj)))}
    res.append(rec)
    print(T, round(rec["ms_freetoken_full"], 2), {N: (round(v["rows_left_frac"], 2), round(v["ms"], 2)) for N, v in rec["head_only"].items()}, flush=True)
Path(out).write_text(json.dumps(res, indent=1))
