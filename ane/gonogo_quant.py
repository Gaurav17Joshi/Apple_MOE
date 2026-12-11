"""Go/no-go: can the weights MLX's affine 4-bit kernels use be represented exactly in what Core ML / ANE accept?

MLX affine: w = scale * q + bias, q in 0..15, scale and bias per group of 64 inputs (stored bf16).
MLX's quantized matmul kernels compute per group scale * sum(x*q) + bias * sum(x) in float32,
so the "true" weight is the real number scale*q + bias (computed here in float64, then checked).

Candidate Core ML representations checked:
  A. dense fp16 weights (what the ANE computes with)
  B. dense fp32 weights (Core ML accepts; ANE casts to fp16)
  C. constexpr_blockwise_shift_scale: w = scale16 * (q - offset16), offset = -bias/scale
  D. scales and biases themselves: bf16 -> fp16 exact?
Usage: uv run python ane/gonogo_quant.py MODEL OUT.json
"""
import json, sys
from pathlib import Path

import mlx.core as mx
import numpy as np

LAYERS = [0, 14, 29]
MATS = ["experts.switch_glu.gate_proj", "experts.switch_glu.up_proj", "experts.switch_glu.down_proj",
        "mlp.gate_proj", "self_attn.q_proj"]
EXPERTS = [0, 37, 101]  # a few experts per layer (expert banks are [128, out, packed])


def unpack_q(w):
    """uint32 packed 4-bit -> q values 0..15 as float32, via MLX's own dequantize with scale 1, bias 0."""
    groups = w.shape[-1] * 8 // 64
    ones = mx.ones(w.shape[:-1] + (groups,), dtype=mx.float32)
    return np.array(mx.dequantize(w, ones, mx.zeros_like(ones), group_size=64, bits=4))


def f(a):
    return np.array(a.astype(mx.float32)).astype(np.float64)


def check(name, w, s, b):
    q = unpack_q(w).astype(np.float64)
    S = np.repeat(f(s), 64, axis=-1)
    B = np.repeat(f(b), 64, axis=-1)
    true = S * q + B
    nz = true != 0
    r = {"matrix": name, "shape": list(q.shape), "elements": int(q.size)}
    for label, rec in [("fp16_dense", true.astype(np.float16).astype(np.float64)),
                       ("fp32_dense", true.astype(np.float32).astype(np.float64)),
                       ("bf16_mlx_dequantize", f(mx.dequantize(w, s, b, group_size=64, bits=4)))]:
        d = np.abs(rec - true)
        r[label] = {"exact_fraction": float((d == 0).mean()),
                    "max_abs_err": float(d.max()),
                    "max_rel_err": float((d[nz] / np.abs(true[nz])).max())}
    s16, b16 = f(s).astype(np.float16), f(b).astype(np.float16)
    r["scales_bf16_to_fp16_exact"] = bool((s16.astype(np.float64) == f(s)).all())
    r["biases_bf16_to_fp16_exact"] = bool((b16.astype(np.float64) == f(b)).all())
    r["scale_zero_count"] = int((f(s) == 0).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        off16 = np.repeat((-f(b) / f(s)).astype(np.float16).astype(np.float64), 64, axis=-1)
    S16 = np.repeat(s16.astype(np.float64), 64, axis=-1)
    recC = (S16 * (q - off16)).astype(np.float16).astype(np.float64)  # Core ML output dtype fp16
    d = np.abs(recC - true)
    r["coreml_shift_scale_fp16"] = {"exact_fraction": float(np.nanmean(d == 0)),
                                     "max_abs_err": float(np.nanmax(d))}
    return r


def main():
    model, out = Path(sys.argv[1]), Path(sys.argv[2])
    idx = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    results, cache = [], {}
    for L in LAYERS:
        for m in MATS:
            base = f"language_model.model.layers.{L}.{m}"
            t = {}
            for part in ("weight", "scales", "biases"):
                shard = idx[f"{base}.{part}"]
                if shard not in cache:
                    cache[shard] = mx.load(str(model / shard))  # lazy: only touched tensors are read
                t[part] = cache[shard][f"{base}.{part}"]
            if t["weight"].ndim == 3:
                for e in EXPERTS:
                    results.append(check(f"L{L}.{m}[e{e}]", t["weight"][e], t["scales"][e], t["biases"][e]))
            else:
                results.append(check(f"L{L}.{m}", t["weight"], t["scales"], t["biases"]))
            print(json.dumps(results[-1]), flush=True)
    out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
