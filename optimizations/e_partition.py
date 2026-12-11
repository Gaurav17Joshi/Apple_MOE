"""Optimization E (Task E1/E2): partition one Linear's output dimension between GPU and ANE.

Y = X W^T with W = [W_gpu; W_ane] split along the OUTPUT dim (rows of W):
    Y[:, :g]  = FreeToken's own quantized linear (same method.apply, same 4-bit weights, rows sliced)  -> GPU
    Y[:, g:]  = Core ML fp16 dense linear of the remaining rows                                        -> ANE
    Y = concat(Y_gpu, Y_ane) in the original column order.
Every output column is an independent dot product, so slicing rows does not change the GPU columns' math.
ANE columns use fp16 dense weights (no exact Core ML form of MLX affine 4-bit; see go/no-go), so they are rounded.
Split point g is aligned to 64 output rows; the actual ratio is recorded. Token counts are padded to a bucket
(zero rows, row-independent op, outputs discarded). Sync and conversions are inside the measured time.
Wraps the Linear at runtime; FreeToken's files are unchanged. Off by default.
arg: "LAYERS;RATIO" e.g. "14;0.5" or "0,14,29;0.25" (ratio = requested fraction of output rows on the ANE).
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

BUCKETS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
ROOT = Path(__file__).resolve().parent.parent
TMP = ROOT / ".cache" / "e_models"



def ane_only_buckets(models):
    """Drop buckets whose compute plan puts any op on a non-ANE device (no silent CPU fallback); returns
    (kept models, plan per bucket). Inputs smaller than the smallest kept bucket get padded up to it."""
    import sys as _s
    from pathlib import Path as _P
    _s.path.insert(0, str(_P(__file__).resolve().parent.parent / "ane"))
    from matmul_crossover import planned_devices
    plans, kept = {}, {}
    for n, m in models.items():
        p = planned_devices(m)
        plans[n] = p
        devs = {x.split(":")[-1] for x in p}
        if devs == {"MLNeuralEngineComputeDevice"}:
            kept[n] = m
    return kept, plans


class Stats:
    def __init__(self):
        self.calls = self.ane_calls = self.rows = self.padded_rows = 0
        self.host_s = 0.0

    def as_dict(self):
        return dict(self.__dict__)


class PartitionedLinear:
    def __init__(self, inner, g, models, stats):
        self.inner, self.g, self.models, self.stats = inner, g, models, stats
        w = dict(tree_flatten(inner.parameters()))
        self.gpu_w = {k: v[:g] for k, v in w.items() if k in ("weight", "scales", "biases")}
        mx.eval(list(self.gpu_w.values()))

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def forward(self, x):
        st = self.stats
        st.calls += 1
        if not self.models:  # ratio rounds to 0 ANE rows: plain FreeToken path
            return self.inner.forward(x)
        method = self.inner.quant_method
        y_gpu = method.apply(self.gpu_w, x) if self.g > 0 else None
        t0 = time.perf_counter()
        x16 = np.array(x.astype(mx.float16)) if x.dtype != mx.float16 else np.array(x)
        T, outs, i = x16.shape[0], [], 0
        while i < T:
            n = min(T - i, max(self.models)); b = next(bk for bk in sorted(self.models) if bk >= n)
            chunk = np.zeros((b, x16.shape[1]), dtype=np.float16); chunk[:n] = x16[i:i + n]
            outs.append(self.models[b].predict({"x": chunk})["y"][:n])
            st.ane_calls += 1; st.rows += n; st.padded_rows += b - n; i += n
        y_ane = mx.array(np.concatenate(outs)).astype(x.dtype)
        y = y_ane if y_gpu is None else mx.concatenate([y_gpu, y_ane], axis=-1)
        if "bias" in self.inner:
            y = y + self.inner.bias
        mx.eval(y)
        st.host_s += time.perf_counter() - t0
        return y


def _build(w_ane16, out_dir):
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    K = w_ane16.shape[1]
    models = {}
    for n in BUCKETS:
        @mb.program(input_specs=[mb.TensorSpec(shape=(n, K), dtype=types.fp16)], opset_version=ct.target.macOS15)
        def prog(x):
            return mb.linear(x=x, weight=w_ane16, name="y")
        m = ct.convert(prog, convert_to="mlprogram", compute_units=ct.ComputeUnit.CPU_AND_NE,
                       minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16)
        p = out_dir / f"n{n}.mlpackage"; m.save(str(p))
        models[n] = ct.models.MLModel(str(p), compute_units=ct.ComputeUnit.CPU_AND_NE)
    return models


def setup(sched, model_path, arg):
    layers_s, ratio_s = arg.split(";")
    ratio = float(ratio_s)
    layers = [int(v) for v in layers_s.split(",")]
    stats, wrapped, info = Stats(), [], {"requested_ratio": ratio, "layers": layers, "per_layer": []}
    t0 = time.perf_counter()
    for L in layers:
        attn = sched.engine.model.model.layers[L].self_attn
        lin = attn.o_proj
        q = lin.quant_method.scheme
        w = dict(tree_flatten(lin.parameters()))
        out_rows = w["weight"].shape[0]
        g = out_rows - int(round(ratio * out_rows / 64)) * 64  # GPU rows; ANE rows multiple of 64
        true = mx.dequantize(w["weight"][g:], w["scales"][g:].astype(mx.float32), w["biases"][g:].astype(mx.float32),
                             group_size=q.group_size, bits=q.bits)
        mx.eval(true)
        out_dir = TMP / f"L{L}_r{ratio}"; shutil.rmtree(out_dir, ignore_errors=True); out_dir.mkdir(parents=True)
        models = _build(np.array(true).astype(np.float16), out_dir) if g < out_rows else {}
        plans = {}
        if models:
            models, plans = ane_only_buckets(models)
        p = PartitionedLinear(lin, g, models, stats)
        wrapped.append((attn, lin, p))
        info["per_layer"].append({"layer": L, "out_rows": out_rows, "gpu_rows": g, "ane_rows": out_rows - g,
                                  "actual_ratio": (out_rows - g) / out_rows, "ane_buckets": sorted(models),
                                  "planned": {str(k): v for k, v in plans.items()}})
    info["compile_s"] = time.perf_counter() - t0

    def set_on(on):
        for attn, lin, p in wrapped:
            if on:
                object.__setattr__(attn, "o_proj", p)
            else:
                attn.__dict__.pop("o_proj", None)
            assert (attn.o_proj is p) == on

    set_on(False)
    return set_on, stats.as_dict, info
