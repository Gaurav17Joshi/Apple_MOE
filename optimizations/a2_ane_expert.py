"""Optimization A, Task A2: execute ONE selected Gemma 4 expert on the ANE inside FreeToken, sequentially.

Off by default. Enabled only by calling enable(sched, layer, expert) (bench scripts expose it as --a2 L:E).
The FreeToken repository itself is not modified; this wraps one decoder layer's `experts` object at runtime.

Math (FreeToken, models/gemma4/model.py + layers/moe.py):
    routed[t] = sum_k  w[t,k] * Expert_{id[t,k]}(h[t])
A2 splits that sum exactly:
    routed[t] = sum_{k: id != E} w[t,k] * Expert_id(h[t])   (FreeToken's GPU MoE kernel, unchanged ids)
              + w_E[t] * Expert_E(h[t])                      (Core ML, ANE, only rows t that selected E)
The GPU call keeps the same ids (so routing, cache lookups and offload behaviour are unchanged) and gets the
target expert's weight set to exactly 0, so its contribution there is exactly 0.
LIMITATION (v1): FreeToken's GPU kernel still computes expert E for those rows and multiplies by 0. So this version
can show correctness and the ANE path's overhead, but it cannot save any GPU time. Removing E from the GPU kernel
needs changes inside FreeToken's MoE method (sorted-pair kernels), not attempted here.

ANE side: dense fp16 weights (the go/no-go found no exact Core ML form of MLX affine 4-bit), one compiled Core ML
program per padded row bucket. Padding rows are zeros; every op in the expert is row-independent, so padded rows
cannot affect valid rows, and they are discarded. Rows above the largest bucket are processed in chunks.
Sync and conversion costs (mx -> numpy -> MLMultiArray -> numpy -> mx) are inside the measured step time.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

BUCKETS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
ROOT = Path(__file__).resolve().parent.parent
TMP = ROOT / ".cache" / "a2_models"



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


class A2Stats:
    def __init__(self):
        self.calls = 0          # forwards of the wrapped layer
        self.ane_calls = 0      # Core ML predictions
        self.rows = 0           # valid rows sent to the ANE
        self.padded_rows = 0    # padding rows (cost included, outputs discarded)
        self.host_s = 0.0       # total wall time of the A2 extra path (sync + convert + predict + scatter)
        self.fp16_overflow = 0  # hidden values outside fp16 range (would make the conversion inexact)
        self.bucket_hist = {}
        self.gpu_pairs = 0      # skip mode: (token, expert) pairs computed on the GPU
        self.skipped_pairs = 0  # skip mode: pairs of expert E removed from the GPU work

    def as_dict(self):
        return dict(self.__dict__)


def _build_models(weights, K, out):
    """weights: dict gate/up/down -> exact float64 [out, in]. Returns {bucket: MLModel}, compile seconds."""
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    wg, wu, wd = (weights[p].astype(np.float16) for p in ("gate_proj", "up_proj", "down_proj"))
    models, t0 = {}, time.perf_counter()
    for n in BUCKETS:
        @mb.program(input_specs=[mb.TensorSpec(shape=(n, K), dtype=types.fp16)], opset_version=ct.target.macOS15)
        def prog(x):
            g = mb.linear(x=x, weight=wg)
            u = mb.linear(x=x, weight=wu)
            return mb.linear(x=mb.mul(x=mb.gelu(x=g, mode="TANH_APPROXIMATION"), y=u), weight=wd, name="y")

        m = ct.convert(prog, convert_to="mlprogram", compute_units=ct.ComputeUnit.CPU_AND_NE,
                       minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16)
        path = out / f"n{n}.mlpackage"
        m.save(str(path))
        models[n] = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    return models, time.perf_counter() - t0


def _expert_weights(model_path, L, E):
    model_path = Path(model_path)
    idx = json.loads((model_path / "model.safetensors.index.json").read_text())["weight_map"]
    w = {}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        base = f"language_model.model.layers.{L}.experts.switch_glu.{proj}"
        p = {k: mx.load(str(model_path / idx[f"{base}.{k}"]))[f"{base}.{k}"][E] for k in ("weight", "scales", "biases")}
        true = mx.dequantize(p["weight"], p["scales"].astype(mx.float32), p["biases"].astype(mx.float32),
                             group_size=64, bits=4)
        mx.eval(true)
        w[proj] = np.array(true).astype(np.float64)
    return w


class ANEExpertProxy:
    """Stands in for one decoder layer's `experts` object; same forward signature."""

    def __init__(self, inner, layer, expert, models, stats):
        self.inner, self.layer, self.expert, self.models, self.stats = inner, layer, expert, models, stats
        self.debug = None  # set to a list to record, per forward, the A2 output vs FreeToken's own routed output
        self.mode = "zero"  # "zero": GPU kernel unchanged, E's weight set to 0 (works with offload; no GPU saving)
                            # "skip": E's pairs removed before the GPU kernels (resident banks only; GPU does 7 of 8)

    def __getattr__(self, name):  # everything else (parameters, moe_layer_id, ...) is the original layer's
        return getattr(self.inner, name)

    def _ane(self, x16):
        """Core ML expert on fp16 rows, chunked to the largest bucket and zero-padded; returns float32 numpy."""
        st, ys, i = self.stats, [], 0
        while i < len(x16):
            n = min(len(x16) - i, max(self.models))
            b = next(bk for bk in sorted(self.models) if bk >= n)
            chunk = np.zeros((b, x16.shape[1]), dtype=np.float16)
            chunk[:n] = x16[i:i + n]
            ys.append(self.models[b].predict({"x": chunk})["y"][:n])
            st.ane_calls += 1; st.rows += n; st.padded_rows += b - n
            st.bucket_hist[b] = st.bucket_hist.get(b, 0) + 1
            i += n
        return np.concatenate(ys).astype(np.float32)

    def _forward_skip(self, h, topk_weights, topk_ids, mask, shared_expert):
        """GPU computes only the pairs whose expert is not E, with FreeToken's own MoE method pieces
        (method.gather = mx.gather_qmm on the layer's 4-bit banks, method.glu = gelu_tanh_and_mul, routing_weights),
        expert-sorted as FreeToken's sorted path does; combination in fp32 then one cast, as moe_combine does.
        Resident banks only (offload pools are addressed through the cache, not by expert id)."""
        assert shared_expert is None, "Gemma 4 computes its shared MLP outside the experts"
        inner, st = self.inner, self.stats
        method = inner.quant_method
        assert method.cfg.strategy == "resident", "skip mode needs resident expert banks (moe_strategy=fused)"
        from mlx.utils import tree_flatten
        banks = dict(tree_flatten(inner.parameters()))
        T, k = topk_ids.shape
        t0 = time.perf_counter()
        flat = topk_ids.flatten()
        mx.eval(flat, mask)
        flat_np = np.array(flat)
        keep = np.nonzero(flat_np != self.expert)[0]
        pair = keep[np.argsort(flat_np[keep], kind="stable")]          # expert-sorted pairs, E removed
        tok = mx.array((pair // k).astype(np.int32))
        eids = mx.array(flat_np[pair].astype(np.uint32))
        weights = method.routing_weights(banks, topk_weights, topk_ids).flatten()[mx.array(pair.astype(np.int32))]
        st.host_s += time.perf_counter() - t0
        st.gpu_pairs += len(pair); st.skipped_pairs += T * k - len(pair)

        def project(projection, x):
            y = method.gather(projection, banks, x, eids, True)
            return method.scale_parts(projection, banks, y, eids)

        y = method.glu(mx.expand_dims(h, -2)[tok], project).squeeze(-2)   # [P, H]
        acc = mx.zeros((T, h.shape[-1]), dtype=mx.float32).at[tok].add(y.astype(mx.float32) * weights.astype(mx.float32)[:, None])
        t0 = time.perf_counter()
        rows = np.nonzero(np.array(mask).any(axis=1))[0]
        if rows.size:
            r = mx.array(rows.astype(np.int32))
            w_e = (method.routing_weights(banks, topk_weights, topk_ids) * mask.astype(topk_weights.dtype)).sum(axis=-1)[r]
            x = h[r]
            mx.eval(x, w_e)
            x32 = np.array(x.astype(mx.float32))
            st.fp16_overflow += int((np.abs(x32) > 65504).sum())
            if self.mode == "skipgpu":  # CONTROL: same split, but E computed on the GPU by FreeToken's own kernel
                e_ids = mx.full((len(rows),), self.expert, dtype=mx.uint32)

                def project_e(projection, xx):
                    yy = method.gather(projection, banks, xx, e_ids, True)
                    return method.scale_parts(projection, banks, yy, e_ids)
                y_e = method.glu(mx.expand_dims(x, -2), project_e).squeeze(-2).astype(mx.float32)
            else:
                y_e = mx.array(self._ane(x32.astype(np.float16)))
            acc = acc.at[r].add(w_e.astype(mx.float32)[:, None] * y_e)
        out = acc.astype(h.dtype)
        mx.eval(out)
        st.host_s += time.perf_counter() - t0
        if self.debug is not None:
            self._record(h, topk_weights, topk_ids, out, len(rows))
        return out

    def _record(self, h, topk_weights, topk_ids, out, n_rows):
        ref = self.inner.forward(h, topk_weights, topk_ids, None)
        d = np.abs(np.array(out.astype(mx.float32)) - np.array(ref.astype(mx.float32)))
        refa = np.abs(np.array(ref.astype(mx.float32)))
        self.debug.append({"tokens": int(h.shape[0]), "rows_on_ane": int(n_rows), "max_abs": float(d.max()),
                           "rms": float(np.sqrt((d ** 2).mean())),
                           "rel_rms": float(np.sqrt((d ** 2).mean()) / max(np.sqrt((refa ** 2).mean()), 1e-30)),
                           "unequal_elements": int((d > 0).sum()), "elements": int(d.size)})

    def forward(self, hidden_states, topk_weights, topk_ids, shared_expert=None):
        st = self.stats
        st.calls += 1
        mask = topk_ids == self.expert                                   # [T, k]
        if self.mode in ("skip", "skipgpu"):
            return self._forward_skip(hidden_states, topk_weights, topk_ids, mask, shared_expert)
        zeroed = mx.where(mask, mx.zeros_like(topk_weights), topk_weights)
        routed = self.inner.forward(hidden_states, zeroed, topk_ids, shared_expert)
        t0 = time.perf_counter()
        sel = mx.any(mask, axis=-1)
        mx.eval(sel)                                                    # host sync: which rows chose E
        rows = np.nonzero(np.array(sel))[0]
        if rows.size == 0:
            st.host_s += time.perf_counter() - t0
            return routed
        r = mx.array(rows.astype(np.int32))
        w_e = (topk_weights * mask.astype(topk_weights.dtype)).sum(axis=-1)[r]   # exactly one k matches per row
        x = hidden_states[r]
        mx.eval(x, w_e)
        x32 = np.array(x.astype(mx.float32))
        st.fp16_overflow += int((np.abs(x32) > 65504).sum())
        x16 = x32.astype(np.float16)
        ys, i = [], 0
        while i < len(rows):
            n = min(len(rows) - i, max(self.models))
            b = next(bk for bk in sorted(self.models) if bk >= n)
            chunk = np.zeros((b, x16.shape[1]), dtype=np.float16)
            chunk[:n] = x16[i:i + n]
            ys.append(self.models[b].predict({"x": chunk})["y"][:n])
            st.ane_calls += 1; st.rows += n; st.padded_rows += b - n
            st.bucket_hist[b] = st.bucket_hist.get(b, 0) + 1
            i += n
        y = mx.array(np.concatenate(ys).astype(np.float32))
        contrib = (w_e.astype(mx.float32)[:, None] * y).astype(routed.dtype)
        out = routed.at[r].add(contrib)
        mx.eval(out)
        st.host_s += time.perf_counter() - t0
        if self.debug is not None:  # diagnostics only (extra GPU work), never during timed runs
            ref = self.inner.forward(hidden_states, topk_weights, topk_ids, shared_expert)
            d = np.abs(np.array(out.astype(mx.float32)) - np.array(ref.astype(mx.float32)))
            refa = np.abs(np.array(ref.astype(mx.float32)))
            self.debug.append({"tokens": int(hidden_states.shape[0]), "rows_on_ane": int(len(rows)),
                               "max_abs": float(d.max()), "rms": float(np.sqrt((d ** 2).mean())),
                               "rel_rms": float(np.sqrt((d ** 2).mean()) / max(np.sqrt((refa ** 2).mean()), 1e-30)),
                               "unequal_elements": int((d > 0).sum()), "elements": int(d.size)})
        return out


def enable(sched, model_path, layer, expert):
    """Wrap decoder layer `layer`'s experts so expert `expert` runs on the ANE. Returns (stats, info, handle)."""
    dec = sched.engine.model.model.layers[layer]
    assert getattr(dec, "is_moe", False), f"layer {layer} has no experts"
    out = TMP / f"L{layer}_E{expert}"
    shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
    w = _expert_weights(model_path, layer, expert)
    models, compile_s = _build_models(w, w["gate_proj"].shape[1], out)
    models, plans = ane_only_buckets(models)
    stats = A2Stats()
    original = dec.experts
    proxy = ANEExpertProxy(original, layer, expert, models, stats)
    object.__setattr__(dec, "experts", proxy)  # instance attribute shadows the module child; params unchanged
    info = {"a2_layer": layer, "a2_expert": expert, "a2_compile_s": compile_s, "a2_buckets_ane": sorted(models),
            "a2_planned": {str(k): v for k, v in plans.items()},
            "a2_model_dir": str(out)}
    return stats, info, (dec, original, proxy)


def set_enabled(handle, on):
    """Swap between FreeToken's own experts object (off, i.e. B0 path) and the A2 proxy (on)."""
    dec, original, proxy = handle
    if on:
        object.__setattr__(dec, "experts", proxy)
    else:
        dec.__dict__.pop("experts", None)  # falls back to the mlx Module child: FreeToken's own experts
    assert (dec.experts is proxy) == on


def setup(sched, model_path, arg):
    """Harness entry (bench/opt_bench.py). arg: "MODE;L:E,L:E,..." with MODE zero|skip; one expert per layer."""
    mode, specs = arg.split(";")
    handles, stats, infos = [], [], []
    for spec in specs.split(","):
        L, E = map(int, spec.split(":"))
        st, info, h = enable(sched, model_path, L, E)
        h[2].mode = mode
        handles.append(h); stats.append(st); infos.append(info)

    def set_on(on):
        for h in handles:
            set_enabled(h, on)

    def stats_fn():
        tot = {}
        for st in stats:
            for k, v in st.as_dict().items():
                if isinstance(v, (int, float)):
                    tot[k] = tot.get(k, 0) + v
        return tot

    set_on(False)
    return set_on, stats_fn, {"mode": mode, "experts": specs, "compile_s_total": sum(i["a2_compile_s"] for i in infos)}
