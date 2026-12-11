"""Optimization B (Task B3, first configuration: "only expert computations on the ANE during prefill"), partial.

During PREFILL forwards (more than one token) of the chosen layers, the chosen experts run on the ANE (Core ML, fp16
dense weights) and are removed from the GPU work (skip mode: GPU computes only the other pairs, built from
FreeToken's own MoE method pieces, as in A2). DECODE forwards (one token) run FreeToken's own GPU path unchanged,
so decode stays on the GPU and no state transfer is needed: the KV cache is produced by FreeToken's GPU attention,
because attention is NOT moved (moving attention/KV construction to the ANE is the documented blocker for full B).
Partial: only the selected experts (default: the 16 most-used experts of the layer in the routing stats), not all 128.
Needs resident expert banks (engine "resident"). Off by default; wraps the layer at runtime.
arg: "L:topN[:overlap][:fine]" e.g. "14:16", "14:16:overlap", "14:16:overlap:fine"
  overlap: ANE predictions run in a worker thread (numpy + Core ML only, no MLX calls) while the main thread evaluates
           the GPU pairs; joined before combining. Records GPU eval time, ANE thread time and wall time per forward.
  fine:    buckets [4, 8, 16, 32, 64, 128, 256] instead of [4, 16, 64, 256] (less padding, 2x the models).
"""
from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

import a2_ane_expert as a2

ROOT = Path(__file__).resolve().parent.parent
BUCKETS = [4, 16, 64, 256]  # resident prefill chunks are <= 256 tokens, so <= 256 rows per expert per forward
TMP = ROOT / ".cache" / "b_models"


_EXEC = None


def _executor():
    global _EXEC
    if _EXEC is None:
        from concurrent.futures import ThreadPoolExecutor
        _EXEC = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ane")
    return _EXEC


class Stats(a2.A2Stats):
    pass


class PrefillExpertsOnANE:
    def __init__(self, inner, experts, models, stats, overlap=False):
        self.inner, self.experts, self.models, self.stats = inner, experts, models, stats
        self.expert_set = np.array(sorted(experts))
        self.overlap = overlap
        import os
        self.gather_combine = os.environ.get("B_GATHER") == "1"
        self.timing = []  # per prefill forward: gpu_eval_s, ane_s, wall_s (overlap mode)

    def _ane_all(self, h16, flat_np, k, rw_np, result):
        st, add_rows, add_vals = self.stats, [], []
        t0 = time.perf_counter()
        for e in self.experts:
            idx = np.nonzero(flat_np == e)[0]
            if idx.size == 0:
                continue
            rows = idx // k
            ys, i = [], 0
            while i < len(rows):
                n = min(len(rows) - i, max(self.models[e])); b = next(bk for bk in sorted(self.models[e]) if bk >= n)
                chunk = np.zeros((b, h16.shape[1]), dtype=np.float16); chunk[:n] = h16[rows[i:i + n]]
                ys.append(self.models[e][b].predict({"x": chunk})["y"][:n])
                st.ane_calls += 1; st.rows += n; st.padded_rows += b - n; i += n
            add_rows.append(rows); add_vals.append(np.concatenate(ys).astype(np.float32) * rw_np[idx][:, None])
        result["rows"], result["vals"], result["ane_s"] = add_rows, add_vals, time.perf_counter() - t0

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def forward(self, h, topk_weights, topk_ids, shared_expert=None):
        if h.shape[0] == 1:  # decode: FreeToken's GPU path, untouched
            return self.inner.forward(h, topk_weights, topk_ids, shared_expert)
        st, inner = self.stats, self.inner
        st.calls += 1
        method = inner.quant_method
        banks = dict(tree_flatten(inner.parameters()))
        T, k = topk_ids.shape
        t0 = time.perf_counter()
        flat = topk_ids.flatten(); mx.eval(flat)
        flat_np = np.array(flat)
        on_ane = np.isin(flat_np, self.expert_set)
        keep = np.nonzero(~on_ane)[0]
        pair = keep[np.argsort(flat_np[keep], kind="stable")]
        st.gpu_pairs += len(pair); st.skipped_pairs += int(on_ane.sum())
        tok = mx.array((pair // k).astype(np.int32)); eids = mx.array(flat_np[pair].astype(np.uint32))
        rw = method.routing_weights(banks, topk_weights, topk_ids)
        w = rw.flatten()[mx.array(pair.astype(np.int32))]
        st.host_s += time.perf_counter() - t0

        def project(p, x):
            return method.scale_parts(p, banks, method.gather(p, banks, x, eids, True), eids)

        rw_np = np.array(rw.astype(mx.float32)).reshape(-1)
        h32 = np.array(h.astype(mx.float32))
        st.fp16_overflow += int((np.abs(h32) > 65504).sum())
        h16 = h32.astype(np.float16)
        result = {}
        tw = time.perf_counter()
        th = None
        if self.overlap:
            if getattr(self, "persistent", False):  # one long-lived worker thread (B_PERSIST=1), not a new thread per call
                th = _executor().submit(self._ane_all, h16, flat_np, k, rw_np, result)
            else:
                th = threading.Thread(target=self._ane_all, args=(h16, flat_np, k, rw_np, result)); th.start()
        tg = time.perf_counter()
        if getattr(self, "gather_combine", False):
            # B_GATHER=1: no scatter-add. One table [GPU rows; ANE rows; zero row], gathered back to (T, k, D) in the
            # original pair order, then the routing-weighted sum over k (fp32), like FreeToken's own combine.
            D = h.shape[-1]
            y = method.glu(mx.expand_dims(h, -2)[tok], project).squeeze(-2) if len(pair) else mx.zeros((0, D), h.dtype)
            mx.eval(y)
            gpu_s = time.perf_counter() - tg
            if th is None:
                self._ane_all(h16, flat_np, k, rw_np, result)
            else:
                th.result() if hasattr(th, "result") else th.join()
            t0 = time.perf_counter()
            assert not result["rows"] or result.get("pairs"), "B_GATHER needs an _ane_all that returns pairs (b_fused)"
            ap = np.concatenate(result["pairs"]) if result.get("pairs") else np.zeros(0, np.int64)
            av = np.concatenate(result["uvals"]) if result.get("uvals") else np.zeros((0, D), np.float32)
            inv = np.full(T * k, len(pair) + len(ap), dtype=np.int32)
            inv[pair] = np.arange(len(pair), dtype=np.int32)
            inv[ap] = len(pair) + np.arange(len(ap), dtype=np.int32)
            table = mx.concatenate([y.astype(mx.float32), mx.array(av.astype(np.float32)), mx.zeros((1, D), mx.float32)])
            full = table[mx.array(inv)].reshape(T, k, D)
            out = (full * rw.astype(mx.float32).reshape(T, k, 1)).sum(axis=1).astype(h.dtype); mx.eval(out)
            st.host_s += time.perf_counter() - t0
        else:
            acc = mx.zeros((T, h.shape[-1]), dtype=mx.float32)
            if len(pair):
                y = method.glu(mx.expand_dims(h, -2)[tok], project).squeeze(-2)
                acc = acc.at[tok].add(y.astype(mx.float32) * w.astype(mx.float32)[:, None])
            mx.eval(acc)
            gpu_s = time.perf_counter() - tg
            if th is None:
                self._ane_all(h16, flat_np, k, rw_np, result)
            else:
                th.result() if hasattr(th, "result") else th.join()
            t0 = time.perf_counter()
            if result["rows"]:
                acc = acc.at[mx.array(np.concatenate(result["rows"]).astype(np.int32))].add(mx.array(np.concatenate(result["vals"])))
            out = acc.astype(h.dtype); mx.eval(out)
            st.host_s += time.perf_counter() - t0
        self.timing.append({"tokens": T, "gpu_eval_s": gpu_s, "ane_s": result["ane_s"], "wall_s": time.perf_counter() - tw,
                            "overlap": self.overlap, "pack_s": result.get("pack_s"), "call_s": result.get("call_s")})
        return out


def setup(sched, model_path, arg):
    parts = arg.split(":")
    L, topn = int(parts[0]), int(parts[1])
    overlap, fine = "overlap" in parts, "fine" in parts
    global BUCKETS
    BUCKETS = [4, 8, 16, 32, 64, 128, 256] if fine else [4, 16, 64, 256]
    counts = np.load(ROOT / "results/routing/counts_prefill.npy")[L]
    experts = [int(e) for e in np.argsort(-counts)[:topn]]
    dec = sched.engine.model.model.layers[L]
    assert dec.experts.quant_method.cfg.strategy == "resident", "B partial needs engine 'resident'"
    a2.BUCKETS = BUCKETS
    stats, models, t0 = Stats(), {}, time.perf_counter()
    shutil.rmtree(TMP, ignore_errors=True)
    for e in experts:
        out = TMP / f"L{L}_E{e}"; out.mkdir(parents=True)
        models[e], plan = a2.ane_only_buckets(a2._build_models(a2._expert_weights(model_path, L, e), 2816, out)[0])
        dropped = sorted(set(BUCKETS) - set(models[e]))
        if dropped:
            print(f"expert {e}: buckets planned off the ANE and dropped: {dropped}", flush=True)
    info = {"layer": L, "experts": experts, "prefill_share_of_selected": float(counts[experts].sum() / counts.sum()),
            "buckets": BUCKETS, "compile_s": time.perf_counter() - t0}
    original = dec.experts
    proxy = PrefillExpertsOnANE(original, experts, models, stats, overlap)
    info.update(overlap=overlap, fine=fine)

    def stats_fn():
        d = stats.as_dict()
        d["prefill_gpu_eval_s"] = sum(t["gpu_eval_s"] for t in proxy.timing)
        d["prefill_ane_s"] = sum(t["ane_s"] for t in proxy.timing)
        d["prefill_wall_s"] = sum(t["wall_s"] for t in proxy.timing)
        return d

    def set_on(on):
        if on:
            object.__setattr__(dec, "experts", proxy)
        else:
            dec.__dict__.pop("experts", None)
        assert (dec.experts is proxy) == on

    set_on(False)
    return set_on, stats_fn, info
