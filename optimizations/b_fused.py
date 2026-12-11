"""Optimization B, native fused variant (B-fused). Same split as b_prefill_experts (prefill only, selected experts
skipped on the GPU and computed on the ANE, decode untouched), but:
  * all selected experts of a layer run in ONE Core ML call (fused model, x: (E, n, K), weights for E experts),
    so the ~0.27 ms fixed cost per ANE dispatch is paid once per layer per prefill chunk, not once per expert;
  * one model per layer with enumerated row buckets (shared weights, no copy per bucket);
  * the call goes through ane_native (Swift bridge via ctypes): zero-copy input, GIL released during the call,
    so the ANE worker thread does not stall the main thread that drives the GPU;
  * several layers at once.
arg: "L1,L2,...:topN[:overlap][:prewarm]"   e.g. "14:16:overlap", "10,14,18,22:12:overlap:prewarm"
  prewarm: layer 0's expert block (not moved) gets a thin hook: on a prefill forward, if the ANE models have been idle
           for > 0.2 s, it starts a background thread that runs one small call (smallest bucket) on every fused model,
           so their first real call in this request does not pay the cold-start (13 to 31 ms measured in-engine).
           Layer 0's own computation is untouched.
Rows per expert above the largest bucket are split into several calls (prefill chunks are <= 256 tokens).
"""
from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path

import numpy as np

import a2_ane_expert as a2
import ane_native as an
from b_prefill_experts import PrefillExpertsOnANE, Stats

ROOT = Path(__file__).resolve().parent.parent
TMP = ROOT / ".cache" / "bfused_models"
NS = [8, 16, 32, 64, 128, 256]
K = 2816


class FusedPrefill(PrefillExpertsOnANE):
    def __init__(self, inner, experts, fused, stats, overlap):
        super().__init__(inner, experts, None, stats, overlap)
        self.fused = fused
        self.pos = {e: i for i, e in enumerate(experts)}
        import os
        self.persistent = os.environ.get("B_PERSIST") == "1"

    def _ane_all(self, h16, flat_np, k, rw_np, result):
        st, E = self.stats, len(self.experts)
        t0 = time.perf_counter()
        sel = np.nonzero(np.isin(flat_np, self.expert_set))[0]
        add_rows, add_vals, pairs, uvals = [], [], [], []
        tp = tc = 0.0
        if sel.size:
            ex = flat_np[sel]
            per = [sel[ex == e] for e in self.experts]
            maxn = max(len(p) for p in per)
            start = 0
            while start < maxn:
                cnt = min(maxn - start, NS[-1])
                b = next(x for x in NS if x >= cnt)
                t1 = time.perf_counter()
                X = np.zeros((E, b, K), dtype=np.float16)
                parts = []
                for i, p in enumerate(per):
                    q = p[start:start + b]
                    if len(q):
                        X[i, :len(q)] = h16[q // k]; parts.append((i, q))
                t2 = time.perf_counter()
                Y = self.fused(X)
                tc += time.perf_counter() - t2; tp += t2 - t1
                st.ane_calls += 1
                for i, q in parts:
                    yq = Y[i, :len(q)].astype(np.float32)
                    pairs.append(q); uvals.append(yq)
                    add_rows.append(q // k)
                    add_vals.append(yq * rw_np[q][:, None])
                    st.rows += len(q)
                st.padded_rows += E * b - sum(len(q) for _, q in parts)
                start += b
        result["rows"], result["vals"], result["ane_s"] = add_rows, add_vals, time.perf_counter() - t0
        result["pack_s"], result["call_s"] = tp, tc
        result["pairs"], result["uvals"] = pairs, uvals


class PrewarmHook:
    def __init__(self, inner, fused_models, stats):
        self.inner, self.fused, self.stats, self.last = inner, fused_models, stats, 0.0
        self.warm_s, self.idle_s = [], 0.2

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def _warm(self):
        t = time.perf_counter()
        for f, E in self.fused:
            f(np.zeros((E, NS[0], K), dtype=np.float16))
        self.warm_s.append(time.perf_counter() - t)

    def forward(self, h, topk_weights, topk_ids, shared_expert=None):
        if h.shape[0] > 1 and time.time() - self.last > self.idle_s:
            threading.Thread(target=self._warm, daemon=True).start()
        if h.shape[0] > 1:
            self.last = time.time()
        return self.inner.forward(h, topk_weights, topk_ids, shared_expert)


class KeepAlive:
    """Keeps the ANE busy during prefill so the real calls never find it idle (teammate's direction).
    A daemon thread pings every PING_GAP_S while armed; layer 0's hook re-arms it for ARM_S on every prefill forward,
    so it stops on its own during decode. targets: list of (callable, input) pinged round-robin."""
    PING_GAP_S, ARM_S = 0.003, 0.6

    def __init__(self, targets):
        self.targets, self.until, self.pings, self.ping_s = targets, 0.0, 0, 0.0
        self.th = threading.Thread(target=self._loop, daemon=True); self.th.start()

    def arm(self):
        self.until = time.time() + self.ARM_S

    def _loop(self):
        i = 0
        while True:
            if time.time() < self.until:
                f, x = self.targets[i % len(self.targets)]; i += 1
                t = time.perf_counter(); f(x); self.ping_s += time.perf_counter() - t; self.pings += 1
                time.sleep(self.PING_GAP_S)
            else:
                time.sleep(0.01)


class ArmHook:
    def __init__(self, inner, ka):
        self.inner, self.ka = inner, ka

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def forward(self, h, topk_weights, topk_ids, shared_expert=None):
        if h.shape[0] > 1:
            self.ka.arm()
        return self.inner.forward(h, topk_weights, topk_ids, shared_expert)


def setup(sched, model_path, arg):
    parts = arg.split(":")
    layers, topn, overlap = [int(x) for x in parts[0].split(",")], int(parts[1]), "overlap" in parts
    prewarm = "prewarm" in parts
    jitwarm = "jitwarm" in parts  # layer L-2 starts a small call on layer L's model just before it is needed
    keepalive = "keepalive" in parts  # ping the layer models continuously during prefill
    keepalive_tiny = "keepalive_tiny" in parts  # ping a tiny separate ANE model continuously during prefill
    counts_all = np.load(ROOT / "results/routing/counts_prefill.npy")
    shutil.rmtree(TMP, ignore_errors=True); TMP.mkdir(parents=True)
    stats, proxies, info, t0 = Stats(), {}, {"layers": {}, "topn": topn, "overlap": overlap, "buckets": NS}, time.perf_counter()
    for L in layers:
        counts = counts_all[L]
        experts = [int(e) for e in np.argsort(-counts)[:topn]]
        dec = sched.engine.model.model.layers[L]
        assert dec.experts.quant_method.cfg.strategy == "resident", "B needs engine 'resident'"
        W = [a2._expert_weights(model_path, L, e) for e in experts]
        m, cs = an.build_fused(W, None, TMP / f"L{L}.mlpackage", K, ns=NS)
        import sys; sys.path.insert(0, str(ROOT / "ane")); from matmul_crossover import planned_devices
        plan = sorted(set(planned_devices(m)))
        assert all(p.endswith("MLNeuralEngineComputeDevice") for p in plan), f"fused model not planned on the ANE: {plan}"
        fused = an.FlexModel(an.compiled_path(m))
        tw = time.perf_counter()
        for b in NS:  # Core ML prepares each enumerated shape on first use (slow); do it here, not in the run
            fused(np.zeros((len(experts), b, K), dtype=np.float16))
        warm_s = time.perf_counter() - tw
        del m, W
        proxies[L] = (dec, dec.experts, FusedPrefill(dec.experts, experts, fused, stats, overlap))
        info["layers"][L] = {"experts": experts, "prefill_share_of_selected": float(counts[experts].sum() / counts.sum()),
                             "convert_s": cs, "planned": plan, "shape_warmup_s": warm_s}
    info["setup_s"] = time.perf_counter() - t0
    info["prewarm"] = prewarm
    hook = None
    if prewarm:
        assert 0 not in layers, "prewarm hooks layer 0; do not move layer 0"
        d0 = sched.engine.model.model.layers[0]
        hook = PrewarmHook(d0.experts, [(p.fused, len(p.experts)) for _, _, p in proxies.values()], stats)
        proxies["prewarm0"] = (d0, d0.experts, hook)

    def stats_fn():
        d = stats.as_dict()
        for key in ("gpu_eval_s", "ane_s", "wall_s"):
            d[f"prefill_{key}"] = sum(t[key] for _, _, p in proxies.values() if hasattr(p, "timing") for t in p.timing)
        d["per_forward"] = [dict(layer=L, **t) for L, (_, _, p) in proxies.items() if hasattr(p, "timing") for t in p.timing]
        if hook is not None:
            d["prewarm_s"] = list(hook.warm_s)
        if ka is not None:
            d["keepalive_pings"], d["keepalive_ping_s"] = ka.pings, ka.ping_s
        return d

    def set_on(on):
        for dec, orig, proxy in proxies.values():
            if on:
                object.__setattr__(dec, "experts", proxy)
            else:
                dec.__dict__.pop("experts", None)
            assert (dec.experts is proxy) == on

    if jitwarm:
        for L in layers:
            assert L - 2 >= 0 and (L - 2) not in layers and f"jit{L}" not in proxies
            dw = sched.engine.model.model.layers[L - 2]
            hk = PrewarmHook(dw.experts, [(proxies[L][2].fused, len(proxies[L][2].experts))], stats)
            hk.idle_s = 0.0  # every prefill forward
            proxies[f"jit{L}"] = (dw, dw.experts, hk)
    info["jitwarm"] = jitwarm
    ka = None
    if keepalive or keepalive_tiny:
        assert not prewarm and 0 not in layers, "keepalive hooks layer 0 (do not combine with prewarm)"
        if keepalive_tiny:
            rng = np.random.default_rng(0)
            tw = {"gate_proj": rng.standard_normal((64, 256)) * 0.02, "up_proj": rng.standard_normal((64, 256)) * 0.02,
                  "down_proj": rng.standard_normal((256, 64)) * 0.02}
            tm, _ = an.build_fused([tw], 8, TMP / "tiny.mlpackage", K=256)
            tiny = an.NativeModel(an.compiled_path(tm), (1, 8, 256), (1, 8, 256))
            targets = [(tiny, np.zeros((1, 8, 256), np.float16))]
        else:
            targets = [(p.fused, np.zeros((len(p.experts), NS[0], K), np.float16)) for k_, (_, _, p) in proxies.items()
                       if isinstance(k_, int)]
        ka = KeepAlive(targets)
        d0 = sched.engine.model.model.layers[0]
        proxies["keepalive0"] = (d0, d0.experts, ArmHook(d0.experts, ka))
    info["keepalive"] = "tiny" if keepalive_tiny else ("models" if keepalive else None)
    set_on(False)
    return set_on, stats_fn, info
