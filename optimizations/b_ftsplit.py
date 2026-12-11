"""Optimization B, "FreeToken split" variant (day 3 item 3).

Prefill forwards of a wrapped layer send a chosen set of experts to the ANE, but unlike b_prefill_experts/b_fused the
GPU part is NOT rebuilt from pieces: it reuses FreeToken's own resident fast path (the trick FreeToken uses for
offload, apply_sorted_first/rest): experts are given sort ranks with the ANE's experts LAST, FreeToken's moe_align
kernel sorts the pairs by rank on the GPU, the GPU runs FreeToken's sorted gather_qmm glu on the head rows only (GPU
experts, ascending ids), the ANE fills the tail rows (same sorted order), and FreeToken's moe_combine kernel
un-sorts and sums with the routing weights (fp32 accumulate), exactly like FreeToken's own apply.
One host sync per wrapped layer forward (expert offsets + sorted token rows + hidden state for packing).
tail="gpu" computes the tail rows on the GPU with the same kernels: a control that must equal FreeToken bit-for-bit.
Decode forwards (T == 1) and small prefills (< SORT_MIN_PAIRS pairs) use FreeToken's own forward untouched.
"""
from __future__ import annotations

import threading
import time

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from ftmetal.kernel.moe.moe_align import moe_align, moe_combine
from ftmetal.layers.moe import add_shared_expert
from ftmetal.layers.quantization.moe import SORT_MIN_PAIRS

NS = [8, 16, 32, 64, 128, 256]


def slot_plan(shares, n_slots):
    """Slots per expert proportional to expected rows (>= 1 each), as a slot list of expert indices."""
    shares = np.asarray(shares, dtype=np.float64); k = np.ones(len(shares), int)
    while k.sum() < n_slots:
        k[np.argmax(shares / k)] += 1
    return [i for i in range(len(shares)) for _ in range(k[i])]


class FTSplit:
    def __init__(self, inner, ane_experts, fused=None, tail="ane", overlap=True, num_experts=128, K=2816, slots=None):
        """slots: for each slot of the fused ANE model, the index (into ane_experts) of the expert whose weights it
        holds. Default one slot per expert. A hot expert given k slots has its rows split evenly over them, so fused
        calls are not padded to the hottest expert (see slot_plan)."""
        self.inner, self.experts, self.fused, self.tail, self.overlap = inner, list(ane_experts), fused, tail, overlap
        self.slots = list(range(len(self.experts))) if slots is None else list(slots)
        self.E, self.K = num_experts, K
        gpu = sorted(set(range(num_experts)) - set(self.experts))
        self.nG = len(gpu)
        order = np.array(gpu + self.experts, dtype=np.int32)  # rank -> expert id
        rank = np.empty(num_experts, dtype=np.int32); rank[order] = np.arange(num_experts, dtype=np.int32)
        self.order_mx, self.rank_mx = mx.array(order), mx.array(rank)
        self.timing = []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def _ane_tail(self, h16, sti, offs, nrows, out):
        """Fill out [n_tail, H] (fp16) in sorted order: expert i of self.experts owns sorted rows
        offs[nG+i]:offs[nG+i+1]; one fused call per chunk of <= NS[-1] rows per expert."""
        t0 = time.perf_counter(); calls = 0
        segs = []
        for i in range(len(self.experts)):
            mine = [j for j, e in enumerate(self.slots) if e == i]
            a, b = int(offs[self.nG + i]), int(offs[self.nG + i + 1]); k = len(mine)
            cuts = [a + (b - a) * q // k for q in range(k + 1)]
            segs += [(j, cuts[q], cuts[q + 1]) for q, j in enumerate(mine)]
        segs = [(a, b) for _, a, b in sorted(segs)]  # slot order
        maxn = max(b - a for a, b in segs)
        start = 0
        while start < maxn:
            cnt = min(maxn - start, NS[-1]); bkt = next(x for x in NS if x >= cnt)
            X = np.zeros((len(segs), bkt, self.K), dtype=np.float16)
            for i, (a, b) in enumerate(segs):
                r = sti[a + start:min(b, a + start + bkt)]
                X[i, :len(r)] = h16[r]
            Y = self.fused(X); calls += 1
            for i, (a, b) in enumerate(segs):
                n = max(0, min(b, a + start + bkt) - (a + start))
                if n:
                    out[a + start - nrows:a + start - nrows + n] = Y[i, :n]
            start += bkt
        return time.perf_counter() - t0, calls

    def _segs(self, offs):
        segs = []
        for i in range(len(self.experts)):
            mine = [j for j, e in enumerate(self.slots) if e == i]
            a, b = int(offs[self.nG + i]), int(offs[self.nG + i + 1]); k = len(mine)
            cuts = [a + (b - a) * q // k for q in range(k + 1)]
            segs += [(j, cuts[q], cuts[q + 1]) for q, j in enumerate(mine)]
        return [(a, b) for _, a, b in sorted(segs)]  # slot order

    def _forward_event(self, h, h16_mx, al, offs, sti, nrows, ntot, H, T, method, banks, sorted_x, weights,
                       shared_expert, sync_s):
        """Day 4: the tail rows go GPU -> ANE -> GPU inside MLX's command buffers (optimizations/ane_handoff,
        Metal shared events). The CPU only builds two small index arrays from the expert offsets it already read;
        it never waits for the GPU or the ANE and never touches the activations."""
        tw = time.perf_counter()
        segs = self._segs(offs); S = len(segs); maxn = max(b - a for a, b in segs)
        pad = T  # index of an appended zero row
        hpad = mx.concatenate([h16_mx.reshape(T, H), mx.zeros((1, H), mx.float16)])
        ys, tidx, base, start, ci = [], np.empty(ntot - nrows, dtype=np.int64), 0, 0, 0
        while start < maxn:
            cnt = min(maxn - start, NS[-1]); bkt = next(x for x in NS if x >= cnt)
            pidx = np.full((S, bkt), pad, dtype=np.int32)
            for i, (a, b) in enumerate(segs):
                n = max(0, min(b, a + start + bkt) - (a + start))
                if n:
                    pidx[i, :n] = sti[a + start:a + start + n]
                    tidx[a + start - nrows:a + start - nrows + n] = base + i * bkt + np.arange(n)
            X = mx.take(hpad, mx.array(pidx.reshape(-1)), axis=0).reshape(S, bkt, self.K)
            ys.append(self.event.call(X, bkt, ci).reshape(S * bkt, self.K))
            base += S * bkt; start += bkt; ci += 1
        Y = ys[0] if len(ys) == 1 else mx.concatenate(ys)
        tail = mx.take(Y, mx.array(tidx), axis=0).astype(h.dtype).reshape(ntot - nrows, 1, H)
        head_ids = mx.take(self.order_mx, al.sorted_expert_ids[:nrows]).astype(mx.uint32)

        def proj_head(projection, x):
            y = method.gather(projection, banks, x, head_ids, True)
            return method.scale_parts(projection, banks, y, head_ids)
        head = method.glu(sorted_x[:nrows], proj_head) if nrows else mx.zeros((0, 1, H), h.dtype)
        out = moe_combine(mx.concatenate([head, tail]), al.pair_positions, weights)
        self.timing.append({"tokens": T, "sync_s": sync_s, "ane_calls": ci, "issue_s": time.perf_counter() - tw,
                            "rows_gpu": nrows, "rows_ane": ntot - nrows})
        return add_shared_expert(out, h, shared_expert)

    def forward(self, h, topk_weights, topk_ids, shared_expert=None):
        T = h.shape[0]
        if T == 1 or topk_ids.size < SORT_MIN_PAIRS or not self.experts:
            return self.inner.forward(h, topk_weights, topk_ids, shared_expert)
        method = self.inner.quant_method
        banks = dict(tree_flatten(self.inner.parameters()))
        t0 = time.perf_counter()
        al = moe_align(mx.take(self.rank_mx, topk_ids), self.E)
        h16_mx = h.astype(mx.float16)
        mx.eval(al.expert_offsets, al.sorted_token_indices, h16_mx)
        offs = np.array(al.expert_offsets); nrows = int(offs[self.nG]); ntot = int(offs[-1])
        sti = np.array(al.sorted_token_indices)
        sync_s = time.perf_counter() - t0
        H = h.shape[-1]
        sorted_x = mx.expand_dims(h, -2)[al.sorted_token_indices]

        def project(projection, x):
            ids = mx.take(self.order_mx, al.sorted_expert_ids[:x.shape[0]] if x.shape[0] == nrows else al.sorted_expert_ids)
            ids = ids.astype(mx.uint32)
            y = method.gather(projection, banks, x, ids, True)
            return method.scale_parts(projection, banks, y, ids)

        weights = method.routing_weights(banks, topk_weights, topk_ids)
        if self.tail == "gpu":  # control: everything on the GPU, rank-sorted
            def project_all(projection, x):
                ids = mx.take(self.order_mx, al.sorted_expert_ids).astype(mx.uint32)
                y = method.gather(projection, banks, x, ids, False)  # rank order is not ascending in expert id
                return method.scale_parts(projection, banks, y, ids)
            head_ids = mx.take(self.order_mx, al.sorted_expert_ids[:nrows]).astype(mx.uint32)
            tail_ids = mx.take(self.order_mx, al.sorted_expert_ids[nrows:]).astype(mx.uint32)

            def proj_part(ids, sorted_flag):
                def p(projection, x):
                    y = method.gather(projection, banks, x, ids, sorted_flag)
                    return method.scale_parts(projection, banks, y, ids)
                return p
            head = method.glu(sorted_x[:nrows], proj_part(head_ids, True))
            tail = method.glu(sorted_x[nrows:], proj_part(tail_ids, False))
            out = moe_combine(mx.concatenate([head, tail]), al.pair_positions, weights)
            self.timing.append({"tokens": T, "sync_s": sync_s, "rows_gpu": nrows, "rows_ane": ntot - nrows})
            return add_shared_expert(out, h, shared_expert)
        if self.tail == "event" and ntot > nrows:
            return self._forward_event(h, h16_mx, al, offs, sti, nrows, ntot, H, T, method, banks, sorted_x,
                                       weights, shared_expert, sync_s)
        h16 = np.array(h16_mx)
        tail_np = (np.zeros if self.tail == "zeros" else np.empty)((ntot - nrows, H), dtype=np.float16)
        res = {}

        def run():
            res["ane_s"], res["calls"] = self._ane_tail(h16, sti, offs, nrows, tail_np)
        th = None
        tw = time.perf_counter()
        if self.tail == "zeros":  # overhead probe: no ANE work, tail rows are zeros
            run = lambda: res.update(ane_s=0.0, calls=0)
        if self.overlap and ntot > nrows:
            th = threading.Thread(target=run); th.start()
        head_ids = mx.take(self.order_mx, al.sorted_expert_ids[:nrows]).astype(mx.uint32)

        def proj_head(projection, x):
            y = method.gather(projection, banks, x, head_ids, True)
            return method.scale_parts(projection, banks, y, head_ids)
        head = method.glu(sorted_x[:nrows], proj_head) if nrows else mx.zeros((0, 1, H), h.dtype)
        tg = time.perf_counter(); mx.eval(head); gpu_s = time.perf_counter() - tg
        if th is not None:
            th.join()
        elif ntot > nrows:
            run()
        tc = time.perf_counter()
        tail = mx.array(tail_np).astype(head.dtype).reshape(ntot - nrows, 1, H)
        out = moe_combine(mx.concatenate([head, tail]), al.pair_positions, weights)
        self.timing.append({"tokens": T, "sync_s": sync_s, "gpu_eval_s": gpu_s, "ane_s": res.get("ane_s", 0.0),
                            "ane_calls": res.get("calls", 0), "wall_s": time.perf_counter() - tw,
                            "combine_issue_s": time.perf_counter() - tc, "rows_gpu": nrows, "rows_ane": ntot - nrows})
        return add_shared_expert(out, h, shared_expert)


class AFEvent:
    """Day 4: event-synchronized ANE tail. Per bucket size an ANEForge-emitted program (MIL dir), and per (bucket,
    call index within a forward) one handle of the MLX extension optimizations/ane_handoff (own e5rt op, buffers and
    shared events), created on first use. Calls run on their own GPU stream so FreeToken's GPU experts overlap."""
    def __init__(self, W, K=2816, stream=None, zero_copy_out=True):
        import os, sys, warnings
        from pathlib import Path
        import aneforge as af
        root = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(root / ".cache/ane_handoff"))
        import _ane_handoff as ah
        warnings.filterwarnings("ignore", category=af.DispatchFloorWarning)
        self.af, self.ah, self.K, self.S = af, ah, K, len(W)
        self.wg = np.stack([w["gate_proj"].T for w in W]).astype(np.float16)
        self.wu = np.stack([w["up_proj"].T for w in W]).astype(np.float16)
        self.wd = np.stack([w["down_proj"].T for w in W]).astype(np.float16)
        self.dir = root / ".cache/ane_handoff/ftsplit"
        self.progs, self.handles, self.zc = {}, {}, zero_copy_out
        self.stream = stream if stream is not None else mx.new_stream(mx.gpu)

    def _prog(self, n):
        if n not in self.progs:
            af = self.af
            x = af.input((self.S, n, self.K)); g, u = x.bmm_weight(self.wg), x.bmm_weight(self.wu)
            a = (g + (g * g * g) * 0.044715) * 0.7978845608028654
            d = self.dir / f"n{n}"
            m = af.compile((((g * 0.5) * (a.tanh() + 1.0)) * u).bmm_weight(self.wd), opt=0, build_dir=str(d))
            self.progs[n] = (str(d), m._inputs[0][0], m._out_name); m.release()
        return self.progs[n]

    def prewarm(self, buckets=None, per_bucket=1):
        """Compile programs and create handles up front, so no ANE compile lands inside a timed request."""
        for n in (buckets or NS):
            for ci in range(per_bucket):
                X = mx.zeros((self.S, n, self.K), mx.float16)
                mx.eval(self.call(X, n, ci))

    def call(self, X, n, ci):
        key = (n, ci)
        if key not in self.handles:
            d, pin, pout = self._prog(n); nb = self.S * n * self.K * 2
            self.handles[key] = self.ah.create(d, pin, pout, nb, nb, low_latency=False, zero_copy_out=self.zc)
        return self.ah.call(X, self.handles[key], [self.S, n, self.K], self.stream)


class AFFlex:
    """Drop-in for ane_native.FlexModel built with ANEForge (direct e5rt dispatch, no Core ML; day 4): one compiled
    program per bucket in NS, same graph as build_fused (gate/up, gelu tanh, down, fp16), zero-copy input/output views.
    Called as fused(X) with X (slots, bucket, K) fp16; returns (slots, bucket, K) fp16."""
    def __init__(self, W, K=2816, ns=None):
        import os, warnings
        import aneforge as af
        root = os.environ.get("ANEFORGE_CACHE_DIR", "")
        assert root and os.path.realpath(root).startswith(os.path.realpath(os.path.join(os.path.dirname(__file__), ".."))), \
            "set ANEFORGE_CACHE_DIR inside the project"
        warnings.filterwarnings("ignore", category=af.DispatchFloorWarning)
        wg = np.stack([w["gate_proj"].T for w in W]).astype(np.float16)
        wu = np.stack([w["up_proj"].T for w in W]).astype(np.float16)
        wd = np.stack([w["down_proj"].T for w in W]).astype(np.float16)
        self.m, self.iv = {}, {}
        for n in (ns or NS):
            x = af.input((len(W), n, K)); g, u = x.bmm_weight(wg), x.bmm_weight(wu)
            a = (g + (g * g * g) * 0.044715) * 0.7978845608028654
            m = af.compile((((g * 0.5) * (a.tanh() + 1.0)) * u).bmm_weight(wd), opt=0)
            self.m[n], self.iv[n] = m, m.input_view()

    def __call__(self, X):
        n = X.shape[1]; m = self.m[n]
        self.iv[n][...] = X; m.execute()
        return np.array(m.output_view(), dtype=np.float16).reshape(X.shape)


def setup(sched, model_path, arg):
    """opt_bench module. arg "L1,L2:topn:slots[:keepalive][:int8|:aneforge]" e.g. "14:6:8:keepalive". Experts = top-n by prefill
    routing counts; slots via slot_plan. Engine must be "resident"."""
    import shutil
    from pathlib import Path
    import a2_ane_expert as a2
    import ane_native as an
    from b_fused import KeepAlive, ArmHook
    root = Path(__file__).resolve().parent.parent; tmp = root / ".cache" / "ftsplit_models"
    parts = arg.split(":"); layers = [int(x) for x in parts[0].split(",")]; topn, nslots = int(parts[1]), int(parts[2])
    keepalive = "keepalive" in parts
    counts_all = np.load(root / "results/routing/counts_prefill.npy")
    shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    proxies, info, K = {}, {"layers": {}, "topn": topn, "slots": nslots}, 2816
    for L in layers:
        counts = counts_all[L]; experts = [int(e) for e in np.argsort(-counts)[:topn]]
        slots = slot_plan(counts[experts], nslots)
        dec = sched.engine.model.model.layers[L]
        assert dec.experts.quant_method.cfg.strategy == "resident", "FTSplit needs engine 'resident'"
        W = [a2._expert_weights(model_path, L, e) for e in experts]
        if "int8" in parts:  # conv rows_slice form with int8 per-channel weights (day 3 log sec. 6)
            import coremltools as ct, coremltools.optimize.coreml as cto
            m, cs = an.build_fused_conv([W[j] for j in slots], None, tmp / f"c{L}.mlpackage", K, layout="rows", split="slice", ns=NS)
            m = cto.linear_quantize_weights(m, config=cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(
                mode="linear_symmetric", dtype="int8", granularity="per_channel")))
            m.save(str(tmp / f"q{L}.mlpackage")); m = ct.models.MLModel(str(tmp / f"q{L}.mlpackage"), compute_units=ct.ComputeUnit.CPU_AND_NE)
        elif "aneforge" in parts or "event" in parts:
            m = None
        else:
            m, cs = an.build_fused([W[j] for j in slots], None, tmp / f"L{L}.mlpackage", K, ns=NS)
        if "event" in parts:  # keep-alive pings only need one small bucket
            fused = AFFlex([W[j] for j in slots], K, ns=[NS[0]])
        else:
            fused = AFFlex([W[j] for j in slots], K) if "aneforge" in parts else an.FlexModel(an.compiled_path(m))
        for b in ([NS[0]] if "event" in parts else NS):
            fused(np.zeros((len(slots), b, K), np.float16))
        tail = "event" if "event" in parts else ("zeros" if "zeros" in parts else "ane")  # zeros: no ANE work (probe)
        fs = FTSplit(dec.experts, experts, fused=fused, slots=slots, tail=tail)
        if "event" in parts:
            fs.event = AFEvent([W[j] for j in slots], K)
            fs.event.prewarm()
        del m, W
        proxies[L] = (dec, dec.experts, fs)
        info["layers"][L] = {"experts": experts, "slots": slots, "share": float(counts[experts].sum() / counts.sum())}
    ka = None
    if keepalive:
        assert 0 not in layers
        ka = KeepAlive([(p.fused, np.zeros((len(p.slots), NS[0], K), np.float16)) for _, _, p in proxies.values()])
        d0 = sched.engine.model.model.layers[0]
        proxies["keepalive0"] = (d0, d0.experts, ArmHook(d0.experts, ka))
    info["keepalive"] = keepalive

    def stats_fn():
        tt = [dict(layer=L, **t) for L, (_, _, p) in proxies.items() if isinstance(p, FTSplit) for t in p.timing]
        d = {"forwards": len(tt), "per_forward": tt}
        for k in ("sync_s", "gpu_eval_s", "ane_s", "wall_s"):
            d[f"prefill_{k}"] = sum(t.get(k, 0.0) for t in tt)
        if ka is not None:
            d["keepalive_pings"] = ka.pings
        return d

    def set_on(on):
        for dec, orig, proxy in proxies.values():
            if on:
                object.__setattr__(dec, "experts", proxy)
            else:
                dec.__dict__.pop("experts", None)
    set_on(False)
    return set_on, stats_fn, info
