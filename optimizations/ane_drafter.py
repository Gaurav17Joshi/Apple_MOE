"""Day 3 (D): Gemma 3 270M drafter on the ANE as a reusable class (graph validated in ane/draft_ane_gemma3.py,
results/day3_log.md section 8). One Core ML call runs up to N tokens (rows) at consecutive positions with a host-owned
KV cache: prefill feeds the prompt N tokens per call; decoding feeds 1 token per call (padding rows 1..N-1).
Vocabulary: top-V tokens from results/day3/vocab_rank.npy (+ ids < 256). Residual stream carried / 8, max-normalized
RMSNorm (fp16 fixes, see the log).
    d = AneDrafter(model_dir, weights="int8"); d.prefill(prompt_ids); t = d.next(last_token)   # returns a token id
    d.truncate(n) drops cache positions >= n (after a rejected draft)."""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
H, I, NH, HD, NL, WIN = 640, 2048, 4, 256, 18, 512
GLOBAL = [i for i in range(NL) if (i + 1) % 6 == 0]
RS = 8.0


def _build(W, lm_sub, N, C, weights, path, ring=False):
    import coremltools as ct
    import coremltools.optimize.coreml as cto
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    f16 = lambda a: np.ascontiguousarray(a, dtype=np.float16)
    V = lm_sub.shape[0]

    def rms(x, w, post=1.0):
        m = mb.maximum(x=mb.reduce_max(x=mb.abs(x=x), axes=[-1], keep_dims=True), y=np.float16(1e-3))
        xs = mb.real_div(x=x, y=m)
        ms = mb.reduce_mean(x=mb.mul(x=xs, y=xs), axes=[-1], keep_dims=True)
        return mb.mul(x=mb.mul(x=xs, y=mb.rsqrt(x=ms, epsilon=np.float16(1e-6))), y=f16((1.0 + w) * post))

    def rope(x, cos, sin):
        x1, x2 = mb.split(x=x, num_splits=2, axis=-1)
        return mb.add(x=mb.mul(x=x, y=cos), y=mb.mul(x=mb.concat(values=[mb.mul(x=x2, y=np.float16(-1)), x1], axis=-1), y=sin))

    lin = lambda x, n: mb.linear(x=x, weight=f16(W[n]))
    CL = WIN + N if ring else C  # ring: N spare slots so rolling back up to N rejected tokens loses nothing
    nloc, nglob = NL - len(GLOBAL), len(GLOBAL)
    if ring:
        specs = [mb.TensorSpec(shape=s, dtype=types.fp16) for s in [(N, H)] + [(N, HD)] * 4 + [(N, CL + N), (N, C + N)]
                 + [(nloc, CL, HD)] * 2 + [(nglob, C, HD)] * 2]
    else:
        specs = [mb.TensorSpec(shape=s, dtype=types.fp16) for s in [(N, H)] + [(N, HD)] * 4 + [(N, C + N)] * 2 + [(NL, C, HD)] * 2]

    def body(x, cosl, sinl, cosg, sing, maskl, maskg, kcs, vcs):
        kn, vn = [], []
        for i in range(NL):
            p = f"model.layers.{i}."
            cos, sin, mask = (cosg, sing, maskg) if i in GLOBAL else (cosl, sinl, maskl)
            xn = rms(x, W[p + "input_layernorm.weight"])
            q = mb.transpose(x=mb.reshape(x=lin(xn, p + "self_attn.q_proj.weight"), shape=[N, NH, HD]), perm=[1, 0, 2])
            q = rope(rms(q, W[p + "self_attn.q_norm.weight"]), cos, sin)
            k = rope(rms(lin(xn, p + "self_attn.k_proj.weight"), W[p + "self_attn.k_norm.weight"]), cos, sin)
            v = lin(xn, p + "self_attn.v_proj.weight")
            k3, v3 = mb.reshape(x=k, shape=[1, N, HD]), mb.reshape(x=v, shape=[1, N, HD])
            kn.append(k3); vn.append(v3)
            K = mb.concat(values=[kcs[i], k3], axis=1); Vv = mb.concat(values=[vcs[i], v3], axis=1)
            sc = mb.add(x=mb.mul(x=mb.matmul(x=q, y=K, transpose_y=True), y=np.float16(HD ** -0.5)), y=mask)
            a = mb.reshape(x=mb.transpose(x=mb.matmul(x=mb.softmax(x=sc, axis=-1), y=Vv), perm=[1, 0, 2]), shape=[N, NH * HD])
            x = mb.add(x=x, y=rms(lin(a, p + "self_attn.o_proj.weight"), W[p + "post_attention_layernorm.weight"], 1.0 / RS))
            hn = rms(x, W[p + "pre_feedforward_layernorm.weight"])
            mlp = lin(mb.mul(x=mb.gelu(x=lin(hn, p + "mlp.gate_proj.weight"), mode="TANH_APPROXIMATION"),
                             y=lin(hn, p + "mlp.up_proj.weight")), p + "mlp.down_proj.weight")
            x = mb.add(x=x, y=rms(mlp, W[p + "post_feedforward_layernorm.weight"], 1.0 / RS))
        hc = mb.reshape(x=mb.transpose(x=rms(x, W["model.norm.weight"]), perm=[1, 0]), shape=[1, H, 1, N])
        lc = mb.conv(x=hc, weight=lm_sub[:, :, None, None], pad_type="valid")
        logits = mb.transpose(x=mb.reshape(x=lc, shape=[V, N]), perm=[1, 0], name="logits")
        return logits, mb.concat(values=kn, axis=0, name="knew"), mb.concat(values=vn, axis=0, name="vnew")

    if ring:
        @mb.program(input_specs=specs, opset_version=ct.target.macOS15)
        def prog(x, cosl, sinl, cosg, sing, maskl, maskg, kcl, vcl, kcg, vcg):
            kl, vl = mb.split(x=kcl, num_splits=nloc, axis=0), mb.split(x=vcl, num_splits=nloc, axis=0)
            kg, vg = mb.split(x=kcg, num_splits=nglob, axis=0), mb.split(x=vcg, num_splits=nglob, axis=0)
            kcs, vcs, il, ig = [], [], 0, 0
            for i in range(NL):
                if i in GLOBAL:
                    kcs.append(kg[ig]); vcs.append(vg[ig]); ig += 1
                else:
                    kcs.append(kl[il]); vcs.append(vl[il]); il += 1
            return body(x, cosl, sinl, cosg, sing, maskl, maskg, kcs, vcs)
    else:
        @mb.program(input_specs=specs, opset_version=ct.target.macOS15)
        def prog(x, cosl, sinl, cosg, sing, maskl, maskg, kc, vc):
            return body(x, cosl, sinl, cosg, sing, maskl, maskg, mb.split(x=kc, num_splits=NL, axis=0), mb.split(x=vc, num_splits=NL, axis=0))

    m = ct.convert(prog, convert_to="mlprogram", compute_units=ct.ComputeUnit.CPU_AND_NE,
                   minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16)
    if weights == "int8":
        m = cto.linear_quantize_weights(m, config=cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype="int8", granularity="per_channel")))
    m.save(str(path))
    return ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)


class AneDrafter:
    def __init__(self, model_dir, V=32768, N=16, C=1024, weights="int8", tmp=None, ring=False):
        import mlx.core as mx
        import ane_native as an
        self.N, self.C, self.ring = N, C, ring
        self.CL = WIN + N if ring else C
        self.loc = [i for i in range(NL) if i not in GLOBAL]
        W = {k: np.array(v.astype(mx.float32)) for k, v in mx.load(str(Path(model_dir) / "model.safetensors")).items()}
        ranked = np.load(ROOT / "results/day3/vocab_rank.npy")
        self.subset = np.array(sorted(set(ranked[:V - 256].tolist()) | set(range(256))), dtype=np.int64)
        self.tmp = Path(tmp or ROOT / ".cache/ane_drafter"); shutil.rmtree(self.tmp, ignore_errors=True); self.tmp.mkdir(parents=True)
        t0 = time.time()
        self.mlmodel = _build(W, np.ascontiguousarray(W["lm_head.weight"][self.subset], dtype=np.float16), N, C, weights,
                              self.tmp / "step.mlpackage", ring=ring)
        self.build_s = time.time() - t0
        self.emb = np.ascontiguousarray(W["model.embed_tokens.weight"] * np.float32(np.sqrt(H) / RS), dtype=np.float16)
        del W
        caches = ((("kcl", (len(self.loc), self.CL, HD)), ("vcl", (len(self.loc), self.CL, HD)),
                   ("kcg", (len(GLOBAL), C, HD)), ("vcg", (len(GLOBAL), C, HD))) if ring else
                  (("kc", (NL, C, HD)), ("vc", (NL, C, HD))))
        self.b = {n: np.zeros(s, np.float16) for n, s in (("x", (N, H)), ("cosl", (N, HD)), ("sinl", (N, HD)),
                  ("cosg", (N, HD)), ("sing", (N, HD)), ("maskl", (N, self.CL + N)), ("maskg", (N, C + N))) + caches}
        self.o = {"logits": np.zeros((N, len(self.subset)), np.float16), "knew": np.zeros((NL, N, HD), np.float16),
                  "vnew": np.zeros((NL, N, HD), np.float16)}
        self.model = an.MultiModel(an.compiled_path(self.mlmodel), self.b, self.o)
        pos = np.arange(C + N)[:, None]
        self.tab = {}
        for base in (1e4, 1e6):
            ang = pos * (1.0 / base ** (np.arange(0, HD, 2) / HD))[None]
            self.tab[base] = (np.concatenate([np.cos(ang)] * 2, -1).astype(np.float16), np.concatenate([np.sin(ang)] * 2, -1).astype(np.float16))
        self.n = 0  # tokens in cache
        self.calls, self.call_s = 0, 0.0
        import threading
        self.lock = threading.Lock(); self.ka_until = 0.0; self.pings = 0; self.ka_gap = 0.003
        self._ka = None

    def keepalive(self, gap_s=0.003):
        """Teammate's direction: while armed (arm(seconds)), a thread re-runs the model on the current buffers every
        gap_s so the ANE never idles. Pings write only the output buffers; _run holds the lock and reads its outputs
        before releasing, so pings cannot corrupt the cache."""
        import threading
        self.ka_gap = gap_s
        if self._ka is None:
            def loop():
                while self.model is not None:
                    if time.time() < self.ka_until:
                        with self.lock:
                            self.model(); self.pings += 1
                        time.sleep(self.ka_gap)
                    else:
                        time.sleep(0.002)
            self._ka = threading.Thread(target=loop, daemon=True); self._ka.start()

    def arm(self, seconds):
        self.ka_until = time.time() + seconds

    def reset(self):
        self.n = 0

    def truncate(self, n):
        self.n = min(self.n, n)

    def _run(self, toks):
        """Feed tokens at positions n..n+len-1 (len <= N); write their k/v into the cache; return logits rows."""
        N, C, n, r = self.N, self.C, self.n, len(toks)
        assert r <= N and n + r <= C
        b = self.b
        b["x"][:r] = self.emb[toks]; b["x"][r:] = 0
        for (cn, sn, base) in (("cosl", "sinl", 1e4), ("cosg", "sing", 1e6)):
            c, s = self.tab[base]; b[cn][:r] = c[n:n + r]; b[sn][:r] = s[n:n + r]
        for mk, win, CC in (("maskl", WIN, self.CL), ("maskg", None, C)):
            M = b[mk]; M[:] = -30000
            for j in range(N):
                if j < r:
                    p = n + j; lo = 0 if win is None else max(0, p - win + 1)
                    if self.ring and win is not None:
                        M[j, np.arange(lo, n) % CC] = 0
                    else:
                        M[j, lo:n] = 0
                    M[j, CC + max(0, lo - n):CC + j + 1] = 0
                else:
                    M[j, CC + j] = 0
        with self.lock:
            t = time.perf_counter(); self.model(); self.call_s += time.perf_counter() - t; self.calls += 1
            if self.ring:
                sl = np.arange(n, n + r) % self.CL
                for c_, o_ in (("kcl", "knew"), ("vcl", "vnew")):
                    b[c_][:, sl] = self.o[o_][self.loc, :r]
                b["kcg"][:, n:n + r] = self.o["knew"][GLOBAL, :r]; b["vcg"][:, n:n + r] = self.o["vnew"][GLOBAL, :r]
            else:
                b["kc"][:, n:n + r] = self.o["knew"][:, :r]; b["vc"][:, n:n + r] = self.o["vnew"][:, :r]
            lg = self.o["logits"][:r].copy()
        self.n += r
        return lg

    def prefill(self, toks):
        """Feed all but nothing returned except the draft after the last token."""
        for s in range(0, len(toks), self.N):
            lg = self._run(list(toks[s:s + self.N]))
        return int(self.subset[int(np.argmax(lg[-1]))])

    def step(self, toks):
        """Feed 1..N tokens in ONE call (e.g. an accepted draft plus the target's bonus token); return
        (drafted next token id, drafter confidence = softmax max over the subset)."""
        lg = self._run(list(toks))[-1].astype(np.float32)
        e = np.exp(lg - lg.max())
        i = int(np.argmax(lg))
        return int(self.subset[i]), float(e[i] / e.sum())

    def next(self, tok):
        """Feed one token; return the drafted next token id."""
        lg = self._run([tok])
        return int(self.subset[int(np.argmax(lg[0]))])

    def close(self):
        self.model = None
        shutil.rmtree(self.tmp, ignore_errors=True)
