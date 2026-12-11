"""Day 3 (D): a REAL Gemma 3 270M decode step on the ANE (attention + KV cache + truncated LM head), to replace the
no-attention lower bound (ane/draft_proxy_ane.py). One Core ML call per decoded token:
  inputs  x (N,640) scaled embeddings (row 0 real, rows 1..N-1 padding), cos/sin tables for the local (base 1e4) and
          global (base 1e6) RoPE (N,256), additive masks (N,C+N) for sliding (512) and full layers,
          kc / vc (18,C,256) the KV cache (host-owned, zero-copy through ane_native.MultiModel)
  outputs logits (1,V,1,N) over the top-V token subset (1x1 conv form, the only form the ANE takes for the head),
          knew / vnew (18,N,256): this step's roped keys and values; the host writes row 0 into the cache.
Validation: teacher-forced over a chat target (prompt + target tokens); argmax over the subset vs mlx_lm's logits
restricted to the same subset. Timing: median per call.
Usage: uv run --with coremltools python ane/draft_ane_gemma3.py DRAFT_MODEL OUT_JSON   (env V, N, C, WEIGHTS=fp16|int8)"""
import collections, glob, json, os, shutil, statistics, sys, time
from pathlib import Path
import numpy as np
import coremltools as ct
import coremltools.optimize.coreml as cto
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import mlx.core as mx
from mlx_lm import load
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "optimizations")); sys.path.insert(0, str(R / "ane"))
import ane_native as an
from matmul_crossover import planned_devices

V, N, C = int(os.environ.get("V", 32768)), int(os.environ.get("N", 8)), int(os.environ.get("C", 1024))
WEIGHTS = os.environ.get("WEIGHTS", "fp16")
H, I, NH, HD, NL, WIN, EPS = 640, 2048, 4, 256, 18, 512, 1e-6
GLOBAL = [i for i in range(NL) if (i + 1) % 6 == 0]
dm, out = sys.argv[1], Path(sys.argv[2])
model, tok = load(dm)
W = {k: np.array(v.astype(mx.float32)) for k, v in mx.load(str(Path(dm) / "model.safetensors")).items()}
f16 = lambda a: np.ascontiguousarray(a, dtype=np.float16)

# token subset: top V by frequency in a local corpus without the targets (same corpus as bench/d_trunc_acceptance.py)
rank_f = R / "results/day3/vocab_rank.npy"
if not rank_f.exists():
    files = glob.glob(str(R / ".cache/python/cpython-3.13*/lib/python3.13/**/*.py"), recursive=True)[:3000]
    files += [f for f in glob.glob(str(R / "**/*.md"), recursive=True) if "/.cache/" not in f]
    cnt = collections.Counter()
    for f in files:
        try:
            cnt.update(tok.encode(open(f, errors="ignore").read()[:200000]))
        except Exception:
            pass
    np.save(rank_f, np.array([t for t, _ in cnt.most_common()], dtype=np.int64))
ranked = np.load(rank_f)
subset = np.array(sorted(set(ranked[:V - 256].tolist()) | set(range(256))), dtype=np.int64)
V = len(subset)
lm_sub = f16(W["lm_head.weight"][subset])


RS = float(os.environ.get("RSCALE", 8))  # residual stream carried as x / RS: Gemma's residual reaches ~1e5 > fp16 max


def rms(x, w, s=None, post=1.0):
    """Gemma RMSNorm x * rsqrt(mean(x^2) + eps) * (1 + w), max-normalized first so that squares neither overflow nor
    fall into fp16 subnormals (the ANE flushes them): xs = x / max|x| has max 1, so mean(xs^2) >= 1/dim."""
    m = mb.maximum(x=mb.reduce_max(x=mb.abs(x=x), axes=[-1], keep_dims=True), y=np.float16(1e-3))
    xs = mb.real_div(x=x, y=m)
    ms = mb.reduce_mean(x=mb.mul(x=xs, y=xs), axes=[-1], keep_dims=True)
    return mb.mul(x=mb.mul(x=xs, y=mb.rsqrt(x=ms, epsilon=np.float16(1e-6))), y=f16((1.0 + w) * post))


def rope(x, cos, sin):  # non-traditional: rotate halves
    x1, x2 = mb.split(x=x, num_splits=2, axis=-1)
    rot = mb.concat(values=[mb.mul(x=x2, y=np.float16(-1)), x1], axis=-1)
    return mb.add(x=mb.mul(x=x, y=cos), y=mb.mul(x=rot, y=sin))


def lin(x, name):
    return mb.linear(x=x, weight=f16(W[name]))


specs = [mb.TensorSpec(shape=s_, dtype=types.fp16) for s_ in [(N, H)] + [(N, HD)] * 4 + [(N, C + N)] * 2 + [(NL, C, HD)] * 2]


@mb.program(input_specs=specs, opset_version=ct.target.macOS15)
def prog(x, cosl, sinl, cosg, sing, maskl, maskg, kc, vc):
    kcs, vcs = mb.split(x=kc, num_splits=NL, axis=0), mb.split(x=vc, num_splits=NL, axis=0)
    kn, vn = [], []
    for i in range(NL):
        p = f"model.layers.{i}."
        g = i in GLOBAL
        cos, sin, mask = (cosg, sing, maskg) if g else (cosl, sinl, maskl)
        xn = rms(x, W[p + "input_layernorm.weight"])
        q = mb.transpose(x=mb.reshape(x=lin(xn, p + "self_attn.q_proj.weight"), shape=[N, NH, HD]), perm=[1, 0, 2])
        q = rope(rms(q, W[p + "self_attn.q_norm.weight"], 1.0), cos, sin)  # (NH,N,HD)
        k = rope(rms(lin(xn, p + "self_attn.k_proj.weight"), W[p + "self_attn.k_norm.weight"], 1.0), cos, sin)  # (N,HD)
        v = lin(xn, p + "self_attn.v_proj.weight")
        k3, v3 = mb.reshape(x=k, shape=[1, N, HD]), mb.reshape(x=v, shape=[1, N, HD])
        kn.append(k3); vn.append(v3)
        K = mb.concat(values=[kcs[i], k3], axis=1); Vv = mb.concat(values=[vcs[i], v3], axis=1)  # (1,C+N,HD)
        sc = mb.add(x=mb.mul(x=mb.matmul(x=q, y=K, transpose_y=True), y=np.float16(HD ** -0.5)), y=mask)
        a = mb.matmul(x=mb.softmax(x=sc, axis=-1), y=Vv)  # (NH,N,HD)
        a = mb.reshape(x=mb.transpose(x=a, perm=[1, 0, 2]), shape=[N, NH * HD])
        x = mb.add(x=x, y=rms(lin(a, p + "self_attn.o_proj.weight"), W[p + "post_attention_layernorm.weight"], post=1.0 / RS))
        hn = rms(x, W[p + "pre_feedforward_layernorm.weight"])
        mlp = lin(mb.mul(x=mb.gelu(x=lin(hn, p + "mlp.gate_proj.weight"), mode="TANH_APPROXIMATION"),
                         y=lin(hn, p + "mlp.up_proj.weight")), p + "mlp.down_proj.weight")
        x = mb.add(x=x, y=rms(mlp, W[p + "post_feedforward_layernorm.weight"], post=1.0 / RS))
    hf = rms(x, W["model.norm.weight"])
    hc = mb.reshape(x=mb.transpose(x=hf, perm=[1, 0]), shape=[1, H, 1, N])
    lc = mb.conv(x=hc, weight=lm_sub[:, :, None, None], pad_type="valid")  # (1,V,1,N)
    logits = mb.transpose(x=mb.reshape(x=lc, shape=[V, N]), perm=[1, 0], name="logits")  # (N,V)
    return logits, mb.concat(values=kn, axis=0, name="knew"), mb.concat(values=vn, axis=0, name="vnew")


d = R / ".cache/draftane"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
t0 = time.time()
m = ct.convert(prog, convert_to="mlprogram", compute_units=ct.ComputeUnit.CPU_AND_NE,
               minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16)
if WEIGHTS.startswith("pal"):  # e.g. pal6u: uniform per-tensor palettization (no sklearn needed)
    m = cto.palettize_weights(m, config=cto.OptimizationConfig(global_config=cto.OpPalettizerConfig(
        mode="uniform", nbits=int(WEIGHTS[3]), granularity="per_tensor")))
elif WEIGHTS == "int8":
    m = cto.linear_quantize_weights(m, config=cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype="int8", granularity="per_channel")))
m.save(str(d / "step.mlpackage")); m = ct.models.MLModel(str(d / "step.mlpackage"), compute_units=ct.ComputeUnit.CPU_AND_NE)
plan = collections.Counter(p.split(":")[-1] for p in planned_devices(m))
cpu_ops = sorted({p.split(":")[0] for p in planned_devices(m) if not p.endswith("NeuralEngineComputeDevice")})
print("convert", round(time.time() - t0, 1), "s; plan", dict(plan), "non-ANE ops", cpu_ops, flush=True)

# host buffers
emb = f16(W["model.embed_tokens.weight"] * np.float32(np.sqrt(H) / RS))
del W
bufs = {n: np.zeros(s, np.float16) for n, s in (("x", (N, H)), ("cosl", (N, HD)), ("sinl", (N, HD)), ("cosg", (N, HD)),
                                                 ("sing", (N, HD)), ("maskl", (N, C + N)), ("maskg", (N, C + N)),
                                                 ("kc", (NL, C, HD)), ("vc", (NL, C, HD)))}
outs = {"logits": np.zeros((N, V), np.float16), "knew": np.zeros((NL, N, HD), np.float16), "vnew": np.zeros((NL, N, HD), np.float16)}
step = an.MultiModel(an.compiled_path(m), bufs, outs, units=int(os.environ.get("UNITS", 0)))
inv = {b: 1.0 / (b ** (np.arange(0, HD, 2) / HD)) for b in (1e4, 1e6)}


def tables(pos, base):
    ang = pos * inv[base]; c, s = np.cos(ang), np.sin(ang)
    return np.concatenate([c, c]), np.concatenate([s, s])


def run_pos(tok_id, pos):
    bufs["x"][0] = emb[tok_id]
    for (cn, sn, base) in (("cosl", "sinl", 1e4), ("cosg", "sing", 1e6)):
        c, s = tables(pos, base); bufs[cn][0] = c; bufs[sn][0] = s
    for mk, win in (("maskl", WIN), ("maskg", None)):
        mrow = np.full(C + N, -30000.0, np.float32)
        lo = 0 if win is None else max(0, pos - win + 1)
        mrow[lo:pos] = 0.0; mrow[C] = 0.0
        bufs[mk][0] = mrow
    step()
    bufs["kc"][:, pos] = outs["knew"][:, 0]; bufs["vc"][:, pos] = outs["vnew"][:, 0]
    return outs["logits"][0]


for r in range(1, N):  # padding rows attend only to themselves
    bufs["maskl"][r] = -30000; bufs["maskl"][r, C + r] = 0; bufs["maskg"][r] = -30000; bufs["maskg"][r, C + r] = 0
targets = json.loads((R / "results/d/chat_targets.json").read_text())
res = {"residual_scale": RS, "V": V, "N": N, "C": C, "weights": WEIGHTS, "plan": dict(plan), "non_ane_ops": cpu_ops, "workloads": {}}
sub_mx = mx.array(subset)
for name in os.environ.get("WORKLOADS", "short_code,doc_questions").split(","):
    seq = targets[name]["prompt_ids"] + targets[name]["token_ids"]
    assert len(seq) <= C
    ref = model(mx.array(seq)[None])[0]
    ref = np.array(mx.take(ref, sub_mx, axis=1).astype(mx.float32)); mx.clear_cache()
    bufs["kc"][:] = 0; bufs["vc"][:] = 0
    agree, rel, ts, finite, hit, hit_ref, conf = [], [], [], True, [], [], []
    for pos, t in enumerate(seq):
        t1 = time.perf_counter(); lg = run_pos(t, pos).astype(np.float32); ts.append(time.perf_counter() - t1)
        finite &= bool(np.isfinite(lg).all())
        agree.append(int(lg.argmax() == ref[pos].argmax()))
        if pos + 1 < len(seq):
            e = np.exp(lg - lg.max()); conf.append(float(e.max() / e.sum()))
            hit.append(int(subset[lg.argmax()] == seq[pos + 1])); hit_ref.append(int(subset[ref[pos].argmax()] == seq[pos + 1]))
        rel.append(float(np.sqrt(((lg - ref[pos]) ** 2).mean() / (ref[pos] ** 2).mean())))
    P = len(targets[name]["prompt_ids"])
    rec = {"positions": len(seq), "argmax_agree_all": float(np.mean(agree)), "argmax_agree_target_part": float(np.mean(agree[P - 1:])),
           "logit_rel_rms_median": float(np.median(rel)),
           "next_token_match_target_part": float(np.mean(hit[P - 1:])), "hit_target_part": hit[P - 1:], "conf_target_part": conf[P - 1:], "next_token_match_ref_drafter_same_subset": float(np.mean(hit_ref[P - 1:])), "all_finite": finite,
           "step_ms_median": 1e3 * statistics.median(ts), "rel_per_pos": rel[:40], "step_ms_p90": 1e3 * float(np.percentile(ts, 90))}
    res["workloads"][name] = rec; print(name, json.dumps(rec), flush=True)
    out.write_text(json.dumps(res, indent=1))
# pure call time (no host work), warm and back to back
ts = []
for _ in range(100):
    t1 = time.perf_counter(); step(); ts.append(time.perf_counter() - t1)
res["call_only_ms_median"] = 1e3 * statistics.median(ts); print("call only", round(res["call_only_ms_median"], 3), "ms", flush=True)
out.write_text(json.dumps(res, indent=1))
del step, m; shutil.rmtree(d, ignore_errors=True)
