"""Day 3 item 3 test on ONE real layer (no full model): FreeToken MoELayer with layer 14's experts (~0.4 GB).
Synthetic hidden states, routing drawn from layer 14's prefill routing counts, T tokens per forward.
Compares (a) FreeToken's own forward, (b) FTSplit tail="gpu" (control, must be bit-identical to a),
(c) FTSplit tail="ane" with top-N experts on the ANE (fused fp16, native; error vs a), and (d) our older rebuilt
path (b_prefill_experts with no experts moved) for its GPU cost. Medians of timed forwards (mx.eval).
Usage: uv run --with coremltools python bench/ftsplit_layer_test.py MODEL OUT_JSON"""
import json, os, shutil, statistics, sys, time
from pathlib import Path
import mlx.core as mx
import numpy as np
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "optimizations")); sys.path.insert(0, str(R / "ane"))
from ftmetal.layers.moe import MoELayer
from ftmetal.layers.quantization.moe import ExpertSchemes
from ftmetal.layers.quantization.config import AffineScheme
import a2_ane_expert as a2, ane_native as an  # noqa
from b_ftsplit import FTSplit, NS, slot_plan
from ftmetal.kernel.moe.moe_align import moe_align
from b_prefill_experts import PrefillExpertsOnANE, Stats

L, K, I, E = 14, 2816, 704, 128
model, out = Path(sys.argv[1]), Path(sys.argv[2])
idx = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
get = lambda p, k: mx.load(str(model / idx[f"language_model.model.layers.{L}.experts.switch_glu.{p}.{k}"]))[f"language_model.model.layers.{L}.experts.switch_glu.{p}.{k}"]
layer = MoELayer(E, 8, K, I, schemes=ExpertSchemes.uniform(AffineScheme(bits=4, group_size=64)), activation="gelu_tanh")
for k in ("weight", "scales", "biases"):
    setattr_v = {"gate_up_proj": mx.concatenate([get("gate_proj", k), get("up_proj", k)], axis=1), "down_proj": get("down_proj", k)}
    for p, v in setattr_v.items():
        getattr(layer, p)[k] = v.astype(mx.bfloat16) if k != "weight" else v
mx.eval(layer.parameters())
counts = np.load(R / "results/routing/counts_prefill.npy")[L].astype(np.float64)
rng = np.random.default_rng(0)


def med(fn, reps=20, warm=3):
    for _ in range(warm): fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(1e3 * (time.perf_counter() - t))
    return statistics.median(ts)


res = []
d = R / ".cache/ftsplit"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
for topn in [int(v) for v in os.environ.get("TOPNS", "4,8,16").split(",")]:
    experts = [int(e) for e in np.argsort(-counts)[:topn]]
    W = [a2._expert_weights(model, L, e) for e in experts]
    nslots = int(os.environ.get("SLOTS", 0)) or topn
    slots = slot_plan(counts[experts], nslots)
    kind = os.environ.get("TAILKIND", "matmul")
    if kind in ("aneforge", "event"):  # day 4: same fused graph through ANEForge (direct e5rt, no Core ML)
        from b_ftsplit import AFFlex, AFEvent
        m = None
    elif kind == "matmul":
        m, _ = an.build_fused([W[j] for j in slots], None, d / f"f{topn}.mlpackage", ns=NS)
    else:  # conv rows_slice, optionally int8 per-channel weights
        import coremltools as ct, coremltools.optimize.coreml as cto
        m, _ = an.build_fused_conv([W[j] for j in slots], None, d / f"c{topn}.mlpackage", layout="rows", split="slice", ns=NS)
        if kind == "conv_int8":
            m = cto.linear_quantize_weights(m, config=cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(
                mode="linear_symmetric", dtype="int8", granularity="per_channel")))
            m.save(str(d / f"q{topn}.mlpackage")); m = ct.models.MLModel(str(d / f"q{topn}.mlpackage"), compute_units=ct.ComputeUnit.CPU_AND_NE)
    from matmul_crossover import planned_devices
    if m is not None:
        print("planned", kind, sorted(set(planned_devices(m))), flush=True)
    fused = AFFlex([W[j] for j in slots], K) if kind in ("aneforge", "event") else an.FlexModel(an.compiled_path(m))
    evt = AFEvent([W[j] for j in slots], K, zero_copy_out=os.environ.get("ZCOUT", "1") == "1") if kind == "event" else None
    for b in NS: fused(np.zeros((len(slots), b, K), np.float16))
    for T in [int(v) for v in os.environ.get("TS", "128,256").split(",")]:
        ids = np.stack([rng.choice(E, 8, replace=False, p=counts / counts.sum()) for _ in range(T)]).astype(np.int32)
        h = mx.array(rng.standard_normal((T, K)).astype(np.float32) * 0.5).astype(mx.bfloat16)
        tw = mx.softmax(mx.array(rng.standard_normal((T, 8)).astype(np.float32)), axis=-1).astype(mx.bfloat16)
        tid = mx.array(ids); mx.eval(h, tw, tid)
        ref = layer.forward(h, tw, tid); mx.eval(ref)
        ctl = FTSplit(layer, experts, tail="gpu"); y_ctl = ctl.forward(h, tw, tid); mx.eval(y_ctl)
        ane = FTSplit(layer, experts, fused=fused, tail="ane", slots=slots, overlap=os.environ.get("OVERLAP", "1") == "1"); y_ane = ane.forward(h, tw, tid); mx.eval(y_ane)
        if evt is not None:  # day 4: event-synchronized tail (MLX extension), compared with the CPU-mediated ANEForge tail
            ev = FTSplit(layer, experts, fused=fused, tail="event", slots=slots); ev.event = evt
            y_ev = ev.forward(h, tw, tid); mx.eval(y_ev)
        zer = FTSplit(layer, experts, fused=fused, tail="zeros", slots=slots)
        zseq = FTSplit(layer, experts, fused=fused, tail="zeros", slots=slots, overlap=False)
        old = PrefillExpertsOnANE(layer, [], {}, Stats(), overlap=False); y_old = old.forward(h, tw, tid); mx.eval(y_old)
        r32 = np.array(ref.astype(mx.float32))
        rel = lambda y: float(np.sqrt(((np.array(y.astype(mx.float32)) - r32) ** 2).mean() / (r32 ** 2).mean()))
        rec = {"tail_kind": kind, "topn": topn, "slots": len(slots), "tokens": T, "rows_ane": ane.timing[-1]["rows_ane"], "rows_gpu": ane.timing[-1]["rows_gpu"],
               "ctl_equal_freetoken": bool(mx.array_equal(y_ctl, ref).item()), "ctl_max_abs": float(np.abs(np.array(y_ctl.astype(mx.float32)) - r32).max()),
               "ane_rel_rms": rel(y_ane), "old_rebuilt_rel_rms": rel(y_old),
               "ms_freetoken": med(lambda: mx.eval(layer.forward(h, tw, tid))),
               "ms_split_gpu_ctl": med(lambda: mx.eval(ctl.forward(h, tw, tid))),
               "ms_split_ane": med(lambda: mx.eval(ane.forward(h, tw, tid))),
               "ms_split_zeros": med(lambda: mx.eval(zer.forward(h, tw, tid))),
               "ms_split_zeros_seq": med(lambda: mx.eval(zseq.forward(h, tw, tid))),
               "ms_align_only": med(lambda: mx.eval(moe_align(mx.take(ane.rank_mx, tid), E).expert_offsets)),
               "ms_old_rebuilt_noane": med(lambda: mx.eval(old.forward(h, tw, tid))) if T <= 256 else None}
        if evt is not None:
            rec["event_rel_rms"] = rel(y_ev)
            rec["event_vs_cpu_tail_max_abs"] = float(np.abs(np.array(y_ev.astype(mx.float32)) - np.array(y_ane.astype(mx.float32))).max())
            rec["ms_split_event"] = med(lambda: mx.eval(ev.forward(h, tw, tid)))
            rec["ms_split_ane_again"] = med(lambda: mx.eval(ane.forward(h, tw, tid)))
            rec["ms_freetoken_again"] = med(lambda: mx.eval(layer.forward(h, tw, tid)))
        tt = ane.timing[-20:]
        for k in ("sync_s", "gpu_eval_s", "ane_s", "wall_s"):
            rec[f"split_ane_{k}_ms"] = 1e3 * statistics.median(t[k] for t in tt)
        res.append(rec)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
        Path(out).write_text(json.dumps(res, indent=1))
    del fused, m
shutil.rmtree(d, ignore_errors=True)
