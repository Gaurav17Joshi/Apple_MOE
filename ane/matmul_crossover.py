"""Task 3.2 / 3.5: Y = X W^T on real Gemma 4 weights, GPU (MLX) vs ANE (Core ML), N = 1..1024 tokens.

Backends per (matrix, N):
  gpu_q4    MLX quantized_matmul on the checkpoint's affine 4-bit weights (what FreeToken runs)
  gpu_fp16  MLX matmul on dense fp16 weights (matched control for the ANE's representation)
  ane_fp16  Core ML, dense fp16 weights, compute_units=CPU_AND_NE, one compiled model per N
Timing: per call, synchronous (mx.eval for MLX; Core ML predict returns host numpy). ANE time includes
numpy <-> MLMultiArray conversion; MLX -> numpy conversion of X is timed separately (conv_ms).
ANE placement: Core ML compute plan (planned) + timestamps of a 2 s sustained ANE loop per (matrix, N)
to match against powermetrics "ANE Power" (observed).
Inputs X are k/64 for integer k in [-128, 128): exact in fp16 and bf16, so all backends see identical X.
Usage: uv run --with coremltools python ane/matmul_crossover.py MODEL OUT_DIR
"""
import json, random, shutil, statistics, sys, time, traceback
from pathlib import Path

import mlx.core as mx
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

NS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
MATS = [  # (name, tensor base, expert index or None)
    ("expert_gate L14 e101", "language_model.model.layers.14.experts.switch_glu.gate_proj", 101),
    ("expert_down L14 e101", "language_model.model.layers.14.experts.switch_glu.down_proj", 101),
    ("expert_up L14 e101", "language_model.model.layers.14.experts.switch_glu.up_proj", 101),
    ("expert_gate L0 e37", "language_model.model.layers.0.experts.switch_glu.gate_proj", 37),
    ("expert_down L0 e37", "language_model.model.layers.0.experts.switch_glu.down_proj", 37),
    ("expert_gate L29 e0", "language_model.model.layers.29.experts.switch_glu.gate_proj", 0),
    ("expert_down L29 e0", "language_model.model.layers.29.experts.switch_glu.down_proj", 0),
    ("dense_mlp_gate L14", "language_model.model.layers.14.mlp.gate_proj", None),
    ("attn_q_proj L14", "language_model.model.layers.14.self_attn.q_proj", None),
]
WARM, REPS, EVIDENCE_S = 10, 100, 2.0
ROOT = Path(__file__).resolve().parent.parent
TMP = ROOT / ".cache" / "ane_models"


def load(model, base, e):
    idx = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    t = {p: mx.load(str(model / idx[f"{base}.{p}"]))[f"{base}.{p}"] for p in ("weight", "scales", "biases")}
    if e is not None:
        t = {k: v[e] for k, v in t.items()}
    w_true = mx.dequantize(t["weight"], t["scales"].astype(mx.float32), t["biases"].astype(mx.float32),
                           group_size=64, bits=4)  # float32, exact (checked in gonogo_quant)
    mx.eval(w_true)
    return t, np.array(w_true).astype(np.float64)


def time_calls(fn, reps=REPS, warm=WARM):
    for _ in range(warm):
        fn()
    out = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); out.append(1000 * (time.perf_counter() - t))
    return out


def stats(xs):
    s = sorted(xs)
    return {"median_ms": statistics.median(s), "mean_ms": statistics.mean(s), "min_ms": s[0], "max_ms": s[-1],
            "p95_ms": s[max(0, -(-95 * len(s) // 100) - 1)], "std_ms": statistics.pstdev(s), "n": len(s)}


def err(y, ref):
    d = np.abs(y.astype(np.float64) - ref)
    return {"max_abs": float(d.max()), "rms": float(np.sqrt((d ** 2).mean())),
            "rel_rms": float(np.sqrt((d ** 2).mean()) / np.sqrt((ref ** 2).mean()))}


def build_ane(w16, n, path):
    K = w16.shape[1]

    @mb.program(input_specs=[mb.TensorSpec(shape=(n, K), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        return mb.linear(x=x, weight=w16, name="y")

    t = time.perf_counter()
    m = ct.convert(prog, convert_to="mlprogram", compute_units=ct.ComputeUnit.CPU_AND_NE,
                   minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16)
    m.save(str(path))
    conv_s = time.perf_counter() - t
    t = time.perf_counter()
    m = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)  # compiles + loads
    load_s = time.perf_counter() - t
    return m, conv_s, load_s


def planned_devices(m):
    try:
        from coremltools.models.compute_plan import MLComputePlan
        plan = MLComputePlan.load_from_path(path=m.get_compiled_model_path(),
                                            compute_units=ct.ComputeUnit.CPU_AND_NE)
        ops = plan.model_structure.program.functions["main"].block.operations
        res = []
        for op in ops:
            u = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if u is not None:
                res.append(f"{op.operator_name}:{type(u.preferred_compute_device).__name__}")
        return res
    except Exception as e:
        return [f"compute plan unavailable: {type(e).__name__}: {e}"]


def main():
    model, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    log = (out / "crossover_runs.jsonl").open("a")
    rng = np.random.default_rng(0)
    order_rng = random.Random(0)
    for name, base, e in MATS:
        t, w_true = load(model, base, e)
        w16_np = w_true.astype(np.float16)
        w16 = mx.array(w16_np)
        O, K = w_true.shape
        for n in NS:
            rec = {"matrix": name, "out": O, "in": K, "tokens": n, "time": time.strftime("%F %T")}
            try:
                xi = rng.integers(-128, 128, size=(n, K))
                x16_np = (xi / 64).astype(np.float16)
                ref = x16_np.astype(np.float64) @ w_true.T
                x_bf = mx.array(x16_np).astype(mx.bfloat16)
                x16 = mx.array(x16_np)

                def gq():
                    y = mx.quantized_matmul(x_bf, t["weight"], t["scales"], t["biases"], transpose=True,
                                            group_size=64, bits=4)
                    mx.eval(y); return y

                def gf():
                    y = x16 @ w16.T
                    mx.eval(y); return y

                path = TMP / f"m_{O}x{K}_n{n}.mlpackage"
                m, conv_s, load_s = build_ane(w16_np, n, path)
                feed = {"x": x16_np}

                def an():
                    return m.predict(feed)["y"]

                rec.update(ane_convert_s=conv_s, ane_compile_load_s=load_s, ane_planned=planned_devices(m))
                t0 = time.perf_counter(); m.predict(feed); rec["ane_first_call_ms"] = 1000 * (time.perf_counter() - t0)
                rec["conv_mlx_to_numpy_ms"] = stats(time_calls(lambda: np.array(x_bf.astype(mx.float16))))
                backends = [("gpu_q4", gq), ("gpu_fp16", gf), ("ane_fp16", an)]
                order_rng.shuffle(backends)
                rec["order"] = [b for b, _ in backends]
                for b, fn in backends:
                    rec[b] = stats(time_calls(fn))
                    y = fn()
                    rec[b]["err_vs_exact"] = err(np.array(y.astype(mx.float32)) if isinstance(y, mx.array) else y, ref)
                yq = np.array(gq().astype(mx.float32)).astype(np.float64)
                rec["ane_vs_gpu_q4"] = err(an(), yq)
                # observed-placement evidence: sustained ANE loop, timestamps for powermetrics
                s = time.time(); k = 0
                while time.time() - s < EVIDENCE_S:
                    an(); k += 1
                rec["ane_evidence"] = {"start_epoch": s, "end_epoch": time.time(), "calls": k}
                del m
                shutil.rmtree(path, ignore_errors=True)
                rec["status"] = "ok"
            except Exception:
                rec.update(status="failed", error=traceback.format_exc())
            log.write(json.dumps(rec) + "\n"); log.flush()
            msg = {k: (round(rec[k]["median_ms"], 3) if isinstance(rec.get(k), dict) and "median_ms" in rec[k] else None)
                   for k in ("gpu_q4", "gpu_fp16", "ane_fp16")}
            print(name, n, rec["status"], msg, rec.get("ane_planned", "")[:3] if rec["status"] == "ok" else rec["error"][-400:], flush=True)


if __name__ == "__main__":
    main()
