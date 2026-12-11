"""Task 3.3: one complete Gemma 4 expert on the ANE vs the GPU.

FreeToken's expert (models/gemma4/moe.py, layers/activation.py):
  gate = x Wg^T, up = x Wu^T (affine 4-bit, bf16 out); a = bf16(gelu_tanh(f32 gate) * f32 up); y = a Wd^T
gelu_tanh = 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))) (mlx.nn.gelu_approx). Core ML's
gelu(mode="TANH_APPROXIMATION") is the same formula, so no activation is substituted.
The routing weight multiplies outside the expert (MoELayer); excluded here and in the reference alike.
Backends: gpu_q4 (FreeToken ops: quantized_matmul + ftmetal gelu_tanh_mul), gpu_fp16 (matched dense fp16
control), ane_fp16 (Core ML, CPU_AND_NE). Exact reference in float64 from the true weights.
Usage: uv run --with coremltools python ane/expert_ane.py MODEL OUT_DIR "L:E,L:E,..."
"""
import json, random, shutil, sys, time, traceback
from pathlib import Path

import mlx.core as mx
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

sys.path.insert(0, str(Path(__file__).resolve().parent))
from matmul_crossover import NS, TMP, stats, time_calls, err, planned_devices  # noqa: E402

from ftmetal.layers.activation import gelu_tanh_mul

WARM, REPS, EVIDENCE_S = 10, 100, 2.0


def load_expert(model, L, E):
    idx = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    t = {}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        base = f"language_model.model.layers.{L}.experts.switch_glu.{proj}"
        p = {k: mx.load(str(model / idx[f"{base}.{k}"]))[f"{base}.{k}"][E] for k in ("weight", "scales", "biases")}
        true = mx.dequantize(p["weight"], p["scales"].astype(mx.float32), p["biases"].astype(mx.float32),
                             group_size=64, bits=4)
        mx.eval(true)
        p["true"] = np.array(true).astype(np.float64)
        t[proj] = p
    return t


def gelu_tanh64(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def build(t, n, path):
    K = t["gate_proj"]["true"].shape[1]
    wg, wu, wd = (t[p]["true"].astype(np.float16) for p in ("gate_proj", "up_proj", "down_proj"))

    @mb.program(input_specs=[mb.TensorSpec(shape=(n, K), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        g = mb.linear(x=x, weight=wg)
        u = mb.linear(x=x, weight=wu)
        a = mb.mul(x=mb.gelu(x=g, mode="TANH_APPROXIMATION"), y=u)
        return mb.linear(x=a, weight=wd, name="y")

    t0 = time.perf_counter()
    m = ct.convert(prog, convert_to="mlprogram", compute_units=ct.ComputeUnit.CPU_AND_NE,
                   minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16)
    m.save(str(path))
    c = time.perf_counter() - t0
    t0 = time.perf_counter()
    m = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    return m, c, time.perf_counter() - t0


def main():
    model, out, which = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    out.mkdir(parents=True, exist_ok=True); TMP.mkdir(parents=True, exist_ok=True)
    log = (out / "expert_runs.jsonl").open("a")
    rng, orng = np.random.default_rng(1), random.Random(1)
    for spec in which.split(","):
        L, E = map(int, spec.split(":"))
        t = load_expert(model, L, E)
        w16 = {p: mx.array(t[p]["true"].astype(np.float16)) for p in t}
        K = t["gate_proj"]["true"].shape[1]
        for n in NS:
            rec = {"layer": L, "expert": E, "tokens": n, "time": time.strftime("%F %T")}
            try:
                x16_np = (rng.integers(-128, 128, size=(n, K)) / 64).astype(np.float16)
                x64 = x16_np.astype(np.float64)
                ref = (gelu_tanh64(x64 @ t["gate_proj"]["true"].T) * (x64 @ t["up_proj"]["true"].T)) @ t["down_proj"]["true"].T
                xb, x16 = mx.array(x16_np).astype(mx.bfloat16), mx.array(x16_np)
                q = lambda x, p: mx.quantized_matmul(x, t[p]["weight"], t[p]["scales"], t[p]["biases"],
                                                     transpose=True, group_size=64, bits=4)

                def gq():
                    y = q(gelu_tanh_mul(q(xb, "gate_proj"), q(xb, "up_proj")), "down_proj"); mx.eval(y); return y

                def gf():
                    y = gelu_tanh_mul(x16 @ w16["gate_proj"].T, x16 @ w16["up_proj"].T) @ w16["down_proj"].T
                    mx.eval(y); return y

                path = TMP / f"expert_L{L}_E{E}_n{n}.mlpackage"
                m, c, l = build(t, n, path)
                feed = {"x": x16_np}
                an = lambda: m.predict(feed)["y"]
                rec.update(ane_convert_s=c, ane_compile_load_s=l, ane_planned=planned_devices(m))
                b = [("gpu_q4", gq), ("gpu_fp16", gf), ("ane_fp16", an)]
                orng.shuffle(b); rec["order"] = [k for k, _ in b]
                for k, fn in b:
                    rec[k] = stats(time_calls(fn, REPS, WARM))
                    y = fn()
                    rec[k]["err_vs_exact"] = err(np.array(y.astype(mx.float32)) if isinstance(y, mx.array) else y, ref)
                yq = np.array(gq().astype(mx.float32)).astype(np.float64)
                rec["ane_vs_gpu_q4"] = err(an(), yq)
                s = time.time(); k = 0
                while time.time() - s < EVIDENCE_S:
                    an(); k += 1
                rec["ane_evidence"] = {"start_epoch": s, "end_epoch": time.time(), "calls": k}
                del m; shutil.rmtree(path, ignore_errors=True)
                rec["status"] = "ok"
            except Exception:
                rec.update(status="failed", error=traceback.format_exc())
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(L, E, n, rec["status"], {k: round(rec[k]["median_ms"], 3) for k in ("gpu_q4", "gpu_fp16", "ane_fp16") if k in rec},
                  rec.get("ane_planned", rec.get("error", "")[-300:]), flush=True)


if __name__ == "__main__":
    main()
