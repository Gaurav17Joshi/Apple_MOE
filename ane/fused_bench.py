"""Microbench: E experts x n rows each, four ways: coremltools per expert, native per expert, native fused (1 call),
GPU gather_qmm on the checkpoint's 4-bit weights (FreeToken's kernel family). Also checks fused vs per-expert error.
Usage: uv run --with coremltools python ane/fused_bench.py MODEL OUT_DIR
"""
import json, shutil, sys, time
from pathlib import Path
import mlx.core as mx
import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "ane")); sys.path.insert(0, str(R / "optimizations"))
from matmul_crossover import stats, time_calls, planned_devices  # noqa: E402
import a2_ane_expert as a2  # noqa: E402
import ane_native as an  # noqa: E402

L, K = 14, 2816
TMP = R / ".cache" / "fused_models"


def main():
    model, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(TMP, ignore_errors=True); TMP.mkdir(parents=True)
    counts = np.load(R / "results/routing/counts_prefill.npy")[L]
    idx = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    bank = {}
    for p in ("gate_proj", "up_proj", "down_proj"):
        base = f"language_model.model.layers.{L}.experts.switch_glu.{p}"
        bank[p] = {k: mx.load(str(model / idx[f"{base}.{k}"]))[f"{base}.{k}"] for k in ("weight", "scales", "biases")}
    rng, res = np.random.default_rng(0), []
    for E in (4, 16):
        experts = [int(e) for e in np.argsort(-counts)[:E]]
        W = [a2._expert_weights(model, L, e) for e in experts]
        for n in (16, 64):
            rec = {"experts": E, "rows_each": n}
            x = (rng.integers(-128, 128, size=(E, n, K)) / 64).astype(np.float16)
            # per-expert models (coremltools + native on the same compiled model)
            a2.BUCKETS = [n]
            per = []
            for i, e in enumerate(experts):
                d = TMP / f"E{E}_e{e}_n{n}"; d.mkdir()
                m = a2._build_models(W[i], K, d)[0][n]
                per.append((m, an.NativeModel(an.compiled_path(m), (n, K), (n, K))))
            rec["per_planned"] = sorted(set(planned_devices(per[0][0])))
            rec["py_per_expert"] = stats(time_calls(lambda: [m.predict({"x": x[i]})["y"] for i, (m, _) in enumerate(per)], 100, 10))
            rec["native_per_expert"] = stats(time_calls(lambda: [nm(x[i]).copy() for i, (_, nm) in enumerate(per)], 100, 10))
            fm, cs = an.build_fused(W, n, TMP / f"fused_E{E}_n{n}.mlpackage")
            fn = an.NativeModel(an.compiled_path(fm), (E, n, K), (E, n, K))
            rec["fused_planned"] = sorted(set(planned_devices(fm))); rec["fused_convert_s"] = cs
            rec["native_fused"] = stats(time_calls(lambda: fn(x).copy(), 100, 10))
            rec["py_fused"] = stats(time_calls(lambda: fm.predict({"x": x})["y"], 100, 10))
            ref = np.stack([per[i][1](x[i]).copy() for i in range(E)]).astype(np.float32)
            yf = fn(x).astype(np.float32)
            rec["fused_vs_per_rel_rms"] = float(np.sqrt(((yf - ref) ** 2).mean() / (ref ** 2).mean()))
            # GPU: gather_qmm over the same E*n (row, expert) pairs, sorted by expert, bf16 like FreeToken
            xb = mx.array(x.reshape(E * n, 1, K)).astype(mx.bfloat16)
            ids = mx.array(np.repeat(np.array(experts, dtype=np.uint32), n))
            q = lambda p, v: mx.gather_qmm(v, bank[p]["weight"], bank[p]["scales"], bank[p]["biases"], rhs_indices=ids,
                                           transpose=True, group_size=64, bits=4, sorted_indices=True)

            def g():
                y = q("down_proj", mx.nn.gelu_approx(q("gate_proj", xb)) * q("up_proj", xb)) if hasattr(mx, "nn") else None
                mx.eval(y); return y
            import mlx.nn as nn

            def g():
                y = q("down_proj", nn.gelu_approx(q("gate_proj", xb)) * q("up_proj", xb)); mx.eval(y); return y
            rec["gpu_gather_qmm"] = stats(time_calls(g, 100, 10))
            xe = [mx.array(x[i]).astype(mx.bfloat16) for i in range(E)]
            sl = lambda p, j: {k: v[experts[j]] for k, v in bank[p].items()}
            WS = [{p: sl(p, j) for p in bank} for j in range(E)]; mx.eval(WS)
            qm = lambda v, w: mx.quantized_matmul(v, w["weight"], w["scales"], w["biases"], transpose=True, group_size=64, bits=4)

            def gl():
                ys = [qm(nn.gelu_approx(qm(xe[j], WS[j]["gate_proj"])) * qm(xe[j], WS[j]["up_proj"]), WS[j]["down_proj"]) for j in range(E)]
                mx.eval(ys); return ys
            rec["gpu_qmm_loop"] = stats(time_calls(gl, 100, 10))
            yg = np.array(g().astype(mx.float32)).reshape(E, n, K)
            rec["fused_vs_gpu_rel_rms"] = float(np.sqrt(((yf - yg) ** 2).mean() / (yg ** 2).mean()))
            res.append(rec)
            print(E, n, {k: round(rec[k]["median_ms"], 3) for k in ("py_per_expert", "native_per_expert", "native_fused", "py_fused", "gpu_gather_qmm", "gpu_qmm_loop")},
                  rec["fused_planned"], round(rec["fused_vs_per_rel_rms"], 5), round(rec["fused_vs_gpu_rel_rms"], 5), flush=True)
            del per, fm, fn
    (out / "fused_bench.json").write_text(json.dumps(res, indent=1))
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
