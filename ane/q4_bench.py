"""4-bit weights on the ANE: fused E-expert model with Core ML blockwise int4 (constexpr_blockwise_shift_scale) vs the
same model with fp16 weights vs GPU per-expert quantized_matmul loop. Error vs exact float64 expert output.
Usage: uv run --with coremltools python ane/q4_bench.py MODEL OUT_DIR
"""
import json, shutil, sys
from pathlib import Path
import mlx.core as mx, mlx.nn as nn
import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "ane")); sys.path.insert(0, str(R / "optimizations"))
from matmul_crossover import stats, time_calls, planned_devices  # noqa: E402
import ane_native as an  # noqa: E402

L, K = 14, 2816
TMP = R / ".cache" / "q4_models"


def gelu64(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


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
        P = [{p: {k: np.array(v[e].astype(mx.float32) if k != "weight" else v[e]) for k, v in bank[p].items()} for p in bank} for e in experts]
        true = [{p: np.array(mx.dequantize(bank[p]["weight"][e], bank[p]["scales"][e].astype(mx.float32), bank[p]["biases"][e].astype(mx.float32),
                                            group_size=64, bits=4)).astype(np.float64) for p in bank} for e in experts]
        WS = [{p: {k: v[e] for k, v in bank[p].items()} for p in bank} for e in experts]; mx.eval(WS)
        qm = lambda v, w: mx.quantized_matmul(v, w["weight"], w["scales"], w["biases"], transpose=True, group_size=64, bits=4)
        for n in (16, 64, 128):
            rec = {"experts": E, "rows_each": n}
            x = (rng.integers(-128, 128, size=(E, n, K)) / 64).astype(np.float16)
            x64 = x.astype(np.float64)
            ref = np.stack([(gelu64(x64[i] @ t["gate_proj"].T) * (x64[i] @ t["up_proj"].T)) @ t["down_proj"].T for i, t in enumerate(true)])
            def e_(y):
                d = y.astype(np.float64) - ref; return float(np.sqrt((d ** 2).mean() / (ref ** 2).mean()))
            for kind in ("fp16", "q4"):
                try:
                    if kind == "fp16":
                        m, cs = an.build_fused(true, n, TMP / f"f_{E}_{n}.mlpackage")
                    else:
                        m, cs = an.build_fused_q4(P, n, TMP / f"q_{E}_{n}.mlpackage")
                    nm = an.NativeModel(an.compiled_path(m), (E, n, K), (E, n, K))
                    rec[f"ane_{kind}"] = stats(time_calls(lambda: nm(x), 100, 10))
                    rec[f"ane_{kind}"].update(planned=sorted(set(planned_devices(m))), convert_s=cs, rel_rms_vs_exact=e_(nm(x)))
                    del m, nm
                except Exception as ex:
                    rec[f"ane_{kind}"] = {"error": repr(ex)[-500:]}
            xe = [mx.array(x[i]).astype(mx.bfloat16) for i in range(E)]

            def gl():
                ys = [qm(nn.gelu_approx(qm(xe[j], WS[j]["gate_proj"])) * qm(xe[j], WS[j]["up_proj"]), WS[j]["down_proj"]) for j in range(E)]
                mx.eval(ys); return ys
            rec["gpu_q4_loop"] = stats(time_calls(gl, 100, 10))
            rec["gpu_q4_loop"]["rel_rms_vs_exact"] = e_(np.stack([np.array(y.astype(mx.float32)) for y in gl()]))
            res.append(rec)
            print(E, n, {k: (round(rec[k]["median_ms"], 3), round(rec[k]["rel_rms_vs_exact"], 5)) if "median_ms" in rec[k] else rec[k] for k in ("ane_fp16", "ane_q4", "gpu_q4_loop")},
                  rec["ane_q4"].get("planned"), flush=True)
            shutil.rmtree(TMP, ignore_errors=True); TMP.mkdir(parents=True)
    (out / "q4_bench.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
