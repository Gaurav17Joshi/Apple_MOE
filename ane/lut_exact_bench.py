"""Day 3 item 2b: the checkpoint's own 4-bit weights on the ANE, represented with block lookup tables (one 16-entry
fp16 table per output row and 64-input group: entry j = scale*j + bias), conv form (rows_slice). Compared with the
fp16 conv form and the fp16 matmul form (current B). Also checks the dense weights reconstructed from the tables
equal dense fp16 dequantization. Layer 14 top-16 experts; E=16 and E=4. Usage: ... ane/lut_exact_bench.py MODEL OUT"""
import json, os, shutil, statistics, sys, time, traceback
from pathlib import Path
import mlx.core as mx
import numpy as np
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "ane")); sys.path.insert(0, str(R / "optimizations"))
from matmul_crossover import planned_devices  # noqa
import a2_ane_expert as a2, ane_native as an  # noqa
L, K = 14, 2816


def gelu64(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def med(fn, reps=30, warm=5):
    for _ in range(warm): fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(1e3 * (time.perf_counter() - t))
    return statistics.median(ts)


def main():
    model, out = Path(sys.argv[1]), Path(sys.argv[2])
    idx = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    bank = {p: {k: mx.load(str(model / idx[f"language_model.model.layers.{L}.experts.switch_glu.{p}.{k}"]))[f"language_model.model.layers.{L}.experts.switch_glu.{p}.{k}"]
                for k in ("weight", "scales", "biases")} for p in ("gate_proj", "up_proj", "down_proj")}
    counts = np.load(R / "results/routing/counts_prefill.npy")[L]
    d = R / ".cache/lutbench"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    rng, res = np.random.default_rng(0), []
    # check: table reconstruction == fp16 dense dequantization, for one expert
    e0 = int(np.argsort(-counts)[0])
    P0 = {p: {k: np.array(v[e0].astype(mx.float32)) if k != "weight" else np.array(v[e0]) for k, v in bank[p].items()} for p in bank}
    chk = {}
    for p in bank:
        qi, lut = an.mlx_q4_lut(P0[p])
        qi = qi.astype(np.int64)[:, :, 0, 0]; o, i = qi.shape
        dense_lut = lut[np.arange(o)[:, None], np.arange(i)[None, :] // 64, 0, 0, qi, 0]
        dense16 = np.array(mx.dequantize(bank[p]["weight"][e0], bank[p]["scales"][e0].astype(mx.float32), bank[p]["biases"][e0].astype(mx.float32), group_size=64, bits=4)).astype(np.float16)
        chk[p] = int((dense_lut != dense16).sum())
    print("lut vs fp16 dense mismatching elements:", chk, flush=True)
    res.append({"check_lut_vs_fp16_dense_mismatches": chk})
    for E in (16, 4):
        experts = [int(e) for e in np.argsort(-counts)[:E]]
        P = [{p: {k: np.array(v[e].astype(mx.float32)) if k != "weight" else np.array(v[e]) for k, v in bank[p].items()} for p in bank} for e in experts]
        W = [a2._expert_weights(model, L, e) for e in experts]
        for n in (32, 64, 128, 256):
            x = (rng.integers(-128, 128, size=(E, n, K)) / 64).astype(np.float16); x64 = x.astype(np.float64)
            ref = np.stack([(gelu64(x64[i] @ w["gate_proj"].T) * (x64[i] @ w["up_proj"].T)) @ w["down_proj"].T for i, w in enumerate(W)])
            for name in ("matmul_fp16", "conv_fp16", "conv_lut4"):
                rec = {"variant": name, "experts": E, "rows_each": n}
                try:
                    p = d / f"{name}_{E}_{n}.mlpackage"
                    if name == "matmul_fp16": m, cs = an.build_fused(W, n, p)
                    elif name == "conv_fp16": m, cs = an.build_fused_conv(W, n, p, layout="rows", split="slice")
                    else: m, cs = an.build_fused_conv_lut(P, n, p)
                    rec["convert_s"] = cs; rec["planned"] = sorted(set(planned_devices(m)))
                    rec["all_ane"] = all(q.endswith("NeuralEngineComputeDevice") for q in rec["planned"])
                    rec["size_mb"] = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6
                    nm = an.NativeModel(an.compiled_path(m), (E, n, K), (E, n, K))
                    rec["call_ms"] = med(lambda: nm(x))
                    dl = nm(x).astype(np.float64) - ref
                    rec["rel_rms_vs_exact"] = float(np.sqrt((dl ** 2).mean() / (ref ** 2).mean()))
                    rec["status"] = "ok"; del nm, m; shutil.rmtree(p, ignore_errors=True)
                except Exception:
                    rec["status"] = "failed"; rec["error"] = traceback.format_exc()[-500:]
                res.append(rec)
                print(E, n, name, rec["status"], round(rec.get("call_ms", 0), 3), round(rec.get("rel_rms_vs_exact", 0), 5),
                      round(rec.get("size_mb", 0), 1), rec.get("all_ane"), rec.get("error", "")[-200:], flush=True)
                Path(out).write_text(json.dumps(res, indent=1))
    shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
