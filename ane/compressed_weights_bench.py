"""Day 3 item 2: compressed weights the ANE may read without expanding (it is fp16 weight-bandwidth bound).
Fused 16-expert model (layer 14 top-16; build_fused matmul form and build_fused_conv rows_slice form), then
coremltools.optimize.coreml post-training compression:
  pal4_tensor   palettize 4-bit, one LUT per tensor (kmeans)
  pal4_group    palettize 4-bit, grouped channels (group 16)
  int8_channel  linear symmetric int8, per channel
  int4_block    linear symmetric int4, per block 64 (like MLX group 64)
Per variant: plan (all ANE?), native call median, rel RMS vs exact float64, model size on disk.
Usage: uv run --with coremltools python ane/compressed_weights_bench.py MODEL OUT_JSON   (env NS, FORMS)"""
import json, os, shutil, statistics, sys, time, traceback
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "ane")); sys.path.insert(0, str(R / "optimizations"))
from matmul_crossover import planned_devices  # noqa
import a2_ane_expert as a2, ane_native as an  # noqa
import coremltools as ct
import coremltools.optimize.coreml as cto
L, K, E = 14, 2816, 16
NS = [int(v) for v in os.environ.get("NS", "64,128,256").split(",")]
FORMS = os.environ.get("FORMS", "matmul,rows_slice").split(",")


def comp(name):
    if name == "fp16":
        return None
    if name == "pal4_tensor":
        return cto.OptimizationConfig(global_config=cto.OpPalettizerConfig(mode="kmeans", nbits=4, granularity="per_tensor"))
    if name == "pal4_group":
        return cto.OptimizationConfig(global_config=cto.OpPalettizerConfig(mode="kmeans", nbits=4, granularity="per_grouped_channel", group_size=16))
    if name.startswith("pal") and name.endswith("_row"):  # e.g. pal8_row, pal6_row: one LUT per output channel
        nb = int(name[3:name.index("_")])
        return cto.OptimizationConfig(global_config=cto.OpPalettizerConfig(mode="kmeans", nbits=nb, granularity="per_grouped_channel", group_size=1))
    if name.startswith("int8_block"):  # e.g. int8_block64
        return cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_block", block_size=int(name[10:])))
    if name == "int8_channel_asym":
        return cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(mode="linear", dtype="int8", granularity="per_channel"))
    if name == "int8_channel":
        return cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel"))
    if name == "int4_block":
        return cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int4", granularity="per_block", block_size=64))


def apply(m, name):
    c = comp(name)
    if c is None:
        return m
    if name.startswith("pal"):
        return cto.palettize_weights(m, config=c)
    return cto.linear_quantize_weights(m, config=c)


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
    counts = np.load(R / "results/routing/counts_prefill.npy")[L]
    W = [a2._expert_weights(model, L, int(e)) for e in np.argsort(-counts)[:E]]
    d = R / ".cache/compbench"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    rng, res = np.random.default_rng(0), []
    for n in NS:
        x = (rng.integers(-128, 128, size=(E, n, K)) / 64).astype(np.float16); x64 = x.astype(np.float64)
        ref = np.stack([(gelu64(x64[i] @ w["gate_proj"].T) * (x64[i] @ w["up_proj"].T)) @ w["down_proj"].T for i, w in enumerate(W)])
        for form in FORMS:
            p0 = d / f"{form}_{n}.mlpackage"
            base = an.build_fused(W, n, p0)[0] if form == "matmul" else an.build_fused_conv(W, n, p0, layout="rows", split="slice")[0]
            for cname in os.environ.get("COMPS", "fp16,pal4_tensor,pal4_group,int8_channel,int4_block").split(","):
                rec = {"form": form, "compression": cname, "rows_each": n}
                try:
                    t0 = time.perf_counter(); m = apply(base, cname); rec["compress_s"] = time.perf_counter() - t0
                    p = d / f"{form}_{n}_{cname}.mlpackage"
                    if cname != "fp16":
                        m.save(str(p)); m = ct.models.MLModel(str(p), compute_units=ct.ComputeUnit.CPU_AND_NE)
                    else:
                        p = p0
                    rec["size_mb"] = sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file()) / 1e6
                    rec["planned"] = sorted(set(planned_devices(m)))
                    nm = an.NativeModel(an.compiled_path(m), (E, n, K), (E, n, K))
                    rec["call_ms"] = med(lambda: nm(x))
                    dl = nm(x).astype(np.float64) - ref
                    rec["rel_rms_vs_exact"] = float(np.sqrt((dl ** 2).mean() / (ref ** 2).mean()))
                    rec["status"] = "ok"; del nm, m
                    if cname != "fp16": shutil.rmtree(p, ignore_errors=True)
                except Exception:
                    rec["status"] = "failed"; rec["error"] = traceback.format_exc()[-500:]
                res.append(rec)
                print(form, n, cname, rec["status"], round(rec.get("call_ms", 0), 3), round(rec.get("rel_rms_vs_exact", 0), 5),
                      round(rec.get("size_mb", 0), 1), all(q.endswith("NeuralEngineComputeDevice") for q in rec.get("planned", [])),
                      rec.get("error", "")[-160:], flush=True)
                Path(out).write_text(json.dumps(res, indent=1))
            del base; shutil.rmtree(p0, ignore_errors=True)
    shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
