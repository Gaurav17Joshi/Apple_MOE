"""ANEForge (direct e5rt dispatch, no Core ML) vs our Core ML path (Swift bridge, ane_native) on the SAME work:
16 layer-14 experts of Gemma 4 26B-A4B (the 16 most-routed in prefill), fp16, gate/up -> gelu(tanh) * up -> down,
input (16, R, 2816). Same graph as ane_native.build_fused (Fig. 1).

Parts (env PARTS, default "floor,rows,conc"):
  floor: per-call cost of a tiny program, both paths.
  rows:  per-call ms at R rows per expert (env ROWS), both paths, plus max error vs an fp32 numpy reference.
         Each backend also runs a DURATION-s ANE-only window (epochs recorded) for the powermetrics join.
  conc:  GPU (FreeToken's gather_qmm, 4-bit, same 16 experts x R rows) alone / ANE alone / both at once, for each
         ANE backend, at R in CONC_ROWS. Reports expert-rows per second (as Fig. 1).
All caches go to .cache (ANEFORGE_CACHE, ANEFORGE_CACHE_DIR must be set; checked). Program dirs deleted after use.
Usage: uv run --with coremltools --with aneforge python ane/aneforge_bench.py MODEL OUT_JSON
"""
import json, os, shutil, statistics, sys, threading, time, warnings
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "ane")); sys.path.insert(0, str(R / "optimizations"))
assert os.environ.get("ANEFORGE_CACHE_DIR", "").startswith(str(R)), "set ANEFORGE_CACHE_DIR inside the project"
assert os.environ.get("ANEFORGE_CACHE", "").startswith(str(R)), "set ANEFORGE_CACHE inside the project"
import mlx.core as mx, mlx.nn as nn  # noqa
import aneforge as af  # noqa
import a2_ane_expert as a2, ane_native as an  # noqa
warnings.filterwarnings("ignore", category=af.DispatchFloorWarning)

L, K, E = 14, 2816, 16
PARTS = os.environ.get("PARTS", "floor,rows,conc").split(",")
ROWS = [int(r) for r in os.environ.get("ROWS", "1,8,32,64,128,256,512").split(",")]
CONC_ROWS = [int(r) for r in os.environ.get("CONC_ROWS", "32,64,128,256").split(",")]
N, DURATION = int(os.environ.get("N", 200)), float(os.environ.get("DURATION", 5.0))
TMP = R / ".cache/afbench"


def med_ms(fn, n=N, warm=10):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return 1e3 * statistics.median(ts), 1e3 * float(np.percentile(ts, 10))


def gelu_tanh(x):
    return 0.5 * x * (1 + np.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))


class AF:
    """ANEForge program for the fused experts; zero-copy input/output views."""
    def __init__(self, wg, wu, wd, r):
        x = af.input((E, r, K))
        g, u = x.bmm_weight(wg), x.bmm_weight(wu)
        # gelu, tanh approximation, written out (matches Core ML's TANH_APPROXIMATION and MLX gelu_approx)
        a = (g + (g * g * g) * 0.044715) * 0.7978845608028654
        h = (g * 0.5) * (a.tanh() + 1.0)
        y = (h * u).bmm_weight(wd)
        t = time.perf_counter(); self.m = af.compile(y, opt=0); self.compile_s = time.perf_counter() - t
        self.iv = self.m.input_view()

    def set(self, xa):
        self.iv[...] = xa

    def run(self):
        self.m.execute()

    def out(self):
        return np.array(self.m.output_view(), dtype=np.float32).reshape(E, -1, K)

    def close(self):
        self.m.release()


class CM:
    """Our Core ML path: fused mlprogram, native Swift bridge (zero-copy, GIL released)."""
    def __init__(self, W, r, d):
        t = time.perf_counter()
        m, _ = an.build_fused(W, r, d / f"f{r}.mlpackage")
        self.nm = an.NativeModel(an.compiled_path(m), (E, r, K), (E, r, K)); self.compile_s = time.perf_counter() - t
        self.x = None

    def set(self, xa):
        self.x = xa

    def run(self):
        self.y = self.nm(self.x)

    def out(self):
        return np.array(self.y, dtype=np.float32).reshape(E, -1, K)

    def close(self):
        pass


def ane_window(be, label, r):
    stop, n = threading.Event(), [0]

    def loop():
        while not stop.is_set():
            be.run(); n[0] += 1
    th = threading.Thread(target=loop); s = time.time(); th.start(); time.sleep(DURATION); stop.set(); th.join(); e = time.time()
    return {"backend": label, "rows": r, "start_epoch": s, "end_epoch": e, "calls_per_s": n[0] / (e - s),
            "expert_rows_per_s": n[0] * E * r / (e - s)}


def main():
    model, out = Path(sys.argv[1]), Path(sys.argv[2])
    shutil.rmtree(TMP, ignore_errors=True); TMP.mkdir(parents=True)
    counts = np.load(R / "results/routing/counts_prefill.npy")[L]
    top16 = sorted(int(e) for e in np.argsort(-counts)[:E])
    W = [a2._expert_weights(model, L, e) for e in top16]
    wg = np.stack([w["gate_proj"].T for w in W]).astype(np.float16)
    wu = np.stack([w["up_proj"].T for w in W]).astype(np.float16)
    wd = np.stack([w["down_proj"].T for w in W]).astype(np.float16)
    rng = np.random.default_rng(0)
    res = {"layer": L, "experts": top16, "floor": {}, "rows": [], "windows": [], "conc": []}

    if "floor" in PARTS:
        # tiny program: (1, 8, 64) @ (1, 64, 64)
        w = (rng.standard_normal((1, 64, 64)) * 0.1).astype(np.float16)
        x = af.input((1, 8, 64)); m = af.compile(x.bmm_weight(w), opt=0); v = m.input_view(); v[...] = 0.1
        res["floor"]["aneforge_ms"] = med_ms(m.execute, n=1000)
        m.release()
        import coremltools as ct
        from coremltools.converters.mil import Builder as mb
        from coremltools.converters.mil.mil import types

        @mb.program(input_specs=[mb.TensorSpec(shape=(1, 8, 64), dtype=types.fp16)], opset_version=ct.target.macOS15)
        def prog(x):
            return mb.matmul(x=x, y=w, name="y")
        cm = ct.convert(prog, convert_to="mlprogram", compute_units=ct.ComputeUnit.CPU_AND_NE,
                        minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16)
        cm.save(str(TMP / "tiny.mlpackage"))
        cm = ct.models.MLModel(str(TMP / "tiny.mlpackage"), compute_units=ct.ComputeUnit.CPU_AND_NE)
        nm = an.NativeModel(an.compiled_path(cm), (1, 8, 64), (1, 8, 64)); xt = np.full((1, 8, 64), 0.1, np.float16)
        res["floor"]["coreml_native_ms"] = med_ms(lambda: nm(xt), n=1000)
        print("floor", json.dumps(res["floor"]), flush=True)

    if "rows" in PARTS:
        for r in ROWS:
            xa = (rng.integers(-128, 128, size=(E, r, K)) / 64).astype(np.float16)
            x32 = xa.astype(np.float32)
            ref = np.matmul(gelu_tanh(np.matmul(x32, wg.astype(np.float32))) * np.matmul(x32, wu.astype(np.float32)),
                            wd.astype(np.float32))
            scale = float(np.abs(ref).max())
            for label, mk in (("coreml", lambda: CM(W, r, TMP)), ("aneforge", lambda: AF(wg, wu, wd, r))):
                be = mk(); be.set(xa); be.run(); y = be.out()
                err = float(np.abs(y - ref).max()) / scale
                ms, p10 = med_ms(be.run)
                row = {"backend": label, "rows": r, "ms_median": ms, "ms_p10": p10, "compile_s": be.compile_s,
                       "max_err_rel_to_max": err, "expert_rows_per_s": E * r / (ms / 1e3)}
                res["rows"].append(row); print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
                if r in (64, 256):
                    wdw = ane_window(be, label, r); res["windows"].append(wdw)
                    print("window", label, r, round(wdw["calls_per_s"], 1), flush=True)
                    time.sleep(2)
                be.close()
            shutil.rmtree(TMP, ignore_errors=True); TMP.mkdir(parents=True)
            for d in Path(os.environ["ANEFORGE_CACHE_DIR"]).glob("*"):
                shutil.rmtree(d, ignore_errors=True)
            out.write_text(json.dumps(res, indent=1))

    if "conc" in PARTS:
        idx = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
        bank = {}
        for p in ("gate_proj", "up_proj", "down_proj"):
            base = f"language_model.model.layers.{L}.experts.switch_glu.{p}"
            bank[p] = {k: mx.load(str(model / idx[f"{base}.{k}"]))[f"{base}.{k}"] for k in ("weight", "scales", "biases")}
        for r in CONC_ROWS:
            xg = mx.array((rng.integers(-128, 128, size=(E * r, 1, K)) / 64).astype(np.float16)).astype(mx.bfloat16)
            ids = mx.array(np.repeat(np.array(top16, dtype=np.uint32), r))
            q = lambda p, v: mx.gather_qmm(v, bank[p]["weight"], bank[p]["scales"], bank[p]["biases"], rhs_indices=ids,
                                           transpose=True, group_size=64, bits=4, sorted_indices=True)

            def gpu_call():
                mx.eval(q("down_proj", nn.gelu_approx(q("gate_proj", xg)) * q("up_proj", xg)))
            xa = (rng.integers(-128, 128, size=(E, r, K)) / 64).astype(np.float16)
            for label, mk in (("coreml", lambda: CM(W, r, TMP)), ("aneforge", lambda: AF(wg, wu, wd, r))):
                be = mk(); be.set(xa)
                for _ in range(20):
                    gpu_call(); be.run()
                for cfg in ("gpu_only", "ane_only", "both"):
                    stop, ng, na = threading.Event(), [0], [0]

                    def aloop():
                        while not stop.is_set():
                            be.run(); na[0] += 1
                    th = threading.Thread(target=aloop) if cfg != "gpu_only" else None
                    s = time.time()
                    if th:
                        th.start()
                    if cfg != "ane_only":
                        while time.time() - s < DURATION:
                            gpu_call(); ng[0] += 1
                    else:
                        time.sleep(DURATION)
                    stop.set()
                    if th:
                        th.join()
                    e = time.time()
                    row = {"ane_backend": label, "rows": r, "config": cfg, "start_epoch": s, "end_epoch": e,
                           "gpu_rows_per_s": ng[0] * E * r / (e - s), "ane_rows_per_s": na[0] * E * r / (e - s)}
                    row["total_rows_per_s"] = row["gpu_rows_per_s"] + row["ane_rows_per_s"]
                    res["conc"].append(row)
                    print(json.dumps({k: round(v) if isinstance(v, float) and "epoch" not in k else v for k, v in row.items() if "epoch" not in k}), flush=True)
                    time.sleep(2)
                be.close()
                shutil.rmtree(TMP, ignore_errors=True); TMP.mkdir(parents=True)
                for d in Path(os.environ["ANEFORGE_CACHE_DIR"]).glob("*"):
                    shutil.rmtree(d, ignore_errors=True)
            out.write_text(json.dumps(res, indent=1))
    out.write_text(json.dumps(res, indent=1)); shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
