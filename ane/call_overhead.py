"""Where does the time of one Core ML (ANE) call go? Builds one real expert (L14 e40) at several row counts plus a
trivial model (y = x * 1) and times Python coremltools predict. Saves compiled .mlmodelc copies for the Swift bench
(ane/swift/bench.swift) so both measure the same models.
Usage: uv run --with coremltools python ane/call_overhead.py MODEL OUT_DIR
"""
import json, shutil, sys, time
from pathlib import Path
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

sys.path.insert(0, str(Path(__file__).resolve().parent))
from matmul_crossover import TMP, stats, time_calls, planned_devices  # noqa: E402
from expert_ane import load_expert, build  # noqa: E402

NS = [2, 8, 32, 128, 256]
K = 2816


def build_trivial(n, path):
    @mb.program(input_specs=[mb.TensorSpec(shape=(n, K), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        return mb.mul(x=x, y=np.float16(1.0), name="y")
    m = ct.convert(prog, convert_to="mlprogram", compute_units=ct.ComputeUnit.CPU_AND_NE,
                   minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16)
    m.save(str(path))
    return ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)


def main():
    model, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    d = TMP / "overhead"; d.mkdir(parents=True, exist_ok=True)
    t = load_expert(model, 14, 40)
    rows, rng = [], np.random.default_rng(0)
    for kind in ("trivial", "expert"):
        for n in NS:
            p = d / f"{kind}_n{n}.mlpackage"
            m = build_trivial(n, p) if kind == "trivial" else build(t, n, p)[0]
            cp = Path(m.get_compiled_model_path())
            dst = d / f"{kind}_n{n}.mlmodelc"
            shutil.rmtree(dst, ignore_errors=True); shutil.copytree(cp, dst)
            x = (rng.integers(-128, 128, size=(n, K)) / 64).astype(np.float16)
            feed = {"x": x}
            s = stats(time_calls(lambda: m.predict(feed), 300, 30))
            r = {"kind": kind, "rows": n, "planned": sorted(set(planned_devices(m))), "py_predict": s}
            rows.append(r)
            print(kind, n, round(s["median_ms"], 3), r["planned"], flush=True)
    (out / "python_predict.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
