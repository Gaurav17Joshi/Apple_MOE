"""Day 3 (D): ANE cost of a TRUNCATED drafter LM head (top-V tokens only) for Gemma 3 270M (hidden 640), 8 padded
rows (1-2 row graphs go to the CPU). Forms: linear vs 1x1 conv, fp16 vs int8 per channel. Random weights (timing only).
Usage: uv run --with coremltools python ane/draft_head_trunc.py OUT_JSON"""
import json, shutil, sys
from pathlib import Path
import numpy as np, coremltools as ct, coremltools.optimize.coreml as cto
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "optimizations")); sys.path.insert(0, str(R / "ane"))
import ane_native as an
from matmul_crossover import stats, time_calls, planned_devices
H, N = 640, 8
rng = np.random.default_rng(0)
d = R / ".cache/drafthead"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
res = []
for V in (4096, 8192, 16384, 32768, 65536):
    W = (rng.standard_normal((V, H)) * 0.02).astype(np.float16)
    for form in ("linear", "conv"):
        if form == "linear":
            @mb.program(input_specs=[mb.TensorSpec(shape=(N, H), dtype=types.fp16)], opset_version=ct.target.macOS15)
            def prog(x):
                return mb.linear(x=x, weight=W, name="y")
            ishape, oshape = (N, H), (N, V)
        else:
            @mb.program(input_specs=[mb.TensorSpec(shape=(1, H, 1, N), dtype=types.fp16)], opset_version=ct.target.macOS15)
            def prog(x):
                return mb.conv(x=x, weight=W[:, :, None, None], pad_type="valid", name="y")
            ishape, oshape = (1, H, 1, N), (1, V, 1, N)
        base = ct.convert(prog, convert_to="mlprogram", compute_units=ct.ComputeUnit.CPU_AND_NE,
                          minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16)
        for comp in ("fp16", "int8"):
            m = base if comp == "fp16" else cto.linear_quantize_weights(base, config=cto.OptimizationConfig(
                global_config=cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel")))
            p = d / f"{V}_{form}_{comp}.mlpackage"; m.save(str(p)); m = ct.models.MLModel(str(p), compute_units=ct.ComputeUnit.CPU_AND_NE)
            nm = an.NativeModel(an.compiled_path(m), ishape, oshape); x = np.ones(ishape, np.float16) * 0.01
            s = stats(time_calls(lambda: nm(x), 50, 5))
            rec = {"V": V, "form": form, "weights": comp, "median_ms": s["median_ms"], "p95_ms": s["p95_ms"],
                   "planned": sorted(set(planned_devices(m)))}
            res.append(rec); print(json.dumps(rec), flush=True)
            del nm, m; shutil.rmtree(p, ignore_errors=True)
Path(sys.argv[1]).write_text(json.dumps(res, indent=1)); shutil.rmtree(d, ignore_errors=True)
