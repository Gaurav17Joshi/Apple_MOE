"""Lower bound for an ANE drafter's cost per token: Gemma 3 270M's matmul weights (18 layers: q 640x1024, k/v 640x256,
o 1024x640, gate/up 640x2048, down 2048x640; LM head 640x262144), random fp16, no attention/norms (small at 1 token),
as Core ML programs on the ANE. Rows padded to N (1-2 row graphs are planned on the CPU). Body and LM head timed
separately (LM head is 168M of the 268M parameters). Usage: uv run --with coremltools python ane/draft_proxy_ane.py OUT_JSON"""
import json, shutil, sys
from pathlib import Path
import numpy as np, coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "optimizations")); sys.path.insert(0, str(R / "ane"))
import ane_native as an
from matmul_crossover import stats, time_calls, planned_devices
H, I, Q, KV, V, NL = 640, 2048, 1024, 256, 262144, 18
rng = np.random.default_rng(0)
w = lambda o, i: (rng.standard_normal((o, i)) * 0.02).astype(np.float16)
d = R / ".cache/draftproxy"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
res = {}
for N in (8, 16):
    layers = [dict(q=w(Q, H), k=w(KV, H), v=w(KV, H), o=w(H, Q), g=w(I, H), u=w(I, H), dn=w(H, I)) for _ in range(NL)]

    @mb.program(input_specs=[mb.TensorSpec(shape=(N, H), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def body(x):
        for L in layers:
            q = mb.linear(x=x, weight=L["q"]); k = mb.linear(x=x, weight=L["k"]); v = mb.linear(x=x, weight=L["v"])
            a = mb.add(x=q, y=mb.concat(values=[k, v, k, v], axis=1))  # keeps k/v live; stands in for attention mixing
            x = mb.add(x=x, y=mb.linear(x=a, weight=L["o"]))
            x = mb.add(x=x, y=mb.linear(x=mb.mul(x=mb.gelu(x=mb.linear(x=x, weight=L["g"]), mode="TANH_APPROXIMATION"),
                                                    y=mb.linear(x=x, weight=L["u"])), weight=L["dn"]))
        return mb.identity(x=x, name="y")
    lm = w(V, H)

    @mb.program(input_specs=[mb.TensorSpec(shape=(N, H), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def head(x):
        return mb.linear(x=x, weight=lm, name="y")
    for name, prog, oshape in (("body", body, (N, H)), ("lm_head", head, (N, V))):
        m = ct.convert(prog, convert_to="mlprogram", compute_units=ct.ComputeUnit.CPU_AND_NE,
                       minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16)
        p = d / f"{name}_{N}.mlpackage"; m.save(str(p)); m = ct.models.MLModel(str(p), compute_units=ct.ComputeUnit.CPU_AND_NE)
        nm = an.NativeModel(an.compiled_path(m), (N, H), oshape); x = np.ones((N, H), np.float16) * 0.01
        s = stats(time_calls(lambda: nm(x), 50, 5)); s["planned"] = sorted(set(planned_devices(m)))
        res[f"{name}_rows{N}"] = s; print(name, N, round(s["median_ms"], 3), s["planned"], flush=True)
        del m, nm
Path(sys.argv[1]).write_text(json.dumps(res, indent=1)); shutil.rmtree(d, ignore_errors=True)
