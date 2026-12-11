"""Native Core ML calls from Python (ctypes over ane/swift/anebridge.swift) and fused multi-expert ANE models.

NativeModel: zero-copy fp16 input, output written into a preallocated numpy buffer, GIL released during the call.
build_fused(weights_list, n, path): ONE Core ML model computing E experts at once on x of shape (E, n, K)
  (expert e's rows in x[e], zero-padded to n). One ANE dispatch instead of E, so the ~0.27 ms fixed cost per
  dispatch (results/ane/overhead) is paid once.
Build the dylib: swiftc -O -emit-library ane/swift/anebridge.swift -o .cache/libanebridge.dylib
"""
from __future__ import annotations

import ctypes
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LIB = ROOT / ".cache" / "libanebridge.dylib"
_lib = None


def lib():
    global _lib
    if _lib is None:
        src = ROOT / "ane/swift/anebridge.swift"
        if not LIB.exists() or LIB.stat().st_mtime < src.stat().st_mtime:
            subprocess.run(["swiftc", "-O", "-emit-library", str(ROOT / "ane/swift/anebridge.swift"), "-o", str(LIB)], check=True)
        _lib = ctypes.CDLL(str(LIB))
        _lib.ane_load.restype = ctypes.c_void_p
        _lib.ane_load.argtypes = [ctypes.c_char_p, ctypes.c_int32]
        _lib.ane_free.argtypes = [ctypes.c_void_p]
        P, I = ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64)
        _lib.ane_predict.argtypes = [P, P, I, ctypes.c_int32, P, I, ctypes.c_int32]
        _lib.ane_predict.restype = ctypes.c_int32
        _lib.ane_predict_multi.argtypes = [P, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_char_p),
                                           ctypes.POINTER(ctypes.c_void_p), I, ctypes.POINTER(ctypes.c_int32)]
        _lib.ane_predict_multi.restype = ctypes.c_int32
        _lib.spin_us.argtypes = [ctypes.c_int64]; _lib.spin_us.restype = None
    return _lib


class MultiModel:
    """Day 3: Core ML model with several named fp16 inputs/outputs. inputs / outputs: dict name -> np.ndarray (fp16,
    C-contiguous, fixed shapes). The arrays are bound once; call() runs one prediction reading the current contents
    of the input arrays (zero-copy) and writing into the output arrays."""

    def __init__(self, mlmodelc: Path, inputs: dict, outputs: dict, units=0):
        self.h = lib().ane_load(str(mlmodelc).encode(), units)
        if not self.h:
            raise RuntimeError(f"ane_load failed: {mlmodelc}")
        items = list(inputs.items()) + list(outputs.items())
        for _, a in items:
            assert a.dtype == np.float16 and a.flags.c_contiguous
        self.inputs, self.outputs, self._keep = inputs, outputs, items
        self._names = (ctypes.c_char_p * len(items))(*[n.encode() for n, _ in items])
        self._ptrs = (ctypes.c_void_p * len(items))(*[a.ctypes.data for _, a in items])
        dims = [d for _, a in items for d in a.shape]
        self._shapes = (ctypes.c_int64 * len(dims))(*dims)
        self._nds = (ctypes.c_int32 * len(items))(*[a.ndim for _, a in items])
        self.nin, self.nout = len(inputs), len(outputs)

    def __call__(self):
        r = lib().ane_predict_multi(self.h, self.nin, self.nout, self._names, self._ptrs, self._shapes, self._nds)
        if r:
            raise RuntimeError("ane_predict_multi failed")

    def __del__(self):
        if getattr(self, "h", None) and _lib is not None:
            _lib.ane_free(self.h)


class NativeModel:
    def __init__(self, mlmodelc: Path, in_shape, out_shape, units=0):
        self.h = lib().ane_load(str(mlmodelc).encode(), units)
        if not self.h:
            raise RuntimeError(f"ane_load failed: {mlmodelc}")
        self.in_shape, self.out_shape = tuple(in_shape), tuple(out_shape)
        self._xs = (ctypes.c_int64 * len(in_shape))(*in_shape)
        self._ys = (ctypes.c_int64 * len(out_shape))(*out_shape)
        self.out = np.empty(out_shape, dtype=np.float16)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        assert x.dtype == np.float16 and x.shape == self.in_shape and x.flags.c_contiguous
        r = lib().ane_predict(self.h, x.ctypes.data, self._xs, len(self.in_shape), self.out.ctypes.data, self._ys, len(self.out_shape))
        if r:
            raise RuntimeError("ane_predict failed")
        return self.out

    def __del__(self):
        if getattr(self, "h", None) and _lib is not None:
            _lib.ane_free(self.h)


class FlexModel:
    """One loaded Core ML model, called with any input shape the model accepts (e.g. enumerated shapes).
    Output buffers cached per shape. out_shape_fn maps input shape -> output shape."""

    def __init__(self, mlmodelc: Path, out_shape_fn=lambda s: s, units=0):
        self.h = lib().ane_load(str(mlmodelc).encode(), units)
        if not self.h:
            raise RuntimeError(f"ane_load failed: {mlmodelc}")
        self.fn, self.buf = out_shape_fn, {}

    def __call__(self, x: np.ndarray) -> np.ndarray:
        assert x.dtype == np.float16 and x.flags.c_contiguous
        if x.shape not in self.buf:
            ys = tuple(self.fn(x.shape))
            self.buf[x.shape] = (np.empty(ys, np.float16), (ctypes.c_int64 * x.ndim)(*x.shape), (ctypes.c_int64 * len(ys))(*ys))
        y, xs, ys = self.buf[x.shape]
        if lib().ane_predict(self.h, x.ctypes.data, xs, x.ndim, y.ctypes.data, ys, y.ndim):
            raise RuntimeError(f"ane_predict failed for shape {x.shape}")
        return y

    def __del__(self):
        if getattr(self, "h", None) and _lib is not None:
            _lib.ane_free(self.h)


def compiled_path(mlmodel):
    return Path(mlmodel.get_compiled_model_path())


def build_fused(weights_list, n, path, K=2816, ns=None):
    """weights_list: per expert dict gate_proj/up_proj/down_proj -> float [out, in]. Returns (MLModel, convert_s)."""
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    E = len(weights_list)
    wg = np.stack([w["gate_proj"].T for w in weights_list]).astype(np.float16)  # (E, K, I)
    wu = np.stack([w["up_proj"].T for w in weights_list]).astype(np.float16)
    wd = np.stack([w["down_proj"].T for w in weights_list]).astype(np.float16)  # (E, I, K)

    from coremltools.converters.mil.mil import get_new_symbol
    dim = get_new_symbol() if ns else n

    @mb.program(input_specs=[mb.TensorSpec(shape=(E, dim, K), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        g = mb.matmul(x=x, y=wg)
        u = mb.matmul(x=x, y=wu)
        return mb.matmul(x=mb.mul(x=mb.gelu(x=g, mode="TANH_APPROXIMATION"), y=u), y=wd, name="y")

    t0 = time.perf_counter()
    kw = {}
    if ns:
        kw["inputs"] = [ct.TensorType(name="x", shape=ct.EnumeratedShapes(shapes=[(E, b, K) for b in ns], default=(E, ns[0], K)),
                                      dtype=np.float16)]
    m = ct.convert(prog, convert_to="mlprogram", compute_units=ct.ComputeUnit.CPU_AND_NE,
                   minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16, **kw)
    m.save(str(path))
    m = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    return m, time.perf_counter() - t0


def unpack_q4(wq):
    """MLX affine 4-bit packing: uint32 [out, in/8], element j of a word in bits 4j..4j+3. Returns uint8 [out, in]."""
    w = np.asarray(wq, dtype=np.uint32)
    sh = (np.arange(8, dtype=np.uint32) * 4)
    return ((w[..., None] >> sh) & 0xF).astype(np.uint8).reshape(w.shape[0], -1)


def q4_const(p, transpose=True):
    """p: dict weight/scales/biases (numpy, one expert, MLX layout [out, in], groups of 64 along in).
    Returns constexpr_blockwise_shift_scale args for W^T [in, out]: w = scale * (q - offset), offset = -bias/scale (fp16).
    Not bit-exact (offset rounded to fp16); error measured by the caller."""
    q = unpack_q4(p["weight"])  # [out, in]
    s = np.asarray(p["scales"], dtype=np.float32); b = np.asarray(p["biases"], dtype=np.float32)  # [out, in/64]
    off = np.where(s != 0, -b / np.where(s == 0, 1, s), 0)
    if transpose:
        q, s, off = q.T, s.T, off.T  # [in, out], [in/64, out]
    return q, s.astype(np.float16), off.astype(np.float16)


def build_fused_q4(params_list, n, path, K=2816):
    """params_list: per expert {gate_proj/up_proj/down_proj: {weight, scales, biases}} numpy, MLX 4-bit layout.
    Same graph as build_fused but weights stay 4-bit in the model (Core ML blockwise shift-scale)."""
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    E = len(params_list)
    W = {}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        qs, ss, os_ = zip(*(q4_const(p[proj]) for p in params_list))
        W[proj] = (np.stack(qs).astype(types.np_uint4_dtype), np.stack(ss), np.stack(os_))

    @mb.program(input_specs=[mb.TensorSpec(shape=(E, n, K), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        w = {k: mb.constexpr_blockwise_shift_scale(data=v[0], scale=v[1], offset=v[2]) for k, v in W.items()}
        g = mb.matmul(x=x, y=w["gate_proj"]); u = mb.matmul(x=x, y=w["up_proj"])
        return mb.matmul(x=mb.mul(x=mb.gelu(x=g, mode="TANH_APPROXIMATION"), y=u), y=w["down_proj"], name="y")

    t0 = time.perf_counter()
    m = ct.convert(prog, convert_to="mlprogram", compute_units=ct.ComputeUnit.CPU_AND_NE,
                   minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16)
    m.save(str(path))
    m = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    return m, time.perf_counter() - t0


def build_fused_conv(weights_list, n, path, K=2816, layout="cf", merge_gate_up=False, split="group", ns=None):
    """Day 3 item 1: the fused E-expert model in the ANE-friendly form (channels-first tensors, 1x1 conv instead of
    matmul). Same math as build_fused: y_e = down_e(gelu_tanh(gate_e x_e) * up_e x_e).
    layout: "cf"    host gives channels-first x (1, E*K, 1, n): x[0, e*K + c, 0, r] = row r, feature c of expert e;
                    output has the same layout.
            "rows"  host gives rows-first x (E, n, K) like build_fused; transposed inside the model, output (E, n, K).
            "batch" host gives rows-first x (E, n, K); inside, rows become the batch axis: (n, E*K, 1, 1).
    split:  "group" one grouped conv per projection (groups=E); "slice" E separate convs on channel slices, concatenated.
    merge_gate_up: gate and up as one conv with 2*I outputs per expert, split afterwards.
    Returns (MLModel, convert_s). Input name x, output name y (works with NativeModel / FlexModel)."""
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types, get_new_symbol
    E = len(weights_list)
    I = weights_list[0]["gate_proj"].shape[0]
    f16 = lambda a: np.ascontiguousarray(a, dtype=np.float16)
    wg = [f16(w["gate_proj"])[:, :, None, None] for w in weights_list]  # (I, K, 1, 1) each
    wu = [f16(w["up_proj"])[:, :, None, None] for w in weights_list]
    wd = [f16(w["down_proj"])[:, :, None, None] for w in weights_list]  # (K, I, 1, 1)
    dim = get_new_symbol() if ns else n
    in_shape = (1, E * K, 1, dim) if layout == "cf" else (E, dim, K)

    def conv(x, ws, groups_each=1):
        if split == "group":
            return mb.conv(x=x, weight=np.concatenate(ws), groups=E * groups_each, pad_type="valid")
        xs = mb.split(x=x, num_splits=E, axis=1)
        return mb.concat(values=[mb.conv(x=xe, weight=w, pad_type="valid") for xe, w in zip(xs, ws)], axis=1)

    @mb.program(input_specs=[mb.TensorSpec(shape=in_shape, dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        if layout == "rows":
            x = mb.reshape(x=mb.transpose(x=x, perm=[0, 2, 1]), shape=[1, E * K, 1, -1])
        elif layout == "batch":
            x = mb.reshape(x=mb.transpose(x=x, perm=[1, 0, 2]), shape=[-1, E * K, 1, 1])
        if merge_gate_up:
            gu = conv(x, [np.concatenate([g, u]) for g, u in zip(wg, wu)])  # channels: per expert [gate I | up I]
            parts = mb.split(x=gu, num_splits=2 * E, axis=1)
            g = mb.concat(values=parts[0::2], axis=1); u = mb.concat(values=parts[1::2], axis=1)
        else:
            g, u = conv(x, wg), conv(x, wu)
        y = conv(mb.mul(x=mb.gelu(x=g, mode="TANH_APPROXIMATION"), y=u), wd)
        if layout == "rows":
            y = mb.transpose(x=mb.reshape(x=y, shape=[E, K, -1]), perm=[0, 2, 1])
        elif layout == "batch":
            y = mb.transpose(x=mb.reshape(x=y, shape=[-1, E, K]), perm=[1, 0, 2])
        return mb.identity(x=y, name="y")

    t0 = time.perf_counter()
    kw = {}
    if ns:
        shp = (lambda b: (1, E * K, 1, b)) if layout == "cf" else (lambda b: (E, b, K))
        kw["inputs"] = [ct.TensorType(name="x", shape=ct.EnumeratedShapes(shapes=[shp(b) for b in ns], default=shp(ns[0])),
                                      dtype=np.float16)]
    m = ct.convert(prog, convert_to="mlprogram", compute_units=ct.ComputeUnit.CPU_AND_NE,
                   minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16, **kw)
    m.save(str(path))
    m = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    return m, time.perf_counter() - t0


def rows_to_cf(x):
    """(E, n, K) rows-first -> (1, E*K, 1, n) channels-first (host side, numpy, one copy)."""
    E, n, K = x.shape
    return np.ascontiguousarray(x.transpose(0, 2, 1)).reshape(1, E * K, 1, n)


def cf_to_rows(y, E, K):
    """(1, E*K, 1, n) -> (E, n, K) view-then-copy."""
    return np.ascontiguousarray(y.reshape(E, K, -1).transpose(0, 2, 1))


def mlx_q4_lut(p):
    """MLX affine 4-bit (one expert, one projection; numpy weight uint32 [out, in/8], scales/biases [out, in/64]) ->
    (indices uint4 [out, in, 1, 1], lut fp16 [out, in/64, 1, 1, 16, 1]) for Core ML constexpr_lut_to_dense.
    lut[o, g, :, :, j, 0] = fp16(scale[o, g] * j + bias[o, g]) (computed in fp32, like MLX's dequantize),
    so the dense result equals the dense fp16 weights; storage stays 4-bit indices."""
    from coremltools.converters.mil.mil import types
    q = unpack_q4(p["weight"])  # [out, in] uint8 in 0..15
    s = np.asarray(p["scales"], dtype=np.float32); b = np.asarray(p["biases"], dtype=np.float32)  # [out, in/64]
    lut = (s[:, :, None] * np.arange(16, dtype=np.float32)[None, None, :] + b[:, :, None]).astype(np.float16)
    return q[:, :, None, None].astype(types.np_uint4_dtype), lut[:, :, None, None, :, None]


def build_fused_conv_lut(params_list, n, path, K=2816, ns=None):
    """Fused E-expert model in the conv form (rows-first input (E, n, K), transposed inside, one 1x1 conv per expert
    slice) with weights stored as the checkpoint's own 4-bit indices + per-(row, 64-block) 16-entry fp16 tables.
    params_list: per expert {gate_proj/up_proj/down_proj: {weight, scales, biases}} numpy (MLX layout)."""
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types, get_new_symbol
    E = len(params_list)
    C = {proj: [mlx_q4_lut(p[proj]) for p in params_list] for proj in ("gate_proj", "up_proj", "down_proj")}
    dim = get_new_symbol() if ns else n

    @mb.program(input_specs=[mb.TensorSpec(shape=(E, dim, K), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        x = mb.reshape(x=mb.transpose(x=x, perm=[0, 2, 1]), shape=[1, E * K, 1, -1])
        xs = mb.split(x=x, num_splits=E, axis=1)
        outs = []
        for e in range(E):
            w = {k: mb.constexpr_lut_to_dense(indices=C[k][e][0], lut=C[k][e][1]) for k in C}
            g = mb.conv(x=xs[e], weight=w["gate_proj"], pad_type="valid")
            u = mb.conv(x=xs[e], weight=w["up_proj"], pad_type="valid")
            outs.append(mb.conv(x=mb.mul(x=mb.gelu(x=g, mode="TANH_APPROXIMATION"), y=u), weight=w["down_proj"], pad_type="valid"))
        y = mb.concat(values=outs, axis=1)
        y = mb.transpose(x=mb.reshape(x=y, shape=[E, K, -1]), perm=[0, 2, 1])
        return mb.identity(x=y, name="y")

    t0 = time.perf_counter()
    kw = {}
    if ns:
        kw["inputs"] = [ct.TensorType(name="x", shape=ct.EnumeratedShapes(shapes=[(E, b, K) for b in ns], default=(E, ns[0], K)),
                                      dtype=np.float16)]
    m = ct.convert(prog, convert_to="mlprogram", compute_units=ct.ComputeUnit.CPU_AND_NE,
                   minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16, **kw)
    m.save(str(path))
    m = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    return m, time.perf_counter() - t0


def rowlut(w, bits, iters=4):
    """Per-output-row lookup table for dense weights w [out, in] (float): 2**bits levels per row, 1-D k-means
    (quantile init + Lloyd iterations, vectorised). Returns (indices uint{bits} [out, in, 1, 1], lut fp16
    [out, 1, 1, 1, 2**bits, 1]) for constexpr_lut_to_dense (one table per output channel, conv weight layout)."""
    from coremltools.converters.mil.mil import types
    w = np.asarray(w, dtype=np.float32); o, i = w.shape; L = 2 ** bits
    c = np.quantile(w, (np.arange(L) + 0.5) / L, axis=1).T.astype(np.float32)  # [out, L]
    for _ in range(iters):
        mid = (c[:, 1:] + c[:, :-1]) / 2
        idx = np.stack([np.searchsorted(mid[r], w[r]) for r in range(o)])
        sums = np.zeros((o, L), np.float64); cnt = np.zeros((o, L), np.float64)
        rows = np.repeat(np.arange(o), i)
        np.add.at(sums, (rows, idx.ravel()), w.ravel()); np.add.at(cnt, (rows, idx.ravel()), 1)
        c = np.where(cnt > 0, sums / np.maximum(cnt, 1), c).astype(np.float32)
        c.sort(axis=1)
    mid = (c[:, 1:] + c[:, :-1]) / 2
    idx = np.stack([np.searchsorted(mid[r], w[r]) for r in range(o)])
    dt = {8: types.np_uint8_dtype if hasattr(types, "np_uint8_dtype") else np.uint8, 6: types.np_uint6_dtype if hasattr(types, "np_uint6_dtype") else None,
          4: types.np_uint4_dtype}[bits]
    return idx[:, :, None, None].astype(dt), c.astype(np.float16)[:, None, None, None, :, None]


def build_fused_conv_rowlut(weights_list, n, path, bits=8, K=2816):
    """Conv form (rows_slice) with per-output-row LUT weights built by rowlut (approximation, error reported by caller)."""
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    E = len(weights_list)
    C = {proj: [rowlut(w[proj], bits) for w in weights_list] for proj in ("gate_proj", "up_proj", "down_proj")}

    @mb.program(input_specs=[mb.TensorSpec(shape=(E, n, K), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        x = mb.reshape(x=mb.transpose(x=x, perm=[0, 2, 1]), shape=[1, E * K, 1, -1])
        xs = mb.split(x=x, num_splits=E, axis=1)
        outs = []
        for e in range(E):
            w = {k: mb.constexpr_lut_to_dense(indices=C[k][e][0], lut=C[k][e][1]) for k in C}
            g = mb.conv(x=xs[e], weight=w["gate_proj"], pad_type="valid")
            u = mb.conv(x=xs[e], weight=w["up_proj"], pad_type="valid")
            outs.append(mb.conv(x=mb.mul(x=mb.gelu(x=g, mode="TANH_APPROXIMATION"), y=u), weight=w["down_proj"], pad_type="valid"))
        y = mb.transpose(x=mb.reshape(x=mb.concat(values=outs, axis=1), shape=[E, K, -1]), perm=[0, 2, 1])
        return mb.identity(x=y, name="y")

    t0 = time.perf_counter()
    m = ct.convert(prog, convert_to="mlprogram", compute_units=ct.ComputeUnit.CPU_AND_NE,
                   minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16)
    m.save(str(path))
    m = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    return m, time.perf_counter() - t0
