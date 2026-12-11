"""Standalone check of the MLX extension optimizations/ane_handoff (day 4): an MLX GPU graph hands an array to the ANE
and gets the result back inside MLX's own command buffers (Metal shared events), with no CPU wait.
Work: the 16 most-routed layer-14 experts (real weights, fp16) x R rows, program emitted by ANEForge.
Checks: (1) output equals ANEForge run directly (same program); (2) many chained calls stay correct;
(3) time per round, GPU producer -> ANE -> GPU consumer, vs the CPU-mediated way (mx.eval, ANEForge execute, copy back).
Usage: uv run --with aneforge python ane/mlx_handoff_check.py MODEL OUT_JSON   (PYTHONPATH must include .cache/ane_handoff)
"""
import json, os, statistics, sys, time, warnings
from pathlib import Path
import numpy as np
import mlx.core as mx
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "optimizations")); sys.path.insert(0, str(R / ".cache/ane_handoff"))
import aneforge as af  # noqa
import a2_ane_expert as a2  # noqa
import _ane_handoff as ah  # noqa
warnings.filterwarnings("ignore", category=af.DispatchFloorWarning)
L, K, E = 14, 2816, 16


def build(wg, wu, wd, r):
    x = af.input((E, r, K)); g, u = x.bmm_weight(wg), x.bmm_weight(wu)
    a = (g + (g * g * g) * 0.044715) * 0.7978845608028654
    d = R / f".cache/ane_handoff/prog_r{r}"
    m = af.compile((((g * 0.5) * (a.tanh() + 1.0)) * u).bmm_weight(wd), opt=0, build_dir=str(d))
    return m, d


def med(ts):
    return 1e3 * statistics.median(ts)


def main():
    model, out = Path(sys.argv[1]), Path(sys.argv[2])
    counts = np.load(R / "results/routing/counts_prefill.npy")[L]
    top = sorted(int(e) for e in np.argsort(-counts)[:E])
    W = [a2._expert_weights(model, L, e) for e in top]
    wg = np.stack([w["gate_proj"].T for w in W]).astype(np.float16)
    wu = np.stack([w["up_proj"].T for w in W]).astype(np.float16)
    wd = np.stack([w["down_proj"].T for w in W]).astype(np.float16)
    s2 = mx.new_stream(mx.gpu) if os.environ.get("STREAM", "same") == "new" else mx.default_stream(mx.gpu)
    rng = np.random.default_rng(0)
    res = []
    for r in [int(v) for v in os.environ.get("ROWS", "8,32,128").split(",")]:
        m, d = build(wg, wu, wd, r)
        nb = E * r * K * 2
        h = ah.create(str(d), m._inputs[0][0], m._out_name, nb, nb, low_latency=os.environ.get("LOWLAT", "1") == "1",
                      zero_copy_out=os.environ.get("ZCOUT", "0") == "1")
        x0 = (rng.integers(-128, 128, size=(E, r, K)) / 64).astype(np.float16)
        ref = np.array(m(x0), dtype=np.float32)
        # (1) single call: GPU computes x (x0 * 1 so it is a real GPU op), ANE, GPU reads y
        xm = mx.array(x0)
        y = ah.call(xm * 1.0, h, [E, r, K], s2)
        y = mx.eval(y) or y
        err1 = float(np.abs(np.array(y, dtype=np.float32) - ref).max())
        # (2) chained: x_{i+1} = alternating sign of the input; checks every output against its reference
        refneg = np.array(m(-x0), dtype=np.float32)
        bad = 0
        for i in range(40):
            xi = xm * (1.0 if i % 2 == 0 else -1.0)
            yi = ah.call(xi, h, [E, r, K], s2) + 0.0
            mx.eval(yi)
            e = float(np.abs(np.array(yi, dtype=np.float32) - (ref if i % 2 == 0 else refneg)).max())
            bad += e > 1e-3
        # (3) timing, one round = GPU producer (x * c) -> ANE -> GPU consumer (y * 1 + 0), then mx.eval
        def ev_round(c):
            y = ah.call(xm * c, h, [E, r, K], s2) * 1.0
            mx.eval(y)
        iv = m.input_view()

        def cpu_round(c):
            x = xm * c; mx.eval(x)                       # GPU producer, CPU waits
            iv[...] = np.array(x)                        # copy into the ANE buffer
            m.execute()                                  # ANE, CPU waits
            y = mx.array(np.array(m.output_view())) * 1.0  # copy back, GPU consumer
            mx.eval(y)
        t = {}
        for name, fn in (("event", ev_round), ("cpu", cpu_round), ("event2", ev_round), ("cpu2", cpu_round)):
            for _ in range(5):
                fn(1.0)
            ts = []
            for i in range(100):
                a = time.perf_counter(); fn(1.0 if i % 2 else -1.0); ts.append(time.perf_counter() - a)
            t[name] = med(ts)
        row = {"rows": r, "single_call_max_abs_err": err1, "chained_rounds_wrong": int(bad), "chained_rounds": 40,
               "round_ms_event": min(t["event"], t["event2"]), "round_ms_cpu": min(t["cpu"], t["cpu2"]),
               "round_ms_all": t, "ane_calls": int(ah.calls(h))}
        res.append(row); print(json.dumps(row), flush=True)
        m.release()
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
