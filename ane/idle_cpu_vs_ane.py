"""Day 3: is the post-idle slowdown of ANE calls the ANE or the CPU? Fused 8-expert x 128-row model (layer 14, the
B workload of ane/ane_idle_wake.py). Gap before each call: sleep (CPU and ANE idle), busy-wait (CPU hot, ANE idle),
sleep with a separate process spinning one core (CPU cluster awake, this thread and the ANE idle).
Usage: uv run --with coremltools python ane/idle_cpu_vs_ane.py MODEL OUT_JSON"""
import json, shutil, statistics, subprocess, sys, time
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "ane")); sys.path.insert(0, str(R / "optimizations"))
import a2_ane_expert as a2, ane_native as an  # noqa
model = Path(sys.argv[1])
counts = np.load(R / "results/routing/counts_prefill.npy")[14]
W = [a2._expert_weights(model, 14, int(e)) for e in np.argsort(-counts)[:8]]
d = R / ".cache/idlecpu"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
m, _ = an.build_fused(W, 128, d / "f.mlpackage"); f = an.NativeModel(an.compiled_path(m), (8, 128, 2816), (8, 128, 2816))
x = np.ones((8, 128, 2816), np.float16) * 0.01
for _ in range(20): f(x)
res = []; spinner = None
for mode in ("sleep", "busy", "spinproc"):
    if mode == "spinproc":
        spinner = subprocess.Popen([sys.executable, "-c", "while True: pass"]); time.sleep(0.5)
    for gap in (0.0, 0.005, 0.02, 0.05, 0.2, 1.0):
        ts = []
        for _ in range(12):
            if mode == "busy":
                e = time.perf_counter() + gap
                while time.perf_counter() < e:
                    pass
            else:
                time.sleep(gap)
            t = time.perf_counter(); f(x); ts.append(1e3 * (time.perf_counter() - t))
        rec = {"mode": mode, "gap_ms": gap * 1e3, "median_ms": statistics.median(ts[2:])}
        res.append(rec); print(json.dumps(rec), flush=True)
if spinner is not None:
    spinner.kill()
Path(sys.argv[2]).write_text(json.dumps(res, indent=1)); del f, m; shutil.rmtree(d, ignore_errors=True)
