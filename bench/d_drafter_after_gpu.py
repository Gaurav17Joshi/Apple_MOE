"""Day 3 (D): drafter latency right after the main thread waited on a GPU job (mx.eval), the situation in the
speculative loop (verify on the GPU ~30 ms, then draft on the ANE). GPU job: bf16 matmuls sized to ~GPU_MS.
Modes: plain; spinner process (one core busy). Usage: uv run --with coremltools python bench/d_drafter_after_gpu.py DRAFT_DIR OUT_JSON"""
import json, os, statistics, subprocess, sys, time
from pathlib import Path
import mlx.core as mx
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "optimizations"))
from ane_drafter import AneDrafter
dr = AneDrafter(sys.argv[1], weights="int8")
prompt = json.loads((R / "results/d/chat_targets.json").read_text())["short_code"]["prompt_ids"]
a = mx.random.normal((4096, 4096)).astype(mx.bfloat16); b = mx.random.normal((4096, 4096)).astype(mx.bfloat16); mx.eval(a, b)


def gpu_job(n):
    y = a
    for _ in range(n):
        y = (y @ b) * 0.01
    mx.eval(y)


t = time.perf_counter(); gpu_job(10); per = (time.perf_counter() - t) / 10
res = {"gpu_ms_per_matmul": per * 1e3, "rows": []}; spinner = None
for mode in ("plain", "spinproc"):
    if mode == "spinproc":
        spinner = subprocess.Popen([sys.executable, "-c", "while True: pass"]); time.sleep(0.3)
    for gpu_ms in (0, 10, 30):
        n = max(0, round(gpu_ms / 1e3 / per)); dr.reset(); tok = dr.prefill(prompt); ts, gs = [], []
        for i in range(40):
            g = time.perf_counter(); gpu_job(n) if n else None; gs.append(time.perf_counter() - g)
            s = time.perf_counter(); tok = dr.next(tok); ts.append(1e3 * (time.perf_counter() - s))
        rec = {"mode": mode, "gpu_ms_target": gpu_ms, "gpu_ms_measured": 1e3 * statistics.median(gs),
               "draft_ms_median": statistics.median(ts[5:]), "draft_ms_p90": sorted(ts[5:])[31]}
        res["rows"].append(rec); print(json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
if spinner is not None:
    spinner.kill()
Path(sys.argv[2]).write_text(json.dumps(res, indent=1)); dr.close()
