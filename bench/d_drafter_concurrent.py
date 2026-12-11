"""Day 3 (D): contention between the ANE drafter and GPU work. GPU job (bf16 matmuls, ~30 ms, main thread waits in
mx.eval) alone vs with the drafter stepping continuously in a thread on the ANE; drafter step time alone vs during
the GPU job. Usage: uv run --with coremltools python bench/d_drafter_concurrent.py DRAFT_DIR OUT_JSON"""
import json, statistics, sys, threading, time
from pathlib import Path
import mlx.core as mx
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "optimizations"))
from ane_drafter import AneDrafter
dr = AneDrafter(sys.argv[1], weights="int8")
prompt = json.loads((R / "results/d/chat_targets.json").read_text())["short_code"]["prompt_ids"]
res = {}
for size, label in ((4096, "matmul_bf16_4096"), (2048, "matmul_bf16_2048")):
    a = mx.random.normal((size, size)).astype(mx.bfloat16); b = mx.random.normal((size, size)).astype(mx.bfloat16); mx.eval(a, b)

    def gpu_job(n):
        y = a
        for _ in range(n):
            y = (y @ b) * 0.01
        mx.eval(y)
    t = time.perf_counter(); gpu_job(20); n = max(1, round(0.03 / ((time.perf_counter() - t) / 20)))
    alone = []
    for _ in range(30):
        t = time.perf_counter(); gpu_job(n); alone.append(1e3 * (time.perf_counter() - t))
    dr.reset(); tok = dr.prefill(prompt); solo = []
    for _ in range(60):
        t = time.perf_counter(); tok = dr.next(tok); solo.append(1e3 * (time.perf_counter() - t))
        if dr.n > dr.C - 2: dr.truncate(len(prompt))
    stop = False; during = []

    def drafter_loop():
        global tok
        while not stop:
            t = time.perf_counter(); tok = dr.next(tok); during.append(1e3 * (time.perf_counter() - t))
            if dr.n > dr.C - 2: dr.truncate(len(prompt))
    th = threading.Thread(target=drafter_loop); th.start(); time.sleep(0.05)
    withd = []
    for _ in range(30):
        t = time.perf_counter(); gpu_job(n); withd.append(1e3 * (time.perf_counter() - t))
    stop = True; th.join()
    res[label] = {"gpu_job_alone_ms": statistics.median(alone), "gpu_job_with_drafter_ms": statistics.median(withd),
                  "draft_alone_ms": statistics.median(solo[5:]), "draft_during_gpu_ms": statistics.median(during[5:]),
                  "drafts_during": len(during)}
    print(label, json.dumps({k: round(v, 2) for k, v in res[label].items()}), flush=True)
    del a, b; mx.clear_cache()
Path(sys.argv[2]).write_text(json.dumps(res, indent=1)); dr.close()
