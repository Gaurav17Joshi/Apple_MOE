"""Optimization C, Task C4 (interference), minimal: does a newly arriving prompt's prefill hurt an ongoing decode?

Scenario (persisted, identical for every config): request 1 (input 128, 256 new tokens) starts alone; when it has
produced ARRIVE_AFTER tokens, request 2 (input 512, 128 new tokens) arrives. max_running_req = 2, FreeToken's own
scheduler (prefill priority), concurrency 2. One run per config after one warm-up, B0 and the optimization
alternated in the same process (as opt_bench).
Configs: B0 (FreeToken, resident engine) vs an optimization module (default: B partial with overlap, i.e.
"prefill experts of layer 14 on the ANE while the GPU computes the rest").
Metrics: request 1 inter-token latency (ITL) during request 2's prefill window vs outside it (max, median),
request 2 TTFT, aggregate throughput, token equality per request vs B0.
NOTE: true C (ANE prefill running asynchronously while the GPU keeps decoding other requests) needs prefill that is
fully independent of the GPU; here the ANE only helps inside each prefill forward, so this measures interference
of ANE-assisted prefill, not asynchronous ANE prefill.
Usage: PYTHONPATH=optimizations uv run --with coremltools python bench/c_interference.py MODEL OUT --opt b_prefill_experts --arg 14:16:overlap
"""
import argparse, importlib, json, statistics, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench")); sys.path.insert(0, str(ROOT / "optimizations"))
from ftmetal.core import SamplingParams
from ftmetal.engine.config import EngineConfig
from ftmetal.scheduler.scheduler import Scheduler

ARRIVE_AFTER = 32


def scenario(sched, p1, p2, uid0):
    sched.cache_manager.flush()
    times = {uid0: [], uid0 + 1: []}; toks = {uid0: [], uid0 + 1: []}
    start = time.perf_counter(); arrive = None
    sched.add_request(uid0, np.asarray(p1, np.int32), SamplingParams(temperature=0.0, max_tokens=256, ignore_eos=True))
    data = None
    while sched.runnable or data is not None or arrive is None:
        if arrive is None and len(toks[uid0]) >= ARRIVE_AFTER:
            arrive = time.perf_counter() - start
            sched.add_request(uid0 + 1, np.asarray(p2, np.int32), SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True))
        data = sched.overlap_loop(data)
        now = time.perf_counter() - start
        for ev in sched.take_results():
            toks[ev.uid].append(int(ev.token)); times[ev.uid].append(now)
    wall = time.perf_counter() - start
    t1, t2 = times[uid0], times[uid0 + 1]
    first2 = t2[0]
    itl = [(b - a, b) for a, b in zip(t1, t1[1:])]
    during = [1000 * d for d, t in itl if arrive < t <= first2 + 1e-9]
    outside = [1000 * d for d, t in itl if not (arrive < t <= first2 + 1e-9)]
    return {"arrive_s": arrive, "req2_ttft_ms": 1000 * (first2 - arrive), "wall_s": wall,
            "aggregate_tps": (len(t1) + len(t2)) / wall,
            "req1_itl_during_req2_prefill_ms": during, "req1_itl_max_during_ms": max(during) if during else None,
            "req1_itl_median_outside_ms": statistics.median(outside), "req1_itl_max_outside_ms": max(outside),
            "req1_tokens": toks[uid0], "req2_tokens": toks[uid0 + 1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("out"); ap.add_argument("--opt", default="b_prefill_experts")
    ap.add_argument("--arg", default="14:16:overlap")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    prompts = json.loads((ROOT / "results/prompts_sweep2.json").read_text())
    p1, p2 = prompts["128"][0], prompts["512"][1]
    cfg = EngineConfig(model_path=a.model, max_running_req=2, attention_backend="mlx", moe_strategy="fused",
                       max_extend_tokens_override=128, swa_windows=5, max_seq_len_override=1100,
                       memory_ratio=0.96)  # +0.3 GiB budget so 2 requests fit with resident experts (both configs)
    sched = Scheduler(cfg, eos_token_ids=set())
    set_on, stats_fn, info = importlib.import_module(a.opt).setup(sched, a.model, a.arg)
    uid = 0
    for on in (False, True):  # warm-up
        set_on(on); scenario(sched, p1, p2, uid); uid += 2
    res = {}
    for on in (False, True, True, False):  # B0, opt, opt, B0 (balanced order)
        set_on(on)
        r = scenario(sched, p1, p2, uid); uid += 2
        res.setdefault("opt" if on else "B0", []).append(r)
        print("opt" if on else "B0", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()
                                      if k not in ("req1_tokens", "req2_tokens", "req1_itl_during_req2_prefill_ms")}, flush=True)
    set_on(False)
    for cfg_name in ("opt",):
        for i, r in enumerate(res[cfg_name]):
            r["req1_equal_B0"] = r["req1_tokens"] == res["B0"][0]["req1_tokens"]
            r["req2_equal_B0"] = r["req2_tokens"] == res["B0"][0]["req2_tokens"]
            print(cfg_name, i, "req1 tokens equal B0:", r["req1_equal_B0"], "req2:", r["req2_equal_B0"])
    print("B0 run-to-run equal:", res["B0"][0]["req1_tokens"] == res["B0"][1]["req1_tokens"],
          res["B0"][0]["req2_tokens"] == res["B0"][1]["req2_tokens"])
    (out / "c_results.json").write_text(json.dumps({"info": info, "arrive_after_tokens": ARRIVE_AFTER, "runs": res}, indent=1))


if __name__ == "__main__":
    main()
