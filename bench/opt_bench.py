"""Common harness for testing each optimization independently against B0 (team rules, 2026-12-08 22:30):
6 smallest workloads (input 128, 512 x output 128, 256, 512), concurrency 1, 1 measured run each, after one
unmeasured warm-up of each configuration. B0 and the optimization run in the same process and engine config
(the optimization is switched on and off), alternating which goes first per workload (recorded).

Correctness: generated token IDs vs B0's for the same workload (greedy). Throughput metrics as sweep2.py.
Prompts: results/prompts_sweep2.json slice 0 (same token IDs as the B0 sweep).

An optimization is a module in optimizations/ exposing
    setup(sched, model_path, arg) -> (set_enabled(on: bool), stats_fn() -> dict, info: dict)
Usage: uv run --with coremltools python bench/opt_bench.py MODEL OUT_DIR --opt a2 --arg "14:40:skip"
       [--engine default|resident]
"""
import argparse, importlib, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench")); sys.path.insert(0, str(ROOT / "optimizations"))
from sweep2 import run_one  # noqa: E402

import tiny_model_patch  # noqa: E402,F401  (day smoke tests only: env TINY_LAYERS)
from ftmetal.engine.config import EngineConfig
from ftmetal.scheduler.scheduler import Scheduler

WORKLOADS = [(128, 128), (128, 256), (128, 512), (512, 128), (512, 256), (512, 512)]


def engine_config(model, kind):
    if kind == "resident":  # all experts resident: fused banks; smaller prefill chunks + SWA pool so they fit
        import os  # CHUNK / SWA env: prefill chunk size and SWA pool windows (defaults 256 / 3 = the "resident" config)
        return EngineConfig(model_path=model, max_running_req=1, attention_backend="mlx", moe_strategy="fused",
                            max_extend_tokens_override=int(os.environ.get("CHUNK", 256)),
                            swa_windows=int(os.environ.get("SWA", 3)), max_seq_len_override=1100,
                            **({"memory_ratio": float(os.environ["MEMRATIO"])} if "MEMRATIO" in os.environ else {}))
    return EngineConfig(model_path=model, max_running_req=1, attention_backend="mlx", max_seq_len_override=1100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("out")
    ap.add_argument("--opt", required=True); ap.add_argument("--arg", default="")
    ap.add_argument("--engine", default="default", choices=["default", "resident"])
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    prompts = {int(k): v[0] for k, v in json.loads((ROOT / "results/prompts_sweep2.json").read_text()).items()}
    cfg = engine_config(a.model, a.engine)
    sched = Scheduler(cfg, eos_token_ids=set())
    mod = importlib.import_module(a.opt)
    t0 = time.perf_counter()
    set_enabled, stats_fn, info = mod.setup(sched, a.model, a.arg)
    import os
    info.update(chunk=os.environ.get("CHUNK", "256"), swa=os.environ.get("SWA", "3"))
    info.update(setup_s=time.perf_counter() - t0, engine=a.engine, offload=sched.moe_offload_cache is not None,
                opt=a.opt, arg=a.arg, time=time.strftime("%F %T"))
    print("setup:", json.dumps(info)[:600], flush=True)
    uid = 0
    for on in (False, True):  # warm-up of each configuration, unmeasured
        set_enabled(on); run_one(sched, [prompts[128]], 32, uid); uid += 1
    rows = []
    log = (out / "runs.jsonl").open("w")
    for i, (n_in, n_out) in enumerate(WORKLOADS):
        order = [False, True] if i % 2 == 0 else [True, False]
        res = {}
        for on in order:
            set_enabled(on)
            s0 = stats_fn()
            r = run_one(sched, [prompts[n_in]], n_out, uid); uid += 1
            s1 = stats_fn()
            q = r["requests"][0]
            res[on] = q
            rec = {"config": a.opt if on else "B0", "input": n_in, "output": n_out, "order": ["opt" if o else "B0" for o in order],
                   "start_epoch": r["start_epoch"], "end_epoch": r["end_epoch"], "ttft_ms": q["ttft_ms"],
                   "prefill_tps": q["prefill_tps"], "decode_tps": q["decode_tps"], "tpot_ms": q["tpot_ms"],
                   "e2e_ms": q["e2e_ms"], "itl_ms": q["itl_ms"], "token_ids": q["token_ids"],
                   "opt_stats_delta": {k: s1[k] - s0[k] for k in s1 if isinstance(s1[k], (int, float))}}
            log.write(json.dumps(rec) + "\n"); log.flush()
        b, o = res[False]["token_ids"], res[True]["token_ids"]
        first = next((j for j, (x, y) in enumerate(zip(b, o)) if x != y), None)
        row = {"input": n_in, "output": n_out,
               "B0_ttft_ms": res[False]["ttft_ms"], "opt_ttft_ms": res[True]["ttft_ms"],
               "B0_prefill_tps": res[False]["prefill_tps"], "opt_prefill_tps": res[True]["prefill_tps"],
               "B0_decode_tps": res[False]["decode_tps"], "opt_decode_tps": res[True]["decode_tps"],
               "B0_e2e_ms": res[False]["e2e_ms"], "opt_e2e_ms": res[True]["e2e_ms"],
               "tokens_equal": b == o, "first_divergence": first}
        rows.append(row)
        print(f"in {n_in} out {n_out}: TTFT {row['B0_ttft_ms']:.0f} -> {row['opt_ttft_ms']:.0f} ms, decode "
              f"{row['B0_decode_tps']:.1f} -> {row['opt_decode_tps']:.1f} tok/s, tokens equal {b == o} (first diff {first})", flush=True)
    set_enabled(False)
    (out / "summary.json").write_text(json.dumps({"info": info, "rows": rows, "stats_total": stats_fn()}, indent=1))


if __name__ == "__main__":
    main()
