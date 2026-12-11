"""Can all experts stay resident (moe_strategy="fused") on this Mac? Compare with auto (offload).

Same prompts and measurement as sweep.py. Small: 2 workloads x 1 warm-up + 5 reps.
Usage: uv run python bench/fused_check.py MODEL --strategy fused|auto --out DIR
"""
import argparse, json, subprocess, sys, time, traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlx.core as mx
from sweep import make_prompts, run_one, INPUTS, OUTPUTS  # noqa: E402

from ftmetal.engine.config import EngineConfig
from ftmetal.scheduler.scheduler import Scheduler


def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--strategy", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    prompts = make_prompts(a.model, Path(__file__).resolve().parent.parent / "results/baseline_b0/prompts.json")
    log = out / f"runs_{a.strategy}.jsonl"
    rec0 = {"strategy": a.strategy, "time": time.strftime("%F %T"), "swap_before": sh("sysctl -n vm.swapusage")}
    t = time.perf_counter()
    try:
        config = EngineConfig(model_path=a.model, max_running_req=1, moe_strategy=a.strategy,
                              max_seq_len_override=max(INPUTS) + max(OUTPUTS) + 16)
        sched = Scheduler(config, eos_token_ids=set())
    except Exception:
        rec0.update(status="load_failed", error=traceback.format_exc())
        log.write_text(json.dumps(rec0) + "\n"); print(rec0["error"]); return 1
    rec0.update(load_s=time.perf_counter() - t, offload=sched.moe_offload_cache is not None,
                mlx_active_gb=mx.get_active_memory() / 1e9, swap_after_load=sh("sysctl -n vm.swapusage"))
    print(json.dumps(rec0), flush=True)
    with log.open("w") as f:
        f.write(json.dumps(rec0) + "\n")
        uid = 0
        for rep in range(-1, a.reps):
            for n_in, n_out in [(128, 128), (8192, 512)]:
                uid += 1
                r = {"rep": rep, "input": n_in, "output": n_out, "swap": sh("sysctl -n vm.swapusage")}
                try:
                    m = run_one(sched, prompts[n_in], n_out, uid)
                    m.pop("token_times_s")
                    r.update(m, status="ok")
                except Exception:
                    r.update(status="failed", error=traceback.format_exc())
                f.write(json.dumps(r) + "\n"); f.flush()
                print(rep, n_in, n_out, r["status"], round(r.get("prefill_tps", 0), 1),
                      round(r.get("decode_tps", 0), 1), r["swap"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
