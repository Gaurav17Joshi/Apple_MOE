"""GPU baseline (B0) sweep, concurrency 1. Uses FreeToken-metal unmodified.

Appends one JSON line per run to runs.jsonl, so it can be stopped and resumed.
Development prompts only (docs and code text), not the final evaluation set.
"""
import argparse, json, random, statistics, subprocess, sys, time, traceback
from pathlib import Path

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from ftmetal.core import SamplingParams
from ftmetal.engine.config import EngineConfig
from ftmetal.scheduler.scheduler import Scheduler

INPUTS = [128, 512, 1024, 2048, 4096, 8192]
OUTPUTS = [128, 256, 512]
WARMUPS, REPS, SEED = 3, 30, 0
ROOT = Path(__file__).resolve().parent.parent


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def make_prompts(model, path):
    """One fixed real-text prompt of exactly n tokens per input length."""
    if path.exists():
        return {int(k): v for k, v in json.loads(path.read_text()).items()}
    tok = Tokenizer.from_file(str(Path(model) / "tokenizer.json"))
    bos = tok.token_to_id("<bos>")
    repo = ROOT / "FreeToken-metal"
    files = sorted(repo.glob("docs/**/*.md")) + sorted(repo.glob("python/ftmetal/**/*.py"))
    ids = tok.encode("\n\n".join(f.read_text() for f in files), add_special_tokens=False).ids
    need = sum(INPUTS)
    assert len(ids) >= need, f"corpus too small: {len(ids)} < {need}"
    prompts, at = {}, 0
    for n in INPUTS:
        head = [bos] if bos is not None else []
        prompts[n] = head + ids[at : at + n - len(head)]
        at += n
    path.write_text(json.dumps(prompts))
    return prompts


def run_one(sched, prompt, n_out, uid):
    sched.cache_manager.flush()  # no prefix reuse between runs
    mx.reset_peak_memory()
    params = SamplingParams(temperature=0.0, max_tokens=n_out, ignore_eos=True)
    tokens, stamps, data = [], [], None
    start = time.perf_counter()
    sched.add_request(uid, np.asarray(prompt, dtype=np.int32), params)
    while sched.runnable or data is not None:
        data = sched.overlap_loop(data)
        now = time.perf_counter()
        for event in sched.take_results():
            tokens.append(int(event.token))
            stamps.append(now - start)
    assert len(tokens) == n_out, f"got {len(tokens)} tokens, wanted {n_out}"
    decode = stamps[-1] - stamps[0]
    return {
        "ttft_ms": 1000 * stamps[0],
        "prefill_tps": len(prompt) / stamps[0],
        "decode_tps": (n_out - 1) / decode,
        "tpot_ms": 1000 * decode / (n_out - 1),
        "e2e_ms": 1000 * stamps[-1],
        "peak_mlx_bytes": mx.get_peak_memory(),
        "token_times_s": [round(s, 6) for s in stamps],
        "token_ids": tokens,
    }


def summarize(log, out):
    groups = {}
    for line in log.read_text().splitlines():
        r = json.loads(line)
        if r["status"] == "ok" and not r["warmup"]:
            groups.setdefault((r["input"], r["output"]), []).append(r)
    rows = ["| in | out | n | TTFT ms | prefill tok/s | decode tok/s | peak GB | same tokens every run |",
            "|---|---|---|---|---|---|---|---|"]
    for (i, o), rs in sorted(groups.items()):
        med = lambda k: statistics.median(r[k] for r in rs)
        same = len({tuple(r["token_ids"]) for r in rs}) == 1
        rows.append(f"| {i} | {o} | {len(rs)} | {med('ttft_ms'):.0f} | {med('prefill_tps'):.1f} | "
                    f"{med('decode_tps'):.1f} | {max(r['peak_mlx_bytes'] for r in rs) / 1e9:.2f} | {same} |")
    out.write_text("Medians over measured runs.\n\n" + "\n".join(rows) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=float, default=7.0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "runs.jsonl"
    prompts = make_prompts(args.model, out / "prompts.json")

    done, failures = set(), {}
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            key = (r["rep"], r["input"], r["output"])
            if r["status"] == "ok":
                done.add(key)
            else:
                shape = (r["input"], r["output"])
                failures[shape] = failures.get(shape, 0) + 1

    config = EngineConfig(model_path=args.model, max_running_req=1,
                          max_seq_len_override=max(INPUTS) + max(OUTPUTS) + 16)
    sched = Scheduler(config, eos_token_ids=set())
    offload = sched.moe_offload_cache is not None
    print(f"MoE strategy: {'OFFLOAD FROM SSD (model did not fit)' if offload else 'all experts in memory'}", flush=True)

    print("preflight: smallest and largest workload", flush=True)
    for n_in, n_out in [(128, 128), (8192, 512)]:
        m = run_one(sched, prompts[n_in], n_out, 0)
        print(f"  in {n_in} out {n_out}: prefill {m['prefill_tps']:.1f} tok/s, decode {m['decode_tps']:.1f} tok/s, "
              f"total {m['e2e_ms'] / 1000:.1f} s, swap [{sh('sysctl -n vm.swapusage')}]", flush=True)
    print("PREFLIGHT OK. You can leave it running now.", flush=True)

    shapes = [(i, o) for i in INPUTS for o in OUTPUTS]
    rng = random.Random(SEED)
    deadline = time.time() + 3600 * args.hours
    uid = 0
    for rep in range(-WARMUPS, REPS):  # negative reps are warm-ups
        order = shapes[:]
        rng.shuffle(order)
        started = time.time()
        for n_in, n_out in order:
            # Warm-ups always rerun after a restart.
            if (rep >= 0 and (rep, n_in, n_out) in done) or failures.get((n_in, n_out), 0) >= 2:
                continue
            if time.time() > deadline:
                summarize(log, out / "summary.md")
                print("time budget reached", flush=True)
                return 0
            uid += 1
            rec = {"rep": rep, "warmup": rep < 0, "input": n_in, "output": n_out,
                   "time": time.strftime("%F %T"), "moe_offload": offload,
                   "therm": sh("pmset -g therm"), "swap": sh("sysctl -n vm.swapusage")}
            try:
                rec.update(run_one(sched, prompts[n_in], n_out, uid), status="ok")
            except Exception:
                rec.update(status="failed", error=traceback.format_exc())
            with log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            if rec["status"] == "failed":
                print(rec["error"], flush=True)
                return 1  # engine state may be bad: the shell wrapper restarts
        summarize(log, out / "summary.md")
        print(f"rep {rep} done in {(time.time() - started) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
