"""B0 sweep v2: unmodified FreeToken, configurable attention backend and concurrency.

Differences from sweep.py (kept for the invalid Metal-attention run):
- --attn (default "mlx": FreeToken's default "metal" attention computes wrong results on this machine).
- --concurrency C: C requests with C DIFFERENT real-text prompts of the same length are submitted together,
  so the prefix cache cannot share them; the cache is also flushed before each run.
- Per-request token timestamps (engine-level TokenEvent per token, no chunking), aggregate throughput,
  wall-clock start/end epochs (to join with powermetrics GPU clock / thermal state), experiment ID, git commit.
- Prompt slice 0 for every length is identical to sweep.py's prompt, so C=1 uses the same token IDs as before.
Metrics per request: ttft_ms (submit -> first token event), prefill_tps (input tokens / ttft), decode_tps
((n_out-1) / (last - first token)), tpot_ms, e2e_ms. Per run: aggregate_tps = all generated tokens / wall time.
Usage: uv run python bench/sweep2.py MODEL --out DIR [--attn mlx] [--concurrency 1] [--reps 30] [--hours H]
       [--inputs 128,512,...] [--outputs 128,256,512]
"""
import argparse, json, random, statistics, subprocess, sys, time, traceback
from pathlib import Path

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from ftmetal.core import SamplingParams
from ftmetal.engine.config import EngineConfig
from ftmetal.scheduler.scheduler import Scheduler

WARMUPS, SEED = 3, 0
ROOT = Path(__file__).resolve().parent.parent


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def make_prompts(model, inputs, conc, path):
    """prompts[n][j]: the j-th distinct real-text prompt of exactly n tokens (slice 0 == sweep.py's)."""
    if path.exists():
        p = {int(k): v for k, v in json.loads(path.read_text()).items()}
        if all(n in p and len(p[n]) >= conc for n in inputs):
            return p
    tok = Tokenizer.from_file(str(Path(model) / "tokenizer.json"))
    bos = tok.token_to_id("<bos>")
    repo = ROOT / "FreeToken-metal"
    files = sorted(repo.glob("docs/**/*.md")) + sorted(repo.glob("python/ftmetal/**/*.py"))
    ids = tok.encode("\n\n".join(f.read_text() for f in files), add_special_tokens=False).ids
    all_inputs = [128, 512, 1024, 2048, 4096, 8192]
    prompts, at = {n: [] for n in all_inputs}, 0
    for j in range(8):
        for n in all_inputs:  # same order as sweep.py, so slice 0 matches it exactly
            prompts[n].append([bos] + ids[at: at + n - 1])
            at += n
    assert at <= len(ids), "corpus too small"
    path.write_text(json.dumps(prompts))
    return prompts


def run_one(sched, prompts, n_out, uid0):
    sched.cache_manager.flush()
    mx.reset_peak_memory()
    params = SamplingParams(temperature=0.0, max_tokens=n_out, ignore_eos=True)
    stamps = {uid0 + j: [] for j in range(len(prompts))}
    tokens = {uid: [] for uid in stamps}
    t_epoch = time.time()
    start = time.perf_counter()
    for j, p in enumerate(prompts):
        sched.add_request(uid0 + j, np.asarray(p, dtype=np.int32), params)
    data = None
    while sched.runnable or data is not None:
        data = sched.overlap_loop(data)
        now = time.perf_counter()
        for ev in sched.take_results():
            tokens[ev.uid].append(int(ev.token)); stamps[ev.uid].append(now - start)
    wall = time.perf_counter() - start
    reqs = []
    for j, uid in enumerate(stamps):
        s, n_in = stamps[uid], len(prompts[j])
        assert len(s) == n_out, f"req {uid}: got {len(s)} tokens, wanted {n_out}"
        dec = s[-1] - s[0]
        reqs.append({"ttft_ms": 1000 * s[0], "prefill_tps": n_in / s[0], "decode_tps": (n_out - 1) / dec,
                     "tpot_ms": 1000 * dec / (n_out - 1), "e2e_ms": 1000 * s[-1],
                     "itl_ms": [round(1000 * (b - a), 3) for a, b in zip(s, s[1:])], "token_ids": tokens[uid]})
    return {"start_epoch": t_epoch, "end_epoch": time.time(), "wall_ms": 1000 * wall,
            "aggregate_tps": len(prompts) * n_out / wall, "peak_mlx_bytes": mx.get_peak_memory(), "requests": reqs}


def summarize(log, out):
    g = {}
    for line in log.read_text().splitlines():
        r = json.loads(line)
        if r["status"] == "ok" and not r["warmup"]:
            g.setdefault((r["concurrency"], r["input"], r["output"]), []).append(r)
    rows = ["| conc | in | out | runs | TTFT ms (med) | prefill tok/s | decode tok/s/req | aggregate tok/s | peak GB | tokens identical across runs |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for (c, i, o), rs in sorted(g.items()):
        rq = [q for r in rs for q in r["requests"]]
        med = lambda k: statistics.median(q[k] for q in rq)
        same = all(len({tuple(r["requests"][j]["token_ids"]) for r in rs}) == 1 for j in range(c))
        rows.append(f"| {c} | {i} | {o} | {len(rs)} | {med('ttft_ms'):.0f} | {med('prefill_tps'):.1f} | {med('decode_tps'):.1f} | "
                    f"{statistics.median(r['aggregate_tps'] for r in rs):.1f} | {max(r['peak_mlx_bytes'] for r in rs) / 1e9:.2f} | {same} |")
    out.write_text("Medians over measured runs (per-request metrics pooled over requests).\n\n" + "\n".join(rows) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("--out", required=True)
    ap.add_argument("--attn", default="mlx"); ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--reps", type=int, default=30); ap.add_argument("--hours", type=float, default=7.0)
    ap.add_argument("--inputs", default="128,512,1024,2048,4096,8192"); ap.add_argument("--outputs", default="128,256,512")
    a = ap.parse_args()
    inputs, outputs, C = [int(x) for x in a.inputs.split(",")], [int(x) for x in a.outputs.split(",")], a.concurrency
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = out / "runs.jsonl"
    prompts = make_prompts(a.model, inputs, C, ROOT / "results" / "prompts_sweep2.json")
    commit = sh(f"git -C {ROOT / 'FreeToken-metal'} rev-parse HEAD")
    exp = f"B0-attn{a.attn}-c{C}"
    done, fails = set(), {}
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            if r["concurrency"] != C:
                continue
            if r["status"] == "ok":
                done.add((r["rep"], r["input"], r["output"]))
            else:
                fails[(r["input"], r["output"])] = fails.get((r["input"], r["output"]), 0) + 1
    config = EngineConfig(model_path=a.model, max_running_req=C, attention_backend=a.attn,
                          max_seq_len_override=max(inputs) + max(outputs) + 16)
    sched = Scheduler(config, eos_token_ids=set())
    offload = sched.moe_offload_cache is not None
    print(f"{exp}: MoE {'offload' if offload else 'resident'}, commit {commit[:12]}", flush=True)
    shapes = [(i, o) for i in inputs for o in outputs]
    rng, deadline, uid = random.Random(SEED + C), time.time() + 3600 * a.hours, 0
    for rep in range(-WARMUPS, a.reps):
        order = shapes[:]; rng.shuffle(order); t0 = time.time()
        for n_in, n_out in order:
            if (rep >= 0 and (rep, n_in, n_out) in done) or fails.get((n_in, n_out), 0) >= 2:
                continue
            if time.time() > deadline:
                summarize(log, out / "summary.md"); print("time budget reached", flush=True); return 0
            rec = {"experiment": exp, "commit": commit, "attn": a.attn, "concurrency": C, "rep": rep, "warmup": rep < 0,
                   "input": n_in, "output": n_out, "time": time.strftime("%F %T"), "moe_offload": offload,
                   "swap": sh("sysctl -n vm.swapusage")}
            try:
                rec.update(run_one(sched, prompts[n_in][:C], n_out, uid), status="ok")
            except Exception:
                rec.update(status="failed", error=traceback.format_exc())
            uid += C
            with log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            if rec["status"] == "failed":
                print(rec["error"][-1500:], flush=True)
                if "memory" in rec["error"].lower() or "too long" in rec["error"].lower():
                    fails[(n_in, n_out)] = 2  # record once, do not retry a capacity failure
                    continue
                return 1
        summarize(log, out / "summary.md")
        print(f"rep {rep} done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
