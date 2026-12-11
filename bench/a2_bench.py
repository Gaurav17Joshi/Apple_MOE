"""A2 correctness + benchmark: B0 (FreeToken, attention_backend=mlx) vs A2 (one expert on the ANE).

Part 1, correctness (diagnostic, not timed): per prompt, greedy generation with A2 off and on; compares token IDs
(first divergence), and per wrapped-layer forward the A2 routed output vs FreeToken's own routed output.
Also runs B0 twice to show B0's own run-to-run determinism.
Part 2, performance: interleaved B0 / A2 runs, recorded seeded order, same prompts, cache flushed each run.
Records A2 path stats (ANE calls, rows, padding, host seconds) and run windows for powermetrics.
Prompts: results/routing/routing_prompts.json (development prompts, chat template applied).
Usage: uv run --with coremltools python bench/a2_bench.py MODEL OUT_DIR [--a2 14:40] [--reps 5] [--new 64]
"""
import argparse, json, random, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench")); sys.path.insert(0, str(ROOT / "optimizations"))
from sweep2 import run_one  # noqa: E402
import a2_ane_expert as a2  # noqa: E402

from ftmetal.engine.config import EngineConfig
from ftmetal.scheduler.scheduler import Scheduler

PROMPTS = ["math", "summarize", "code"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("out")
    ap.add_argument("--a2", default="14:40"); ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--mode", default="zero", choices=["zero", "skip"],
                    help="zero: default B0 config (offload), GPU still computes E with weight 0; "
                         "skip: resident experts (fused, max_extend_tokens=256, swa_windows=3), GPU computes 7 of 8")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    L, E = map(int, a.a2.split(":"))
    prompts = json.loads((ROOT / "results/routing/routing_prompts.json").read_text())
    if a.mode == "skip":  # resident banks needed; smaller prefill chunks and SWA pool so they fit. B0 here = same config.
        cfg = EngineConfig(model_path=a.model, max_running_req=1, attention_backend="mlx", moe_strategy="fused",
                           max_extend_tokens_override=256, swa_windows=3, max_seq_len_override=2200)
    else:
        cfg = EngineConfig(model_path=a.model, max_running_req=1, attention_backend="mlx", max_seq_len_override=8400)
    sched = Scheduler(cfg, eos_token_ids=set())
    stats, info, handle = a2.enable(sched, a.model, L, E)
    print("A2 enabled:", info, flush=True)
    proxy = handle[2]
    proxy.mode = a.mode
    info["mode"] = a.mode
    info["engine"] = {"moe_strategy": cfg.moe_strategy, "max_extend_tokens": cfg.max_extend_tokens,
                      "swa_windows": cfg.swa_windows, "max_seq_len": cfg.max_seq_len, "attention_backend": "mlx"}
    uid = 0
    corr = {"a2": info, "offload": sched.moe_offload_cache is not None, "prompts": {}}

    # ---- Part 1: correctness
    for name in PROMPTS:
        p = prompts[name]
        res = {}
        for tag, on in (("b0_a", False), ("b0_b", False), ("a2", True)):
            a2.set_enabled(handle, on)
            proxy.debug = [] if on else None
            r = run_one(sched, [p], a.new, uid); uid += 1
            res[tag] = r["requests"][0]["token_ids"]
            if on:
                dbg = proxy.debug
        a2.set_enabled(handle, False); proxy.debug = None
        ref, got = res["b0_a"], res["a2"]
        first = next((i for i, (x, y) in enumerate(zip(ref, got)) if x != y), None)
        corr["prompts"][name] = {
            "prompt_tokens": len(p), "b0_deterministic": res["b0_a"] == res["b0_b"],
            "a2_tokens_equal_b0": got == ref, "first_divergence": first,
            "layer_diffs_prefill": [d for d in dbg if d["tokens"] > 1],
            "layer_diffs_decode_summary": {
                "forwards": sum(1 for d in dbg if d["tokens"] == 1),
                "forwards_with_E": sum(1 for d in dbg if d["tokens"] == 1 and d["rows_on_ane"] > 0),
                "max_abs": max((d["max_abs"] for d in dbg if d["tokens"] == 1), default=None)},
            "b0_tokens": ref, "a2_tokens": got}
        print(name, {k: v for k, v in corr["prompts"][name].items() if k not in ("b0_tokens", "a2_tokens", "layer_diffs_prefill")},
              "prefill diffs:", [(d["rows_on_ane"], round(d["rel_rms"], 5), d["unequal_elements"]) for d in dbg if d["tokens"] > 1][:4], flush=True)
    (out / "a2_correctness.json").write_text(json.dumps(corr, indent=1))

    # ---- Part 2: performance, interleaved
    rng = random.Random(7)
    log = (out / "a2_runs.jsonl").open("a")
    for rep in range(-1, a.reps):
        for name in PROMPTS:
            order = [False, True]; rng.shuffle(order)
            for on in order:
                a2.set_enabled(handle, on)
                before = stats.as_dict()
                r = run_one(sched, [prompts[name]], a.new, uid); uid += 1
                after = stats.as_dict()
                q = r["requests"][0]
                rec = {"mode": a.mode, "rep": rep, "warmup": rep < 0, "prompt": name, "prompt_tokens": len(prompts[name]),
                       "config": "A2" if on else "B0", "a2": a.a2, "order": ["A2" if o else "B0" for o in order],
                       "start_epoch": r["start_epoch"], "end_epoch": r["end_epoch"], "e2e_ms": q["e2e_ms"],
                       "ttft_ms": q["ttft_ms"], "prefill_tps": q["prefill_tps"], "decode_tps": q["decode_tps"],
                       "tpot_ms": q["tpot_ms"], "itl_ms": q["itl_ms"], "token_ids": q["token_ids"],
                       "a2_delta": {k: (after[k] - before[k]) if isinstance(after[k], (int, float)) else None
                                    for k in ("calls", "ane_calls", "rows", "padded_rows", "host_s", "fp16_overflow",
                                              "gpu_pairs", "skipped_pairs")}}
                log.write(json.dumps(rec) + "\n"); log.flush()
                print(rep, name, rec["config"], "ttft %.0f decode %.1f" % (rec["ttft_ms"], rec["decode_tps"]),
                      rec["a2_delta"] if on else "", flush=True)
    a2.set_enabled(handle, False)
    (out / "a2_stats_total.json").write_text(json.dumps(stats.as_dict(), indent=1))


if __name__ == "__main__":
    main()
