"""Optimization D feasibility, part 1: how many tokens would a small drafter get accepted? (exact for greedy decoding)
Target: Gemma 4 26B-A4B greedy outputs recorded by FreeToken (B0 rows, resident engine, attention mlx) for the
in128/out512 and in512/out512 workloads. Drafter: Gemma 3 270M-it (same token ids for all text tokens; turn
markers 105/106 coincide; 19 special ids differ, checked in results/d/vocab_check.json).
For every output position t: drafter greedily continues prefix (prompt + target[:t]) for KMAX tokens;
L_t = number of leading draft tokens equal to target[t:]. Greedy speculative decoding with draft length k then
visits positions p0=0, p_{i+1} = p_i + min(L_{p_i}, k) + 1 (accepted tokens + the target's own token per verify);
tokens_per_verify = N / steps. Also times the drafter on the GPU (MLX) per token, as a reference only.
Usage: uv run python bench/d_acceptance.py TARGET_RUNS_JSONL DRAFT_MODEL OUT_DIR
"""
import json, sys, time
from pathlib import Path
import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

KMAX = 8
R = Path(__file__).resolve().parent.parent


def greedy(model, prefix, k):
    cache = make_prompt_cache(model)
    logits = model(mx.array(prefix)[None], cache=cache)
    out = []
    for _ in range(k):
        t = int(mx.argmax(logits[0, -1]).item()); out.append(t)
        logits = model(mx.array([[t]]), cache=cache)
    return out


def main():
    runs, dm, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
    targets, prompts = {}, {}
    if runs.suffix == ".json":  # bench/d_chat_targets.py output: {name: {prompt_ids, token_ids}}
        for name, r in json.loads(runs.read_text()).items():
            targets[name], prompts[name] = r["token_ids"], r["prompt_ids"]
    else:  # FreeToken B0 rows (raw-text benchmark prompts; degenerate outputs, see results/ref)
        prompts = {int(k): v[0] for k, v in json.loads((R / "results/prompts_sweep2.json").read_text()).items()}
        for l in runs.open():
            r = json.loads(l)
            if r["config"] == "B0" and r["output"] == 512:
                targets[r["input"]] = r["token_ids"]
    model, _ = load(dm)
    res = {"draft_model": dm, "target_runs": str(runs), "kmax": KMAX, "workloads": {}}
    for n_in, tgt in targets.items():
        p = prompts[n_in]; L = []; t0 = time.time()
        for t in range(len(tgt)):
            d = greedy(model, p + tgt[:t], KMAX)
            m = 0
            while m < KMAX and t + m < len(tgt) and d[m] == tgt[t + m]:
                m += 1
            L.append(m)
        sim = {}
        for k in range(1, KMAX + 1):
            pos = steps = acc = 0
            while pos < len(tgt):
                a = min(L[pos], k, len(tgt) - pos - 1); acc += a; pos += a + 1; steps += 1
            sim[k] = {"verify_steps": steps, "tokens_per_verify": len(tgt) / steps, "accepted_draft_tokens": acc,
                      "acceptance_rate": acc / (steps * k)}
        # drafter decode speed on GPU (reference): 64 greedy tokens after the full prompt
        cache = make_prompt_cache(model); lg = model(mx.array(p)[None], cache=cache); mx.eval(lg)
        ts = []
        tok = mx.argmax(lg[0, -1])
        for _ in range(64):
            s = time.perf_counter(); lg = model(tok.reshape(1, 1), cache=cache); tok = mx.argmax(lg[0, -1]); mx.eval(tok); ts.append(time.perf_counter() - s)
        res["workloads"][n_in] = {"L": L, "first_token_match_rate": float(np.mean([x > 0 for x in L])), "sim": sim,
                                  "draft_gpu_ms_per_token_median": 1e3 * float(np.median(ts)), "study_s": time.time() - t0}
        print(n_in, "match@1", round(res["workloads"][n_in]["first_token_match_rate"], 3),
              {k: round(v["tokens_per_verify"], 2) for k, v in sim.items()}, "draft ms", round(1e3 * np.median(ts), 2), flush=True)
    (out / f"d_acceptance_{runs.stem}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
