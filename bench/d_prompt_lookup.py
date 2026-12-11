"""Day 3 (D) comparison: prompt-lookup drafting (no model): propose the token that followed the most recent earlier
occurrence of the last n tokens (n = 3, 2, 1, first match wins) in prompt + output so far. k=1 hit rate on the chat
targets vs the ANE drafter's (results/day3/draft_ane_gemma3_int8_conf.json), and the union (use the ANE draft when
lookup has no match, or when they agree). Predicted k=1 speedup with the mlx_lm verify costs.
Usage: python3 bench/d_prompt_lookup.py"""
import json
from pathlib import Path
R = Path(__file__).resolve().parent.parent
T = json.loads((R / "results/d/chat_targets.json").read_text())
A = json.loads((R / "results/day3/draft_ane_gemma3_int8_conf.json").read_text())["workloads"]
ver = json.loads((R / "results/d/verify_cost_mlx_lm.json").read_text())["context"]["512"]
V1, V2, D = ver["1"]["median_ms"], ver["2"]["median_ms"], 2.66
res = {}


def lookup(seq):
    for n in (3, 2, 1):
        if len(seq) < n + 1:
            continue
        key = seq[-n:]
        for i in range(len(seq) - n - 1, -1, -1):
            if seq[i:i + n] == key:
                return seq[i + n]
    return None


def speed(hits, draft_ms, spec_mask=None):
    pos, t, n = 0, 0.0, len(hits)
    while pos < n:
        if spec_mask is not None and not spec_mask[pos]:
            t += V1; pos += 1; continue
        t += draft_ms + V2; pos += 2 if hits[pos] and pos + 1 < n else 1
    return n * V1 / t


for name, w in T.items():
    p, tgt = w["prompt_ids"], w["token_ids"]
    seq = list(p); lk, has = [], []
    for i in range(len(tgt) - 1):
        seq.append(tgt[i]); g = lookup(seq)  # seq now ends with tgt[i]; predict tgt[i+1]
        has.append(g is not None); lk.append(g == tgt[i + 1])
    ane = A[name]["hit_target_part"][1:len(lk) + 1]
    n = min(len(lk), len(ane)); lk, has, ane = lk[:n], has[:n], ane[:n]
    res[name] = {"lookup_hit": sum(lk) / n, "lookup_has_match": sum(has) / n, "ane_hit": sum(ane) / n,
                 "either_hit": sum(a or b for a, b in zip(lk, ane)) / n,
                 "speedup_lookup_spec_only_on_match": speed(lk, 0.0, has),
                 "speedup_ane": speed(ane, D)}
    print(name, {k: round(v, 3) for k, v in res[name].items()})
(R / "results/day3/d_prompt_lookup.json").write_text(json.dumps(res, indent=1))
