"""Day 3 (D): predicted decode speedup with an ANE drafter whose LM head is truncated to the top 32k tokens.
Same method as bench/d_model.py: ms/token = (verify_ms(k+1) + k * draft_ms) / tokens_per_verify, run serially.
Draft costs: GPU drafter (measured, full vocab); ANE drafter = body proxy (2.9 ms, no attention: lower bound,
results/d/draft_proxy_ane.json) + truncated head (top 32768, int8 conv: results/day3/draft_head_trunc.json);
free drafter (upper bound). Tokens per verify for the truncated drafter from results/day3/d_trunc_acceptance.json.
Usage: python3 bench/d_model_ane.py"""
import json
from pathlib import Path
R = Path(__file__).resolve().parent.parent
full = json.loads((R / "results/d/d_acceptance_chat_targets.json").read_text())["workloads"]
tr = json.loads((R / "results/day3/d_trunc_acceptance.json").read_text())["workloads"]
ver = json.loads((R / "results/d/verify_cost_mlx_lm.json").read_text())["context"]["512"]
proxy = json.loads((R / "results/d/draft_proxy_ane.json").read_text())
head = json.loads((R / "results/day3/draft_head_trunc.json").read_text())
body_ms = min(v["median_ms"] for k, v in proxy.items() if k.startswith("body"))
head_ms = next(r["median_ms"] for r in head if r["V"] == 32768 and r["form"] == "conv" and r["weights"] == "int8")
import os
ane_ms = float(os.environ["ANE_MS"]) if "ANE_MS" in os.environ else body_ms + head_ms; base = ver["1"]["median_ms"]
print(f"baseline {base:.2f} ms/token; ANE drafter {ane_ms:.2f} ms/token")
out = {"baseline_ms": base, "ane_draft_ms": ane_ms, "best": {}}
for name in tr:
    best = {}
    for k in (1, 2, 3, 4, 6, 8):
        v = ver[str(k + 1)]["median_ms"]
        cases = {"gpu_draft_full": (full[name]["sim"][str(k)]["tokens_per_verify"], full[name]["draft_gpu_ms_per_token_median"]),
                 "ane_draft_top32k": (tr[name]["top32768"]["tokens_per_verify"][str(k)], ane_ms),
                 "free_draft_full": (full[name]["sim"][str(k)]["tokens_per_verify"], 0.0)}
        for c, (tpv, dms) in cases.items():
            sp = base / ((v + k * dms) / tpv)
            if c not in best or sp > best[c][1]:
                best[c] = (k, sp)
    out["best"][name] = {c: {"k": k, "speedup": sp} for c, (k, sp) in best.items()}
    print(f"{name:14s} " + "  ".join(f"{c} k={k} {sp:.2f}x" for c, (k, sp) in best.items()))
(R / f"results/day3/d_model_ane{os.environ.get('TAG', '')}.json").write_text(json.dumps(out, indent=1))
