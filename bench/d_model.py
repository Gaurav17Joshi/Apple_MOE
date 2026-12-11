"""Optimization D: predicted decode speedup from measured pieces (no end-to-end speculative run exists: blocker).
time per verify step = verify_ms(k+1) [mlx_lm stand-in, context 512] + k * draft_ms; tokens per step from the
acceptance study (greedy, exact). Two draft costs: measured GPU drafter (MLX, 270M) run serially, and 0 ms
(upper bound: a drafter that is free and fully hidden, e.g. on the ANE in parallel).
Usage: python3 bench/d_model.py"""
import json
from pathlib import Path
R = Path(__file__).resolve().parent.parent
acc = json.loads((R / "results/d/d_acceptance_chat_targets.json").read_text())["workloads"]
ver = json.loads((R / "results/d/verify_cost_mlx_lm.json").read_text())["context"]["512"]
base = ver["1"]["median_ms"]
out = {"baseline_ms_per_token": base, "rows": []}
for name, w in acc.items():
    for k in range(1, 9):
        tpv = w["sim"][str(k)]["tokens_per_verify"]
        v = ver[str(k + 1)]["median_ms"]
        for label, dms in (("gpu_draft_serial", w["draft_gpu_ms_per_token_median"]), ("free_draft", 0.0)):
            ms_tok = (v + k * dms) / tpv
            out["rows"].append({"request": name, "k": k, "draft": label, "tokens_per_verify": tpv,
                                "ms_per_token": ms_tok, "speedup": base / ms_tok})
best = {}
for r in out["rows"]:
    key = (r["request"], r["draft"])
    if key not in best or r["speedup"] > best[key]["speedup"]:
        best[key] = r
for (n, d), r in best.items():
    print(f"{n:14s} {d:17s} best k={r['k']} tokens/verify {r['tokens_per_verify']:.2f} speedup {r['speedup']:.2f}x")
(R / "results/d/d_model.json").write_text(json.dumps(out, indent=1))
