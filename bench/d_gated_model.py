"""Day 3 (D): confidence-gated speculation (k=1), simulated from measured parts. At each step the ANE drafter
(ring int8, D_MS) proposes a token with confidence c (softmax max over its 32k subset, teacher-forced data from
results/day3/draft_ane_gemma3_int8_conf.json). If c >= tau: verify 2 tokens (cost V2); else a plain decode step
(V1). Draft calls: one per step, plus one extra after an accepted draft (bonus token). Verify costs: mlx_lm stand-in.
Prints tokens/s speedup vs plain decode for each tau; tau=0 is ungated speculation.
Usage: python3 bench/d_gated_model.py"""
import json, os
from pathlib import Path
R = Path(__file__).resolve().parent.parent
d = json.loads((R / "results/day3/draft_ane_gemma3_int8_conf.json").read_text())["workloads"]
ver = json.loads((R / "results/d/verify_cost_mlx_lm.json").read_text())["context"]["512"]
V1, V2 = ver["1"]["median_ms"], ver["2"]["median_ms"]; D = float(os.environ.get("D_MS", 2.66)); EXTRA = os.environ.get("EXTRA", "0") == "1"
out = {"V1": V1, "V2": V2, "D": D, "rows": []}
for name, w in d.items():
    hit, conf = w["hit_target_part"], w["conf_target_part"]; n = len(hit)
    best = None
    for tau in (0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01):
        pos = 0; t = 0.0
        while pos < n:
            if conf[pos] >= tau:
                acc = hit[pos] and pos + 1 < n
                t += D + V2 + (D if acc and EXTRA else 0.0); pos += 2 if acc else 1
            else:
                t += D + V1; pos += 1          # drafter still fed the token to stay in sync
        sp = (n * V1) / t
        row = {"request": name, "tau": tau, "speedup": sp}; out["rows"].append(row)
        if best is None or sp > best["speedup"]: best = row
        print(f"{name:14s} tau {tau:4.2f}  speedup {sp:.3f}x")
    print(f"  best: tau {best['tau']} -> {best['speedup']:.3f}x")
(R / f"results/day3/d_gated_model{'_extra' if EXTRA else ''}.json").write_text(json.dumps(out, indent=1))
