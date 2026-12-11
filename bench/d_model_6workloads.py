"""Day 3 (D): predicted k=1 decode speedup on the team's 6 benchmark workloads (input 128/512 x output 128/256/512).
Acceptance: Gemma 3 270M greedy drafts vs the 26B's B0 outputs on the raw benchmark prompts
(results/d/d_acceptance_rawprompts_runs.json, out=512 runs; out=128/256 use the first positions). CAVEAT: on these raw
prompts the IT model's output is repetitive (results/ref), so acceptance is far higher than on chat prompts; treat
these as optimistic. Verify costs: mlx_lm stand-in at context 128 / 512. Drafter: ANE ring int8 (D_ANE, one call per
step) vs GPU (measured). ms/token = (verify(2) + draft) / tokens_per_verify.
Usage: python3 bench/d_model_6workloads.py"""
import json, os
from pathlib import Path
R = Path(__file__).resolve().parent.parent
acc = json.loads((R / "results/d/d_acceptance_rawprompts_runs.json").read_text())["workloads"]
ver = json.loads((R / "results/d/verify_cost_mlx_lm.json").read_text())["context"]
D_ANE = float(os.environ.get("D_ANE", 2.66))
out = []
for n_in in ("128", "512"):
    L = acc[n_in]["L"]; d_gpu = acc[n_in]["draft_gpu_ms_per_token_median"]; v1, v2 = ver[n_in]["1"]["median_ms"], ver[n_in]["2"]["median_ms"]
    for n_out in (128, 256, 512):
        Lw = L[:n_out]; pos = steps = 0
        while pos < len(Lw):
            a = min(Lw[pos], 1, len(Lw) - pos - 1); pos += a + 1; steps += 1
        tpv = len(Lw) / steps
        row = {"input": int(n_in), "output": n_out, "match_rate": sum(x > 0 for x in Lw) / len(Lw), "tokens_per_verify": tpv,
               "speedup_gpu_drafter": v1 / ((v2 + d_gpu) / tpv), "speedup_ane_drafter": v1 / ((v2 + D_ANE) / tpv),
               "speedup_free_drafter": v1 / (v2 / tpv)}
        out.append(row)
        print(f"in {n_in:>3} out {n_out:>3}: match {row['match_rate']:.2f}, tpv {tpv:.2f}, GPU drafter {row['speedup_gpu_drafter']:.2f}x, "
              f"ANE drafter {row['speedup_ane_drafter']:.2f}x, free {row['speedup_free_drafter']:.2f}x")
(R / "results/day3/d_model_6workloads.json").write_text(json.dumps(out, indent=1))
