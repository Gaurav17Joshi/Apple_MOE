"""Energy per unit of expert work, GPU vs ANE, from results/ane/hw_concurrency/hw_concurrency.json windows joined to
powermetrics samples (500 ms; GPU Power, ANE Power, CPU Power, package if present). Samples fully inside a window.
Work units: GPU call = 128 experts x 16 rows (2048 expert-rows, 4-bit); ANE call = 16 experts x 64 rows (1024 rows, fp16).
Usage: python3 ane/energy_join.py POWERMETRICS_TXT HW_JSON OUT_JSON"""
import json, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from placement_evidence import parse  # noqa
samples = parse(sys.argv[1])
wins = json.loads(Path(sys.argv[2]).read_text())
out = []
for w in wins:
    inside = [s for s in samples if w["start_epoch"] + 0.5 <= s["t"] <= w["end_epoch"]]
    if not inside:
        continue
    m = {k: statistics.mean(s[k] for s in inside if k in s) for k in inside[0] if k != "t"}
    r = {"config": w["config"], "rep": w["rep"], "n_samples": len(inside), **{f"mean_{k}": v for k, v in m.items()}}
    g = w["gpu_calls_per_s"] * w.get("gpu_experts", 128) * w.get("gpu_rows_each", 16)
    a = w["ane_calls_per_s"] * 16 * w.get("ane_rows_each", 64)
    r["gpu_expert_rows_per_s"], r["ane_expert_rows_per_s"] = g, a
    gp, ap = m.get("gpu_mw", 0) / 1e3, m.get("ane_mw", 0) / 1e3
    if g: r["gpu_mJ_per_1k_expert_rows"] = 1e6 * gp / g
    if a: r["ane_mJ_per_1k_expert_rows"] = 1e6 * ap / a
    out.append(r); print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}))
Path(sys.argv[3]).write_text(json.dumps(out, indent=1))
