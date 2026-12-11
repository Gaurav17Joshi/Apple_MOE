"""Day 3 item 6 (CPU only): what-if model for layer-level B, fitted to today's measured FTSplit sweep.
split_ms = max(gpu_head * g, ane_tail * a / speedup) + over, where g / a are the contention factors measured with
OVERLAP=0 vs 1 and over = split - max(gpu, ane) from the sweep. Prints the ANE speedup needed to beat FreeToken."""
import glob, json, statistics as S
pts = [r for f in sorted(glob.glob("results/day3/ftsplit_sweep_n*_s*.json")) for r in json.load(open(f))]
over = [r["ms_split_ane"] - max(r["split_ane_gpu_eval_s_ms"], r["split_ane_ane_s_ms"]) for r in pts]
o = S.median(over); print(f"overhead beyond max(gpu, ane): median {o:.2f} ms (range {min(over):.2f} to {max(over):.2f})")
out = []
for r in pts:
    ft, g, a = r["ms_freetoken"], r["split_ane_gpu_eval_s_ms"], r["split_ane_ane_s_ms"]
    need = {}
    for target in (1.0, 0.9):  # parity, 10% faster
        budget = target * ft - o
        need[target] = None if g >= budget else round(a / budget, 2)
    row = dict(topn=r["topn"], slots=r["slots"], T=r["tokens"], ft=round(ft, 2), gpu=round(g, 2), ane=round(a, 2),
               need_parity=need[1.0], need_10pct=need[0.9])
    out.append(row); print(row)
json.dump({"overhead_ms": o, "points": out}, open("results/day3/ftsplit_whatif.json", "w"), indent=1)
