"""Summarize night 3 results into markdown tables (prints; also writes results/day3/night3_summary.md).
opt_bench runs (results/opt/n3_*): paired TTFT / decode change per workload, opt vs B0 in the same process.
D runs (results/day3/n3_d_ft_*.json, n3_d_e2e_*.json): decode speed and token equality.
Usage: python3 bench/summarize_night3.py [PREFIX]   (PREFIX default n3_; any opt_bench result dir prefix works)"""
import glob, json, sys
from pathlib import Path
R = Path(__file__).resolve().parent.parent
pre = sys.argv[1] if len(sys.argv) > 1 else "n3_"
L = []
L.append(f"## opt_bench runs ({pre}*): opt vs B0, paired, same process\n")
L.append("| run | TTFT change per workload (128/128 .. 512/512) | decode change | tokens equal |")
L.append("|---|---|---|---|")
for d in sorted(p for p in glob.glob(str(R / f"results/opt/{pre}*")) if Path(p).is_dir()):
    f = Path(d) / "summary.json"
    if not f.exists():
        L.append(f"| {Path(d).name} | (no summary: failed or running) | | |"); continue
    rows = json.loads(f.read_text())["rows"]
    tt = " ".join(f"{100 * (r['opt_ttft_ms'] / r['B0_ttft_ms'] - 1):+.0f}%" for r in rows)
    dc = " ".join(f"{100 * (r['opt_decode_tps'] / r['B0_decode_tps'] - 1):+.0f}%" for r in rows)
    eq = sum(r["tokens_equal"] for r in rows)
    L.append(f"| {Path(d).name} | {tt} | {dc} | {eq}/{len(rows)} |")
L.append("\n## D inside FreeToken (d_ft): decode tok/s\n")
L.append("| run | workload | FreeToken | plain-eager (equal, diff@) | spec (equal, diff@, accepted/verifies) | spec vs FreeToken | spec vs plain-eager |")
L.append("|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(str(R / "results/day3/n3_d_ft_*.json"))):
    d = json.loads(Path(f).read_text())
    for n, w in d["workloads"].items():
        pe, sp = w["plain_eager"], w["spec"]
        L.append(f"| {Path(f).stem} | {n} | {w['freetoken_decode_tps']:.1f} | {pe['decode_tps']:.1f} ({pe['equal_to_freetoken']}, {pe['first_diff']}) | "
                 f"{sp['decode_tps']:.1f} ({sp['equal_to_freetoken']}, {sp['first_diff']}, {sp['accepted']}/{sp['verify_steps']}) | "
                 f"{w['spec_vs_freetoken']:.2f}x | {w['spec_vs_plain_eager']:.2f}x |")
L.append("\n## D with an mlx_lm target (d_e2e): decode tok/s\n")
L.append("| run | prompt | base | k | spec | speedup | tokens/verify | equal (diff@) | draft ms/call |")
L.append("|---|---|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(str(R / "results/day3/n3_d_e2e_*.json"))):
    d = json.loads(Path(f).read_text())
    for n, w in d["workloads"].items():
        for k, s in w["spec"].items():
            L.append(f"| {Path(f).stem} | {n} | {w['base_tok_s']:.1f} | {k} | {s['tok_s']:.1f} | {s['speedup']:.2f}x | "
                     f"{s['tokens_per_verify']:.2f} | {s['equal_to_base']} ({s['first_diff']}) | "
                     f"{1e3 * s['draft_s'] / max(1, s['draft_calls']):.2f} |")
txt = "\n".join(L)
print(txt)
(R / "results/day3/night3_summary.md").write_text(txt + "\n")
