"""Day 3 figures, generated only from raw result files in results/day3 (no typed-in numbers).
Usage (from repo root): uv run --with matplotlib python reports/make_figures_day3.py"""
import glob, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path(__file__).resolve().parent.parent
F = R / "reports/figures"; F.mkdir(parents=True, exist_ok=True)
D = R / "results/day3"
C1, C2, C3 = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3 (fixed order)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "axes.axisbelow": True, "font.size": 9, "legend.frameon": False})

# 8. B through FreeToken's own kernels (FTSplit): FreeToken vs split, one real layer
pts = [r for f in sorted(glob.glob(str(D / "ftsplit_sweep_n*_s*.json"))) for r in json.load(open(f))]
fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=False)
for ax, T in zip(axes, (256, 512)):
    rr = sorted((r for r in pts if r["tokens"] == T), key=lambda r: r["topn"])
    x = np.arange(len(rr)); w = 0.38
    ax.bar(x - w / 2, [r["ms_freetoken"] for r in rr], w - 0.04, color=C1, label="FreeToken alone (GPU)")
    ax.bar(x + w / 2, [r["ms_split_ane"] for r in rr], w - 0.04, color=C2, label="split: GPU head + ANE tail")
    for i, r in enumerate(rr):
        ax.text(i + w / 2, r["ms_split_ane"], f"{100 * (r['ms_split_ane'] / r['ms_freetoken'] - 1):+.0f}%",
                ha="center", va="bottom", fontsize=7, color=INK2)
    ax.set_xticks(x, [f"{r['topn']} exp\n{r['slots']} slots" for r in rr], fontsize=7)
    ax.set_title(f"{T} tokens per chunk", fontsize=9, color=INK); ax.set_ylabel("ms per layer forward")
axes[0].legend(fontsize=7, loc="upper left")
fig.suptitle("B on FreeToken's own MoE kernels, layer 14 (real weights): never faster", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(F / "b_ftsplit_sweep.png", dpi=150); plt.close(fig)

# 9. D: drafter cost per token (GPU vs ANE) with draft match rate
acc = json.load(open(R / "results/d/d_acceptance_chat_targets.json"))["workloads"]
gpu_ms = np.median([w["draft_gpu_ms_per_token_median"] for w in acc.values()])
bars = [("GPU drafter\n(mlx, bf16, full vocab)", gpu_ms, None)]
for tag, label in (("fp16_C1024_N8", "ANE drafter\nfp16, top-32k head"), ("int8_C1024_N8", "ANE drafter\nint8, top-32k head")):
    r = json.load(open(D / f"draft_ane_gemma3_{tag}.json"))
    w = r["workloads"]
    bars.append((label, w["short_code"]["step_ms_median"], (w["short_code"]["next_token_match_target_part"], w["short_code"]["next_token_match_ref_drafter_same_subset"])))
en = {w["tag"]: w for w in json.load(open(D / "d_drafter_energy.json"))["windows"] if w["tokens"]}
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9, 3.4), gridspec_kw={"width_ratios": [3, 2]})
x = np.arange(len(bars))
ax.bar(x, [b[1] for b in bars], 0.55, color=C1)
for i, (lab, v, m) in enumerate(bars):
    ax.text(i, v, f"{v:.2f} ms", ha="center", va="bottom", fontsize=8, color=INK)
    if m:
        ax.text(i, v / 2, f"match {m[0]:.2f}\n(bf16: {m[1]:.2f})", ha="center", va="center", fontsize=7, color="white")
ax.set_xticks(x, [b[0] for b in bars], fontsize=7); ax.set_ylabel("ms per drafted token")
ax.set_title("Time per drafted token", fontsize=9, color=INK)
ev = [("GPU drafter", en["gpu_draft"]["mJ_per_token_total_above_idle"]), ("ANE drafter\nint8 + ring KV", en["ane_draft"]["mJ_per_token_total_above_idle"])]
ax2.bar(range(2), [v for _, v in ev], 0.55, color=C1)
for i, (_, v) in enumerate(ev):
    ax2.text(i, v, f"{v:.1f} mJ", ha="center", va="bottom", fontsize=8, color=INK)
ax2.set_xticks(range(2), [l for l, _ in ev], fontsize=7); ax2.set_ylabel("mJ per token, above idle")
ax2.set_title("Energy per drafted token\n(CPU+GPU+ANE, powermetrics)", fontsize=9, color=INK)
fig.suptitle("D: Gemma 3 270M drafter step (attention + KV cache + head), GPU vs ANE", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(F / "d_drafter_cost.png", dpi=150); plt.close(fig)

# 10. Post-idle slowdown is the CPU side: drafter call after a gap
def rows(f, mode):
    return sorted(((r["gap_ms"], r["median_ms"]) for r in json.load(open(D / f)) if r["mode"] == mode))
series = [("sleep gap (CPU and ANE idle)", rows("d_drafter_idle_busy.json", "none"), C1),
          ("busy-wait gap (CPU kept busy)", rows("d_drafter_idle_busy.json", "busy"), C2),
          ("sleep gap + another process spinning one core", rows("d_drafter_idle_qos_spin.json", "spinproc"), C3)]
fig, ax = plt.subplots(figsize=(6.4, 3.4))
for lab, pts_, c in series:
    ax.plot([p[0] for p in pts_], [p[1] for p in pts_], color=c, lw=2, marker="o", ms=4, label=lab)
ax.set_xlabel("idle gap before the call (ms)"); ax.set_ylabel("drafter call (ms)"); ax.set_ylim(0, None)
ax.legend(fontsize=7, loc="center right")
ax.set_title("The 'ANE idle' slowdown goes away when a CPU core stays busy", fontsize=9, color=INK)
fig.tight_layout(); fig.savefig(F / "idle_cpu_side.png", dpi=150); plt.close(fig)
print("wrote", [p.name for p in sorted(F.glob("*.png"))])

# 11. Night 3, D end to end on the real 26B model (from results/day3/n3_d_*.json)
ld = lambda n: json.load(open(D / f"{n}.json"))["workloads"]
ane, gpu = ld("n3_d_e2e_ane"), ld("n3_d_e2e_gpu")
ftc, ftb = ld("n3_d_ft_tau0"), ld("n3_d_ft_bench_tau0")
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [4, 6]})
ax = axes[0]; names = list(ane); x = np.arange(len(names)); w = 0.38
for off, src, col, lab in ((-w / 2, gpu, C1, "GPU drafter"), (w / 2, ane, C2, "ANE drafter")):
    v = [src[n]["spec"]["1"]["speedup"] for n in names]
    ax.bar(x + off, v, w - 0.04, color=col, label=lab)
    for i, y in enumerate(v):
        ax.text(i + off, y + 0.01, f"{y:.2f}", ha="center", va="bottom", fontsize=7, color=INK2)
ax.axhline(1, color=INK, lw=1); ax.set_ylim(0.8, 1.25)
ax.set_xticks(x, [n.replace("_", "\n") for n in names], fontsize=7)
ax.set_ylabel("decode speedup vs no speculation"); ax.legend(fontsize=7, loc="upper right")
ax.set_title("Same loop (mlx_lm target), k=1", fontsize=9, color=INK)
ax = axes[1]; names = list(ftc) + list(ftb); v = [ftc[n]["spec_vs_freetoken"] for n in ftc] + [ftb[n]["spec_vs_freetoken"] for n in ftb]
cols = [C1] * len(ftc) + [C3] * len(ftb); x = np.arange(len(names))
ax.bar(x, v, 0.7, color=cols)
for i, y in enumerate(v):
    ax.text(i, y + 0.01, f"{y:.2f}", ha="center", va="bottom", fontsize=7, color=INK2)
ax.axhline(1, color=INK, lw=1); ax.set_ylim(0.8, 1.25)
ax.set_xticks(x, [n.replace("_", "\n") for n in names], fontsize=6.5)
ax.set_ylabel("decode speedup vs unmodified FreeToken")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=C1, label="chat prompts"), Patch(color=C3, label="team workloads (raw text, repetitive output)")],
          fontsize=7, loc="upper left")
ax.set_title("ANE drafter inside FreeToken, k=1", fontsize=9, color=INK)
fig.suptitle("Night 3: speculative decoding with the ANE drafter, real Gemma 4 26B-A4B", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(F / "d_night3_e2e.png", dpi=150); plt.close(fig)

# 12. Day 4 (team request): ANEForge vs Core ML beside the GPU, and the GPU<->ANE event ping-pong
D4 = R / "results/day4"
if (D4 / "pingpong.jsonl").exists():
    lay = json.load(open(D4 / "ftsplit_layer_event.json")) if (D4 / "ftsplit_layer_event.json").exists() else None
    fig, axes = plt.subplots(1, 3 if lay else 2, figsize=(15 if lay else 10.5, 3.6))
    ax = axes[0]; rows = [64, 128, 256]; x = np.arange(len(rows)); w = 0.38
    for off, be, col, lab in ((-w / 2, "coreml", C1, "GPU + ANE via Core ML"), (w / 2, "aneforge", C2, "GPU + ANE via ANEForge")):
        reps = []
        for f in ("aneforge_bench.json", "aneforge_conc_rep2.json"):
            c = json.load(open(D4 / f))["conc"]
            g = lambda r, cfg: next(v for v in c if v["ane_backend"] == be and v["rows"] == r and v["config"] == cfg)
            reps.append([100 * (g(r, "both")["total_rows_per_s"] / g(r, "gpu_only")["total_rows_per_s"] - 1) for r in rows])
        m = np.mean(reps, axis=0)
        ax.bar(x + off, m, w - 0.04, color=col, label=lab)
        for rep in reps:
            ax.plot(x + off, rep, "o", ms=3, color=INK, alpha=0.6)
        for i, y in enumerate(m):
            ax.text(i + off, y + 2, f"+{y:.0f}%", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.set_xticks(x, [f"{r} rows/expert" for r in rows], fontsize=8); ax.set_ylim(0, 95)
    ax.set_ylabel("expert work per second vs GPU alone (%)"); ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Same 16 experts on GPU and ANE at once (2 runs, dots)", fontsize=9, color=INK)
    ax = axes[1]
    pp = [json.loads(l) for l in open(D4 / "pingpong.jsonl")]
    Rs = sorted({p["R"] for p in pp}); x = np.arange(len(Rs))
    for off, mode, col, lab in ((-w / 2, "cpu", C1, "CPU in the loop (wait, call, wait)"), (w / 2, "event", C2, "GPU/ANE events, no CPU")):
        v = [np.median([p["round_ms"] for p in pp if p["R"] == r and p["mode"] == mode]) for r in Rs]
        ax.bar(x + off, v, w - 0.04, color=col, label=lab)
        for i, y in enumerate(v):
            ax.text(i + off, y + 0.05, f"{y:.2f}", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.set_xticks(x, [f"{r} row{'s' if r > 1 else ''}/expert" for r in Rs], fontsize=8); ax.set_ylabel("ms per GPU -> ANE -> GPU round")
    ax.legend(fontsize=7, loc="upper left"); ax.set_ylim(0, 8)
    ax.set_title("Handoff of 16 experts' rows (3 runs x 200 rounds, median)", fontsize=9, color=INK)
    if lay:
        ax = axes[2]; Ts = [r["tokens"] for r in lay]; x = np.arange(len(Ts)); w3 = 0.27
        series = (("FreeToken alone", C1, lambda r: min(r["ms_freetoken"], r["ms_freetoken_again"])),
                  ("split, CPU handoff (ANEForge)", C2, lambda r: min(r["ms_split_ane"], r["ms_split_ane_again"])),
                  ("split, event sync (MLX ext.)", C3, lambda r: r["ms_split_event"]))
        for k, (lab, col, f) in enumerate(series):
            v = [f(r) for r in lay]
            ax.bar(x + (k - 1) * w3, v, w3 - 0.03, color=col, label=lab)
            for i, y in enumerate(v):
                ax.text(i + (k - 1) * w3, y + 0.1, f"{y:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK2)
        ax.set_xticks(x, [f"{t} tokens" for t in Ts], fontsize=8); ax.set_ylabel("ms per MoE layer forward")
        ax.legend(fontsize=7, loc="upper left"); ax.set_ylim(0, 13)
        ax.set_title("Inside FreeToken: layer 14, 6 experts on the ANE", fontsize=9, color=INK)
    fig.suptitle("Day 4: ANEForge (direct ANE interface) and Metal shared-event sync, layer 14 experts", fontsize=10, color=INK)
    fig.tight_layout(); fig.savefig(F / "d4_aneforge_pingpong.png", dpi=150); plt.close(fig)
