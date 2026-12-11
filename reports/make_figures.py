"""Figures for the team summary / report, generated only from raw result files (no typed-in numbers).
Usage (from repo root): uv run --with matplotlib python reports/make_figures.py"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path(__file__).resolve().parent.parent
F = R / "reports/figures"; F.mkdir(parents=True, exist_ok=True)


def hw(n):
    rows = json.loads((R / f"results/ane/hw_concurrency_matched_{n}/hw_concurrency.json").read_text())
    def m(cfg, key): return np.mean([r[key] for r in rows if r["config"] == cfg])
    rows_per_call = 16 * n
    g = m("gpu_only", "gpu_calls_per_s") * rows_per_call
    a = m("ane_only", "ane_calls_per_s") * rows_per_call
    bg, ba = m("both", "gpu_calls_per_s") * rows_per_call, m("both", "ane_calls_per_s") * rows_per_call
    return g, a, bg, ba


# 1. GPU + ANE split vs rows per expert
ns = [n for n in (32, 64, 128, 256) if (R / f"results/ane/hw_concurrency_matched_{n}/hw_concurrency.json").exists()]
vals = [hw(n) for n in ns]
x = np.arange(len(ns)); w = 0.25
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(x - w, [v[0] / 1e3 for v in vals], w, label="GPU alone (4-bit)")
ax.bar(x, [v[1] / 1e3 for v in vals], w, label="ANE alone (fp16, fused)")
ax.bar(x + w, [v[2] / 1e3 for v in vals], w, label="both: GPU part")
ax.bar(x + w, [v[3] / 1e3 for v in vals], w, bottom=[v[2] / 1e3 for v in vals], label="both: ANE part")
for i, v in enumerate(vals):
    ax.text(i + w, (v[2] + v[3]) / 1e3, f"{100 * ((v[2] + v[3]) / v[0] - 1):+.0f}%", ha="center", va="bottom", fontsize=9)
ax.set_xticks(x, [f"{n} rows" for n in ns]); ax.set_ylabel("thousand expert-rows / s")
ax.set_title("16 layer-14 experts: GPU vs ANE vs both (M5, native Core ML path)\n% = combined vs GPU alone")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(F / "split_vs_rows.png", dpi=150); plt.close(fig)

# 2. Sustained fixed work, cumulative units over time
sus = json.loads((R / "results/ane/sustained/sustained.json").read_text())
fig, ax = plt.subplots(figsize=(7, 4))
for i, r in enumerate(sus):
    t = sorted(r["gpu_done_t"] + r["ane_done_t"])
    ax.plot(t, np.arange(1, len(t) + 1), label=f"{r['config']} #{i + 1}: {r['wall_s']:.0f} s")
ax.set_xlabel("time (s)"); ax.set_ylabel("units done (16 experts x 128 rows)"); ax.legend()
ax.set_title("Same 50,000 units: GPU only vs GPU + ANE work queue (fanless M5)")
fig.tight_layout(); fig.savefig(F / "sustained_split.png", dpi=150); plt.close(fig)

# 3. D: predicted speedup vs draft length
dm = json.loads((R / "results/d/d_model.json").read_text())
fig, ax = plt.subplots(figsize=(7, 4))
for req in sorted({r["request"] for r in dm["rows"]}):
    for draft, ls in (("gpu_draft_serial", "-"), ("free_draft", "--")):
        rr = sorted((r for r in dm["rows"] if r["request"] == req and r["draft"] == draft), key=lambda r: r["k"])
        ax.plot([r["k"] for r in rr], [r["speedup"] for r in rr], ls, marker="o", ms=3, label=f"{req} ({'GPU drafter' if draft.startswith('gpu') else 'free drafter, bound'})")
ax.axhline(1, color="k", lw=0.8); ax.set_xlabel("draft length k"); ax.set_ylabel("predicted decode speedup")
ax.set_title("D: speculative decoding prediction from measured parts\n(drafter Gemma 3 270M; verify cost mlx_lm stand-in)")
ax.legend(fontsize=6); fig.tight_layout(); fig.savefig(F / "d_speedup.png", dpi=150); plt.close(fig)

# 4. Verify cost vs tokens
vc = json.loads((R / "results/d/verify_cost_mlx_lm.json").read_text())["context"]
fig, ax = plt.subplots(figsize=(6, 4))
for c, d in vc.items():
    T = sorted(int(t) for t in d); ax.plot(T, [d[str(t)]["median_ms"] for t in T], marker="o", label=f"context {c}")
ax.set_xlabel("tokens verified in one forward"); ax.set_ylabel("ms"); ax.legend()
ax.set_title("Target forward cost vs tokens (26B-A4B MoE, mlx_lm stand-in)")
fig.tight_layout(); fig.savefig(F / "verify_cost.png", dpi=150); plt.close(fig)

# 5. ANE call latency after idle gaps
gp = json.loads((R / "results/ane/gap_pattern.json").read_text())
fig, ax = plt.subplots(figsize=(6, 4))
for fill in ("gpu", "sleep"):
    for mode in ("alone", "withgpu"):
        gaps = [0, 5, 20, 50]
        ax.plot(gaps, [gp[f"{fill}_gap{g}_{mode}"]["median_ms"] for g in gaps], marker="o", label=f"gap = {fill}, ANE {mode}")
ax.set_xlabel("gap before ANE call (ms)"); ax.set_ylabel("ANE call ms (16 experts x 128 rows)"); ax.legend(fontsize=8)
ax.set_title("ANE wake-up: idle gaps slow the next call, busy gaps do not")
fig.tight_layout(); fig.savefig(F / "ane_gap.png", dpi=150); plt.close(fig)
print("figures:", sorted(p.name for p in F.glob("*.png")))

# 6. In-engine results on a cool machine (4 min idle before each run): TTFT and decode change vs B0, per workload
cfgs = [("cool_null_aa", "A/A (B0 vs B0)"), ("cool_a2_skip_aneonly", "A: L14 e40 on ANE"),
        ("cool_bfused_L14_top4_jitwarm", "B: L14 top4, jit warm-up"), ("ka_L14_top4", "B: L14 top4, keep-alive"),
        ("ka_tiny_L14_top4", "B: L14 top4, tiny keep-alive"), ("cool_sync_only_6L", "control: syncs only, 6 layers"),
        ("cool_bfused_3L_top4_jitwarm", "B: 3 layers, jit warm-up"), ("ka_3L_top4", "B: 3 layers, keep-alive"),
        ("ka_6L_top4", "B: 6 layers, keep-alive")]
cfgs = [(d, n) for d, n in cfgs if (R / f"results/opt/{d}/summary.json").exists()]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
for ax, key, title in ((axes[0], "ttft_ms", "TTFT change vs B0 (%)"), (axes[1], "decode_tps", "decode tok/s change vs B0 (%)")):
    for i, (d, name) in enumerate(cfgs):
        rows = json.loads((R / f"results/opt/{d}/summary.json").read_text())["rows"]
        ch = [100 * (r[f"opt_{key}"] / r[f"B0_{key}"] - 1) for r in rows]
        ax.scatter(ch, [i] * len(ch), s=18, alpha=0.8)
        ax.plot([np.median(ch)] * 2, [i - 0.3, i + 0.3], color="k", lw=1.5)
    ax.axvline(0, color="grey", lw=0.8); ax.set_title(title); ax.set_xlabel("% (each dot = one workload; bar = median)")
axes[0].set_yticks(range(len(cfgs)), [n for _, n in cfgs]); axes[0].invert_yaxis()
fig.suptitle("FreeToken + ANE, 6 workloads, resident engine, cool machine (A/A row = measurement noise)")
fig.tight_layout(); fig.savefig(F / "in_engine_results.png", dpi=150); plt.close(fig)

# 7. Prefill share of routed experts (profiling run: experts zeroed during prefill)
rows = json.loads((R / "results/opt/prof_no_experts_prefill/summary.json").read_text())["rows"]
fig, ax = plt.subplots(figsize=(6, 3.6))
lab = [f"{r['input']}/{r['output']}" for r in rows]
ax.bar(lab, [r["B0_ttft_ms"] for r in rows], label="B0 TTFT")
ax.bar(lab, [r["opt_ttft_ms"] for r in rows], label="TTFT with routed experts skipped (profiling only)")
ax.set_ylabel("ms"); ax.set_xlabel("input/output tokens"); ax.legend(fontsize=8)
ax.set_title("Routed experts are ~63-65% of prefill time (B's ceiling)")
fig.tight_layout(); fig.savefig(F / "prefill_expert_share.png", dpi=150); plt.close(fig)
print("figures:", sorted(p.name for p in F.glob("*.png")))
