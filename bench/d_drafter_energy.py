"""Day 3 (D): energy per drafted token, ANE drafter (int8, ring) vs the same drafter on the GPU (mlx_lm, bf16), from
the running powermetrics log (500 ms samples: CPU / GPU / ANE power). Windows: idle, ANE drafting nonstop, idle, GPU
drafting nonstop, idle (WIN seconds each). Energy per token = (mean power in window - mean idle power) / tokens per s.
Only the log's tail is parsed. The machine is in use during the day, so idle power is noisy; reported as measured.
Usage: uv run --with coremltools python bench/d_drafter_energy.py DRAFT_DIR POWERMETRICS_TXT OUT_JSON"""
import json, os, statistics, sys, time
from datetime import datetime
from pathlib import Path
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "optimizations"))
from ane_drafter import AneDrafter
draft_dir, pm, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
WIN = float(os.environ.get("WIN", 15))
prompt = json.loads((R / "results/d/chat_targets.json").read_text())["doc_questions"]["prompt_ids"]
dr = AneDrafter(draft_dir, weights="int8", ring=True)
gm, _ = load(draft_dir)
wins = []


def idle(tag):
    t0 = time.time(); time.sleep(WIN); wins.append({"tag": tag, "start": t0, "end": time.time(), "tokens": 0})


def ane_run():
    dr.reset(); t = dr.prefill(prompt); n = 0; t0 = time.time()
    while time.time() - t0 < WIN:
        t, _ = dr.step([t]); n += 1
        if dr.n > dr.C - 2: dr.truncate(len(prompt))
    wins.append({"tag": "ane_draft", "start": t0, "end": time.time(), "tokens": n})


def gpu_run():
    cache = make_prompt_cache(gm); lg = gm(mx.array(prompt)[None], cache=cache); t = int(mx.argmax(lg[0, -1]).item())
    n = 0; L = len(prompt); t0 = time.time()
    while time.time() - t0 < WIN:
        lg = gm(mx.array([[t]]), cache=cache); t = int(mx.argmax(lg[0, -1]).item()); n += 1
        if L + n > 1000: trim_prompt_cache(cache, n); n0 = n  # keep the context bounded like the ANE run
    wins.append({"tag": "gpu_draft", "start": t0, "end": time.time(), "tokens": n})


for f in (idle, ane_run, idle, gpu_run, idle):
    f("idle") if f is idle else f()
time.sleep(2)
size = os.path.getsize(pm); samples = []; cur = None
with open(pm, "rb") as fh:
    fh.seek(max(0, size - 40_000_000)); fh.readline()
    for raw in fh:
        line = raw.decode(errors="replace")
        if line.startswith("*** Sampled system activity"):
            ts = line.split("(")[1].split(")")[0]
            cur = {"t": datetime.strptime(" ".join(ts.split()[:5]), "%a %b %d %H:%M:%S %Y").timestamp()}; samples.append(cur)
        elif cur is not None:
            for key, name in (("CPU Power:", "cpu_mw"), ("GPU Power:", "gpu_mw"), ("ANE Power:", "ane_mw"), ("Combined Power", "all_mw")):
                if line.startswith(key):
                    cur[name] = float(line.split(":")[1].split()[0])
res = {"windows": []}
keys = ("cpu_mw", "gpu_mw", "ane_mw", "all_mw")
for w in wins:
    inside = [s for s in samples if w["start"] + 1 <= s["t"] <= w["end"] - 0.5 and all(k in s for k in keys)]
    w.update({f"mean_{k}": statistics.mean(s[k] for s in inside) if inside else None for k in keys}, n_samples=len(inside))
    res["windows"].append(w)
idle_all = statistics.mean(w["mean_all_mw"] for w in wins if w["tag"] == "idle" and w["mean_all_mw"] is not None)
for w in wins:
    if w["tokens"]:
        tps = w["tokens"] / (w["end"] - w["start"])
        w["tokens_per_s"] = tps; w["ms_per_token"] = 1e3 / tps
        w["mJ_per_token_total_above_idle"] = (w["mean_all_mw"] - idle_all) / tps
        print(w["tag"], f"{w['ms_per_token']:.2f} ms/token, power CPU {w['mean_cpu_mw']:.0f} GPU {w['mean_gpu_mw']:.0f} ANE {w['mean_ane_mw']:.0f} "
              f"all {w['mean_all_mw']:.0f} mW (idle {idle_all:.0f}) -> {w['mJ_per_token_total_above_idle']:.2f} mJ/token above idle", flush=True)
res["idle_all_mw"] = idle_all
out.write_text(json.dumps(res, indent=1)); dr.close()
