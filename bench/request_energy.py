"""Per-request GPU+ANE rail energy, B0 vs optimization, from opt_bench runs.jsonl windows joined to powermetrics
(500 ms samples, rails only, DRAM/CPU excluded). Energy = sum over samples inside [start, end] of (GPU+ANE W) x 0.5 s,
plus mean power. Paired per workload (same process, adjacent runs). Usage: python3 bench/request_energy.py PM_TXT DIR..."""
import json, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ane"))
from placement_evidence import parse  # noqa
smp = parse(sys.argv[1]); smp.sort(key=lambda s: s["t"])
ts = [s["t"] for s in smp]
import bisect
out = {}
for d in sys.argv[2:]:
    rows = [json.loads(l) for l in open(Path(d) / "runs.jsonl")]
    res = []
    for r in rows:
        i, j = bisect.bisect_left(ts, r["start_epoch"]), bisect.bisect_right(ts, r["end_epoch"])
        ins = smp[i:j]
        if len(ins) < 2:
            continue
        g = statistics.mean(s.get("gpu_mw", 0) for s in ins) / 1e3; a = statistics.mean(s.get("ane_mw", 0) for s in ins) / 1e3
        dur = r["end_epoch"] - r["start_epoch"]
        res.append({"config": r["config"], "input": r["input"], "output": r["output"], "dur_s": dur, "gpu_W": g, "ane_W": a,
                    "J": (g + a) * dur, "mJ_per_token": 1e3 * (g + a) * dur / r["output"], "samples": len(ins)})
    out[d] = res
    print(Path(d).name)
    for n_in, n_out in sorted({(x["input"], x["output"]) for x in res}):
        b = [x for x in res if x["input"] == n_in and x["output"] == n_out and x["config"] == "B0"]
        o = [x for x in res if x["input"] == n_in and x["output"] == n_out and x["config"] != "B0"]
        if b and o:
            b, o = b[0], o[0]
            print(f"  {n_in}/{n_out}: B0 {b['J']:.1f} J ({b['gpu_W']:.1f} W GPU) -> opt {o['J']:.1f} J ({o['gpu_W']:.1f} W GPU, {o['ane_W']:.2f} W ANE)  {100*(o['J']/b['J']-1):+.1f}%")
Path("results/opt/request_energy.json").write_text(json.dumps(out, indent=1))
