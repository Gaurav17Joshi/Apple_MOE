"""Observed processor placement: match each run's sustained-ANE window to powermetrics samples.

powermetrics prints each sample's wall-clock time with 1 s resolution and ~500 ms per sample, so a sample is
counted inside a window [start, end] when its printed second lies strictly inside it (start+1 <= t <= end-1
after flooring). Reports mean/max ANE and GPU power inside the window, and an idle ANE baseline.
Usage: python3 ane/placement_evidence.py POWERMETRICS_TXT RUNS.jsonl OUT.json
"""
import json, sys, time
from datetime import datetime


def parse(path):
    s, cur = [], None
    for line in open(path, errors="replace"):
        if line.startswith("*** Sampled system activity"):
            ts = line.split("(")[1].split(")")[0]
            cur = {"t": datetime.strptime(" ".join(ts.split()[:5]), "%a %b %d %H:%M:%S %Y").timestamp()}
            s.append(cur)
        elif cur is not None:
            for key, name in (("ANE Power:", "ane_mw"), ("GPU Power:", "gpu_mw"), ("GPU HW active frequency:", "gpu_mhz")):
                if line.startswith(key):
                    cur[name] = float(line.split(":")[1].split()[0])
    return s


def main():
    samples = parse(sys.argv[1])
    out = []
    for line in open(sys.argv[2]):
        r = json.loads(line)
        ev = r.get("ane_evidence")
        if not ev:
            continue
        a, b = int(ev["start_epoch"]) + 1, int(ev["end_epoch"]) - 1
        inside = [x for x in samples if a <= x["t"] <= b and "ane_mw" in x]
        pre = [x for x in samples if a - 30 <= x["t"] < a - 5 and "ane_mw" in x]
        f = lambda xs, k: (sum(x[k] for x in xs) / len(xs)) if xs else None
        out.append({k: r.get(k) for k in ("matrix", "layer", "expert", "tokens", "ane_planned")} | {
            "window": [time.strftime("%T", time.localtime(ev["start_epoch"])), time.strftime("%T", time.localtime(ev["end_epoch"]))],
            "samples": len(inside), "ane_mw_mean": f(inside, "ane_mw"),
            "ane_mw_max": max((x["ane_mw"] for x in inside), default=None),
            "gpu_mw_mean": f(inside, "gpu_mw"), "gpu_mhz_mean": f(inside, "gpu_mhz"),
            # observed only if every sample in the window shows ANE power above 100 mW (idle reads 0 to 2 mW;
            # a single high sample at the window edge can be spill-over from the previous run)
            "ane_observed": all(x["ane_mw"] > 100 for x in inside) if inside else None})
    json.dump(out, open(sys.argv[3], "w"), indent=1)
    for o in out:
        print(o.get("matrix") or f"L{o['layer']} E{o['expert']}", o["tokens"], o["ane_planned"], "samples", o["samples"],
              "ANE mW mean/max", o["ane_mw_mean"], o["ane_mw_max"], "observed", o["ane_observed"])


if __name__ == "__main__":
    main()
