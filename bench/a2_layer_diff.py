"""Diagnostic: per-forward difference between A2's routed output and FreeToken's own, for modes skipgpu / skip / zero.
Usage: uv run --with coremltools python bench/a2_layer_diff.py MODEL"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench")); sys.path.insert(0, str(ROOT / "optimizations"))
from sweep2 import run_one
from opt_bench import engine_config
import a2_ane_expert as a2
from ftmetal.scheduler.scheduler import Scheduler

model = sys.argv[1]
prompts = {int(k): v[0] for k, v in json.loads((ROOT / "results/prompts_sweep2.json").read_text()).items()}
sched = Scheduler(engine_config(model, "resident"), eos_token_ids=set())
st, info, h = a2.enable(sched, model, 14, 40)
out = {}
for mode in ("skipgpu", "skip", "zero"):
    h[2].mode = mode; h[2].debug = []
    a2.set_enabled(h, True)
    run_one(sched, [prompts[512]], 8, 0)
    a2.set_enabled(h, False)
    d = h[2].debug
    out[mode] = d
    for x in d[:6]:
        print(mode, "tokens", x["tokens"], "rows_on_ane", x["rows_on_ane"], "max_abs %.3g rel_rms %.3g unequal %d/%d"
              % (x["max_abs"], x["rel_rms"], x["unequal_elements"], x["elements"]))
(ROOT / "results/opt/a2_layer_diff.json").write_text(json.dumps(out, indent=1))
