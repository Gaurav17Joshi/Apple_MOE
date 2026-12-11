"""Day 3: ring KV cache for the drafter's sliding layers vs the flat cache: same drafts? faster?
Teacher-forced over chat targets with N=16 prefill + 1-token steps, plus rollbacks (truncate by 1 to 3 every 7 steps
and re-feed the same tokens), comparing the argmax drafts of AneDrafter(ring=False) and AneDrafter(ring=True).
Usage: uv run --with coremltools python bench/d_drafter_ring_check.py DRAFT_DIR OUT_JSON"""
import json, statistics, sys, time
from pathlib import Path
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "optimizations"))
from ane_drafter import AneDrafter
targets = json.loads((R / "results/d/chat_targets.json").read_text())
res = {}
drafts = {}
for ring in (False, True):
    dr = AneDrafter(sys.argv[1], weights="int8", ring=ring, tmp=R / f".cache/ane_drafter_{int(ring)}")
    out = {}
    for name in ("short_code", "doc_questions"):
        p, tgt = targets[name]["prompt_ids"], targets[name]["token_ids"]
        dr.reset(); dr.prefill(p); ds, ts = [], []
        for i, t in enumerate(tgt):
            s = time.perf_counter(); ds.append(dr.next(t)); ts.append(1e3 * (time.perf_counter() - s))
            if i % 7 == 6:  # rollback 1..3 tokens and re-feed them
                back = 1 + i % 3; dr.truncate(dr.n - back)
                for t2 in tgt[i + 1 - back:i + 1]:
                    ds.append(dr.next(t2))
        out[name] = {"drafts": ds, "step_ms_median": statistics.median(ts)}
    drafts[ring] = out; dr.close(); del dr
for name in ("short_code", "doc_questions"):
    a, b = drafts[False][name]["drafts"], drafts[True][name]["drafts"]
    res[name] = {"same_draft_rate": sum(x == y for x, y in zip(a, b)) / len(a), "n": len(a),
                 "flat_ms": drafts[False][name]["step_ms_median"], "ring_ms": drafts[True][name]["step_ms_median"]}
    print(name, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in res[name].items()}), flush=True)
Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
