"""Optimization D feasibility, part 2: what does verifying T = k+1 tokens cost the 26B-A4B target on the GPU?
FreeToken cannot run a multi-token verify step (no per-position logits / KV rollback: section D blocker), so this uses
mlx_lm's Gemma 4 implementation on the same 4-bit checkpoint as a stand-in (labelled as such everywhere).
After a real prompt (512 tokens) is prefilled, times one forward of T tokens (T=1..9), then trims the cache back.
MoE matters here: T tokens route to up to 8T distinct experts, so verify cost grows with T far more than for dense.
Usage: uv run python bench/d_verify_cost.py MODEL OUT_JSON
"""
import json, statistics, sys, time
from pathlib import Path
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache, can_trim_prompt_cache

R = Path(__file__).resolve().parent.parent
model, _ = load(sys.argv[1])
prompts = {int(k): v[0] for k, v in json.loads((R / "results/prompts_sweep2.json").read_text()).items()}
res = {"stand_in": "mlx_lm gemma4 (not FreeToken)", "context": {}}
for n_in in (128, 512):
    cache = make_prompt_cache(model)
    lg = model(mx.array(prompts[n_in])[None], cache=cache); mx.eval(lg)
    assert can_trim_prompt_cache(cache), "cache not trimmable"
    nxt = prompts[1024][:16]  # realistic text tokens to verify
    out = {}
    for rep in range(3):
        for T in range(1, 10):
            ts = []
            for _ in range(5):
                s = time.perf_counter(); y = model(mx.array(nxt[:T])[None], cache=cache); mx.eval(y)
                ts.append(1e3 * (time.perf_counter() - s)); trim_prompt_cache(cache, T)
            out.setdefault(T, []).extend(ts)
    res["context"][n_in] = {T: {"median_ms": statistics.median(v), "min_ms": min(v)} for T, v in out.items()}
    print(n_in, {T: round(statistics.median(v), 2) for T, v in out.items()}, flush=True)
Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
