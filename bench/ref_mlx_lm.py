"""Reference greedy continuation from mlx_lm's Gemma 4 implementation (not FreeToken) for the benchmark prompts,
to check FreeToken's outputs. Usage: uv run python bench/ref_mlx_lm.py MODEL OUT_JSON [N_NEW]"""
import json, sys
from pathlib import Path
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
R = Path(__file__).resolve().parent.parent
model, tok = load(sys.argv[1]); n_new = int(sys.argv[3]) if len(sys.argv) > 3 else 64
prompts = {int(k): v[0] for k, v in json.loads((R / "results/prompts_sweep2.json").read_text()).items()}
res = {}
for n_in in (128, 512, 1024):
    cache = make_prompt_cache(model); lg = model(mx.array(prompts[n_in])[None], cache=cache)
    ids = []
    for _ in range(n_new):
        t = int(mx.argmax(lg[0, -1]).item()); ids.append(t); lg = model(mx.array([[t]]), cache=cache)
    res[n_in] = {"token_ids": ids, "text": tok.decode(ids)}
    print(n_in, repr(res[n_in]["text"][:200]), flush=True)
Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
