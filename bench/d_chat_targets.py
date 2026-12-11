"""Realistic targets for the D acceptance study. The benchmark prompts are raw document text; the instruction-tuned
model degenerates on them (repetitive output, also in mlx_lm: results/ref/mlx_lm_greedy.json), which inflates draft
acceptance. Here: 4 chat-formatted requests (2 short, 2 with a ~450-token document excerpt), greedy 256 new tokens from
the 26B-A4B target via mlx_lm (stand-in for FreeToken; same checkpoint, same greedy rule).
Usage: uv run python bench/d_chat_targets.py MODEL OUT_JSON"""
import json, sys
from pathlib import Path
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
R = Path(__file__).resolve().parent.parent
model, tok = load(sys.argv[1])
doc = tok.decode(json.loads((R / "results/prompts_sweep2.json").read_text())["1024"][0][1:])
words = doc.split()
reqs = {
    "short_explain": "Explain how speculative decoding speeds up LLM inference, step by step.",
    "short_code": "Write a Python function that merges overlapping intervals, with a short explanation.",
    "doc_summarize": "Summarize the following documentation in plain language:\n\n" + " ".join(words[:330]),
    "doc_questions": "Read this documentation and list five questions a new user might ask, with answers:\n\n" + " ".join(words[100:430]),
}
res = {}
for name, text in reqs.items():
    ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True)
    cache = make_prompt_cache(model); lg = model(mx.array(ids)[None], cache=cache)
    out = []
    for _ in range(256):
        t = int(mx.argmax(lg[0, -1]).item()); out.append(t); lg = model(mx.array([[t]]), cache=cache)
    res[name] = {"prompt_ids": list(map(int, ids)), "token_ids": out, "text": tok.decode(out)}
    print(name, len(ids), repr(res[name]["text"][:160]), flush=True)
Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
