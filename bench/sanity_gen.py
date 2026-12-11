"""Sanity check: is FreeToken's Gemma 4 output coherent? Uses FreeToken's own tokenizer + chat template.

Also compares raw-text token IDs from `tokenizers` (what sweep.py used) with FreeToken's TokenizeManager.
Usage: uv run python bench/sanity_gen.py MODEL [auto|fused] [command_graph 0|1]
"""
import sys

import numpy as np
from tokenizers import Tokenizer

from ftmetal.core import SamplingParams
from ftmetal.engine.config import EngineConfig
from ftmetal.message.tokenizer import TokenizeMsg
from ftmetal.scheduler.scheduler import Scheduler
from ftmetal.tokenizer import TokenizeManager, load_eos_token_ids

model = sys.argv[1]
strategy = sys.argv[2] if len(sys.argv) > 2 else "auto"
graph = (sys.argv[3] != "0") if len(sys.argv) > 3 else True
tm = TokenizeManager(model)
text = "The quick brown fox jumps over the lazy dog. Water boils at 100 degrees Celsius."
raw_tok = Tokenizer.from_file(f"{model}/tokenizer.json").encode(text, add_special_tokens=False).ids
ft_tok = tm.tokenizer.encode(text, add_special_tokens=False).ids
print("tokenizers ids :", raw_tok[:20]); print("FreeToken ids  :", list(ft_tok)[:20]); print("same:", list(ft_tok) == raw_tok)

msgs = [[{"role": "user", "content": q}] for q in
        ("What is the capital of France? Answer in one sentence.", "Write a Python function that returns the sum of a list.")]
small = len(sys.argv) > 4 and sys.argv[4] == "small"  # correctness-only: shrink memory so fused fits
extra = dict(max_extend_tokens_override=256, swa_windows=3) if small else {}
attn = sys.argv[5] if len(sys.argv) > 5 else "metal"
cfg = EngineConfig(model_path=model, max_running_req=1, moe_strategy=strategy, command_graph=graph, attention_backend=attn,
                   max_seq_len_override=1024, **extra)
sched = Scheduler(cfg, load_eos_token_ids(model, tm.tokenizer))
print("offload:", sched.moe_offload_cache is not None, "command_graph:", graph)
for m in msgs:
    p = tm.tokenize(TokenizeMsg(uid=0, text=m, sampling_params=SamplingParams(), chat_template_kwargs={"enable_thinking": False}))
    out = sched.generate(np.asarray(p.input_ids, dtype=np.int32), SamplingParams(temperature=0.0, max_tokens=80))
    print("PROMPT:", m[0]["content"]); print("OUTPUT:", repr(tm.tokenizer.decode(out)))
# raw text without chat template, as sweep.py fed it
bos = tm.tokenizer.token_to_id("<bos>")
out = sched.generate(np.asarray([bos] + raw_tok, dtype=np.int32), SamplingParams(temperature=0.0, max_tokens=40, ignore_eos=True))
print("RAW CONTINUATION:", repr(tm.tokenizer.decode(out)))
