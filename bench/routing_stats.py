"""Task A1: which experts Gemma 4 selects, per layer, prefill vs decode, across prompt domains.

Unmodified FreeToken; Gemma4Router.forward is wrapped at runtime (not in the repo) to copy its
top-k ids and weights to host. command_graph=False so decode runs through Python (graph replay
would skip the hook); this changes speed only, not the computation. Timings from this run are NOT
performance data. Greedy decoding, natural termination off (fixed 128 new tokens per prompt). Prompts use FreeToken's chat
template (thinking off). attention_backend="mlx": the default Metal attention is wrong on this machine.
Usage: uv run python bench/routing_stats.py MODEL OUT_DIR
"""
import json, sys, time
from pathlib import Path

import mlx.core as mx
import numpy as np
from ftmetal.message.tokenizer import TokenizeMsg
from ftmetal.tokenizer import TokenizeManager

from ftmetal.core import SamplingParams
from ftmetal.engine.config import EngineConfig
from ftmetal.models.gemma4 import moe as gmoe
from ftmetal.scheduler.scheduler import Scheduler

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / "FreeToken-metal"
N_LAYERS, N_EXPERTS, NEW = 30, 128, 128

MATH = """Solve each problem and show your reasoning step by step.
1. A train travels 240 km at 80 km/h, then 150 km at 50 km/h. What is its average speed for the whole trip?
2. Find all real x such that x^2 - 5x + 6 = 0, then compute the sum of their squares.
3. A rectangle has perimeter 46 and area 120. Find its side lengths.
4. Prove that the sum of the first n odd numbers is n^2.
5. What is the probability of getting at least one six in four rolls of a fair die?
6. Compute the derivative of f(x) = x^3 * ln(x) and find where it is zero for x > 0.
7. If log2(x) + log2(x - 2) = 3, find x.
8. How many ways can 5 people sit around a round table if two of them must sit together?
"""


def domain_prompts(tok):
    bos = tok.token_to_id("<bos>")
    code = "\n\n".join(p.read_text() for p in sorted((REPO / "python/ftmetal/scheduler").glob("*.py")))
    docs = "\n\n".join(p.read_text() for p in sorted(REPO.glob("docs/**/*.md")))
    readme = (REPO / "README.md").read_text() if (REPO / "README.md").exists() else docs[:20000]
    raw = {
        "code": "Explain what the following Python code does:\n\n" + code,
        "english_docs": docs,
        "math": MATH,
        "summarize": "Summarize the following document in five bullet points.\n\n" + readme,
    }
    raw["long_context"] = None
    out = {}
    for name, text in raw.items():
        if name == "long_context":  # long document, then a question about its beginning
            body = tok.decode(tok.encode(docs, add_special_tokens=False).ids[:7800])
            text = body + "\n\nQuestion: what was the title of the first section above?"
        else:
            text = tok.decode(tok.encode(text, add_special_tokens=False).ids[:2000])
        out[name] = [int(i) for i in TM.tokenize(TokenizeMsg(uid=0, text=[{"role": "user", "content": text}],
                                                 sampling_params=SamplingParams(),
                                                 chat_template_kwargs={"enable_thinking": False})).input_ids]
    return out


def main():
    model, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    global TM
    TM = TokenizeManager(model)
    tok = TM.tokenizer
    prompts = domain_prompts(tok)
    (out / "routing_prompts.json").write_text(json.dumps(prompts))

    calls = []
    orig = gmoe.Gemma4Router.forward

    def hooked(self, x):
        ids, w = orig(self, x)
        mx.eval(ids, w)
        calls.append((np.array(ids).astype(np.int16), np.array(w.astype(mx.float32))))
        return ids, w

    gmoe.Gemma4Router.forward = hooked
    config = EngineConfig(model_path=model, max_running_req=1, command_graph=False, max_seq_len_override=8400,
                          attention_backend="mlx")
    sched = Scheduler(config, eos_token_ids=set())
    meta = {"offload": sched.moe_offload_cache is not None, "prompts": {}}
    for name, ids in prompts.items():
        sched.cache_manager.flush()
        calls.clear()
        t = time.time()
        gen = sched.generate(np.asarray(ids, dtype=np.int32),
                             SamplingParams(temperature=0.0, max_tokens=NEW, ignore_eos=True))
        assert len(calls) % N_LAYERS == 0, len(calls)
        steps = [calls[i:i + N_LAYERS] for i in range(0, len(calls), N_LAYERS)]
        pre = [s for s in steps if s[0][0].shape[0] > 1]
        dec = [s for s in steps if s[0][0].shape[0] == 1]
        arrays = {}
        for phase, ss in (("prefill", pre), ("decode", dec)):
            arrays[f"{phase}_ids"] = np.stack([np.concatenate([s[L][0] for s in ss]) for L in range(N_LAYERS)]) if ss else np.zeros((N_LAYERS, 0, 8))
            arrays[f"{phase}_w"] = np.stack([np.concatenate([s[L][1] for s in ss]) for L in range(N_LAYERS)]) if ss else np.zeros((N_LAYERS, 0, 8))
            arrays[f"{phase}_chunk_sizes"] = np.array([s[0][0].shape[0] for s in ss])
        np.savez_compressed(out / f"routing_{name}.npz", **arrays)
        meta["prompts"][name] = {"prompt_tokens": len(ids), "generated": len(gen), "prefill_chunks": len(pre),
                                 "decode_steps": len(dec), "seconds": time.time() - t,
                                 "generated_text": tok.decode(gen)[:300]}
        print(name, json.dumps(meta["prompts"][name])[:300], flush=True)
    (out / "routing_meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
