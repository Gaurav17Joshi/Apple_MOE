"""Day 3 (D): acceptance of the Gemma 3 270M drafter when its LM head is TRUNCATED to the top-V most frequent tokens
(so the head fits the ANE: results/day3/draft_head_trunc.json). Frequency comes from a local corpus that does not
contain the targets (Python 3.13 stdlib sources + the project's .md files). Variants: full vocab; top-V; top-V plus
the request's own prompt tokens (a per-request extra; cheap on the CPU). Same greedy acceptance method as
bench/d_acceptance.py, chat targets (results/d/chat_targets.json).
Usage: uv run python bench/d_trunc_acceptance.py DRAFT_MODEL OUT_JSON"""
import collections, glob, json, os, sys, time
from pathlib import Path
import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
KMAX = 8
R = Path(__file__).resolve().parent.parent
model, tok = load(sys.argv[1]); out = Path(sys.argv[2])
files = glob.glob(str(R / ".cache/python/cpython-3.13*/lib/python3.13/**/*.py"), recursive=True)[:3000]
files += [f for f in glob.glob(str(R / "**/*.md"), recursive=True) if "/.cache/" not in f]
cnt = collections.Counter(); ntok = 0
for f in files:
    try:
        ids = tok.encode(open(f, errors="ignore").read()[:200000]); cnt.update(ids); ntok += len(ids)
    except Exception:
        pass
Vfull = model.args.vocab_size if hasattr(model, "args") else 262144
ranked = [t for t, _ in cnt.most_common()]
print("corpus files", len(files), "tokens", ntok, "distinct", len(ranked), flush=True)
targets = json.loads((R / "results/d/chat_targets.json").read_text())
special = list(range(0, 256))  # low ids: control / special tokens, always kept


def mask_for(V, prompt):
    if V is None:
        return None
    keep = set(ranked[:V]) | set(special) | ({*prompt} if prompt is not None else set())
    m = np.full(Vfull, -1e9, np.float32); m[list(keep)] = 0.0
    return mx.array(m), len(keep)


def greedy(prefix, k, m):
    cache = make_prompt_cache(model); logits = model(mx.array(prefix)[None], cache=cache); o = []
    for _ in range(k):
        lg = logits[0, -1].astype(mx.float32)
        if m is not None:
            lg = lg + m
        t = int(mx.argmax(lg).item()); o.append(t)
        logits = model(mx.array([[t]]), cache=cache)
    return o


variants = [("full", None, False)] + [(f"top{V}", V, False) for V in map(int, os.environ.get("VS", "8192,16384,32768").split(","))] \
    + [(f"top{V}+prompt", V, True) for V in map(int, os.environ.get("VSP", "8192,16384").split(","))]
res = {"corpus_tokens": ntok, "corpus_files": len(files), "workloads": {}}
for name, r in targets.items():
    p, tgt = r["prompt_ids"], r["token_ids"]; res["workloads"][name] = {}
    oov = {V: float(np.mean([t not in set(ranked[:V]) | set(special) for t in tgt])) for V in (8192, 16384, 32768)}
    for vname, V, withp in variants:
        mk = mask_for(V, p if withp else None); m, kept = (mk if mk else (None, Vfull)); t0 = time.time(); L = []
        for t in range(len(tgt)):
            d = greedy(p + tgt[:t], KMAX, m); a = 0
            while a < KMAX and t + a < len(tgt) and d[a] == tgt[t + a]:
                a += 1
            L.append(a)
        sim = {}
        for k in (1, 2, 3, 4, 6, 8):
            pos = steps = 0
            while pos < len(tgt):
                a = min(L[pos], k, len(tgt) - pos - 1); pos += a + 1; steps += 1
            sim[k] = len(tgt) / steps
        rec = {"kept_vocab": kept, "match1": float(np.mean([x > 0 for x in L])), "tokens_per_verify": sim, "L": L, "s": time.time() - t0}
        res["workloads"][name][vname] = rec; res["workloads"][name]["target_oov_rate"] = oov
        print(name, vname, kept, "match@1", round(rec["match1"], 3), {k: round(v, 2) for k, v in sim.items()}, f"{rec['s']:.0f}s", flush=True)
        out.write_text(json.dumps(res, indent=1))
