"""Day 3 (D) end-to-end: greedy speculative decoding with the ANE drafter (optimizations/ane_drafter.py) and an
mlx_lm target on the GPU. FreeToken has no multi-token verify (D blocker), so the target is mlx_lm's implementation of
the same checkpoint (stand-in, labelled as such). For each chat prompt (results/d/chat_targets.json):
  base  : plain greedy decode, NEW tokens, decode time only (after prefill)
  spec k: draft k tokens on the ANE, verify k+1 positions in one target forward, accept the matching prefix,
          trim the target cache on rejection. Output must equal base (greedy); equality is reported, not assumed.
Usage: uv run --with coremltools python bench/d_e2e_ane.py TARGET_DIR DRAFT_DIR OUT_JSON   (env NEW, KS, WORKLOADS)
Day test: TARGET_DIR = the 270M itself (logic check, high acceptance). Night: the 26B-A4B 4-bit checkpoint."""
import json, os, sys, time
from pathlib import Path
import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "optimizations"))
from ane_drafter import AneDrafter

tgt_dir, dr_dir, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
NEW = int(os.environ.get("NEW", 256)); KS = [int(k) for k in os.environ.get("KS", "1,2").split(",")]
model, _ = load(tgt_dir)
class GpuDrafter:
    """Same interface as AneDrafter, mlx_lm on the GPU, full vocabulary (the reference drafter)."""
    def __init__(self, d):
        self.m, _ = load(d); self.build_s = 0.0; self.calls, self.call_s = 0, 0.0; self.n = 0; self.cache = None

    def reset(self):
        self.cache = make_prompt_cache(self.m); self.n = 0

    def _run(self, toks):
        t = time.perf_counter(); lg = self.m(mx.array([toks]), cache=self.cache); y = int(mx.argmax(lg[0, -1]).item())
        self.call_s += time.perf_counter() - t; self.calls += 1; self.n += len(toks); return y

    def prefill(self, toks):
        return self._run(list(toks))

    def next(self, tok):
        return self._run([tok])

    def step(self, toks):
        t = time.perf_counter(); lg = self.m(mx.array([list(toks)]), cache=self.cache)[0, -1].astype(mx.float32)
        p = mx.softmax(lg); i = int(mx.argmax(p).item()); c = float(p[i].item())
        self.call_s += time.perf_counter() - t; self.calls += 1; self.n += len(toks); return i, c

    def truncate(self, n):
        if n < self.n:
            trim_prompt_cache(self.cache, self.n - n); self.n = n

    def close(self):
        pass


DRAFTER = os.environ.get("DRAFTER", "ane")
dr = AneDrafter(dr_dir, weights=os.environ.get("DWEIGHTS", "int8"), ring=os.environ.get("DRING", "1") == "1") if DRAFTER == "ane" else GpuDrafter(dr_dir)
targets = json.loads((R / "results/d/chat_targets.json").read_text())
res = {"drafter": DRAFTER, "target": tgt_dir, "stand_in": "mlx_lm target (not FreeToken)", "drafter_build_s": dr.build_s, "new": NEW, "workloads": {}}


def prefill(prompt):
    cache = make_prompt_cache(model)
    lg = model(mx.array(prompt)[None], cache=cache)
    t = int(mx.argmax(lg[0, -1]).item())
    return cache, t


def base_run(prompt):
    cache, t = prefill(prompt); toks = [t]
    t0 = time.perf_counter()
    while len(toks) < NEW:
        lg = model(mx.array([[toks[-1]]]), cache=cache); toks.append(int(mx.argmax(lg[0, -1]).item()))
    return toks, time.perf_counter() - t0


def spec_run(prompt, k):
    cache, t = prefill(prompt); toks = [t]
    tp = time.perf_counter(); dr.reset(); dr.prefill(prompt); dprefill = time.perf_counter() - tp
    dr.calls, dr.call_s = 0, 0.0
    steps = acc = 0; tv = 0.0
    t0 = time.perf_counter()
    pending = []                                   # accepted tokens the drafter has not been fed yet
    TAU = float(os.environ.get("TAU", 0))         # confidence gate: speculate only if drafter conf >= TAU
    plain = 0
    while len(toks) < NEW:
        last = toks[-1]
        d0, conf = dr.step(pending + [last]); pending = []   # one call feeds the backlog and drafts
        if os.environ.get("FORCE_REJECT"):        # control: drafts never match (token 0), isolates multi-token verify numerics
            d0 = 0
        if conf < TAU:                            # gated off: plain decode step, drafter already in sync
            tvs = time.perf_counter()
            lg = model(mx.array([[last]]), cache=cache); toks.append(int(mx.argmax(lg[0, -1]).item()))
            tv += time.perf_counter() - tvs; plain += 1
            continue
        drafts = [d0]
        for _ in range(k - 1):
            drafts.append(dr.next(drafts[-1]))    # drafter has seen last + drafts[:-1]
        tvs = time.perf_counter()
        lg = model(mx.array([[last] + drafts]), cache=cache)
        ys = [int(v) for v in np.array(mx.argmax(lg[0], axis=-1))]
        tv += time.perf_counter() - tvs
        a = 0
        while a < k and drafts[a] == ys[a]:
            a += 1
        toks += drafts[:a] + [ys[a]]; acc += a; steps += 1
        trim_prompt_cache(cache, k - a)           # target saw last + k drafts; keep last + accepted
        dr.truncate(dr.n - (k - 1 - min(a, k - 1)))  # drafter saw last + drafts[:k-1]; keep last + accepted ones
        if a == k:                                 # all accepted: drafts[k-1] goes into the next call's backlog
            pending = [drafts[-1]]
    return toks[:NEW], time.perf_counter() - t0, {"verify_steps": steps, "accepted": acc, "verify_s": tv,
                                                   "draft_calls": dr.calls, "draft_s": dr.call_s, "drafter_prefill_s": dprefill,
                                                   "plain_steps": plain, "tau": TAU}


for name in os.environ.get("WORKLOADS", ",".join(targets)).split(","):
    prompt = targets[name]["prompt_ids"]
    base_run(prompt[:64])  # warm-up
    btoks, bs = base_run(prompt)
    rec = {"prompt_len": len(prompt), "base_decode_s": bs, "base_tok_s": (NEW - 1) / bs, "spec": {}}
    for k in KS:
        stoks, ss, st = spec_run(prompt, k)
        eq = stoks == btoks
        first_diff = next((i for i, (a, b) in enumerate(zip(stoks, btoks)) if a != b), None)
        rec["spec"][k] = {"decode_s": ss, "tok_s": (NEW - 1) / ss, "speedup": bs / ss, "equal_to_base": eq,
                          "first_diff": first_diff, "tokens_per_verify": (NEW - 1) / max(1, st["verify_steps"]), **st}
        print(name, f"k={k}", f"base {rec['base_tok_s']:.1f} tok/s  spec {rec['spec'][k]['tok_s']:.1f} tok/s "
              f"({bs / ss:.2f}x)  tpv {rec['spec'][k]['tokens_per_verify']:.2f}  equal {eq} (first diff {first_diff})  "
              f"verify {st['verify_s']:.2f}s draft {st['draft_s']:.2f}s/{st['draft_calls']} calls", flush=True)
    res["workloads"][name] = rec
    out.write_text(json.dumps(res, indent=1))
dr.close()
