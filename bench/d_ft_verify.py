"""Day 3 (D) inside FreeToken: greedy speculative decoding (k=1) with FreeToken itself as the target and the ANE
drafter (optimizations/ane_drafter.py). FreeToken is not modified; this wrapper adds the two missing pieces at
runtime:
  * multi-position logits: a verify step is a 2-token "prefill"-phase batch for the running request (positions c, c+1
    = last token, draft), run through FreeToken's own model forward, but logits are taken for EVERY row instead of
    select_last_rows (same lm_head / softcap as Gemma4ForCausalLM.forward);
  * KV rollback: FreeToken's KV is positional (page table + cached_len), so rejecting the draft means setting
    cached_len back to c+1 and writing the target's token at c+1; the stale KV row is recomputed next step.
SWA window slots are freed with FreeToken's own free_swa_out_of_window after each step, as its decode loop does.
Per prompt (results/d/chat_targets.json): FreeToken's normal decode (run_one: graph replay) for NEW tokens, then
  plain-eager: the same wrapper with no draft (1-token extend steps), isolating the eager-vs-replay cost;
  spec: k=1 speculation (optional confidence gate TAU).
Self-checks: the spec / plain-eager tokens vs FreeToken's normal decode tokens (equality and first divergence).
Usage (night, full model): uv run --with coremltools python bench/d_ft_verify.py MODEL DRAFT_DIR OUT_JSON  (env NEW, TAU, WORKLOADS; SET=bench: the team's 6 workloads)"""
import json, os, sys, time
from pathlib import Path
import mlx.core as mx
import numpy as np
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "bench")); sys.path.insert(0, str(R / "optimizations"))
import tiny_model_patch  # noqa: E402,F401  (day tests only: TINY_LAYERS)
from opt_bench import engine_config  # noqa: E402
from sweep2 import run_one  # noqa: E402
from ftmetal.core import Batch, SamplingParams  # noqa: E402
from ftmetal.scheduler.scheduler import Scheduler  # noqa: E402
from ane_drafter import AneDrafter  # noqa: E402

model_dir, draft_dir, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
NEW = int(os.environ.get("NEW", 256)); TAU = float(os.environ.get("TAU", 0))
sched = Scheduler(engine_config(model_dir, "resident"), eos_token_ids=set())
eng = sched.engine; lm = eng.model; table = sched.table_manager
dr = AneDrafter(draft_dir, weights="int8", ring=True)
targets = json.loads((R / "results/d/chat_targets.json").read_text())


def all_logits(batch):
    """Gemma4ForCausalLM.forward without select_last_rows: logits for every token row."""
    hidden = lm.model.forward(batch)
    logits = lm.model.embed_tokens.as_linear(hidden) if lm.config.tie_word_embeddings else lm.lm_head.forward(hidden)
    cap = lm.config.final_logit_softcapping
    if cap is not None:
        from ftmetal.models.gemma4.model import logit_softcap
        logits = logit_softcap(logits, mx.array(cap, dtype=logits.dtype))
    return logits


def start(prompt, uid):
    sched.add_request(uid, np.asarray(prompt, np.int32), SamplingParams(temperature=0.0, max_tokens=NEW + 8, ignore_eos=True))
    while sched.prefill_manager.runnable:
        fi = sched.schedule_next_batch(); sched.process_last_data(sched.forward(fi))
    (req,) = sched.decode_manager.running_reqs
    mx.eval(table.token_pool)
    sched.take_results()  # drop this request's prefill events (run_one would see them later)
    return req, int(req.input_ids[-1])


CHECK = int(os.environ.get("CHECK", 0))  # first CHECK verify steps: compare row 0 of [last, d] with [last] alone
checks = []


def extend_logits(req, toks):
    c = req.cached_len
    if len(toks) > 1:
        table.write_tokens(req.table_idx, c + 1, np.asarray(toks[1:], np.int32))
    req.device_len = c + len(toks)
    batch = Batch(reqs=[req], phase="prefill")
    sched.prepare_batch(batch)
    lg = all_logits(batch).astype(mx.float32)
    mx.eval(lg, table.token_pool, *eng.pool_arrays())
    return np.array(lg)


def extend(req, toks):
    """Run tokens toks at positions cached_len.. (toks[0] is already in the pool at cached_len); return argmax per row."""
    c = req.cached_len
    if len(toks) > 1:
        table.write_tokens(req.table_idx, c + 1, np.asarray(toks[1:], np.int32))
    req.device_len = c + len(toks)
    batch = Batch(reqs=[req], phase="prefill")
    sched.prepare_batch(batch)
    ys = mx.argmax(all_logits(batch), axis=-1)
    mx.eval(ys, table.token_pool, *eng.pool_arrays())  # as FreeToken's own step: KV writes materialized every step
    return [int(v) for v in np.array(ys)]


def commit(req, accepted_upto, bonus, new_tokens=()):
    """KV valid for positions < accepted_upto; bonus token goes to position accepted_upto (next step's input).
    new_tokens: the tokens this step added to the output (accepted draft + bonus); appended to the request's host
    token list as FreeToken's own loop does (append_host), so its finish frees / caches the KV of every position."""
    for t_ in new_tokens:
        req.append_host(int(t_))
    req.cached_len = accepted_upto
    table.write_tokens(req.table_idx, accepted_upto, np.asarray([bonus], np.int32))
    req.device_len = accepted_upto + 1
    if sched.cache_manager.swa_pool is not None:
        sched.cache_manager.free_swa_out_of_window(req)


def kvstate(tag):
    cm = sched.cache_manager
    pool = cm.swa_pool
    print(f"    [kv {tag}] free pages {len(cm.free_slots)} available {cm.available_size} evictable {cm.evictable_size}"
          + (f" swa free {pool.swa_available_size} swa avail {cm.swa_available_size}" if pool is not None else "")
          + f" running {len(sched.decode_manager.running_reqs)} prefill_runnable {sched.prefill_manager.runnable}", flush=True)


def finish(req):
    sched.decode_manager.remove_req(req); sched.free_req_resources(req); sched.take_results()


ORACLE = os.environ.get("ORACLE") == "1"  # test only: drafts = FreeToken's own tokens (exercises the accept path)


def wrapper_run(prompt, uid, speculate, base=None):
    import threading
    pf = {}
    if speculate:  # drafter prefill on the ANE overlapped with FreeToken's prefill on the GPU
        def dpf():
            t_ = time.perf_counter(); dr.reset(); dr.prefill(prompt); pf["drafter_prefill_s"] = time.perf_counter() - t_
        th = threading.Thread(target=dpf); th.start()
    tp = time.perf_counter(); req, t = start(prompt, uid); pf["target_prefill_s"] = time.perf_counter() - tp
    if speculate:
        th.join(); pf["prefill_wall_s"] = time.perf_counter() - tp; pending = []
    toks = [t]
    steps = acc = plain = 0; t0 = time.perf_counter(); tv = 0.0
    while len(toks) < NEW:
        last = toks[-1]; c = req.cached_len
        if speculate:
            d0, conf = dr.step(pending + [last]); pending = []
            if ORACLE and base is not None and len(toks) < len(base):
                d0, conf = base[len(toks)], 1.0
        if not speculate or conf < TAU:
            s = time.perf_counter(); ys = extend(req, [last]); tv += time.perf_counter() - s
            toks.append(ys[0]); commit(req, c + 1, ys[0], [ys[0]]); plain += 1
            continue
        if len(checks) < CHECK:
            one = extend_logits(req, [last])[0]; req.device_len = c + 1  # KV of `last` rewritten by the next call
            two = extend_logits(req, [last, d0])[0]
            checks.append({"rel_rms": float(np.sqrt(((one - two) ** 2).mean() / (one ** 2).mean())), "max_abs": float(np.abs(one - two).max()),
                           "argmax_equal": bool(one.argmax() == two.argmax()), "top2_margin_one": float(np.sort(one)[-1] - np.sort(one)[-2])})
        s = time.perf_counter(); ys = extend(req, [last, d0]); tv += time.perf_counter() - s
        steps += 1
        if ys[0] == d0:
            toks += [d0, ys[1]]; acc += 1; commit(req, c + 2, ys[1], [d0, ys[1]]); pending = [d0]
        else:
            toks.append(ys[0]); commit(req, c + 1, ys[0], [ys[0]]); dr.truncate(dr.n)  # drafter saw only `last`
    dt = time.perf_counter() - t0
    finish(req)
    return toks[:NEW], dt, {"verify_steps": steps, "accepted": acc, "plain_steps": plain, "target_s": tv,
                             "draft_calls": dr.calls if speculate else 0, **pf}


res = {"checks": checks, "model": model_dir, "new": NEW, "tau": TAU, "workloads": {}}
uid = 0
run_one(sched, [targets["short_code"]["prompt_ids"]], 32, uid); uid += 1  # warm-up of FreeToken's path
if os.environ.get("SET") == "bench":  # the team's 6 workloads: raw benchmark prompts, output length per workload
    bp = {int(k): v[0] for k, v in json.loads((R / "results/prompts_sweep2.json").read_text()).items()}
    items = [(f"in{i}_out{o}", bp[i], o) for i, o in ((128, 128), (128, 256), (128, 512), (512, 128), (512, 256), (512, 512))]
else:
    items = [(n, targets[n]["prompt_ids"], NEW) for n in os.environ.get("WORKLOADS", ",".join(targets)).split(",")]
if os.environ.get("ONLY"):
    items = [it for it in items if it[0] in os.environ["ONLY"].split(",")]
for name, prompt, NEW in items:  # NEW (module global) is read by start / wrapper_run
    print("workload", name, "prompt", len(prompt), "new", NEW, time.strftime("%T"), flush=True)
    sched.cache_manager.flush()  # no prefix-cache hits between the runs of the same prompt (fair prefill times)
    kvstate("before run_one")
    q = run_one(sched, [prompt], NEW, uid)["requests"][0]; uid += 1
    base = q["token_ids"]; rec = {"freetoken_decode_tps": q["decode_tps"], "freetoken_ttft_ms": q["ttft_ms"]}
    for mode, spec in (("plain_eager", False), ("spec", True)):
        dr.calls = 0; sched.cache_manager.flush()
        print("  mode", mode, time.strftime("%T"), flush=True); kvstate("before " + mode)
        toks, dt, st = wrapper_run(prompt, uid, spec, base); uid += 1
        first = next((i for i, (a, b) in enumerate(zip(toks, base)) if a != b), None)
        rec[mode] = {"decode_tps": (NEW - 1) / dt, "equal_to_freetoken": toks == base[:NEW], "first_diff": first, **st}
    rec["spec_vs_freetoken"] = rec["spec"]["decode_tps"] / rec["freetoken_decode_tps"]
    rec["spec_vs_plain_eager"] = rec["spec"]["decode_tps"] / rec["plain_eager"]["decode_tps"]
    rec["new"] = NEW; res["workloads"][name] = rec
    print(name, f"FreeToken {rec['freetoken_decode_tps']:.1f} tok/s | plain-eager {rec['plain_eager']['decode_tps']:.1f} "
          f"(equal {rec['plain_eager']['equal_to_freetoken']}, diff@{rec['plain_eager']['first_diff']}) | spec "
          f"{rec['spec']['decode_tps']:.1f} (equal {rec['spec']['equal_to_freetoken']}, diff@{rec['spec']['first_diff']}, "
          f"accepted {rec['spec']['accepted']}/{rec['spec']['verify_steps']}) -> {rec['spec_vs_freetoken']:.2f}x vs FreeToken, "
          f"{rec['spec_vs_plain_eager']:.2f}x vs plain-eager", flush=True)
    if checks:
        print("row-0 check:", sum(c_["argmax_equal"] for c_ in checks), "/", len(checks), "argmax equal; rel_rms median",
              round(float(np.median([c_["rel_rms"] for c_ in checks])), 5), "; mismatches at margins",
              [round(c_["top2_margin_one"], 3) for c_ in checks if not c_["argmax_equal"]][:10], flush=True)
    out.write_text(json.dumps(res, indent=1))
dr.close()
