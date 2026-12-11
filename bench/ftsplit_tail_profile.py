"""Profile FTSplit's ANE tail alone (no GPU work): pack / fused call / unpack time and padding, for top-8 experts
of layer 14 at the row counts seen at T=512..2048. Also the same rows as even 256-row calls (ideal).
Usage: uv run --with coremltools python bench/ftsplit_tail_profile.py MODEL OUT_JSON"""
import json, shutil, statistics, sys, time
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "optimizations")); sys.path.insert(0, str(R / "ane"))
import a2_ane_expert as a2, ane_native as an  # noqa
from b_ftsplit import NS
L, K, E = 14, 2816, 128
model, out = Path(sys.argv[1]), Path(sys.argv[2])
counts = np.load(R / "results/routing/counts_prefill.npy")[L].astype(np.float64)
topn = 8
experts = [int(e) for e in np.argsort(-counts)[:topn]]
d = R / ".cache/ftsplit_prof"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
m, _ = an.build_fused([a2._expert_weights(model, L, e) for e in experts], None, d / "f.mlpackage", ns=NS)
fused = an.FlexModel(an.compiled_path(m))
for b in NS: fused(np.zeros((topn, b, K), np.float16))
rng = np.random.default_rng(0); res = []
for T in (512, 1024, 2048):
    share = counts[experts] / counts.sum() * 8 * T  # expected rows per expert
    sizes = np.maximum(1, share.round().astype(int))
    h16 = (rng.standard_normal((T, K)) * 0.5).astype(np.float16)
    sti = np.concatenate([rng.integers(0, T, s) for s in sizes]); offs = np.concatenate([[0], np.cumsum(sizes)])
    tp = tc = tu = 0.0; calls = padded = 0; reps = 15
    for rep in range(reps + 3):
        t_pack = t_call = t_unp = 0.0; outb = np.empty((offs[-1], K), np.float16); start = 0; maxn = sizes.max(); c = p = 0
        while start < maxn:
            cnt = min(maxn - start, NS[-1]); bkt = next(x for x in NS if x >= cnt)
            t = time.perf_counter(); X = np.zeros((topn, bkt, K), np.float16)
            for i in range(topn):
                r = sti[offs[i] + start:min(offs[i + 1], offs[i] + start + bkt)]; X[i, :len(r)] = h16[r]
            t2 = time.perf_counter(); Y = fused(X); t3 = time.perf_counter()
            for i in range(topn):
                n = max(0, min(offs[i + 1], offs[i] + start + bkt) - (offs[i] + start))
                if n: outb[offs[i] + start:offs[i] + start + n] = Y[i, :n]
            t4 = time.perf_counter(); t_pack += t2 - t; t_call += t3 - t2; t_unp += t4 - t3; c += 1; p += topn * bkt; start += bkt
        if rep >= 3: tp += t_pack; tc += t_call; tu += t_unp; calls, padded = c, p
    X256 = np.zeros((topn, 256, K), np.float16); n_even = -(-int(offs[-1]) // (topn * 256))
    ts = []
    for _ in range(20):
        t = time.perf_counter(); fused(X256); ts.append(time.perf_counter() - t)
    rec = {"T": T, "rows": int(offs[-1]), "sizes": sizes.tolist(), "calls": calls, "padded_rows": padded,
           "pack_ms": 1e3 * tp / reps, "call_ms": 1e3 * tc / reps, "unpack_ms": 1e3 * tu / reps,
           "even_256_call_ms": 1e3 * statistics.median(ts), "ideal_even_ms": 1e3 * statistics.median(ts) * n_even}
    res.append(rec); print(json.dumps(rec), flush=True)
Path(out).write_text(json.dumps(res, indent=1)); del fused, m; shutil.rmtree(d, ignore_errors=True)
