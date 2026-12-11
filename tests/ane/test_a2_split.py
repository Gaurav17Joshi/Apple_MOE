"""Unit test for A2's exact split (runs on the CPU; no model, no GPU, no Core ML).

routed[t] = sum_k w[t,k] E_id(h[t]) must equal
            (inner kernel with w of expert E zeroed) + w_E[t] * E_E(h[t]) on the rows that chose E,
including chunking above the largest bucket and zero padding. Fake experts are random linear maps in float32.
Run: uv run python -m pytest tests/ane/test_a2_split.py -q   (from the project root, inside FreeToken's env)
"""
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "optimizations"))
import a2_ane_expert as a2  # noqa: E402

mx.set_default_device(mx.cpu)
H, NE, K = 16, 6, 3
rng = np.random.default_rng(0)
W = rng.standard_normal((NE, H, H)).astype(np.float32)


class FakeInner:
    def forward(self, h, w, ids, shared=None):
        hn, wn, idn = np.array(h), np.array(w), np.array(ids)
        out = np.zeros_like(hn)
        for t in range(hn.shape[0]):
            for k in range(idn.shape[1]):
                out[t] += wn[t, k] * (hn[t] @ W[idn[t, k]].T)
        return mx.array(out)


class FakeModel:
    def __init__(self, e, n):
        self.e, self.n = e, n

    def predict(self, feed):
        x = feed["x"]
        assert x.shape[0] == self.n and x.dtype == np.float16
        return {"y": x.astype(np.float32) @ W[self.e].T}


def run(T, target, buckets):
    a2.BUCKETS = buckets
    h = mx.array(rng.integers(-64, 64, size=(T, H)).astype(np.float32) / 32)  # fp16-exact inputs
    ids = mx.array(np.stack([rng.choice(NE, K, replace=False) for _ in range(T)]).astype(np.int32))
    w = mx.array(rng.random((T, K)).astype(np.float32))
    inner = FakeInner()
    proxy = a2.ANEExpertProxy(inner, 0, target, {b: FakeModel(target, b) for b in buckets}, a2.A2Stats())
    got, ref = np.array(proxy.forward(h, w, ids)), np.array(inner.forward(h, w, ids))
    return got, ref, proxy.stats, int(np.array((ids == target).any(axis=1)).sum())


def test_split_matches_reference():
    got, ref, st, n = run(T=40, target=2, buckets=[1, 2, 4, 8, 16, 32, 64])
    assert np.allclose(got, ref, rtol=1e-5, atol=1e-5)
    assert st.rows == n and st.ane_calls == 1


def test_chunking_and_padding():
    got, ref, st, n = run(T=300, target=1, buckets=[1, 2, 4, 8])  # many rows -> several chunks of 8
    assert np.allclose(got, ref, rtol=1e-5, atol=1e-5)
    assert st.rows == n and st.ane_calls == -(-n // 8)
    rem = n % 8
    assert st.padded_rows == (0 if rem == 0 else next(b for b in [1, 2, 4, 8] if b >= rem) - rem)


def test_no_rows_selected():
    a2.BUCKETS = [1, 2]
    h = mx.array(np.ones((3, H), np.float32)); ids = mx.array(np.zeros((3, K), np.int32)); w = mx.ones((3, K))
    proxy = a2.ANEExpertProxy(FakeInner(), 0, 5, {}, a2.A2Stats())
    assert np.allclose(np.array(proxy.forward(h, w, ids)), np.array(FakeInner().forward(h, w, ids)))
    assert proxy.stats.ane_calls == 0


class FakeMethod:
    """Mimics FreeToken's MoEMethod surface used by skip mode: one linear 'down_proj' per expert."""
    class cfg:
        strategy = "resident"

    def gather(self, projection, banks, x, eids, sorted_indices):
        xn, en = np.array(x), np.array(eids)
        assert sorted_indices and (np.diff(en.astype(np.int64)) >= 0).all(), "pairs must be expert-sorted"
        return mx.array(np.stack([xn[p] @ W[en[p]].T for p in range(len(en))]))

    def scale_parts(self, projection, banks, y, eids):
        return y

    def routing_weights(self, banks, w, ids):
        return w

    def glu(self, x, project):
        return project("down_proj", x)


class FakeResidentInner(FakeInner):
    quant_method = FakeMethod()

    def parameters(self):
        return {}


def test_skip_mode_gpu_does_k_minus_one():
    a2.BUCKETS = [1, 2, 4, 8, 16, 32, 64]
    T, target = 50, 3
    h = mx.array(rng.integers(-64, 64, size=(T, H)).astype(np.float32) / 32)
    ids = mx.array(np.stack([rng.choice(NE, K, replace=False) for _ in range(T)]).astype(np.int32))
    w = mx.array(rng.random((T, K)).astype(np.float32))
    inner = FakeResidentInner()
    proxy = a2.ANEExpertProxy(inner, 0, target, {b: FakeModel(target, b) for b in a2.BUCKETS}, a2.A2Stats())
    proxy.mode = "skip"
    got, ref = np.array(proxy.forward(h, w, ids)), np.array(inner.forward(h, w, ids))
    n = int(np.array((ids == target).any(axis=1)).sum())
    assert np.allclose(got, ref, rtol=1e-5, atol=1e-5)
    assert proxy.stats.skipped_pairs == n and proxy.stats.gpu_pairs == T * K - n and proxy.stats.rows == n
