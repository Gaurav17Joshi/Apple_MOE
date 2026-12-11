"""CPU unit test for B partial: several experts' pairs removed from the GPU work and computed by the 'ANE' (fakes)."""
import sys
from pathlib import Path
import mlx.core as mx
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "optimizations"))
from test_a2_split import FakeResidentInner, FakeModel, W, NE, K, H, rng  # noqa: E402
import b_prefill_experts as b  # noqa: E402

mx.set_default_device(mx.cpu)


def test_prefill_multi_expert_split_and_decode_passthrough():
    experts = [0, 2, 5]
    models = {e: {n: FakeModel(e, n) for n in b.BUCKETS} for e in experts}
    inner = FakeResidentInner()
    proxy = b.PrefillExpertsOnANE(inner, experts, models, b.Stats())
    T = 120
    h = mx.array(rng.integers(-64, 64, size=(T, H)).astype(np.float32) / 32)
    ids = mx.array(np.stack([rng.choice(NE, K, replace=False) for _ in range(T)]).astype(np.int32))
    w = mx.array(rng.random((T, K)).astype(np.float32))
    assert np.allclose(np.array(proxy.forward(h, w, ids)), np.array(inner.forward(h, w, ids)), rtol=1e-5, atol=1e-5)
    n_ane = int(np.isin(np.array(ids), experts).sum())
    assert proxy.stats.skipped_pairs == n_ane and proxy.stats.gpu_pairs == T * K - n_ane and proxy.stats.rows == n_ane
    calls = proxy.stats.calls
    proxy.forward(h[:1], w[:1], ids[:1])  # decode: untouched GPU path, not counted
    assert proxy.stats.calls == calls
