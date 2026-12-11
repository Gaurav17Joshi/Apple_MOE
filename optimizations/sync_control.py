"""CONTROLS for B (no ANE work).
arg "L1,L2,...[;mode]":
  mode rebuild (default): B's exact path with zero experts moved: routing ids / hidden state / routing weights pulled to
       the host, GPU pairs rebuilt from FreeToken's MoE method pieces, fp32 scatter-add combine.
  mode synconly: FreeToken's own expert kernel (inner.forward) unchanged, plus the same host round trips
       (np.array of topk_ids, hidden state, routing weights) before it. Isolates synchronization cost.
TTFT(control) - TTFT(B0) = that cost. Needs engine "resident"."""
import mlx.core as mx
import numpy as np
from b_prefill_experts import PrefillExpertsOnANE, Stats


class SyncOnly:
    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, n):
        return getattr(self.inner, n)

    def forward(self, h, topk_weights, topk_ids, shared_expert=None):
        if h.shape[0] > 1:
            np.array(topk_ids); np.array(h.astype(mx.float32)); np.array(topk_weights.astype(mx.float32))
        return self.inner.forward(h, topk_weights, topk_ids, shared_expert)


def setup(sched, model_path, arg):
    spec, _, mode = arg.partition(";")
    mode = mode or "rebuild"
    layers = [int(x) for x in spec.split(",")]
    stats, pairs = Stats(), []
    for L in layers:
        d = sched.engine.model.model.layers[L]
        p = SyncOnly(d.experts) if mode == "synconly" else PrefillExpertsOnANE(d.experts, [], {}, stats, overlap=False)
        pairs.append((d, p))

    def set_on(on):
        for d, p in pairs:
            if on:
                object.__setattr__(d, "experts", p)
            else:
                d.__dict__.pop("experts", None)
    set_on(False)
    return set_on, (lambda: stats.as_dict()), {"layers": layers, "mode": mode, "note": "control, no ANE"}
