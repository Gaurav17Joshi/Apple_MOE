"""PROFILING ONLY (output is wrong on purpose): during prefill forwards (T > 1) every layer's routed-expert block returns
zeros, so TTFT(B0) - TTFT(this) = time FreeToken spends in routed experts during prefill. Gives the Amdahl bound for
B (moving expert work off the GPU). Decode untouched. arg ignored. Needs engine "resident" (same as B)."""
import mlx.core as mx


class NoExperts:
    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, n):
        return getattr(self.inner, n)

    def forward(self, h, topk_weights, topk_ids, shared_expert=None):
        if h.shape[0] == 1:
            return self.inner.forward(h, topk_weights, topk_ids, shared_expert)
        return mx.zeros_like(h)


def setup(sched, model_path, arg):
    layers = sched.engine.model.model.layers
    pairs = [(d, NoExperts(d.experts)) for d in layers if hasattr(d, "experts")]

    def set_on(on):
        for d, p in pairs:
            if on:
                object.__setattr__(d, "experts", p)
            else:
                d.__dict__.pop("experts", None)

    set_on(False)
    return set_on, (lambda: {}), {"layers_wrapped": len(pairs), "note": "profiling only, output invalid"}
