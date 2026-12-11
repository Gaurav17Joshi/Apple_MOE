"""Day test helper: with env TINY_LAYERS=n, FreeToken loads only checkpoint tensors of layers < n (plus non-layer
tensors), so a config copy with num_hidden_layers=n (.cache/tiny26b_6L, weight files symlinked) loads in ~3 GB.
Runtime patch of ftmetal.models.register.load_checkpoint in this process only; FreeToken itself is unchanged.
Import before building the Scheduler. No effect when TINY_LAYERS is unset."""
import os, re
n = int(os.environ.get("TINY_LAYERS", 0))
if n:
    import ftmetal.models.register as reg
    _orig = reg.load_checkpoint

    def load_checkpoint(model_path):
        st = _orig(model_path)
        keep = {}
        for k, v in st.items():
            m = re.search(r"\.layers\.(\d+)\.", k)
            if m and "vision" not in k and "audio" not in k and int(m.group(1)) >= n:
                continue
            keep[k] = v
        return keep
    reg.load_checkpoint = load_checkpoint
