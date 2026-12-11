"""NULL optimization (A/A test): changes nothing. opt_bench then compares B0 with B0 in the same process and order
pattern as every optimization, so the paired TTFT/decode differences it reports are pure measurement noise."""


def setup(sched, model_path, arg):
    return (lambda on: None), (lambda: {}), {"note": "A/A noise test"}
