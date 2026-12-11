"""Day 3 (D): ANE drafter latency after an idle gap (the GPU verify step leaves the ANE idle ~25-35 ms per token),
with and without keep-alive pings during the gap (teammate's direction). The gap is a sleep (no GPU load: idle
effect only; contention is measured in the night end-to-end run). Latency = time from the end of the gap until the
draft token is returned, including any wait for an in-flight ping.
Usage: uv run --with coremltools python bench/d_drafter_idle.py DRAFT_DIR OUT_JSON"""
import json, statistics, sys, time
from pathlib import Path
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "optimizations"))
from ane_drafter import AneDrafter
import ane_native as an
dr = AneDrafter(sys.argv[1], weights="int8")
prompt = json.loads((R / "results/d/chat_targets.json").read_text())["short_code"]["prompt_ids"]
res = []
import ctypes, os, subprocess
QOS = {"qos_ui": 0x21, "qos_init": 0x19}  # QOS_CLASS_USER_INTERACTIVE / USER_INITIATED
spinner = None
for mode in os.environ.get("MODES", "none,ka3,ka1").split(","):
    if mode in QOS:
        r = ctypes.CDLL(None).pthread_set_qos_class_self_np(QOS[mode], 0); print("qos set", mode, r, flush=True)
    if mode.startswith("duty"):   # dutyON_OFF (ms): a process spins ON ms, sleeps OFF ms, repeatedly
        if spinner is not None:
            spinner.kill()
        on, off = (float(v) / 1e3 for v in mode[4:].split("_"))
        spinner = subprocess.Popen([sys.executable, "-c", f"import time\nwhile True:\n e=time.perf_counter()+{on}\n while time.perf_counter()<e: pass\n time.sleep({off})"])
        time.sleep(0.3)
    if mode == "spinproc" and spinner is None:   # another process keeps one CPU core busy during the gaps
        spinner = subprocess.Popen([sys.executable, "-c", "while True: pass"])
    if mode.startswith("ka"):
        dr.keepalive(gap_s=0.003 if mode == "ka3" else 0.001)
    for gap_ms in (0, 5, 10, 20, 30, 50):
        dr.reset(); t = dr.prefill(prompt); ts = []; cs = []
        for i in range(40):
            if mode.startswith("ka"):
                dr.arm(gap_ms / 1e3)            # ping during the gap only, disarmed when the real call is due
            if mode.startswith("prespin"):      # sleep, then spin the last P ms before the call (prespinP)
                P = float(mode[7:]) / 1e3
                time.sleep(max(0.0, gap_ms / 1e3 - P)); an.lib().spin_us(int(min(P, gap_ms / 1e3) * 1e6))
            elif mode == "busy":                # busy-wait gap: CPU stays hot, ANE idles
                e = time.perf_counter() + gap_ms / 1e3
                while time.perf_counter() < e:
                    pass
            else:
                time.sleep(gap_ms / 1e3)
            c0 = dr.call_s
            s = time.perf_counter(); t = dr.next(t); ts.append(1e3 * (time.perf_counter() - s)); cs.append(1e3 * (dr.call_s - c0))
            if dr.n > dr.C - 2:
                dr.truncate(len(prompt))
        rec = {"mode": mode, "gap_ms": gap_ms, "median_ms": statistics.median(ts[5:]), "p90_ms": sorted(ts[5:])[int(0.9 * 35)], "pings": dr.pings, "model_call_median_ms": statistics.median(cs[5:])}
        res.append(rec); print(json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
Path(sys.argv[2]).write_text(json.dumps(res, indent=1)); dr.close()
if spinner is not None:
    spinner.kill()
