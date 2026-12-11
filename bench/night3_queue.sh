#!/bin/bash
# Night 3 queue (prepared on day 3; DO NOT start before 22:00, the full model needs the machine).
# Usage: nohup bench/night3_queue.sh > results/opt/night3_console.log 2>&1 &
# Each run: 4 min idle (COOL) + ~5 min. Total ~4.1 h. Keeps the Mac awake itself (caffeinate -i for this script).
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
caffeinate -i -w $$ &
export COOL=${COOL:-240}
run() {  # NAME MODULE ARG [env assignments...]
  local name=$1 mod=$2 arg=$3; shift 3
  env "$@" "$ROOT/bench/run_opt.sh" "n3_$name" "$mod" "$arg" resident 1800
  rm -rf "$ROOT/.cache/ftsplit_models" "$ROOT/.cache/bfused_models"
}
spin_on() { python3 -c "while True: pass" & SPIN_PID=$!; echo "spinner $SPIN_PID on"; }
spin_off() { kill $SPIN_PID 2>/dev/null; echo "spinner off"; }
d_e2e() {  # NAME DRAFTER KS [TAU]
  [ -n "$COOL" ] && sleep "$COOL"
  echo "== d_e2e $1 start $(date +%T)"
  ( cd "$ROOT/FreeToken-metal" && source "$ROOT/bench/day3_env.sh" && DRAFTER=$2 KS=$3 TAU=${4:-0} NEW=256 \
    perl -e 'alarm 2400; exec @ARGV' uv run --with coremltools python "$ROOT/bench/d_e2e_ane.py" "$MODEL" \
    "$ROOT/models/gemma-3-270m-it-bf16" "$ROOT/results/day3/n3_d_e2e_$1.json" 2>&1 | grep --line-buffered "k=\|Error\|error" )
  rm -rf "$ROOT/.cache/ane_drafter"
  echo "== d_e2e $1 done $(date +%T)"
}
d_ft() {  # NAME TAU [SET]
  [ -n "$COOL" ] && sleep "$COOL"
  echo "== d_ft $1 start $(date +%T)"
  ( cd "$ROOT/FreeToken-metal" && source "$ROOT/bench/day3_env.sh" && TAU=$2 SET=${3:-} NEW=256 \
    perl -e 'alarm 2400; exec @ARGV' uv run --with coremltools python "$ROOT/bench/d_ft_verify.py" "$MODEL" \
    "$ROOT/models/gemma-3-270m-it-bf16" "$ROOT/results/day3/n3_d_ft_$1.json" 2>&1 | grep --line-buffered -v "Running MIL\|PyTorch\|passes/s\|^\s*$" | tail -40 )
  rm -rf "$ROOT/.cache/ane_drafter"
  echo "== d_ft $1 done $(date +%T)"
}
echo "NIGHT3 START $(date +%T)"
# Order: most promising first (D), then B confirmations, spinner tests, A, A/A at the end.
# 1. A/A noise at the default chunk (256)
run null_c256_a null_opt x
# 2. D inside FreeToken itself (bench/d_ft_verify.py: wrapper adds multi-position logits + KV rollback at runtime)
d_ft tau0 0
d_ft tau08 0.8
d_ft bench_tau0 0 bench          # the team's 6 workloads (raw prompts; repetitive outputs, see day3_log sec. 17)
# 3. D with an mlx_lm target (stand-in): ANE drafter vs GPU drafter, and the confidence gate
d_e2e ane ane 1,2
d_e2e gpu gpu 1,2
d_e2e ane_tau08 ane 1,2 0.8
# 4. B through FreeToken's own kernels (FTSplit): best layer-level variant (int8 conv ANE tail) first
run ftsplit_L14_6s8_ka_int8_c256 b_ftsplit 14:6:8:keepalive:int8
run ftsplit_L14_6s8_ka_c256 b_ftsplit 14:6:8:keepalive
run null_c512 null_opt x CHUNK=512 SWA=4 MEMRATIO=0.99
run ftsplit_L14_6s8_ka_int8_c512 b_ftsplit 14:6:8:keepalive:int8 CHUNK=512 SWA=4 MEMRATIO=0.99
run ftsplit_L14_6s8_ka_c512 b_ftsplit 14:6:8:keepalive CHUNK=512 SWA=4 MEMRATIO=0.99
run ftsplit_L14_2s4_ka_c256 b_ftsplit 14:2:4:keepalive
run ftsplit_3L_4s8_ka_c256 b_ftsplit 14,17,20:4:8:keepalive
# 7. CPU spinner (day3_log sec. 10: the "ANE idle" slowdown is the CPU side going idle; a process spinning one core
#    removes it). B and D again with a spinner, plus a null run with a spinner (does it slow the GPU?)
# Day test on a 6-layer cut (day3_log sec. 16): in-engine the spinner made B0 and B slower, so only a null run
# (does the spinner slow FreeToken?) and one B run remain.
# (cool first, then start the spinner, so it does not heat the machine during the cooldown)
sleep $COOL; spin_on; COOL= run null_c256_spin null_opt x; spin_off
sleep $COOL; spin_on; COOL= run bfused_L14_top4_spin b_fused 14:4:overlap; spin_off
# 8. A/A again at the end (drift / heat check)
run null_c256_b null_opt x
echo "NIGHT3 ALL DONE $(date +%T)"
