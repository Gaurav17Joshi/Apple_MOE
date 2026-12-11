#!/bin/bash
# Build the MLX extension (day 4). Needs nanobind==3.0.0 (same internals ABI, v22, as the installed MLX 0.32.3) and
# MLX's installed headers. Output: .cache/ane_handoff/_ane_handoff*.so (add to PYTHONPATH).
set -e
R="$(cd "$(dirname "$0")/../.." && pwd)"
NB="$1"; PYINC="$2"; MLXP="$3"
OUT="$R/.cache/ane_handoff"; mkdir -p "$OUT"
SUF=$(python3 -c "print('.cpython-313-darwin.so')")
xcrun clang++ -std=c++20 -O2 -fPIC -shared -fobjc-arc -fvisibility=hidden \
  -DNB_DOMAIN=mlx -I"$NB/include" -I"$NB/ext/robin_map/include" -I"$PYINC" \
  -I"$MLXP/include" -I"$MLXP/include/metal_cpp" \
  "$R/optimizations/ane_handoff/ane_handoff.mm" -x c++ "$NB/src/nb_combined.cpp" \
  -L"$MLXP/lib" -lmlx -Wl,-rpath,"$MLXP/lib" -undefined dynamic_lookup \
  -framework Foundation -framework Metal -o "$OUT/_ane_handoff$SUF"
echo built "$OUT/_ane_handoff$SUF"
