#!/usr/bin/env bash
# test_eager_host.sh — off-board test of the eager board host scripts (board/eager_{int12,bf16}/run.py --emulate):
# builds the kernel's C++ source natively (build/emu_eager_<fmt>) and runs both board data sets; expect PASS.
# Needs Python 3 + NumPy and the Vitis HLS 2023.1 headers (source <Vitis_HLS>/2023.1/settings64.sh first).
set -euo pipefail
H="$(cd "$(dirname "$0")" && pwd)"; E="$H/../hw/eager/src/eager_v3.cpp"
: "${XILINX_HLS:?source <Vitis_HLS>/2023.1/settings64.sh first}"
mkdir -p "$H/build"
g++ -O2 -std=c++14 -w -I"$XILINX_HLS/include" -DERASE=0 -DGDN_DV=64 -DSFMT=1 -o "$H/build/emu_eager_int12" "$H/eager_emu.cpp" "$E"
g++ -O2 -std=c++14 -w -I"$XILINX_HLS/include" -DERASE=0 -DGDN_DV=64 -DSFMT=0 -o "$H/build/emu_eager_bf16" "$H/eager_emu.cpp" "$E"
for f in int12 bf16; do
  python3 "$H/../board/eager_$f/run.py" --reps 1 --emulate "$H/build/emu_eager_$f" --out "$H/build/emu_eager_$f.csv" | grep -E "PASS|FAIL"
done
