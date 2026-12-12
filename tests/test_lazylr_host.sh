#!/usr/bin/env bash
# test_lazylr_host.sh — off-board test of the LazyLR board host script (board/lazylr/run.py) against the kernel's C
# model: builds build/libcmodel.so from hw/lazylr/src and runs both board data sets; expect "bit-exact" twice.
# Needs Python 3 + NumPy and the Vitis HLS 2023.1 headers (source <Vitis_HLS>/2023.1/settings64.sh first).
set -euo pipefail
H="$(cd "$(dirname "$0")" && pwd)"; S="$H/../hw/lazylr/src"
: "${XILINX_HLS:?source <Vitis_HLS>/2023.1/settings64.sh first}"
mkdir -p "$H/build"
g++ -O2 -std=c++14 -fPIC -shared -static-libstdc++ -static-libgcc -I"$XILINX_HLS/include" -I"$S" -DLZ_CFG=5 -DLZ_P=256 -DC4_CL=2 -DLZ_TAUSPAN=8 \
    -o "$H/build/libcmodel.so" "$S/lazylr.cpp" "$S/token_core.cpp" "$S/commit_core.cpp" "$H/lazylr_cmodel_wrap.cpp"
for s in short long; do
  python3 "$H/test_lazylr_host.py" --data "$H/../board/lazylr/data/$s" | grep -E "vs FP32|SUMMARY|identical"
done
