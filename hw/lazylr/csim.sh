#!/usr/bin/env bash
# csim.sh — fast C simulation of the LazyLR kernel with g++ (same sources and flags as the HLS build).
#   hw/lazylr/csim.sh [data dir]      default: board/lazylr/data/short
# Needs the Vitis HLS 2023.1 headers: source <Vitis_HLS>/2023.1/settings64.sh first (sets XILINX_HLS).
# Prints the testbench summary (accuracy vs the INT16 / FP32 goldens, DDR bytes per token-head) and compares the
# outputs with the C-model reference o_ref.bin of the data set (the shipped bitstream reproduces it bit for bit).
set -euo pipefail
H="$(cd "$(dirname "$0")" && pwd)"
D="$(cd "${1:-$H/../../board/lazylr/data/short}" && pwd)"
: "${XILINX_HLS:?source <Vitis_HLS>/2023.1/settings64.sh first}"
T=$(awk '{print $2}' "$D/cfg.txt")
B="$H/build"; mkdir -p "$B"
g++ -O2 -std=c++14 -I"$XILINX_HLS/include" -I"$H/src" -DLZ_CFG=5 -DLZ_P=256 -DC4_CL=2 -DLZ_TAUSPAN=8 -DLZ_TB_T=$T \
    -o "$B/tb_lazylr_T$T" "$H/src/lazylr.cpp" "$H/src/token_core.cpp" "$H/src/commit_core.cpp" "$H/tb/tb_lazylr.cpp"
LZ_OUT="$B/o_csim.bin" "$B/tb_lazylr_T$T" "$D" | tee "$B/csim.log" | grep -E "SUMMARY|PASS|FAIL|bytes" || true
if [ -f "$D/o_ref.bin" ]; then
  cmp -s "$B/o_csim.bin" "$D/o_ref.bin" && echo "outputs identical to $D/o_ref.bin" || { echo "outputs DIFFER from o_ref.bin"; exit 1; }
fi
