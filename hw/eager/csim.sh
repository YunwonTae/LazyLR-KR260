#!/usr/bin/env bash
# csim.sh — fast C simulation of the eager kernel with g++ (same source and flags as the HLS build).
#   hw/eager/csim.sh [int12|bf16 ...]      (default: both)
# Generates a 16-head x 8-token test set with eager_golden.py (build/data_<fmt>), runs one kernel call and checks o
# and the final state bit for bit against the hw model. Needs the Vitis HLS 2023.1 headers
# (source <Vitis_HLS>/2023.1/settings64.sh first).
set -euo pipefail
H="$(cd "$(dirname "$0")" && pwd)"
: "${XILINX_HLS:?source <Vitis_HLS>/2023.1/settings64.sh first}"
B="$H/build"; mkdir -p "$B"
for fmt in ${@:-int12 bf16}; do
  case $fmt in int12) defs="-DERASE=0 -DGDN_DV=64 -DSFMT=1" ;; bf16) defs="-DERASE=0 -DGDN_DV=64 -DSFMT=0" ;;
               *) echo "format must be int12 or bf16"; exit 2 ;; esac
  d="$B/data_$fmt"; mkdir -p "$d" "$B/out_$fmt"
  python3 "$H/eager_golden.py" gen "$d" --dv 64 --erase 0 --fmt $fmt --heads 16 --tokens 8 --seed 0 > /dev/null
  g++ -O2 -std=c++14 -w -I"$XILINX_HLS/include" $defs -o "$B/tb_eager_$fmt" "$H/src/eager_v3.cpp" "$H/tb/tb_eager.cpp"
  "$B/tb_eager_$fmt" "$d" "$B/out_$fmt" 8 > "$B/csim_$fmt.log" && echo "eager $fmt: PASS (bit-exact vs hw model)" \
    || { tail -5 "$B/csim_$fmt.log"; echo "eager $fmt: FAIL"; exit 1; }
done
