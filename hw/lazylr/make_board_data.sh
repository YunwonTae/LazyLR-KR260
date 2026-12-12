#!/usr/bin/env bash
# make_board_data.sh — regenerate the LazyLR board data sets board/lazylr/data/{short,long}.
#   short: T = 64 tokens (4 kernel calls; the co-simulation set), long: T = 256 tokens (16 calls)
# Inputs and goldens come from gen_data.py; o_ref.bin (the kernel's expected output, bit-exact) is the g++ C-sim of
# the kernel sources (csim.sh). Needs Python 3 + NumPy and the Vitis HLS 2023.1 headers
# (source <Vitis_HLS>/2023.1/settings64.sh first).
set -euo pipefail
H="$(cd "$(dirname "$0")" && pwd)"
D="$H/../../board/lazylr/data"
for s in short:64 long:256; do
  n=${s%%:*}; t=${s##*:}
  python3 "$H/gen_data.py" "$D/$n" --T "$t" --tauspan 8
  rm -f "$D/$n/o_ref.bin"
  "$H/csim.sh" "$D/$n"
  cp "$H/build/o_csim.bin" "$D/$n/o_ref.bin"
done
