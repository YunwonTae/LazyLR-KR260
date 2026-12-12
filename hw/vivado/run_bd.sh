#!/usr/bin/env bash
# run_bd.sh — HLS IP -> KR260 bitstream + .hwh + .xsa + reports + <name>_impl.csv + <name>_regs.json.
#   usage: hw/vivado/run_bd.sh <ip_zip_or_dir> <top> <name> <out_dir> [jobs] [pl_mhz] [kclk_mhz]
#   e.g.   hw/vivado/run_bd.sh prj_lazylr/lazylr.zip lazylr m_v4 build_m_v4 4 200 180
# The IP may be the .zip written by export_design -format ip_catalog (unzipped to <out_dir>/ip) or an IP directory.
# Needs Vivado 2023.1 on PATH (source <Vivado>/2023.1/settings64.sh). Env SYNTH_STRATEGY / IMPL_STRATEGY: see bd.tcl.
set -euo pipefail
H="$(cd "$(dirname "$0")" && pwd)"
ip="$1"; top="$2"; name="$3"; out="$4"; jobs="${5:-8}"; mhz="${6:-200}"; kmhz="${7:-}"
command -v vivado >/dev/null || { echo "vivado not found: source <Vivado>/2023.1/settings64.sh first" >&2; exit 2; }
mkdir -p "$out"; out="$(cd "$out" && pwd)"
if [[ "$ip" == *.zip ]]; then rm -rf "$out/ip"; mkdir -p "$out/ip"; unzip -q -o "$ip" -d "$out/ip"; ip="$out/ip"; fi
ip="$(cd "$ip" && pwd)"
cd "$out"
vivado -mode batch -nojournal -log "$out/vivado_bd.log" -source "$H/bd.tcl" -tclargs "$ip" "$top" "$name" "$out" "$jobs" "$mhz" $kmhz
python3 "$H/parse_reports.py" "$out"
python3 "$H/make_regs.py" "$ip" "$top" "$out/${name}_regs.json"
# record the kernel clock (MMCM or pl_clk0) in regs.json; the host computes time at this clock
python3 - "$out/reports/impl_stats.txt" "$out/${name}_regs.json" <<'PY'
import json, sys
st = dict(l.split(None, 1) for l in open(sys.argv[1]) if l.strip())
r = json.load(open(sys.argv[2]))
r['kernel_clk_mhz'] = float(st['kernel_clk_mhz']); r['kernel_clk_source'] = st['kernel_clk_source'].strip()
r['pl_clk0_mhz'] = float(st['pl_clk_mhz_actual'])
json.dump(r, open(sys.argv[2], 'w'), indent=1)
PY
echo "run_bd.sh: OK $out/$name.bit"
