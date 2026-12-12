# hls.tcl — Vitis HLS 2023.1 build of the LazyLR kernel in its KR260 board configuration
# (Mamba-2 head: DK 128, DV 64, rank 16, window 16; 256-MAC commit engine; window closes in the first 8 tokens).
#
#   cd <work dir> && vitis_hls -f <repo>/hw/lazylr/hls.tcl
#
# env (all optional):
#   LZ_STEPS  any of: csim csynth cosim export      (default "csynth export"; cosim / export without csynth
#             reopen the existing project)
#   LZ_PRJ    project directory, relative to the current directory (default prj_lazylr)
#   LZ_DATA   test set for csim / cosim (default <repo>/board/lazylr/data/short: 4 calls x 16 tokens x 16 heads)
#   LZ_TRACE  co-sim trace level (default none)
# export writes <LZ_PRJ>/lazylr.zip (IP catalog), the input of hw/vivado/run_bd.sh.
# Run times: csynth + export ~5 min, co-sim ~1 h.
set here [file normalize [file dirname [info script]]]
set prj   [expr {[info exists ::env(LZ_PRJ)]   ? $::env(LZ_PRJ)   : "prj_lazylr"}]
set steps [expr {[info exists ::env(LZ_STEPS)] ? $::env(LZ_STEPS) : "csynth export"}]
set data  [expr {[info exists ::env(LZ_DATA)]  ? $::env(LZ_DATA)  : "$here/../../board/lazylr/data/short"}]
set trace [expr {[info exists ::env(LZ_TRACE)] ? $::env(LZ_TRACE) : "none"}]
# board configuration (must match board/lazylr/data and the shipped bitstream)
set cfl "-I$here/src -DLZ_CFG=5 -DLZ_P=256 -DC4_CL=2 -DLZ_TAUSPAN=8"
set fresh [expr {[lsearch $steps csynth] >= 0}]
if {$fresh} { open_project -reset $prj } else { open_project $prj }
set_top lazylr
add_files $here/src/lazylr.cpp -cflags $cfl
add_files $here/src/token_core.cpp -cflags $cfl
add_files $here/src/commit_core.cpp -cflags $cfl
add_files -tb $here/tb/tb_lazylr.cpp -cflags $cfl
if {$fresh} { open_solution -reset sol1 -flow_target vivado } else { open_solution sol1 -flow_target vivado }
set_part xck26-sfvc784-2LV-c
create_clock -period 5
set_clock_uncertainty 1.6
# depth of the scalar FIFOs of DATAFLOW regions: with the automatic depth (5) the S_c write pointer FIFO let at most
# 7 commit groups into the commit pipeline (co-sim 255 -> 231.5 cycles per token-head with depth 16)
if {$fresh} { config_dataflow -scalar_fifo_depth 16 }
if {[lsearch $steps csim] >= 0}   { csim_design -argv $data }
if {[lsearch $steps csynth] >= 0} { csynth_design }
if {[lsearch $steps cosim] >= 0}  { cosim_design -argv $data -trace_level $trace }
if {[lsearch $steps export] >= 0} {
    export_design -flow none -format ip_catalog -output $prj/lazylr.zip -ipname lazylr -vendor ucieecs298 -library hls -version 1.0
}
exit
