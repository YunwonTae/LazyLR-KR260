# hls.tcl — Vitis HLS 2023.1 build of the eager baseline kernel (top eager_v3) for the Mamba-2 head
# (DV 64, DK 128, no erase), state in DDR as INT12g32 or BF16.
#
#   cd <work dir> && EAGER_FMT=int12 vitis_hls -f <repo>/hw/eager/hls.tcl
#
# env:
#   EAGER_FMT    int12 | bf16                               (default int12)
#   EAGER_STEPS  any of: csim csynth cosim export          (default "csynth export"; csynth always runs)
#   EAGER_PRJ    project directory (default prj_eager_<fmt>)
#   EAGER_DATA   test set for csim / cosim, made by eager_golden.py gen (e.g. csim.sh leaves one in build/data_<fmt>)
#   EAGER_NTOK   tokens per call in csim / cosim (default 8)
# export writes <EAGER_PRJ>/eager_v3.zip (IP catalog), the input of hw/vivado/run_bd.sh.
set here [file normalize [file dirname [info script]]]
set fmt   [expr {[info exists ::env(EAGER_FMT)]   ? $::env(EAGER_FMT)   : "int12"}]
set steps [expr {[info exists ::env(EAGER_STEPS)] ? $::env(EAGER_STEPS) : "csynth export"}]
set prj   [expr {[info exists ::env(EAGER_PRJ)]   ? $::env(EAGER_PRJ)   : "prj_eager_$fmt"}]
set ntok  [expr {[info exists ::env(EAGER_NTOK)]  ? $::env(EAGER_NTOK)  : 8}]
switch $fmt {
    int12 { set defs "-DERASE=0 -DGDN_DV=64 -DSFMT=1" }
    bf16  { set defs "-DERASE=0 -DGDN_DV=64 -DSFMT=0" }
    default { error "EAGER_FMT must be int12 or bf16" }
}
open_project -reset $prj
set_top eager_v3
add_files $here/src/eager_v3.cpp -cflags $defs
add_files -tb $here/tb/tb_eager.cpp -cflags $defs
open_solution -reset sol1 -flow_target vivado
set_part xck26-sfvc784-2LV-c
create_clock -period 5
set_clock_uncertainty 2.0
if {[lsearch $steps csim] >= 0 || [lsearch $steps cosim] >= 0} {
    if {![info exists ::env(EAGER_DATA)]} { error "set EAGER_DATA for csim / cosim" }
    set data [file normalize $::env(EAGER_DATA)]
    file mkdir $prj/out
}
if {[lsearch $steps csim] >= 0} { csim_design -argv "$data [file normalize $prj/out] $ntok" }
csynth_design
if {[lsearch $steps cosim] >= 0} { cosim_design -rtl verilog -argv "$data [file normalize $prj/out] $ntok" }
if {[lsearch $steps export] >= 0} {
    export_design -rtl verilog -format ip_catalog -output $prj/eager_v3.zip -vendor ucieecs298 -library hls -version 1.0 -display_name "eager_v3 $fmt"
}
exit
