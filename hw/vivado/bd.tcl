# bd.tcl — KR260 block design around one Vitis HLS kernel, then synth / impl / bitstream / exports.
#
#   vivado -mode batch -source bd.tcl -tclargs <ip_repo_dir> <top> <name> <out_dir> [jobs] [pl_mhz] [kclk_mhz]
#   (normally called through run_bd.sh)
#
#   ip_repo_dir : directory holding the HLS-exported IP (e.g. <prj>/sol1/impl/ip, or an unzipped ip_catalog zip)
#   top         : HLS top function name (= IP name)
#   name        : output base name: <out_dir>/<name>.bit, <name>.hwh, <name>.xsa
#   out_dir     : output directory (the Vivado project goes to <out_dir>/proj)
#   jobs        : parallel Vivado jobs (default 8)
#   pl_mhz      : PS pl_clk0 request (default 200; the PS divider gives 1000 MHz / n: 200, 166.665, ...)
#   kclk_mhz    : optional kernel clock from a PL MMCM (e.g. 180), see kclk below
# env SYNTH_STRATEGY / IMPL_STRATEGY: Vivado run strategies (default: Vivado defaults), e.g.
#   SYNTH_STRATEGY=Flow_AlternateRoutability IMPL_STRATEGY=Performance_ExplorePostRoutePhysOpt
#
# Block design (cell names are fixed so the host helper can rely on them):
#   ps     zynq_ultra_ps_e, KR260 SOM board preset; S_AXI_HP0..HP3_FPD at 128 bit; pl_clk0 = pl_mhz (200 MHz)
#   kernel the HLS IP; m_axi_gmem<i> -> S_AXI_HP<i>_FPD directly (one bundle per HP port, no interconnect);
#          s_axi_control on M_AXI_HPM0_FPD
#   timer  axi_timer on M_AXI_HPM0_FPD; host runs it as a free-running 64-bit cascade counter on the kernel clock;
#          capturetrig0 <- kernel/interrupt (ap_done), so the done time is latched in hardware
#   rst_pl0 proc_sys_reset, axi_smc SmartConnect (1 x 2) for the control path
#   kclk   (only if kclk_mhz is given) clk_wiz MMCM pl_clk0 -> kclk_mhz; the kernel, timer, SmartConnect, HPM0 and
#          HP0..3 PS-side ports all run on kclk (the PS PL0 divider only reaches 1000 MHz / n = 200, 166.7, ...);
#          rst_pl0 is held until the MMCM locks. Without kclk_mhz everything runs on pl_clk0.
# Reports: <out_dir>/reports/{utilization.rpt,utilization_hier.rpt,timing_summary.rpt,route_status.rpt,impl_stats.txt}
if {[llength $argv] < 4} { error "usage: -tclargs <ip_repo_dir> <top> <name> <out_dir> \[jobs\] \[pl_mhz\] \[kclk_mhz\]" }
lassign $argv ip_repo top name out_dir jobs pl_mhz kclk_mhz
if {$jobs eq ""} { set jobs 8 }
if {$pl_mhz eq ""} { set pl_mhz 200 }
set ip_repo [file normalize $ip_repo]
set out_dir [file normalize $out_dir]
file mkdir $out_dir $out_dir/reports
set part xck26-sfvc784-2LV-c
set bd system

create_project -force $name $out_dir/proj -part $part
set_property board_part xilinx.com:kr260_som:part0:1.1 [current_project]
set_property ip_repo_paths [list $ip_repo] [current_project]
update_ip_catalog -rebuild

create_bd_design $bd
# --- PS -------------------------------------------------------------------------------------------------------
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e ps]
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} $ps
# --- kernel ---------------------------------------------------------------------------------------------------
set defs [get_ipdefs -all -filter "NAME == $top"]
if {[llength $defs] == 0} { error "no IP named $top in $ip_repo" }
set vlnv [lindex [lsort $defs] end]
puts "BD: kernel IP $vlnv"
set k [create_bd_cell -type ip -vlnv $vlnv kernel]
set nports 0
for {set i 0} {$i < 4} {incr i} {
  if {[llength [get_bd_intf_pins -quiet kernel/m_axi_gmem$i]]} { incr nports } else { break }
}
puts "BD: kernel has $nports m_axi bundles gmem0..gmem[expr {$nports-1}]"
set cfg [list CONFIG.PSU__USE__M_AXI_GP0 1 CONFIG.PSU__USE__M_AXI_GP1 0 CONFIG.PSU__USE__M_AXI_GP2 0 \
             CONFIG.PSU__FPGA_PL0_ENABLE 1 CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ $pl_mhz]
for {set i 0} {$i < 4} {incr i} {
  set gp [expr {$i + 2}]
  if {$i < $nports} {
    lappend cfg CONFIG.PSU__USE__S_AXI_GP$gp 1 CONFIG.PSU__SAXIGP${gp}__DATA_WIDTH 128
  } else {
    lappend cfg CONFIG.PSU__USE__S_AXI_GP$gp 0
  }
}
set_property -dict $cfg $ps
puts "BD: PL0 actual MHz = [get_property CONFIG.PSU__CRL_APB__PL0_REF_CTRL__ACT_FREQMHZ $ps]"
# --- timer ----------------------------------------------------------------------------------------------------
set tm [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_timer timer]
# --- clock, reset, AXI-Lite control (explicit, no automation: deterministic cell names) ------------------------
set clk [get_bd_pins ps/pl_clk0]
set rst [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset rst_pl0]
if {$kclk_mhz ne ""} {
  set cw [create_bd_cell -type ip -vlnv xilinx.com:ip:clk_wiz kclk]
  set_property -dict [list CONFIG.PRIM_IN_FREQ [get_property CONFIG.PSU__CRL_APB__PL0_REF_CTRL__ACT_FREQMHZ $ps] \
      CONFIG.PRIM_SOURCE Global_buffer CONFIG.USE_RESET false CONFIG.USE_LOCKED true \
      CONFIG.CLKOUT1_REQUESTED_OUT_FREQ $kclk_mhz] $cw
  connect_bd_net $clk [get_bd_pins kclk/clk_in1]
  connect_bd_net [get_bd_pins kclk/locked] [get_bd_pins rst_pl0/dcm_locked]
  set clk [get_bd_pins kclk/clk_out1]
  puts "BD: kernel clock = MMCM kclk/clk_out1, requested $kclk_mhz MHz"
}
connect_bd_net $clk [get_bd_pins rst_pl0/slowest_sync_clk]
connect_bd_net [get_bd_pins ps/pl_resetn0] [get_bd_pins rst_pl0/ext_reset_in]
set smc [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect axi_smc]
set_property -dict [list CONFIG.NUM_SI 1 CONFIG.NUM_MI 2] $smc
connect_bd_net $clk [get_bd_pins axi_smc/aclk]
connect_bd_net [get_bd_pins rst_pl0/interconnect_aresetn] [get_bd_pins axi_smc/aresetn]
connect_bd_intf_net [get_bd_intf_pins ps/M_AXI_HPM0_FPD] [get_bd_intf_pins axi_smc/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_smc/M00_AXI] [get_bd_intf_pins kernel/s_axi_control]
connect_bd_intf_net [get_bd_intf_pins axi_smc/M01_AXI] [get_bd_intf_pins timer/S_AXI]
foreach p {kernel/ap_clk ps/maxihpm0_fpd_aclk timer/s_axi_aclk} { connect_bd_net $clk [get_bd_pins $p] }
connect_bd_net [get_bd_pins rst_pl0/peripheral_aresetn] [get_bd_pins kernel/ap_rst_n] [get_bd_pins timer/s_axi_aresetn]
# --- data path: gmem<i> -> HP<i> directly ---------------------------------------------------------------------
for {set i 0} {$i < $nports} {incr i} {
  connect_bd_intf_net [get_bd_intf_pins kernel/m_axi_gmem$i] [get_bd_intf_pins ps/S_AXI_HP${i}_FPD]
  connect_bd_net $clk [get_bd_pins ps/saxihp${i}_fpd_aclk]
}
# kernel done -> timer capture input 0 (hardware timestamp of ap_done)
if {[llength [get_bd_pins -quiet kernel/interrupt]]} {
  connect_bd_net [get_bd_pins kernel/interrupt] [get_bd_pins timer/capturetrig0]
}
assign_bd_address
validate_bd_design
save_bd_design
puts "BD: address map"
foreach s [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps/Data]] {
  puts "  [get_property NAME $s] offset [get_property OFFSET $s] range [get_property RANGE $s]"
}
# --- synth / impl / bitstream ---------------------------------------------------------------------------------
set bdfile [get_files $bd.bd]
generate_target all $bdfile
make_wrapper -files $bdfile -top
add_files -norecurse [glob $out_dir/proj/$name.gen/sources_1/bd/$bd/hdl/${bd}_wrapper.v]
set_property top ${bd}_wrapper [current_fileset]
update_compile_order -fileset sources_1
set synth_strat [expr {[info exists ::env(SYNTH_STRATEGY)] ? $::env(SYNTH_STRATEGY) : ""}]
set impl_strat [expr {[info exists ::env(IMPL_STRATEGY)] ? $::env(IMPL_STRATEGY) : ""}]
if {$synth_strat ne ""} {
  set_property strategy $synth_strat [get_runs synth_1]
  # the kernel is synthesized in its own out-of-context IP run: apply the strategy there too
  catch {create_ip_run $bdfile}
  foreach sr [get_runs -filter {IS_SYNTHESIS}] { catch {set_property strategy $synth_strat $sr} }
}
if {$impl_strat ne ""} { set_property strategy $impl_strat [get_runs impl_1] }
puts "BD: synth strategy [get_property strategy [get_runs synth_1]], impl strategy [get_property strategy [get_runs impl_1]]"
launch_runs synth_1 -jobs $jobs
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} { error "synth_1 failed" }
launch_runs impl_1 -to_step write_bitstream -jobs $jobs
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} { error "impl_1 failed" }
# --- exports and reports --------------------------------------------------------------------------------------
open_run impl_1
report_utilization -file $out_dir/reports/utilization.rpt
report_utilization -hierarchical -hierarchical_depth 2 -file $out_dir/reports/utilization_hier.rpt
report_timing_summary -max_paths 10 -file $out_dir/reports/timing_summary.rpt
report_route_status -file $out_dir/reports/route_status.rpt
set r [get_runs impl_1]
set fh [open $out_dir/reports/impl_stats.txt w]
puts $fh "name $name"
puts $fh "top $top"
puts $fh "part $part"
puts $fh "pl_clk_mhz_requested $pl_mhz"
puts $fh "pl_clk_mhz_actual [get_property CONFIG.PSU__CRL_APB__PL0_REF_CTRL__ACT_FREQMHZ [get_bd_cells ps]]"
if {$kclk_mhz ne ""} {
  set kc [get_clocks -quiet -of_objects [get_pins -quiet -hier -filter {NAME =~ */kernel/ap_clk}]]
  if {[llength $kc] != 1} { set kc [get_clocks clk_out1*] }
  set cwc [get_bd_cells kclk]
  set kf [expr {[get_property CONFIG.PRIM_IN_FREQ $cwc] * [get_property CONFIG.MMCM_CLKFBOUT_MULT_F $cwc] /
                ([get_property CONFIG.MMCM_DIVCLK_DIVIDE $cwc] * [get_property CONFIG.MMCM_CLKOUT0_DIVIDE_F $cwc])}]
  puts $fh "kernel_clk_mhz [format %.6f $kf]"
  puts $fh "kernel_clk_source mmcm"
  puts $fh "period_ns [get_property PERIOD $kc]"
} else {
  puts $fh "kernel_clk_mhz [get_property CONFIG.PSU__CRL_APB__PL0_REF_CTRL__ACT_FREQMHZ [get_bd_cells ps]]"
  puts $fh "kernel_clk_source pl_clk0"
  puts $fh "period_ns [get_property PERIOD [get_clocks clk_pl_0]]"
}
puts $fh "synth_strategy [get_property strategy [get_runs synth_1]]"
puts $fh "impl_strategy [get_property strategy $r]"
puts $fh "WNS [get_property STATS.WNS $r]"
puts $fh "TNS [get_property STATS.TNS $r]"
puts $fh "WHS [get_property STATS.WHS $r]"
puts $fh "THS [get_property STATS.THS $r]"
close $fh
set bit [glob [get_property DIRECTORY $r]/*.bit]
file copy -force $bit $out_dir/$name.bit
set hwh [glob $out_dir/proj/$name.gen/sources_1/bd/$bd/hw_handoff/$bd.hwh]
file copy -force $hwh $out_dir/$name.hwh
write_hw_platform -fixed -include_bit -force -file $out_dir/$name.xsa
puts "BD: done -> $out_dir/$name.bit $out_dir/$name.hwh $out_dir/$name.xsa"
