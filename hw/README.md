# Hardware sources and build flow

Everything needed to regenerate the board data, simulate both kernels, and rebuild the bitstreams in `board/`.

| directory | content |
|---|---|
| `lazylr/src/` | LazyLR kernel (top `lazylr`): `lazylr.cpp` (top, AXI bundles), `token_core.*` (token engine), `commit_core.*` (commit engine), `lazylr_if.h` (shared types, commit schedule), `lazylr_cfg.h` (build knobs) |
| `lazylr/tb/` | C-sim / co-sim testbench |
| `lazylr/gen_data.py` | test data + INT16 / FP32 goldens (uses `golden/lowbit_core.py`) |
| `lazylr/hls.tcl`, `csim.sh`, `make_board_data.sh` | HLS build, fast g++ C-sim, board data regeneration |
| `eager/src/`, `eager/tb/` | eager baseline kernel (top `eager_v3`) and its testbench |
| `eager/eager_golden.py` | bit-level reference model, test data generator |
| `eager/hls.tcl`, `csim.sh`, `make_board_data.py` | HLS build, fast g++ C-sim, board data regeneration |
| `golden/lowbit_core.py` | NumPy reference model of eager and LazyLR decode with low-bit arithmetic |
| `vivado/` | KR260 block design + bitstream (`run_bd.sh` → `bd.tcl`), report parser, register-map extractor |

## Requirements

- AMD Vitis HLS 2023.1 and Vivado 2023.1 with the KR260 board files (`xilinx.com:kr260_som:part0:1.1`).
- g++ (C++14), Python 3 with NumPy.
- About 32 GB of RAM for a Vivado build.

Source the tool settings first; the scripts contain no installation paths:

```bash
source <Xilinx>/Vitis_HLS/2023.1/settings64.sh     # C-sim, HLS (sets XILINX_HLS)
source <Xilinx>/Vivado/2023.1/settings64.sh        # bitstreams
```

## Quick checks (minutes, no Vivado)

```bash
hw/lazylr/csim.sh                        # C-sim on board/lazylr/data/short: PASS, outputs identical to o_ref.bin
hw/lazylr/csim.sh board/lazylr/data/long
hw/eager/csim.sh                         # INT12 and BF16: bit-exact against the reference model
tests/test_lazylr_host.sh                # board/lazylr/run.py against the C model: bit-exact on both data sets
tests/test_eager_host.sh                 # board/eager_*/run.py --emulate against the C model: PASS
```

## Regenerate the board data

```bash
hw/lazylr/make_board_data.sh             # board/lazylr/data/{short,long} (inputs, goldens, o_ref.bin)
python3 hw/eager/make_board_data.py      # board/eager_{int12,bf16}/data/{cosim8,long64}
```

Both generators are deterministic. Regenerating gives files identical to the shipped ones.

## Rebuild LazyLR

```bash
mkdir -p work && cd work
vitis_hls -f ../hw/lazylr/hls.tcl                                  # csynth + IP export, ~5 min -> prj_lazylr/lazylr.zip
LZ_STEPS=cosim vitis_hls -f ../hw/lazylr/hls.tcl                   # optional: co-sim of board/lazylr/data/short, ~1 h
../hw/vivado/run_bd.sh prj_lazylr/lazylr.zip lazylr m_v4 build_m_v4 4 200 180    # bitstream at 180 MHz, ~2.5 h
```

- **Board configuration:** the build is fixed in `hls.tcl`:
  - flags `-DLZ_CFG=5 -DLZ_P=256 -DC4_CL=2 -DLZ_TAUSPAN=8`;
  - 5 ns target with 1.6 ns HLS clock uncertainty;
  - `config_dataflow -scalar_fifo_depth 16`.
- **`run_bd.sh` arguments:** IP, top, output name, output directory, Vivado jobs, pl_clk0 MHz, and the optional
  MMCM kernel clock in MHz. It writes:
  - `<name>.bit`, `.hwh`, `.xsa`;
  - `<name>_regs.json` (register map + kernel clock);
  - `<name>_impl.csv` and `reports/`.
- **166.7 MHz fallback:** `run_bd.sh ... 4 166.67` (pl_clk0 only, no MMCM argument). 200 MHz (`... 4 200`) does not
  meet timing.
- **Equivalence check:** csynth of these sources gives the same RTL as the shipped bitstream (all 309 Verilog
  files). The only differences are the source line numbers that HLS embeds in signal and loop names.

## Rebuild the eager baselines

```bash
cd work
EAGER_FMT=int12 vitis_hls -f ../hw/eager/hls.tcl                   # -> prj_eager_int12/eager_v3.zip, ~2 min
EAGER_FMT=bf16  vitis_hls -f ../hw/eager/hls.tcl                   # -> prj_eager_bf16/eager_v3.zip
SYNTH_STRATEGY=Flow_AlternateRoutability IMPL_STRATEGY=Performance_ExplorePostRoutePhysOpt \
  ../hw/vivado/run_bd.sh prj_eager_int12/eager_v3.zip eager_v3 m_eager_int12 build_eager_int12 4 200
IMPL_STRATEGY=Performance_ExplorePostRoutePhysOpt \
  ../hw/vivado/run_bd.sh prj_eager_bf16/eager_v3.zip eager_v3 m_eager_bf16 build_eager_bf16 4 200
```

- **Strategies:** the shipped eager bitstreams were built with these strategies; the defaults do not meet 5 ns.
- **Co-simulation:**
  - `hw/eager/csim.sh` leaves a test set in `hw/eager/build/data_<fmt>`;
  - run `EAGER_STEPS="csynth cosim" EAGER_DATA=<that dir> vitis_hls -f ../hw/eager/hls.tcl`.
- **INT12 equivalence check:** csynth of this source gives the shipped RTL. The only differences are line-number
  signal names and a simulation-only deadlock detector in the shipped IP.
- **BF16:** the shipped bitstream was compiled from an earlier revision of `eager_v3.cpp` that computes the same
  function (C-sim outputs byte-identical). Rebuilding from this source gives slightly smaller quantizers.
