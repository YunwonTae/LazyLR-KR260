# LazyLR on the AMD Kria KR260

**LazyLR** (lazy commits + low-rank reads) speeds up bandwidth-bound decoding of delta-rule / state-space
recurrent layers. Instead of reading and rewriting the whole recurrent state for every token (eager decode), it:
- answers each token from a rank-R copy of the state plus a short exact correction over recent tokens;
- commits a window of tokens to the full state only once every M tokens.

This repository contains:
- an FPGA implementation for one Mamba2-780M head shape (state 64 × 128, rank 16, window 16);
- the eager baseline it is compared against, on the same platform;
- prebuilt KR260 bitstreams, host scripts and test data;
- the full HLS / Vivado flow to rebuild them.

## Results

Kernel time per token per head (16 heads streamed); details in [RESULTS.md](RESULTS.md).

| design | fits KR260 | kernel clock | cycles / token-head | µs / token-head | vs eager INT12 | vs eager BF16 |
|---|---|---|---|---|---|---|
| eager, BF16 state | yes | 200 MHz | 358.0 | 1.790 | 0.82× | 1.00× |
| eager, INT12 state | yes | 200 MHz | 294.3 | 1.472 | 1.00× | 1.22× |
| **LazyLR** | **yes** (LUT 88.8 %) | **180 MHz** | **231.5** | **1.286** | **1.14×** | **1.39×** |

- **Sources:**
  - cycles: Vitis HLS C/RTL co-simulation (ideal memory) or the DDR bound, whichever is larger;
  - clocks and area: Vivado post-route results of the full KR260 design;
  - LazyLR's RTL output is bit-exact against its C model in co-simulation.
- **Clock:** LazyLR takes 1.27× fewer cycles than eager INT12. It runs at 180 MHz because 200 MHz does not close
  timing (routing congestion at 89 % LUT).
- **On the board** (KR260, measured): LazyLR takes 252.3 cycles = **1.402 µs** per token-head. Eager INT12
  takes 3.551 µs and eager BF16 4.436 µs, so LazyLR is **2.53× / 3.17×** faster in time. Real DDR makes eager
  2.4–2.8× slower than its co-simulation, while LazyLR stays within 9 % ([RESULTS.md](RESULTS.md#board-measurements),
  [`results/board.csv`](results/board.csv)).
- **Qwen3.5-0.8B:** the same approach does not fit the KR260. The commit engine alone needs 178 % of the device's
  LUTs ([RESULTS.md](RESULTS.md#qwen35-08b-does-not-fit)).

## Quick start: run on a KR260

Requirements: a KR260 with Kria-PYNQ (PYNQ 3.x, Ubuntu 22.04). Nothing needs to be built.

```bash
scp -r board xilinx@<kr260-ip>:~/lazylr_board          # keep the directory layout
ssh xilinx@<kr260-ip>
cd ~/lazylr_board/lazylr      && sudo -E python3 run.py --data data/short --reps 1
                                 sudo -E python3 run.py --data data/long  --reps 3
cd ~/lazylr_board/eager_int12 && sudo -E python3 run.py                              # expect "PASS"
cd ~/lazylr_board/eager_bf16  && sudo -E python3 run.py
```

Each run:
1. compares every output with the kernel's C model;
2. reads the kernel cycles from a hardware timer;
3. prints cycles and µs per token-head;
4. writes a CSV.

See [board/README.md](board/README.md) for the expected numbers, output columns and troubleshooting.

## Check without a board

With Vitis HLS 2023.1 installed (for its C headers), Python 3 + NumPy and g++:

```bash
source <Xilinx>/Vitis_HLS/2023.1/settings64.sh
hw/lazylr/csim.sh              # C simulation of the LazyLR kernel: PASS, identical to the shipped reference output
hw/eager/csim.sh               # eager kernel, INT12 and BF16: bit-exact against the reference model
tests/test_lazylr_host.sh      # board host scripts against the kernels' C models
tests/test_eager_host.sh
```

## Rebuild

[hw/README.md](hw/README.md) covers:
- data generation;
- HLS synthesis and co-simulation;
- the KR260 block design and bitstreams (Vitis HLS and Vivado 2023.1).

## Repository layout

| path | content |
|---|---|
| [`board/`](board/) | prebuilt KR260 packages: `lazylr/`, `eager_int12/`, `eager_bf16/`, shared host code in `common/` |
| [`hw/lazylr/`](hw/lazylr/) | LazyLR kernel (HLS C++), testbench, data generator, build scripts |
| [`hw/eager/`](hw/eager/) | eager baseline kernel, testbench, reference model, build scripts |
| [`hw/golden/`](hw/golden/) | NumPy reference model of eager and LazyLR decode with low-bit arithmetic |
| [`hw/vivado/`](hw/vivado/) | KR260 block design, bitstream build, report parsing |
| [`tests/`](tests/) | off-board tests of the board host scripts |
| [`results/`](results/) | result tables (CSV) and the end-to-end projection script |
| [RESULTS.md](RESULTS.md) | results, design notes, timing closure, Qwen feasibility |
| [LICENSE](LICENSE) | MIT license |

## License

[MIT](LICENSE). The bitstreams in [`board/`](board/) are built with AMD Vitis HLS and Vivado 2023.1 and contain AMD
IP (Zynq UltraScale+ PS, SmartConnect, AXI Timer, Clocking Wizard). That IP stays under AMD's own license terms.
