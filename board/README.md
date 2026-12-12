# Running on the KR260

Three prebuilt packages for the AMD Kria KR260 with Kria-PYNQ (PYNQ 3.x on Ubuntu 22.04). Each package holds a
bitstream, its `.hwh`, a register map, test data with expected outputs, and a `run.py`.

| package | kernel | kernel clock | expected cycles / token-head | expected µs / token-head |
|---|---|---|---|---|
| `lazylr/` | LazyLR, Mamba-2 head | 179.998 MHz (PL MMCM) | 231.5 (co-sim) | 1.286 |
| `eager_int12/` | eager, INT12g32 state | 199.998 MHz | 294.3 (co-sim; DDR bound 283.3) | 1.472 |
| `eager_bf16/` | eager, BF16 state | 199.998 MHz | 317.9 (co-sim); DDR bound 358.0 | 1.59–1.79 |

Co-simulation uses an ideal memory. On the board, expect a number near max(co-sim, DDR bound) or somewhat above it.

## Setup

Copy the whole `board/` directory to the board, keeping the layout. `common/` must sit next to the packages.

```bash
scp -r board xilinx@<kr260-ip>:~/lazylr_board
ssh xilinx@<kr260-ip>
cd ~/lazylr_board
```

Run the scripts as root with the PYNQ environment: `sudo -E python3 ...`, or as the `xilinx` user inside the PYNQ
virtual environment. They need NumPy and under 4 MiB of CMA each.

## Run

```bash
# 1. LazyLR: the co-simulation set first (4 calls), then 16 calls x 3 repetitions
cd ~/lazylr_board/lazylr
sudo -E python3 run.py --data data/short --reps 1
sudo -E python3 run.py --data data/long  --reps 3

# 2. eager baselines (data/cosim8 and data/long64, 5 calls each)
cd ~/lazylr_board/eager_int12 && sudo -E python3 run.py
cd ~/lazylr_board/eager_bf16  && sudo -E python3 run.py
```

Each script:
1. loads the overlay;
2. allocates the DDR buffers and fills them exactly as the HLS testbench does;
3. runs the kernel;
4. reads the cycle count from an AXI Timer that latches `ap_done` in hardware;
5. checks every output.

For each package, look for these lines:

- **LazyLR:**
  - `vs C-model reference` and `vs FP32 golden`: the output check of each repetition;
  - `repetitions bit-identical`: whether repeated runs give the same outputs;
  - `SUMMARY m_v4 steady cycles/token/head ...` — steady state = calls 1..N-1; call 0 is a warm-up with short first
    windows;
  - the speed-up vs eager in time and in cycles, against the eager co-sim / DDR-model numbers and against the eager
    numbers measured on the board ([../results/board.csv](../results/board.csv)). The time comparison assumes eager
    at 200 MHz.
  - `--timing-only` measures and prints the cycles only and skips the output checks; its CSV leaves the check
    columns empty.
- **eager:**
  - `o mismatches 0/...`, `state mismatches 0 -> PASS` (bit-exact against the reference model);
  - the cycles per token-head of each data set. `long64` has the least per-call overhead.

## Output files

All rows carry `source = board`.

`lazylr/m_v4_board_<set>.csv` (one row per call):

| column | meaning |
|---|---|
| `cycles` | kernel cycles of the call (timer capture), at the kernel clock |
| `cycles_per_token_head` | `cycles / (16 tokens × 16 heads)` |
| `us_per_token_head` | at the kernel clock `f_mhz` (from `m_v4_regs.json`, scaled by the live pl_clk0) |
| `start_overhead_cycles` | median timer-read + AXI-Lite write round trip (included in `cycles`, tens of cycles) |
| `err32_max`, `ok_fp32_golden` | accuracy against the FP32-MAC golden |
| `ref_mismatches` | output words that differ from the C model (`o_ref.bin`); 0 = bit-exact |

`eager_<fmt>/m_eager_<fmt>_board.csv` (one row per call): `cycles`, `cycles_per_token_head`, `us_per_token_head`,
`o_mismatch_vs_hw_model`, `state_byte_mismatch` (0 = bit-exact), `ok`, `start_overhead_cycles`, `pl_clk_mhz`.

## Package contents

| file | content |
|---|---|
| `<name>.bit`, `<name>.hwh` | bitstream and hardware handoff (same base name; PYNQ needs both) |
| `<name>_regs.json` | kernel register map from the HLS driver header. For LazyLR it also records the kernel clock: `kernel_clk_mhz`, `kernel_clk_source`, `pl_clk0_mhz` |
| `run.py` | host script for the package; shared logic in `common/` (`kr260.py`, `lazylr_run.py`, `eager_run.py`) |
| `lazylr/data/{short,long}/` | T = 64 / 256 tokens × 16 heads (see the table below) |
| `lazylr/fallback_166mhz/` | the same kernel built at 166.665 MHz on pl_clk0 (no MMCM), timing met |
| `eager_*/data/{cosim8,long64}/` | 16 heads × 8 / 64 tokens (see the table below) |

LazyLR data files are raw little-endian; H = 16 heads, TW = 11, FW = 96 words of 32 × uint16:

| file | dtype | shape | meaning |
|---|---|---|---|
| `cfg.txt` | text | 8 ints | H T DK DV R M ERASE call_len |
| `x.bin` | uint16 | [T][H][TW][32] | token records (INT16 q, k, v with power-of-two exponents, FP32 a, b) |
| `f0.bin` | uint16 | [H][FW][32] | initial factors B, Qb (BF16) |
| `s0.bin` | uint16 | [H][DV][DK] | initial checkpoint state S_c (BF16) |
| `o_ref.bin` | float32 | [T][H][DV] | kernel C-model output (the co-simulation reference) |
| `o32.bin`, `o16.bin` | float32 | [T][H][DV] | FP32-MAC and INT16-MAC goldens |
| `s16.bin`, `s32.bin` | float32 | [H][DV][DK] | final S_c of the goldens |
| `m.bin`, `meta.json` | | | correction length per (token, head); generator settings |

Eager data files:

| file | dtype | shape | meaning |
|---|---|---|---|
| `meta.bin` | int32 | [6] | H, DK, DV, T, ERASE, SFMT |
| `x.bin` | float32 | [T][16][322] | per token and head: C (q) [128], B (k) [128], x (v) [64], a, dt |
| `s0_0.bin` | uint16 | [16][64][128] | initial state (BF16 bits, or INT12 values sign-extended to 16 bit) |
| `s0_1.bin` | uint16 | [16][64][4] | INT12 group scales (BF16 bits); INT12 only |
| `o_hw.bin` | float32 | [T][16][64] | expected outputs (bit-exact) |
| `s_final.bin` | bytes | | expected final state (`s0_0` format, then `s0_1` for INT12) |

## Troubleshooting

- **`TimeoutError: kernel did not finish`:**
  - Check that the `.hwh` next to the `.bit` is the one from the same package.
  - Reload the overlay.
  - A hung m_axi transaction needs a power cycle.
- **`allocate` fails:** CMA is too small. Check `grep Cma /proc/meminfo`. Each package needs under 4 MiB.
- **`timing_source = timer-poll` (eager):** the hardware capture did not trigger. The cycles then include the poll
  latency, a few µs.
- **LazyLR prints `WARNING: pl_clk0 is ...`:** the MMCM expects a 200 MHz input. PYNQ sets pl_clk0 from the `.hwh`
  on download, so this should not happen. The script scales the kernel clock accordingly.
- **LazyLR `ref_mismatches > 0`:** the RTL was bit-exact with the C model in co-simulation. Compare the outputs,
  S_c and factor slots call by call to find the first call that differs. The buffers are non-cacheable and synced
  around every call.
- **Use the fallback bitstream** only if the 180 MHz one misbehaves. It has the same kernel IP and register map;
  expected 1.389 µs per token-head:

  ```bash
  cd ~/lazylr_board/lazylr
  sudo -E python3 run.py --bit fallback_166mhz/m_v4.bit --data data/long --reps 3 --out m_v4_166mhz_board_long.csv
  ```
- **Off-board check of the host scripts** (no board): `tests/test_lazylr_host.sh` and `tests/test_eager_host.sh`
  run them against the kernels' C models (see [../hw/README.md](../hw/README.md)).
