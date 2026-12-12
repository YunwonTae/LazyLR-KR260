# Results

LazyLR kernel for one Mamba2-780M recurrent head shape on the AMD Kria KR260 (xck26), compared with an eager
baseline on the same platform. Every number carries its source:

| tag | meaning |
|---|---|
| `cosim` | Vitis HLS 2023.1 C/RTL co-simulation (xsim) with an ideal AXI memory (fixed latency, no DDR refresh or contention) |
| `csim` | C simulation: outputs, accuracy, DDR byte counters |
| `csynth` | Vitis HLS synthesis estimate |
| `vivado-synth` | Vivado 2023.1 synthesis |
| `vivado-impl` | Vivado 2023.1 post-route result of the full KR260 block design (PS, SmartConnect, AXI timer, kernel) |
| `model` | arithmetic on the numbers above |
| `board` | measured on the KR260 with the packages in [board/](board/) (Kria-PYNQ, AXI Timer on the kernel clock) |

Tables: [`results/`](results/).

## Board measurements

All three kernels were run on a KR260 (Ubuntu 22.04, Kria-PYNQ) with the prebuilt packages in [`board/`](board/).
Kernel time per token per head, measured with an AXI Timer on the kernel clock. Source:
[`results/board.csv`](results/board.csv) [`board`].

| design | kernel clock | cycles / token-head | µs / token-head | vs eager INT12 (time) | vs eager BF16 (time) | board / co-sim cycles |
|---|---|---|---|---|---|---|
| eager BF16 | 200 MHz | 887.2 | 4.436 | 0.80× | 1.00× | 2.79× |
| eager INT12 | 200 MHz | 710.2 | 3.551 | 1.00× | 1.25× | 2.41× |
| **LazyLR** | **180 MHz** | **252.3** | **1.402** | **2.53×** | **3.17×** | **1.09×** |

- **Speed-up on the board:**
  - LazyLR is 2.53× faster in time than eager INT12 and 3.17× faster than eager BF16;
  - in cycles, 2.82× and 3.52×.
- **Board vs co-simulation:**
  - The eager kernels take 2.4–2.8× more cycles on the board than in co-simulation. Co-simulation uses an ideal
    memory, so it misses real DDR latency and bandwidth. Eager reads and writes the whole state every token, so it
    is hit hardest.
  - LazyLR moves 2.8–3.6× fewer DDR bytes per token-head and stays within 9 % of its co-simulated cycles.
  - The board gap is therefore larger than the co-simulation gap (1.14× / 1.39×, table below).
- **Measurement:**
  - eager: data set `long64` (64 tokens × 16 heads per call), the three repetitions whose `ap_done` was captured
    in hardware;
  - LazyLR: data set `long`, calls 1–15 of three repetitions of 16 calls (45 calls); per call 244–274
    cycles / token-head.
  - Each call's count includes part of the host's register round trip from Python (~5.4k cycles in full). That
    is a few % of a LazyLR call; eager `long64` calls are 11× longer.

## Summary

Steady-state kernel time per token per head (16 heads streamed back-to-back). Eager runs at 200 MHz; LazyLR runs at
the fastest clock its bitstream closes timing at. Source: [`results/speed.csv`](results/speed.csv).

| design | kernel clock | cycles / token-head | µs / token-head | vs eager INT12 (time) | vs eager BF16 (time) |
|---|---|---|---|---|---|
| eager BF16 | 200 MHz | 358.0 (DDR bound; co-sim 317.9) | 1.790 | 0.82× | 1.00× |
| eager INT12 | 200 MHz | 294.3 (co-sim; DDR bound 283.3) | 1.472 | 1.00× | 1.22× |
| **LazyLR (shipped bitstream)** | **180 MHz** (PL MMCM) | **231.5** | **1.286** | **1.14×** | **1.39×** |
| LazyLR (fallback bitstream) | 166.7 MHz (PS clock) | 231.5 | 1.389 | 1.06× | 1.29× |

Cycles are `cosim` (DDR bound = bytes / 96 B per cycle, `model`); clocks are `vivado-impl`; time and speed-up
are `model`. In cycles alone LazyLR is 1.27× (INT12) and 1.55× (BF16) faster; it runs at 180 MHz because 200 MHz
does not close timing (see [Timing closure](#timing-closure)).

- **Fits the KR260 and meets timing** at 180 MHz. Post-route, full block design: LUT 103,978 (88.8 %),
  FF 103,702 (44.3 %), BRAM36 135.5 / 144, URAM 54 / 64, DSP 577 (46 %), WNS +0.005 ns, WHS +0.010 ns
  [`vivado-impl`].
- **Bit-exact RTL:** the co-simulated RTL reproduces the C model output bit for bit. The shipped bitstream comes
  from that RTL [`cosim`].
- **Accuracy:** the maximum relative error per (token, head) against the FP32-MAC golden is 1.30e-3 over 64 tokens
  and 2.95e-3 over 256 tokens. The INT16 golden itself is 2.34e-3 / 3.27e-3 away from FP32 [`csim`].
- **DDR traffic:** 9,664 B per token-head (eager INT12: 27,200 B; BF16: 34,368 B). The DDR bound is 100.7 cycles,
  far below the co-sim cycles [`csim` + `model`].
- **End to end (model):** whole-model Mamba2-780M decode on one KR260 is dominated by reading the BF16 weights at
  small batch:

  | batch | vs eager INT12 | vs eager BF16 |
  |---|---|---|
  | 1 | +0.5 % | +1.4 % |
  | 64 | 1.10× | 1.27× |

  Source: [`results/e2e_projection.csv`](results/e2e_projection.csv) [`model`].
- **Qwen3.5-0.8B:** no LazyLR kernel with the commit on the PL fits the KR260. Its commit engine alone needs
  178 % of the device's LUTs, and at that size it would still be slower than eager
  (see [Qwen3.5-0.8B](#qwen35-08b-does-not-fit)).

## The design

Both kernels process one Mamba-2 head shape: state 64 × 128 (DV × DK), 16 heads per layer, INT16 MACs, four
128-bit AXI ports (HP0–HP3).

**Eager baseline** (`hw/eager`):
- Reads and writes the whole state in DDR every token.
- The state is stored as BF16 or as INT12 with one BF16 scale per 32 values.
- One state row per 4 cycles; heads stream back-to-back.
- Outputs and final state match a bit-level reference model.

**LazyLR** (`hw/lazylr`). One kernel call covers 16 tokens × 16 heads, with two engines in one DATAFLOW region:
- **Token engine:**
  - Computes every output from a rank-16 copy of the state (factors Q, B in BF16).
  - Adds an exact INT16 correction over the tokens buffered since those factors were made.
  - At a window close, streams the window to the commit engine.
- **Commit engine:**
  - Replays the head's closed 16-token window on the checkpoint state S_c (BF16 in DDR).
  - Refreshes the head's factors with one warm-started subspace step (shifted CholeskyQR 1+1) into the other
    factor slot.
  - The token engine switches to the new factors at the next call boundary.
  - Large GEMMs use 256 MAC/cycle.
- **Commit schedule:** head h closes its window after token T when (T − ⌊8h/16⌋) mod 16 = 0. Every head commits
  once per 16 tokens, and the closes are spread over the first 8 tokens of a call.
- **Area:** the arithmetic is bit-identical to an earlier, larger version of the commit engine (186.9k LUT alone
  [`vivado-synth`]). The area was cut to 63.5k LUT for the commit block inside the kernel [`vivado-synth`]:
  - fewer quantizer lanes, with rows in shift registers;
  - half-width R-stage sub-iterations;
  - FIFOs instead of ping-pong buffers;
  - small memories in LUTRAM, state copies in URAM.

### Co-simulation

Source: [`results/lazylr_cosim.csv`](results/lazylr_cosim.csv), all [`cosim`], 4 calls × 16 tokens × 16 heads.

| variant | cycles per call (calls 1–3) | cycles / token-head |
|---|---|---|
| **shipped: closes in the first 8 tokens, scalar FIFO depth 16** | **59,253** | **231.5** |
| closes spread over all 16 tokens | 65,391 | 255.4 |
| automatic (depth-5) scalar FIFO between the region entry and the S_c writer | 70,187 | 274.2 |

- **Expected cost:** a call costs about 15 × II + L. II ≈ 2.4k cycles is the slowest commit stage; L ≈ 23k is the
  commit pipeline latency. That predicts ~59k cycles per call, and co-sim gives 59.3k.
- **Automatic FIFO depth:** HLS sized a scalar FIFO to depth 5, which let at most 7 commit groups into the
  pipeline. An xsim probe of every process's start and done found this; `config_dataflow -scalar_fifo_depth 16`
  removes it.

### Timing closure

Source: [`results/implementation.csv`](results/implementation.csv), all [`vivado-impl`], same kernel IP.

| build | kernel clock | LUT | WNS (ns) | result |
|---|---|---|---|---|
| LazyLR | 200 MHz (PS pl_clk0) | 104,061 (88.9 %) | −0.471 | fails, not shipped |
| **LazyLR** | **180 MHz** (PL MMCM: 199.998 × 43.875 / 48.75 = 179.998 MHz) | **103,978 (88.8 %)** | **+0.005** | met, `board/lazylr` |
| LazyLR | 166.665 MHz (PS pl_clk0, 1000 / 6) | 103,822 (88.7 %) | +0.103 | met, `board/lazylr/fallback_166mhz` |
| eager INT12 | 200 MHz | 92,806 (79.2 %) | +0.037 | met, `board/eager_int12` |
| eager BF16 | 200 MHz | 66,906 (57.1 %) | +0.013 | met, `board/eager_bf16` |

- **Why 200 MHz fails: routing congestion, not logic depth.**
  - The failing paths are 1–3 logic levels with 50–93 % routing delay.
  - They sit in three level-5 congestion windows inside the commit engine (R, Y, QB and SW2 stages).
  - Out of context the kernel synthesizes with +0.335 ns slack at 5 ns [`vivado-synth`].
  - The routed design uses 89 % of the LUTs and 94 % of the BRAM.
- **Why an MMCM:**
  - The PS derives pl_clk0 from a 1000 MHz PLL with integer dividers, so it can only make 200 or 166.7 MHz.
  - A Clocking Wizard (MMCM) in the PL makes 180 MHz from pl_clk0 and clocks the kernel, the AXI timer, the
    SmartConnect and the PS-side HP/HPM0 ports. There is no clock-domain crossing in the fabric.
  - 190 MHz did not route.
- **Not done:** 200 MHz would need RTL changes to the congested commit stages and a new co-simulation. At 200 MHz
  the same cycle counts would give 1.27× / 1.55×.

## Qwen3.5-0.8B does not fit

A Qwen3.5 GDN head is larger: 128 × 128 state, rank 32, erase term. To beat eager INT12 (569.4 cycles per
token-head [`cosim`]), a call must take at most 145.8k cycles, so the commit group interval must be about 5.5k
cycles or less. The commit engine was synthesized in the Qwen configuration, in an earlier revision of the same
area-reduced engine. Source: [`results/qwen_feasibility.csv`](results/qwen_feasibility.csv).

| commit engine (alone) | LUT | group interval | → cycles / token-head | source |
|---|---|---|---|---|
| 128 MAC/cycle | 243,462 | ~16.6k | > 1,155 | csynth |
| 256 MAC/cycle | 248,201 | ~15.2k | ~1,155 | csynth + model |
| 512 MAC/cycle | 265,553 (csynth); **209,017 = 178 % of the device** | ~7–10k | ~700–820 | csynth / vivado-synth + model |

Even at 512 MAC/cycle the commit engine alone exceeds the device, before the ~57k-LUT Qwen token engine. It would
also still be slower than eager INT12. Conclusion: on the KR260, Qwen LazyLR with the commit on the PL cannot beat
eager.

## Measured vs modelled

- **Measured** (`cosim`, `csim`, `vivado-*`):
  - co-simulated cycles;
  - C-simulation outputs and DDR byte counts;
  - synthesis and implementation area and timing.
- **Modelled:**
  - the DDR bound;
  - time and speed-up (cycles / clock);
  - the end-to-end projection;
  - the Qwen cycles per token-head.
- **Board** (`board`): kernel cycles per call on the KR260
  ([Board measurements](#board-measurements)).
