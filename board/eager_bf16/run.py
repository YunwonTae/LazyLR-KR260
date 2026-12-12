#!/usr/bin/env python3
"""run.py — eager baseline (kernel eager_v3), Mamba-2 780M head shape (DV 64, DK 128), state in DDR as BF16, on
the KR260 (Kria-PYNQ).

    sudo -E python3 run.py [--data all|<dir>] [--reps 5] [--heads 16] [--tokens N] [--emulate <emu exe>]

Runs data/cosim8 (16 heads x 8 tokens: the co-simulation set) and data/long64 (16 heads x 64 tokens), one kernel call
each per rep, checks o and the final state bit-exact against the hw model, reports cycles (AXI Timer, ap_done captured
in hardware) per token per head and writes m_eager_bf16_board.csv. Logic: ../common/eager_run.py.
Expected: co-sim 317.9 cycles per token-head (ideal AXI memory); DDR bound 358.0 (bytes / 96 B per cycle).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from eager_run import main  # noqa: E402

if __name__ == '__main__':
    sys.exit(main('M-EAGER-BF16', 'm_eager_bf16', cosim_cpt=317.9, ddr_model_cpt=358.0))
