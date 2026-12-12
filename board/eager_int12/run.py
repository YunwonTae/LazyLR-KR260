#!/usr/bin/env python3
"""run.py — eager baseline (kernel eager_v3), Mamba-2 780M head shape (DV 64, DK 128), state in DDR as INT12g32
(12-bit values, one BF16 scale per 32), on the KR260 (Kria-PYNQ).

    sudo -E python3 run.py [--data all|<dir>] [--reps 5] [--heads 16] [--tokens N] [--emulate <emu exe>]

Runs data/cosim8 (16 heads x 8 tokens: the co-simulation set) and data/long64 (16 heads x 64 tokens), one kernel call
each per rep, checks o and the final state bit-exact against the hw model, reports cycles (AXI Timer, ap_done captured
in hardware) per token per head and writes m_eager_int12_board.csv. Logic: ../common/eager_run.py.
Expected: co-sim 294.3 cycles per token-head (ideal AXI memory); DDR bound 283.3 (bytes / 96 B per cycle).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from eager_run import main  # noqa: E402

if __name__ == '__main__':
    sys.exit(main('M-EAGER-INT12', 'm_eager_int12', cosim_cpt=294.3, ddr_model_cpt=283.3))
