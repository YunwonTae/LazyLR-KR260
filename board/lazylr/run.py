#!/usr/bin/env python3
"""run.py — LazyLR kernel, Mamba-2 780M head shape (DK 128, DV 64, R 16, M 16, no erase), on the KR260.

    sudo -E python3 run.py [--bit m_v4.bit] [--data data/long] [--reps 3] [--out ...] [--timing-only]

See ../common/lazylr_run.py for the DDR layout and the checks, ../README.md for the expected numbers.
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'common'))
import lazylr_run  # noqa: E402

# eager baselines, cycles per token per head at 200 MHz: co-sim / DDR model, and measured on the KR260
# (results/board.csv: data set long64, timer-capture repetitions)
EAGER = {'eager BF16 (DDR model)': 358.0, 'eager INT12 (co-sim)': 294.3,
         'eager BF16 (board)': 887.2, 'eager INT12 (board)': 710.2}

if __name__ == '__main__':
    lazylr_run.main('m_v4', (128, 64, 16, 16, 0, 16), HERE, EAGER)
