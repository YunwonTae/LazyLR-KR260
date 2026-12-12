#!/usr/bin/env python3
"""make_board_data.py — regenerate the eager board data sets board/eager_{int12,bf16}/data/{cosim8,long64}/.
cosim8 : 16 heads x 8 tokens, synthetic, seed 0 (the co-simulation set)
long64 : 16 heads x 64 tokens, synthetic, seed 1
Both made with eager_golden.py gen (Mamba-2 head: DV 64, DK 128, no erase). Files kept: meta.bin, x.bin, s0_0.bin,
[s0_1.bin], o_hw.bin (bit-exact expected output), s_final.bin (expected final state), gen.json.
usage: python3 hw/eager/make_board_data.py [--out <dir>]   (default: the board packages of this repository)
"""
import argparse, json, os, shutil, subprocess, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
BOARD = os.path.join(HERE, '..', '..', 'board')
SETS = {'cosim8': (8, 0), 'long64': (64, 1)}       # tokens, seed


def keep(src, dst):
    os.makedirs(dst, exist_ok=True)
    for f in ['meta.bin', 'x.bin', 's0_0.bin', 's0_1.bin', 'o_hw.bin']:
        if os.path.exists(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), dst)
    g = json.load(open(os.path.join(src, 'gen.json')))
    g.pop('dir', None)
    json.dump(g, open(os.path.join(dst, 'gen.json'), 'w'), indent=1)
    T = int(np.fromfile(os.path.join(src, 'meta.bin'), np.int32)[3])
    s = np.fromfile(os.path.join(src, 's_hw.bin'), np.uint8)
    s.reshape(T, -1)[T - 1].tofile(os.path.join(dst, 's_final.bin'))


ap = argparse.ArgumentParser()
ap.add_argument('--out', default=BOARD, help='root holding eager_int12/ and eager_bf16/')
a = ap.parse_args()
for pkg, fmt in (('eager_int12', 'int12'), ('eager_bf16', 'bf16')):
    for name, (tokens, seed) in SETS.items():
        with tempfile.TemporaryDirectory() as td:
            subprocess.run([sys.executable, os.path.join(HERE, 'eager_golden.py'), 'gen', td, '--dv', '64', '--erase', '0',
                            '--fmt', fmt, '--heads', '16', '--tokens', str(tokens), '--seed', str(seed)], check=True,
                           stdout=subprocess.DEVNULL)
            keep(td, os.path.join(a.out, pkg, 'data', name))
    print(pkg, 'ok')
