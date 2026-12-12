#!/usr/bin/env python3
"""test_lazylr_host.py — run board/lazylr/run.py off-board against the kernel's C model (no board, no PYNQ):
a mock kr260.Board whose alloc() returns numpy arrays and whose run() calls lz_call() of build/libcmodel.so
(built by test_lazylr_host.sh). Checks the host script's DDR layout / argument plumbing end to end; expect
'vs C-model reference: bit-exact'.
    python3 test_lazylr_host.py [--data board/lazylr/data/short]"""
import ctypes, os, sys, types
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.path.join(HERE, 'build', 'libcmodel.so'))
assert lib.lz_beat_size() == 16, lib.lz_beat_size()
ORDER = ['in0', 'in1', 'in2', 'in3', 'o0', 'o1', 'o2', 'o3', 's0p', 's1p', 's0w', 's1w', 'fq', 'fw', 'fq3',
         'xoff', 'foff', 'psz', 'nh', 't0', 'n_tok']
lib.lz_call.argtypes = [ctypes.c_size_t] * 15 + [ctypes.c_int] * 6


class Buf(np.ndarray):
    @property
    def device_address(self):
        return self.ctypes.data
    def sync_to_device(self): pass
    def sync_from_device(self): pass
    def freebuffer(self): pass


class MockBoard:
    f_mhz = 200.0
    regs = None
    def __init__(self, bit, **kw): self.calls = 0
    def start_overhead_cycles(self): return 0
    def alloc(self, shape, dtype, cacheable=False):
        return np.zeros(shape, dtype).view(Buf)
    def run(self, timeout=0, **args):
        v = [int(args[k].device_address) if hasattr(args[k], 'device_address') else int(args[k]) for k in ORDER]
        lib.lz_call(*v)
        self.calls += 1
        return dict(cycles=1, cycles_poll=1)
    def free(self): pass


sys.modules['kr260'] = types.SimpleNamespace(Board=MockBoard)
PKG = os.path.join(HERE, '..', 'board', 'lazylr')
sys.path.insert(0, PKG)
sys.path.insert(0, os.path.join(HERE, '..', 'board', 'common'))
import lazylr_run  # noqa: E402
lazylr_run.kr260 = sys.modules['kr260']
import run  # noqa: E402
for k, v in (('--bit', 'mock.bit'), ('--out', os.path.join(HERE, 'build', 'mock_board.csv')), ('--reps', '2')):
    if k not in sys.argv:
        sys.argv += [k, v]
lazylr_run.main('m_v4', (128, 64, 16, 16, 0, 16), PKG, run.EAGER)
