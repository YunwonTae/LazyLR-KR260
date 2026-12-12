"""eager_run.py — host side of the eager baseline (kernel eager_v3) on the KR260 (Kria-PYNQ).

Called by board/eager_{int12,bf16}/run.py. Builds on kr260.Board (overlay, buffers, register map, AXI-Timer cycle
counter with hardware capture of ap_done).

One kernel call = n_tok tokens x n_heads heads (heads streamed back-to-back inside a token, tokens in sequence), the
recurrent state is updated in place in DDR. The DDR layout is the one of hw/eager/src/eager_v3.h and
hw/eager/tb/tb_eager.cpp (port p = column quarter p, 16-byte beats):
  x_p [tok][head][XWP beats]   FP32: 8 beats q[32p..], 8 beats k[32p..], DV/16 beats v[p*DV/4..], 1 beat (alpha, beta, 0, 0)
  o_p [tok][head][DV/16 beats] FP32: o[p*DV/4 ..]
  s_p [head][row][4 beats]     BF16 state, columns 32p..32p+31                         (SFMT=0)
  s_p [head][row][3 beats]     INT12 state, 32 x 12 bit, element l at bit 12 l     (SFMT=1)
  c_p [head][row/8 beats]      INT12 group scale (BF16 bits) of group p of row r at bits 16 (r mod 8)
Data sets (written by hw/eager/make_board_data.py with hw/eager/eager_golden.py gen):
  meta.bin int32 [H, DK, DV, T, ERASE, SFMT]; x.bin f32 [T][H][2 DK + DV + 2]; s0_0.bin u16 [H][DV][DK] (BF16 bits or
  INT12 value sign-extended to 16 bit); s0_1.bin u16 [H][DV][4] (INT12 scales); o_hw.bin f32 [T][H][DV] (bit-level hw
  model = expected kernel output, bit-exact); s_final.bin u8 = final state in the s0_0 (+ s0_1) format.
The check is bit-exact: the RTL was co-simulated bit-exact against the same hw model.

--emulate <exe> runs the same packing / unpacking / checking code off-board against the kernel's C++ source compiled
natively (tests/test_eager_host.sh builds it).
"""
import argparse, csv, os, subprocess, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

NP, DK = 4, 128
CFG = {  # id: (DV, ERASE, SFMT)
    'M-EAGER-BF16': (64, 0, 0), 'M-EAGER-INT12': (64, 0, 1),
}


class Geom:
    def __init__(self, dv, sfmt):
        self.dv, self.sfmt = dv, sfmt
        self.dkp, self.dvp = DK // NP, dv // NP
        self.xwp = 2 * self.dkp // 4 + self.dvp // 4 + 1
        self.owp = self.dvp // 4
        self.sbr = 3 if sfmt else 4
        self.cph = dv // 8


# ------------------------------------------------------------------------------------------------ data
def load_data(d):
    meta = np.fromfile(os.path.join(d, 'meta.bin'), np.int32)
    H, dk, dv, T, erase, sfmt = [int(v) for v in meta[:6]]
    D = dict(H=H, dk=dk, dv=dv, T=T, erase=erase, sfmt=sfmt)
    D['x'] = np.fromfile(os.path.join(d, 'x.bin'), np.float32).reshape(T, H, 2 * dk + dv + 2)
    D['s0'] = np.fromfile(os.path.join(d, 's0_0.bin'), np.uint16).reshape(H, dv, dk)
    D['c0'] = np.fromfile(os.path.join(d, 's0_1.bin'), np.uint16).reshape(H, dv, NP) if sfmt else None
    D['o_hw'] = np.fromfile(os.path.join(d, 'o_hw.bin'), np.float32).reshape(T, H, dv)
    D['s_final'] = np.fromfile(os.path.join(d, 's_final.bin'), np.uint8)
    return D


# ------------------------------------------------------------------------------------------------ packing
def pack_x(x, g, p, nt, nh):
    """x [T][H][2DK+DV+2] f32 -> port p buffer [nt][nh][XWP][4] f32."""
    out = np.zeros((nt, nh, g.xwp, 4), np.float32)
    xs = x[:nt, :nh]
    out[:, :, 0:8] = xs[..., g.dkp * p:g.dkp * (p + 1)].reshape(nt, nh, 8, 4)
    out[:, :, 8:16] = xs[..., DK + g.dkp * p:DK + g.dkp * (p + 1)].reshape(nt, nh, 8, 4)
    nvb = g.dvp // 4
    out[:, :, 16:16 + nvb] = xs[..., 2 * DK + g.dvp * p:2 * DK + g.dvp * (p + 1)].reshape(nt, nh, nvb, 4)
    out[:, :, 16 + nvb, 0:2] = xs[..., 2 * DK + g.dv:2 * DK + g.dv + 2]
    return out


def pack_s(s0, g, p, nh):
    """state words [H][DV][DK] u16 -> port p buffer bytes."""
    cols = s0[:nh, :, g.dkp * p:g.dkp * (p + 1)]                     # [nh][DV][32]
    if not g.sfmt:
        return np.ascontiguousarray(cols).view(np.uint8).reshape(-1)  # 4 beats x 8 BF16 per row
    m = (cols.astype(np.uint32) & 0xFFF)
    e0, e1 = m[..., 0::2], m[..., 1::2]                              # element pairs -> 3 bytes (24 bits)
    b = np.empty(cols.shape[:-1] + (16, 3), np.uint8)
    b[..., 0] = e0 & 0xFF
    b[..., 1] = ((e0 >> 8) & 0xF) | ((e1 & 0xF) << 4)
    b[..., 2] = (e1 >> 4) & 0xFF
    return b.reshape(-1)                                             # 48 bytes = 3 beats per row


def unpack_s(buf, g, nh):
    """port p buffer bytes -> [nh][DV][32] u16 (BF16 bits, or INT12 sign-extended to 16 bit)."""
    if not g.sfmt:
        return np.asarray(buf[:nh * g.dv * 64]).view(np.uint16).reshape(nh, g.dv, g.dkp)
    b = np.asarray(buf[:nh * g.dv * 48]).reshape(nh, g.dv, 16, 3).astype(np.int32)
    e0 = b[..., 0] | ((b[..., 1] & 0xF) << 8)
    e1 = (b[..., 1] >> 4) | (b[..., 2] << 4)
    m = np.empty((nh, g.dv, 32), np.int32)
    m[..., 0::2], m[..., 1::2] = e0, e1
    m = np.where(m >= 2048, m - 4096, m)
    return m.astype(np.int16).view(np.uint16)


def pack_c(c0, p, nh):
    """INT12 scales [H][DV][NP] u16 -> port p buffer [nh][DV/8 beats][8] u16 (row r -> beat r/8, lane r%8)."""
    return np.ascontiguousarray(c0[:nh, :, p]).view(np.uint8).reshape(-1)


def unpack_c(buf, g, nh):
    return np.asarray(buf[:nh * g.dv * 2]).view(np.uint16).reshape(nh, g.dv)


def unpack_o(bufs, g, nt, nh):
    o = np.zeros((nt, nh, g.dv), np.float32)
    for p in range(NP):
        o[..., g.dvp * p:g.dvp * (p + 1)] = np.asarray(bufs[p][:nt * nh * g.owp * 16]).view(np.float32).reshape(nt, nh, g.dvp)
    return o


# ------------------------------------------------------------------------------------------------ back ends
class EmuBoard:
    """Off-board stand-in for kr260.Board: buffers are numpy arrays, run() calls the native C-sim build."""

    def __init__(self, exe):
        self.exe, self.f_mhz, self.bufs = os.path.abspath(exe), 200.0, {}

    def alloc(self, n, dtype):
        return np.zeros(n, dtype)

    def start_overhead_cycles(self):
        return 0

    def run(self, timeout=60.0, **args):
        with tempfile.TemporaryDirectory() as td:
            for k, v in args.items():
                if isinstance(v, np.ndarray):
                    v.tofile(os.path.join(td, k + '.bin'))
            w0 = time.perf_counter()
            subprocess.run([self.exe, td, str(args['n_heads']), str(args['n_tok'])], check=True, stdout=subprocess.DEVNULL)
            w1 = time.perf_counter()
            for k, v in args.items():
                if isinstance(v, np.ndarray) and k[0] in 'sco':
                    v[:] = np.fromfile(os.path.join(td, k + '.bin'), v.dtype)
        return dict(cycles=None, cycles_poll=None, wall_s=w1 - w0, f_mhz=self.f_mhz, seconds=w1 - w0,
                    timing_source='emulate-csim')


def sync_from(buf):
    if hasattr(buf, 'sync_from_device'):
        buf.sync_from_device()


def sync_to(buf):
    if hasattr(buf, 'sync_to_device'):
        buf.sync_to_device()


# ------------------------------------------------------------------------------------------------ main
def main(ID, name, cosim_cpt, ddr_model_cpt, argv=None, default_fclk=0.0):
    """ID: config id; name: bitstream base name; cosim_cpt: co-sim cycles per token-head (8 tok x 16 heads);
    ddr_model_cpt: bytes / 96 (model)."""
    pkg = os.path.dirname(os.path.abspath(sys.argv[0]))
    ap = argparse.ArgumentParser(description='%s on the KR260: eager_v3 kernel, N tokens x 16 heads, bit-exact check' % ID)
    ap.add_argument('--bit', default=os.path.join(pkg, name + '.bit'))
    ap.add_argument('--data', default='all', help="'all' (data/cosim8 then data/long64) or a data directory")
    ap.add_argument('--heads', type=int, default=0, help='heads per call (default: all in the data set, 16)')
    ap.add_argument('--tokens', type=int, default=0, help='tokens per call (default: all in the data set)')
    ap.add_argument('--reps', type=int, default=5, help='calls per data set (state reloaded before each call)')
    ap.add_argument('--out', default=os.path.join(pkg, '%s_board.csv' % name))
    ap.add_argument('--emulate', default='', help='path of tests/build/emu_eager_<fmt>: run off-board against the C-sim')
    ap.add_argument('--fclk', type=float, default=default_fclk,
                    help='set pl_clk0 (MHz) after loading the overlay; 0 = keep the bitstream clock (200 MHz). Used for '
                         'builds that miss timing at 5 ns (see README: safe clock from the re-timed post-route design)')
    a = ap.parse_args(argv)
    dv, erase, sfmt = CFG[ID]
    g = Geom(dv, sfmt)
    dsets = [os.path.join(pkg, 'data', 'cosim8'), os.path.join(pkg, 'data', 'long64')] if a.data == 'all' else [a.data]

    if a.emulate:
        b = EmuBoard(a.emulate); src = 'emulate-csim'
    else:
        from kr260 import Board
        b = Board(a.bit); src = 'board'
        if a.fclk:
            from pynq.ps import Clocks
            Clocks.fclk0_mhz = a.fclk          # PS PLL divider: the actual value is the nearest reachable frequency
            b.f_mhz = float(Clocks.fclk0_mhz)
            print('%s: pl_clk0 set to %.3f MHz (requested %.3f)' % (ID, b.f_mhz, a.fclk))
    ovh = b.start_overhead_cycles()
    print('%s: PL clock %.3f MHz, timer start overhead ~%d cycles (%s)' % (ID, b.f_mhz, ovh, src))

    rows = []
    for d in dsets:
        D = load_data(d)
        assert (D['dk'], D['dv'], D['erase'], D['sfmt']) == (DK, dv, erase, sfmt), '%s does not match %s' % (d, ID)
        nh = a.heads or D['H']; nt = a.tokens or D['T']
        assert nh <= 16 and nh <= D['H'] and nt <= D['T']
        # buffers (bytes); x / o token-major, state per head
        xb = [b.alloc(nt * nh * g.xwp * 16, np.uint8) for _ in range(NP)]
        sb = [b.alloc(nh * g.dv * g.sbr * 16, np.uint8) for _ in range(NP)]
        cb = [b.alloc(nh * g.cph * 16, np.uint8) for _ in range(NP)] if sfmt else []
        ob = [b.alloc(nt * nh * g.owp * 16, np.uint8) for _ in range(NP)]
        for p in range(NP):
            np.asarray(xb[p])[:] = pack_x(D['x'], g, p, nt, nh).view(np.uint8).reshape(-1)
            sync_to(xb[p])
        # golden: o of the first nt tokens; final state only checked when the call covers the whole data set
        o_ref = D['o_hw'][:nt, :nh]
        check_state = (nt == D['T'] and nh == D['H'])
        for rep in range(a.reps):
            for p in range(NP):
                np.asarray(sb[p])[:] = pack_s(D['s0'], g, p, nh); sync_to(sb[p])
                if sfmt:
                    np.asarray(cb[p])[:] = pack_c(D['c0'], p, nh); sync_to(cb[p])
                np.asarray(ob[p])[:] = 0; sync_to(ob[p])
            args = {'x%d' % p: xb[p] for p in range(NP)}
            args.update({'s%d' % p: sb[p] for p in range(NP)})
            args.update({'o%d' % p: ob[p] for p in range(NP)})
            if sfmt:
                args.update({'c%d' % p: cb[p] for p in range(NP)})
            args.update(n_heads=nh, n_tok=nt)
            r = b.run(timeout=60.0, **args)
            for buf in ob + sb + cb:
                sync_from(buf)
            o = unpack_o(ob, g, nt, nh)
            o_bad = int(np.sum(o.view(np.uint32) != o_ref.view(np.uint32)))
            o_err = float(np.max(np.abs(o.astype(np.float64) - o_ref)) / (np.max(np.abs(o_ref)) + 1e-30))
            s_bad = ''
            if check_state:
                S = np.zeros((nh, g.dv, DK), np.uint16)
                for p in range(NP):
                    S[..., g.dkp * p:g.dkp * (p + 1)] = unpack_s(sb[p], g, nh)
                got = S.view(np.uint8).reshape(-1)
                if sfmt:
                    C = np.stack([unpack_c(cb[p], g, nh) for p in range(NP)], axis=-1)   # [nh][DV][NP]
                    got = np.concatenate([got, np.ascontiguousarray(C).view(np.uint8).reshape(-1)])
                s_bad = int(np.sum(got != D['s_final']))
            ok = o_bad == 0 and (s_bad == '' or s_bad == 0)
            cyc = r['cycles'] if r['cycles'] is not None else r['cycles_poll']
            cpt = (cyc / (nt * nh)) if cyc is not None else None
            row = dict(id=ID, data=os.path.basename(d), rep=rep, n_heads=nh, n_tok=nt, cycles=cyc,
                       timing_source=r['timing_source'], start_overhead_cycles=ovh,
                       cycles_per_token_head=('%.1f' % cpt) if cpt is not None else '',
                       us_per_token_head=('%.4f' % (cpt / b.f_mhz)) if cpt is not None else '',
                       pl_clk_mhz=b.f_mhz, wall_s='%.6f' % r['wall_s'],
                       cosim_cycles_per_token_head=cosim_cpt, ddr_model_cycles_per_token_head=ddr_model_cpt,
                       o_mismatch_vs_hw_model=o_bad, o_elems=o.size, o_max_err_rel=o_err,
                       state_byte_mismatch=s_bad, ok=int(ok), source=src)
            rows.append(row)
            print('%-8s rep %d: %s cycles (%s) = %s cyc/token-head (co-sim %s, DDR model %s), o mismatches %d/%d, '
                  'state mismatches %s -> %s' % (row['data'], rep, cyc, r['timing_source'], row['cycles_per_token_head'],
                                                 cosim_cpt, ddr_model_cpt, o_bad, o.size, s_bad, 'PASS' if ok else 'FAIL'))
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print('wrote', a.out)
    return 0 if all(r['ok'] for r in rows) else 1
