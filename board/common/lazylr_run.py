#!/usr/bin/env python3
"""lazylr_run.py — the LazyLR kernel (token engine + commit engine on the PL) on the KR260 (Kria-PYNQ).
Called by board/lazylr/run.py, which sets the defaults.

    sudo -E python3 run.py [--bit m_v4.bit] [--data data/long] [--reps 3] [--out m_v4_board_long.csv]

One kernel call = n_tok = M = 16 tokens x H = 16 heads (global tokens t0 .. t0+15). The token engine produces every
output from the rank-R factors plus the INT16 correction over the buffered tokens; the commit engine concurrently
replays each head's closed window on S_c and refreshes the factors. Commits are staggered (head h closes its window
after token T with (T - tau_h) % M == 0, tau_h = floor(h * 8 / 16): closes spread over the first 8 tokens), so every head commits
once per call. Calls run back to
back from t0 = 0: call 0 is the warm-up (short first windows), calls 1.. are whole commit periods.

DDR layout = the HLS testbench (hw/lazylr/tb/tb_lazylr.cpp):
  big   4 parts of psz beats (16 B): [factor slots 2 x 17 heads x FW words | token records T x H x TW words];
        beat i of every 64-byte word lives in part i; in_i = big + i * psz; fq = fq3 = fw = big
  sbuf  S_c BF16 of 17 heads [DV][DK] row-major (s0p = s1p = s0w = s1w = sbuf; NSP = 1 for P < 1024)
  ob    outputs of one call on gmem0 only (LZ_OSINGLE): FP32 row-major [t][h][DV]; o1..o3 are unused ports
and checks every output against
  o_ref.bin  the kernel's C model output (g++ C-sim of the same sources as the bitstream) -> expect bit-exact
  o32.bin    FP32-MAC golden -> per (token, head) rel err <= max(2 |o16-o32|/|o32|, 1e-2)
Timing: AXI Timer on the kernel clock, ap_done captured in hardware (kr260.py). The kernel clock is pl_clk0 or a
PL MMCM (regs.json kernel_clk_source / kernel_clk_mhz); us are computed at that clock. Reported per call and as
cycles / us per token per head averaged over calls 1..N-1 (whole commit periods, warm-up excluded).
"""
import argparse, csv, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kr260  # noqa: E402

NHMAX, NHS = 16, 17
EAGER_MHZ = 200.0   # clock of the eager bitstreams (timing met at 5 ns)


def main(name, cfg_expect, pkg_dir, eager_ref):
    """name: bitstream base name; cfg_expect: (DK, DV, R, M, ERASE, call_len); eager_ref: {label: cycles/token/head}."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--bit', default=os.path.join(pkg_dir, name + '.bit'))
    ap.add_argument('--data', default=os.path.join(pkg_dir, 'data', 'long'),
                    help='data/long (T = 16 calls) or data/short (T = 4 calls = the C-sim / co-sim set)')
    ap.add_argument('--reps', type=int, default=3, help='repeat the whole call sequence (from t0 = 0, buffers reloaded)')
    ap.add_argument('--out', default=None)
    ap.add_argument('--timeout', type=float, default=10.0, help='seconds per call before declaring a hang')
    ap.add_argument('--timing-only', action='store_true',
                    help='measure and print kernel cycles only; skip the output checks (CSV check columns left empty)')
    a = ap.parse_args()

    H, T, DK, DV, R, M, ERASE, CL = [int(v) for v in open(os.path.join(a.data, 'cfg.txt')).read().split()]
    assert (DK, DV, R, M, ERASE, CL) == tuple(cfg_expect), 'data set %s is not %s' % (a.data, name)
    FW, TW, OW = (DV + DK) * R // 32, 1 + (2 * DK + DV) // 32, DV // 16
    ntok, ncall = CL, T // CL
    xbase = 2 * NHS * FW
    psz = xbase + T * H * TW

    x = np.fromfile(os.path.join(a.data, 'x.bin'), np.uint16).reshape(T, H, TW, 4, 8)
    f0 = np.fromfile(os.path.join(a.data, 'f0.bin'), np.uint16).reshape(H, FW, 4, 8)
    s0 = np.fromfile(os.path.join(a.data, 's0.bin'), np.uint16).reshape(H, DV * DK)
    o32 = np.fromfile(os.path.join(a.data, 'o32.bin'), np.float32).reshape(T, H, DV)
    o16 = np.fromfile(os.path.join(a.data, 'o16.bin'), np.float32).reshape(T, H, DV)
    ref_f = os.path.join(a.data, 'o_ref.bin')
    oref = np.fromfile(ref_f, np.float32).reshape(T, H, DV) if os.path.exists(ref_f) else None

    b = kr260.Board(a.bit)
    ovh = b.start_overhead_cycles()
    print('PL clock %.3f MHz; timer start overhead ~%d cycles; %d calls x %d tokens x %d heads' % (b.f_mhz, ovh, ncall, ntok, H))
    if a.timing_only:
        print('timing-only run: output checks off')
    big = b.alloc((4, psz, 8), np.uint16)            # 4 parts x psz beats x 8 uint16
    sbuf = b.alloc((NHS, DV * DK), np.uint16)
    ob = b.alloc((ntok * NHMAX * DV,), np.float32)
    beat_bytes = 16
    big_addr = big.device_address
    known = getattr(b, 'regs', None)
    known = set(known['args']) if known else None

    def load():
        big[:] = 0
        for i in range(4):
            big[i, :H * FW].reshape(H, FW, 8)[:] = f0[:, :, i, :]                  # factor slot 0 of heads 0..H-1
            big[i, xbase:xbase + T * H * TW].reshape(T, H, TW, 8)[:] = x[:, :, :, i, :]
        big.sync_to_device()
        sbuf[:] = 0
        sbuf[:H] = s0
        sbuf.sync_to_device()

    rows, out_all = [], []
    for rep in range(a.reps):
        load()
        o = np.zeros((T, H, DV), np.float32)
        cyc = []
        for c in range(ncall):
            t0 = c * ntok
            args = dict(in0=big_addr, in1=big_addr + 1 * psz * beat_bytes, in2=big_addr + 2 * psz * beat_bytes,
                        in3=big_addr + 3 * psz * beat_bytes, o0=ob, o1=ob, o2=ob, o3=ob,
                        s0p=sbuf, s1p=sbuf, s0w=sbuf, s1w=sbuf, fq=big_addr, fw=big_addr, fq3=big_addr,
                        xoff=xbase + t0 * H * TW, foff=0, psz=psz, nh=H, t0=t0, n_tok=ntok)
            if known is not None:                     # ports HLS removed (unused o1..o3) have no register
                args = {k: v for k, v in args.items() if k in known}
            r = b.run(timeout=a.timeout, **args)
            cyc.append(r['cycles'] if r['cycles'] is not None else r['cycles_poll'])
            ob.sync_from_device()
            o[t0:t0 + ntok] = np.asarray(ob)[:ntok * H * DV].reshape(ntok, H, DV)
        out_all.append(o)
        # ---- checks
        if a.timing_only:
            err32, ok32, nbad_ref = '', '', ''
        else:
            d32 = np.sqrt(((o - o32) ** 2).sum(-1) / np.maximum((o32 ** 2).sum(-1), 1e-300))
            g = np.sqrt(((o16 - o32) ** 2).sum(-1) / np.maximum((o32 ** 2).sum(-1), 1e-300))
            ok32 = bool(np.all(d32 <= np.maximum(2 * g, 1e-2)))
            nbad_ref = int((o.view(np.uint32) != oref.view(np.uint32)).sum()) if oref is not None else -1
            err32 = float(d32.max())
        steady = np.array(cyc[1:], np.float64)
        cpth = steady.mean() / (ntok * H) if steady.size else float('nan')
        print('rep %d: cycles per call %s' % (rep, cyc))
        print('  steady state (calls 1..%d): %.1f cycles / token / head = %.3f us at %.3f MHz; call 0 (warm-up) %d' %
              (ncall - 1, cpth, cpth / b.f_mhz, b.f_mhz, cyc[0]))
        if not a.timing_only:
            print('  vs FP32 golden: max %.3e mean %.3e -> %s;  vs C-model reference: %s' %
                  (d32.max(), d32.mean(), 'PASS' if ok32 else 'FAIL',
                   'no o_ref.bin' if nbad_ref < 0 else ('bit-exact' if nbad_ref == 0 else '%d values differ' % nbad_ref)))
        for c in range(ncall):
            rows.append(dict(config=name, rep=rep, call=c, t0=c * ntok, n_tok=ntok, heads=H, cycles=cyc[c],
                             cycles_per_token_head=cyc[c] / (ntok * H), us_per_token_head=cyc[c] / (ntok * H) / b.f_mhz,
                             f_mhz=b.f_mhz, start_overhead_cycles=ovh, err32_max=err32,
                             ok_fp32_golden=ok32, ref_mismatches=nbad_ref, source='board'))
    if not a.timing_only:
        same = all(np.array_equal(out_all[0].view(np.uint32), z.view(np.uint32)) for z in out_all[1:])
        print('repetitions bit-identical: %s' % same)
    steady = [r['cycles'] for r in rows if r['call'] > 0]
    cpth = np.mean(steady) / (ntok * H)
    print('SUMMARY %s steady cycles/token/head %.1f  us/token/head %.3f  (%d calls)' %
          (name, cpth, cpth / b.f_mhz, len(steady)))
    for k, v in eager_ref.items():
        # eager bitstreams run at 200 MHz; compare time per token-head, and cycles
        print('  vs %-28s %.1f cycles/token/head at %.0f MHz: time %.2fx, cycles %.2fx' %
              (k, v, EAGER_MHZ, (v / EAGER_MHZ) / (cpth / b.f_mhz), v / cpth))
    out = a.out or os.path.join(pkg_dir, '%s_board_%s.csv' % (name, os.path.basename(os.path.normpath(a.data))))
    with open(out, 'w', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print('wrote', out)
    b.free()
