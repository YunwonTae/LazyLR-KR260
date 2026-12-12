#!/usr/bin/env python3
"""eager_golden.py — golden data and checks for the eager baseline kernel (hw/eager, top eager_v3).

Two references per build:
  hw   bit-level model of the kernel arithmetic (defined below; the kernel must match it bit for bit, up to the
       float conversion of an exact integer sum, which is exact here). Used as the C-sim / co-sim pass criterion.
  v2   hw/golden/lowbit_core.py GDNLayerV2(mode='eager', mac='int16', state=<bf16 | int12g32>) (erase=False for
       Mamba-2). The kernel vs v2 difference is reported, not a pass gate:
         - INT16 block floating point: lowbit_core divides x / s with s = amax/32767 + 1e-30 and sums FP32 products;
           the kernel multiplies by 1/s (one reciprocal per row) and sums the exact INT16 x INT16 products.
         - INT12g32: lowbit_core keeps an FP32 group scale amax/2047; the kernel stores a BF16 scale (2 B, as the
           lowbit_core byte count assumes), rounded up so that no element clips.
  fp64 exact eager recurrence in float64 (no quantisation) for context.

hw arithmetic, per head (q, k, v FP32 in; alpha, beta scalars):
  bfp16(x):  E = exponent of max|x|; s = 2^(E-141) (power of two); m = clip(rint(x / s), +-32767) (one rounding)
  (qq, sq) = bfp16(q), (qk, sk) = bfp16(k), (qv, sv) = bfp16(v);  khat = f32(qk)*sk;  vhat = f32(qv)*sv
  row i:  s_j = dequantised state row (BF16 -> FP32, or m12 * scale_bf16)
          ERASE=1: (qs, ss) = bfp16(s);  kv = f32(sum qs*qk) * f32(ss*sk);  d = beta * (vhat_i - alpha*kv)
          ERASE=0: d = beta * vhat_i
          ns_j = f32(alpha*s_j) + f32(d*khat_j)
          (qn, sn) = bfp16(ns);  o_i = f32(sum qn*qq) * f32(sn*sq)
          store BF16: RNE(ns_j)
          store INT12g32: per group of 32: Eg = exponent of max|ns|; c = 2^(Eg-137) (BF16 bits, exponent only);
                          m = clip(rint(ns / c), +-2047)  (c = m = 0 if Eg < 11);  value = m * c

usage:
  eager_golden.py gen   <dir> --dv 128 --erase 1 --fmt bf16|int12 [--heads 16 --tokens 8 --seed 0 | --trace <dir>]
  eager_golden.py check <dir>          # compare kernel outputs (o_k.bin, s_k.bin written by the TB) with hw / v2 / fp64
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "golden"))
import lowbit_core as lc  # noqa: E402

F = np.float32
C1 = F(1.0 / 32767.0)
C2 = F(1.0 / 2047.0)
G = 32
FMT = {"bf16": 0, "int12": 1}


# ---------------------------------------------------------------- number formats (bit level)
def bf16_bits(x):
    u = np.ascontiguousarray(x, F).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bits_bf16(b):
    return (b.astype(np.uint32) << 16).view(F)


def bf16_up_bits(x):
    """non-negative x -> smallest BF16 >= x (bits)."""
    u = np.ascontiguousarray(x, F).view(np.uint32)
    hi = (u >> 16).astype(np.uint32)
    hi = hi + ((u & 0xFFFF) != 0)
    return hi.astype(np.uint16)


def rint_sat(y, m):
    return np.clip(np.rint(y), -m, m).astype(np.int64)


def expo(x):
    """biased exponent field of f32 x (0 for zero / subnormal)."""
    return ((np.ascontiguousarray(x, F).view(np.uint32) >> 23) & 0xFF).astype(np.int64)


def pow2f(e):
    """f32 2^(e-127) for biased exponent e (array); 0 where e < 1 (the kernel flushes instead of making subnormals)."""
    e = np.asarray(e, np.int64)
    return np.where(e >= 1, (np.clip(e, 1, 254).astype(np.uint32) << 23), 0).astype(np.uint32).view(F)


def qpow(x, E, shift, m):
    """clip(rint(x * 2^(shift - E)), +-m) with x f32 (subnormals -> 0), E the shared biased exponent (0 -> all 0)."""
    x = np.asarray(x, F)
    xf = np.where(expo(x) > 0, x, F(0)).astype(np.float64)
    y = np.rint(np.ldexp(xf, np.broadcast_to(shift - E, xf.shape).astype(np.int32)))
    return np.where(E > 0, np.clip(y, -m, m), 0).astype(np.int64)


def bfp16_hw(x):
    """INT16 block floating point along the last axis with a power-of-two shared scale:
    E = exponent of max|x|, scale 2^(E-141) (max|x| maps to [2^14, 2^15)), m = clip(rint(x / scale), +-32767)
    (single rounding). -> (int mantissas, f32 scale [..., 1])."""
    x = np.asarray(x, F)
    E = np.max(expo(x), axis=-1, keepdims=True)
    return qpow(x, E, 141, 32767), pow2f(E - 14)


def i2f(n):
    return np.asarray(n, np.int64).astype(F)


def int12_quant(ns):
    """ns [..., dk] -> (m int [..., dk], scale bits uint16 [..., dk/32]). Power-of-two group scale
    2^(Eg-137) (Eg = exponent of the group max, max maps to [1024, 2048)), stored as BF16 bits (exponent only, 2 bytes
    per 32 elements as in lowbit_core's byte count); scale 0 (m = 0) when Eg < 11."""
    sh = ns.shape
    g = np.asarray(ns, F).reshape(sh[:-1] + (sh[-1] // G, G))
    Eg = np.max(expo(g), axis=-1)
    ok = Eg >= 11
    m = np.where(ok[..., None], qpow(g, Eg[..., None], 137, 2047), 0)
    cb = np.where(ok, (Eg - 10) << 7, 0).astype(np.uint16)
    return m.reshape(sh), cb


def int12_deq(m, cb):
    sh = m.shape
    c = bits_bf16(cb)
    return (m.reshape(sh[:-1] + (sh[-1] // G, G)).astype(F) * c[..., None]).astype(F).reshape(sh)


# ---------------------------------------------------------------- hw model of one eager step (all heads)
class HwState(object):
    def __init__(self, S0, fmt):
        self.fmt = fmt
        if fmt == "bf16":
            self.b = bf16_bits(S0)
        else:
            self.m, self.c = int12_quant(np.asarray(S0, F))

    def deq(self):
        return bits_bf16(self.b) if self.fmt == "bf16" else int12_deq(self.m, self.c)

    def store(self, ns):
        if self.fmt == "bf16":
            self.b = bf16_bits(ns)
        else:
            self.m, self.c = int12_quant(ns)

    def words(self):
        """state as uint16 arrays for the TB: bf16 bits, or (m as int16, scale bits)."""
        if self.fmt == "bf16":
            return [self.b.astype(np.uint16)]
        return [self.m.astype(np.int16), self.c.astype(np.uint16)]


def hw_step(st, q, k, v, a, b, erase):
    S = st.deq()
    qq, sq = bfp16_hw(q)
    qk, sk = bfp16_hw(k)
    qv, sv = bfp16_hw(v)
    kh = (i2f(qk) * sk).astype(F)
    vh = (i2f(qv) * sv).astype(F)
    a3, b2 = a[:, None].astype(F), b[:, None].astype(F)
    if erase:
        qs, ss = bfp16_hw(S)                                        # [H,dv,dk], [H,dv,1]
        kvi = np.einsum("hij,hj->hi", qs, qk)                       # exact int64
        kv = (i2f(kvi) * (ss[..., 0] * sk).astype(F)).astype(F)
        d = (b2 * (vh - (a3 * kv).astype(F)).astype(F)).astype(F)
    else:
        d = (b2 * vh).astype(F)
    ns = ((a[:, None, None].astype(F) * S).astype(F) + (d[:, :, None] * kh[:, None, :]).astype(F)).astype(F)
    qn, sn = bfp16_hw(ns)
    oi = np.einsum("hij,hj->hi", qn, qq)
    o = (i2f(oi) * (sn[..., 0] * sq).astype(F)).astype(F)
    st.store(ns)
    return o


def fp64_step(S, q, k, v, a, b, erase):
    S = S.astype(np.float64)
    if erase:
        kv = np.einsum("hij,hj->hi", S, k)
        d = b[:, None] * (v - a[:, None] * kv)
    else:
        d = b[:, None] * v
    Sn = a[:, None, None] * S + d[:, :, None] * k[:, None, :]
    return np.einsum("hij,hj->hi", Sn, q), Sn


# ---------------------------------------------------------------- data
def synth(H, dk, dv, T, erase, seed):
    rng = np.random.RandomState(seed)
    X = np.zeros((T, H, 2 * dk + dv + 2), F)
    if erase:   # Qwen3.5 GDN: q, k L2-normalised, q scaled by 1/sqrt(dk) (as in the real model)
        l2 = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)  # noqa: E731
        X[..., :dk] = l2(rng.randn(T, H, dk)) / np.sqrt(dk)
        X[..., dk:2 * dk] = l2(rng.randn(T, H, dk))
        X[..., 2 * dk:2 * dk + dv] = rng.randn(T, H, dv) * 0.3
        X[..., -2] = rng.uniform(0.85, 1.0, (T, H))
        X[..., -1] = rng.uniform(0.0, 1.0, (T, H))
    else:       # Mamba-2 (q, k, v, alpha, beta) = (C, B, x, exp(dt A), dt); synthetic, not model data
        X[..., :dk] = rng.randn(T, H, dk) * 0.5
        X[..., dk:2 * dk] = rng.randn(T, H, dk) * 0.5
        X[..., 2 * dk:2 * dk + dv] = rng.randn(T, H, dv) * 0.3
        X[..., -2] = rng.uniform(0.85, 1.0, (T, H))
        X[..., -1] = rng.uniform(0.0, 0.3, (T, H))
    S0 = (rng.randn(H, dv, dk) * 0.05).astype(F)
    return S0, X


def load_trace(d, T):
    meta = np.fromfile(os.path.join(d, "meta.bin"), np.int32)
    H, dk, dv, TT = [int(x) for x in meta[:4]]
    S0 = np.fromfile(os.path.join(d, "s0.bin"), F).reshape(H, dv, dk)
    Xr = np.fromfile(os.path.join(d, "x.bin"), F).reshape(TT, H, -1)[:T]
    X = np.zeros((Xr.shape[0], H, 2 * dk + dv + 2), F)
    X[...] = Xr[..., :2 * dk + dv + 2]
    return S0, X


def split(X, dk, dv):
    return X[..., :dk], X[..., dk:2 * dk], X[..., 2 * dk:2 * dk + dv], X[..., -2], X[..., -1]


def gen(a):
    os.makedirs(a.dir, exist_ok=True)
    dk = 128
    if a.trace:
        S0, X = load_trace(a.trace, a.tokens)
        dv = S0.shape[1]
    else:
        dv = a.dv
        S0, X = synth(a.heads, dk, dv, a.tokens, a.erase, a.seed)
    H, T = S0.shape[0], X.shape[0]
    st = HwState(S0, a.fmt)
    for i, w in enumerate(st.words()):
        w.tofile(os.path.join(a.dir, "s0_%d.bin" % i))
    X.astype(F).tofile(os.path.join(a.dir, "x.bin"))
    O = np.zeros((T, H, dv), F)
    with open(os.path.join(a.dir, "s_hw.bin"), "wb") as f:
        for t in range(T):
            q, k, v, al, be = split(X[t], dk, dv)
            O[t] = hw_step(st, q, k, v, al, be, a.erase)
            for w in st.words():
                w.tofile(f)
    O.tofile(os.path.join(a.dir, "o_hw.bin"))
    np.array([H, dk, dv, T, a.erase, FMT[a.fmt]], np.int32).tofile(os.path.join(a.dir, "meta.bin"))
    S0.astype(F).tofile(os.path.join(a.dir, "s0_f32.bin"))
    json.dump(dict(vars(a)), open(os.path.join(a.dir, "gen.json"), "w"), indent=1)
    print("wrote %s: H=%d dk=%d dv=%d T=%d erase=%d fmt=%s" % (a.dir, H, dk, dv, T, a.erase, a.fmt))


# ---------------------------------------------------------------- check kernel outputs
def nerr(x, ref):
    """per (token, head) error normalised by max|ref| of that head-token; returns max, mean."""
    e = np.max(np.abs(x - ref), axis=-1) / (np.max(np.abs(ref), axis=-1) + 1e-30)
    return float(np.max(e)), float(np.mean(e))


def check(a):
    meta = np.fromfile(os.path.join(a.dir, "meta.bin"), np.int32)
    H, dk, dv, T, erase, fm = [int(x) for x in meta]
    fmt = "bf16" if fm == 0 else "int12"
    X = np.fromfile(os.path.join(a.dir, "x.bin"), F).reshape(T, H, -1)
    S0 = np.fromfile(os.path.join(a.dir, "s0_f32.bin"), F).reshape(H, dv, dk)
    Ohw = np.fromfile(os.path.join(a.dir, "o_hw.bin"), F).reshape(T, H, dv)
    Tk = T
    ok = os.path.join(a.dir, a.kout)
    Ok = np.fromfile(ok, F)
    Tk = Ok.size // (H * dv)
    Ok = Ok.reshape(Tk, H, dv)
    # v2 lowbit_core and fp64, from the same (format-rounded) initial state as the kernel
    st0 = HwState(S0, fmt)
    Sinit = st0.deq()
    L = lc.GDNLayerV2(Sinit, mode="eager", state=("bf16" if fmt == "bf16" else "int12g32"), mac="int16",
                      erase=bool(erase))
    S64 = Sinit.astype(np.float64)
    Ov2 = np.zeros((Tk, H, dv), F)
    O64 = np.zeros((Tk, H, dv))
    for t in range(Tk):
        q, k, v, al, be = split(X[t], dk, dv)
        Ov2[t] = L.step(q, k, v, al, be)
        O64[t], S64 = fp64_step(S64, q.astype(np.float64), k.astype(np.float64), v.astype(np.float64),
                                al.astype(np.float64), be.astype(np.float64), erase)
    res = dict(dir=a.dir, kernel_file=a.kout, H=H, dv=dv, tokens_checked=Tk, erase=erase, fmt=fmt,
               o_bitexact_vs_hw=int(np.sum(Ok.view(np.uint32) != Ohw[:Tk].view(np.uint32))),
               o_elems=int(Ok.size))
    res["o_err_vs_hw_max"], res["o_err_vs_hw_mean"] = nerr(Ok, Ohw[:Tk])
    res["o_err_vs_v2_max"], res["o_err_vs_v2_mean"] = nerr(Ok, Ov2)
    res["o_err_vs_fp64_max"], res["o_err_vs_fp64_mean"] = nerr(Ok, O64)
    res["v2_err_vs_fp64_max"], res["v2_err_vs_fp64_mean"] = nerr(Ov2, O64)
    sk = os.path.join(a.dir, a.sout)
    if os.path.exists(sk):
        nw = H * dv * dk
        per_tok = nw * 2 + (0 if fmt == "bf16" else (nw // G) * 2)
        shw = np.fromfile(os.path.join(a.dir, "s_hw.bin"), np.uint8).reshape(T, per_tok)
        skr = np.fromfile(sk, np.uint8)
        res["state_bytes_mismatch_final"] = int(np.sum(skr != shw[Tk - 1]))
    print(json.dumps(res, indent=1))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd")
    g = sp.add_parser("gen")
    g.add_argument("dir")
    g.add_argument("--dv", type=int, default=128)
    g.add_argument("--erase", type=int, default=1)
    g.add_argument("--fmt", default="bf16", choices=["bf16", "int12"])
    g.add_argument("--heads", type=int, default=16)
    g.add_argument("--tokens", type=int, default=8)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--trace", default="")
    c = sp.add_parser("check")
    c.add_argument("dir")
    c.add_argument("--kout", default="o_k.bin")
    c.add_argument("--sout", default="s_k.bin")
    c.add_argument("--json", default="")
    a = p.parse_args()
    gen(a) if a.cmd == "gen" else check(a)
