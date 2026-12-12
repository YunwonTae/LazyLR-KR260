#!/usr/bin/env python3
"""gen_data.py — test data and goldens for the LazyLR kernel (Mamba-2 head: DK 128, DV 64, rank R 16, window M 16).

Golden: hw/golden/lowbit_core.py LazyLRv3 (lazy read='lr', state='bf16', CholeskyQR 1+1) with the kernel's commit
timing: head h's window closes after global token T with (T - tau_h) % M == 0, tau_h = floor(h * TAUSPAN / 16); new
factors are used from the next call boundary (call_len = tokens per kernel call, default M); Q_prev of a commit = the
BF16 factor copy. Two goldens with the same inputs and the same initial factors: mac='int16' (o16, s16) and mac='fp32'
(o32, s32).

Inputs (host format, as the kernel gets them): q, k, v INT16 with one power-of-two exponent per vector
(e = ceil(log2(amax/32767))); the goldens get exactly these values. alpha, beta FP32.
16 synthetic Mamba-2 heads (seed 7): a = exp(dt A), b = dt, k ~ 4/sqrt(DK) N(0,1), uneven v channel scales,
q ~ 0.5 N(0,1), S0 = state after 200 FP32 steps.
Files in <dir>: cfg.txt (H T DK DV R M ERASE call_len), x.bin (uint16 [T][H][TW*32] token records), f0.bin
(uint16 [H][FW*32]: B then Qb BF16 = initial factors, slot 0), s0.bin (uint16 [H][DV][DK] BF16 S_c), o16.bin / o32.bin
(f32 [T][H][DV]), s16.bin / s32.bin (f32 [H][DV][DK] final S_c), m.bin (int32 [T][H] correction length), meta.json.
usage: gen_data.py <dir> [--T 64] [--tauspan 8]      (board sets: data/short = --T 64, data/long = --T 256)
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "golden"))
import lowbit_core as lc  # noqa: E402

F = np.float32
CFG = {"M16": dict(DK=128, DV=64, R=16, M=16, ERASE=0)}
NHMAX = 16


def bf16_bits(x):
    u = np.ascontiguousarray(x, F).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return u.astype(np.uint16)


def pow2_bfp16(x):
    x = np.asarray(x, np.float64)
    amax = np.max(np.abs(x), axis=-1)
    e = np.where(amax > 0, np.ceil(np.log2(np.maximum(amax, 1e-300) / 32767.0)), 0).astype(np.int32)
    m = np.clip(np.rint(x * np.exp2(-e.astype(np.float64))[..., None]), -32767, 32767).astype(np.int16)
    return m, e


def mamba_data(H, T, DV, DK, seed=7):
    rng = np.random.RandomState(seed)
    TT = 200 + T
    A = -rng.uniform(1, 8, H).astype(F)
    dt = np.log1p(np.exp(rng.randn(TT, H) - 3.0)).astype(F)
    a = np.exp(dt * A[None, :]).astype(F)
    b = dt
    v = rng.randn(TT, H, DV).astype(F) * (1 + 3 * rng.rand(1, 1, DV)).astype(F)
    k = (rng.randn(TT, H, DK) * 4 / np.sqrt(DK)).astype(F)
    q = (rng.randn(TT, H, DK) * 0.5).astype(F)
    S = np.zeros((H, DV, DK), F)
    for t in range(200):
        S = (a[t][:, None, None] * S + (b[t][:, None] * v[t])[:, :, None] * k[t][:, None, :]).astype(F)
    X = np.zeros((T, H, 2 * DK + DV + 2), F)
    X[..., :DK], X[..., DK:2 * DK], X[..., 2 * DK:2 * DK + DV] = q[200:], k[200:], v[200:]
    X[..., -2], X[..., -1] = a[200:], b[200:]
    return S, X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--cfg", default="M16", choices=list(CFG))
    ap.add_argument("--T", type=int, default=0)
    ap.add_argument("--call-len", type=int, default=0)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--tauspan", type=int, default=8, help="window closes in the first TAUSPAN tokens (kernel -DLZ_TAUSPAN)")
    a = ap.parse_args()
    c = CFG[a.cfg]
    DK, DV, R, M, ERASE = c["DK"], c["DV"], c["R"], c["M"], c["ERASE"]
    H, T, CL = a.heads, a.T or 4 * M, a.call_len or M
    S0, X = mamba_data(H, T, DV, DK)
    # host quantisation of q, k, v (pow2 BFP16) -> the values every model sees
    qI, eq = pow2_bfp16(X[..., :DK])
    kI, ek = pow2_bfp16(X[..., DK:2 * DK])
    vI, ev = pow2_bfp16(X[..., 2 * DK:2 * DK + DV])
    q = (qI * np.exp2(eq.astype(np.float64))[..., None]).astype(F)
    k = (kI * np.exp2(ek.astype(np.float64))[..., None]).astype(F)
    v = (vI * np.exp2(ev.astype(np.float64))[..., None]).astype(F)
    al, be = X[..., -2].astype(F), X[..., -1].astype(F)
    tau = [(h * (a.tauspan or M)) // NHMAX for h in range(H)]
    g16 = lc.LazyLRv3(S0, M, R, tau, call_len=CL, mac="int16", erase=bool(ERASE), qprev_bf16=True)
    g32 = lc.LazyLRv3(S0, M, R, tau, call_len=CL, mac="fp32", erase=bool(ERASE), qprev_bf16=True)
    for l16, l32 in zip(g16.L, g32.L):                       # same initial factors (the kernel gets one set)
        l32.Qb, l32.B, l32.Q = l16.Qb.copy(), l16.B.copy(), l16.Q.copy()
    o16 = np.zeros((T, H, DV), F)
    o32 = np.zeros((T, H, DV), F)
    Qb0 = np.concatenate([l.Qb for l in g16.L])               # [H, DV, R]
    B0 = np.concatenate([l.B for l in g16.L])                 # [H, R, DK]
    Sc0 = g16.S.copy()                                        # bf16(S0)
    for t in range(T):
        o16[t] = g16.step(t, q[t], k[t], v[t], al[t], be[t])
        o32[t] = g32.step(t, q[t], k[t], v[t], al[t], be[t])
    os.makedirs(a.dir, exist_ok=True)
    p = lambda n: os.path.join(a.dir, n)  # noqa: E731
    open(p("cfg.txt"), "w").write("%d %d %d %d %d %d %d %d\n" % (H, T, DK, DV, R, M, ERASE, CL))
    TW = 1 + (2 * DK + DV) // 32
    rec = np.zeros((T, H, TW * 32), np.uint16)
    hdr = np.zeros((T, H, 16), np.uint32)
    hdr[..., 0] = al.view(np.uint32)
    hdr[..., 1] = be.view(np.uint32)
    hdr[..., 2] = eq.astype(np.int32).view(np.uint32)
    hdr[..., 3] = ek.astype(np.int32).view(np.uint32)
    hdr[..., 4] = ev.astype(np.int32).view(np.uint32)
    rec[..., :32] = hdr.view(np.uint16).reshape(T, H, 32)
    rec[..., 32:32 + DK] = qI.view(np.uint16)
    rec[..., 32 + DK:32 + 2 * DK] = kI.view(np.uint16)
    rec[..., 32 + 2 * DK:32 + 2 * DK + DV] = vI.view(np.uint16)
    rec.astype("<u2").tofile(p("x.bin"))
    fb = np.concatenate([bf16_bits(B0).reshape(H, -1), bf16_bits(Qb0).reshape(H, -1)], axis=1)
    fb.astype("<u2").tofile(p("f0.bin"))
    bf16_bits(Sc0).astype("<u2").tofile(p("s0.bin"))
    o16.astype("<f4").tofile(p("o16.bin"))
    o32.astype("<f4").tofile(p("o32.bin"))
    g16.S.astype("<f4").tofile(p("s16.bin"))
    g32.S.astype("<f4").tofile(p("s32.bin"))
    np.array(g16.mlog, np.int32).tofile(p("m.bin"))
    e = np.linalg.norm(o16 - o32, axis=-1) / (np.linalg.norm(o32, axis=-1) + 1e-30)
    meta = dict(cfg=a.cfg, H=H, T=T, DK=DK, DV=DV, R=R, M=M, ERASE=ERASE, call_len=CL, tau=tau, TW=TW, FW=fb.shape[1] // 32,
                golden="hw/golden/lowbit_core.py LazyLRv3 lazy lr state=bf16 CholQR 1+1 qprev_bf16, mac int16 (o16) / fp32 (o32)",
                o16_vs_o32_max=float(e.max()), o16_vs_o32_mean=float(e.mean()), commits=int(sum(g16.ncommit)),
                m_max=int(np.max(g16.mlog)))
    json.dump(meta, open(p("meta.json"), "w"), indent=1)
    print("gen %s cfg %s: H=%d T=%d call_len=%d; o16 vs o32 rel err max %.3e mean %.3e; m max %d; |o| mean %.4g"
          % (a.dir, a.cfg, H, T, CL, e.max(), e.mean(), int(np.max(g16.mlog)), float(np.abs(o16).mean())))


if __name__ == "__main__":
    main()
