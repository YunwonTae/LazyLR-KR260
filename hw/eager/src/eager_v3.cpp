// eager_v3.cpp — fair eager decode kernel (see eager_v3.h for the formats and the DDR layout).
//
// Dataflow per token (all heads of one layer streamed back-to-back, no drain between heads):
//
//   rd0..rd3  (gmem0..3) --xs[p]--> prep --pw--> +---------+ --ws[p]/cw[p]/os[p]--> wr0..wr3 (gmem0..3)
//             (x, c, s)  --ss[p]/cs[p]--------->| compute |                       (s, c, o)
//                                               +---------+
//   rd_p  : x of head h+2, then INT12 scales and state rows of head h (bursts)
//   prep  : one head ahead of compute: INT16 block-FP quantisation of q, k, v (+ khat, vhat), packed into XW words
//   compute: one state row per ROW_II cycles (128 elements, HLS shares the units ROW_II ways); the next head's XW
//            words are taken XPR per row while the current head runs
//   wr_p  : state rows, INT12 scales, o of head h (bursts)
// The token loop sits outside the dataflow region, so token t+1 reads the state only after token t has written it.
#include "eager_v3.h"

// ---------------------------------------------------------------- reduction trees
template <int N>
struct Tr {
    static acc_t sum(const ap_int<32> *t) {
#pragma HLS INLINE
        return Tr<N / 2>::sum(t) + Tr<N / 2>::sum(t + N / 2);
    }
    template <typename T>
    static T max(const T *t) {
#pragma HLS INLINE
        T a = Tr<N / 2>::max(t), b = Tr<N / 2>::max(t + N / 2);
        return a > b ? a : b;
    }
};
template <>
struct Tr<1> {
    static acc_t sum(const ap_int<32> *t) {
#pragma HLS INLINE
        return t[0];
    }
    template <typename T>
    static T max(const T *t) {
#pragma HLS INLINE
        return t[0];
    }
};

// one column quarter (32 elements): shared ROW_II ways in the row pipeline (one instance per call site and 4 cycles)
static ex_t max32(const ex_t t[DKP]) {                 // max exponent of a column quarter
#pragma HLS INLINE off
    return Tr<DKP>::max(t);
}
static acc_t dot32(const i16 a[DKP], const i16 b[DKP]) {
#pragma HLS INLINE off
    ap_int<32> p[DKP];
#pragma HLS ARRAY_PARTITION variable = p complete
    for (int j = 0; j < DKP; j++) p[j] = a[j] * b[j];
    return Tr<DKP>::sum(p);
}

static inline float i2f(acc_t a) { return (float)(long long)a.to_int64(); }   // one rounding (RNE)

// ---------------------------------------------------------------- reader (one per port)
// Manual bursts (hls::burst_maxi): the requests of head h+1 (x of head h+3) are issued before the data of head h is
// consumed, so no m_axi request latency is paid between the per-head bursts (with plain per-head burst
// loops co-sim showed ~90 idle cycles per head).
#if SFMT
static void rd(mptr x, mptr s, mptr c, int t, int nh, hls::stream<word_t> &xs, hls::stream<word_t> &ss,
               hls::stream<word_t> &cs) {
#else
static void rd(mptr x, mptr s, int t, int nh, hls::stream<word_t> &xs, hls::stream<word_t> &ss) {
#endif
    const int xb = t * nh * XWP;
    const int npre = nh < 2 ? nh : 2;
    x.read_request(xb, npre * XWP);
    if (nh > 2) x.read_request(xb + 2 * XWP, XWP);
#if SFMT
    c.read_request(0, CPH);
#endif
    s.read_request(0, SPH);
RD_XPRE:
    for (int b = 0; b < npre * XWP; b++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 2 * XWP max = 2 * XWP
        xs.write(x.read());
    }
RD_HEAD:
    for (int h = 0; h < nh; h++) {
#pragma HLS LOOP_TRIPCOUNT min = TCH max = TCH
        if (h + 3 < nh) x.read_request(xb + (h + 3) * XWP, XWP);
        if (h + 1 < nh) {
#if SFMT
            c.read_request((h + 1) * CPH, CPH);
#endif
            s.read_request((h + 1) * SPH, SPH);
        }
        if (h + 2 < nh) {
        RD_X:
            for (int b = 0; b < XWP; b++) {
#pragma HLS PIPELINE II = 1
                xs.write(x.read());
            }
        }
#if SFMT
    RD_C:
        for (int b = 0; b < CPH; b++) {
#pragma HLS PIPELINE II = 1
            cs.write(c.read());
        }
#endif
    RD_S:
        for (int b = 0; b < SPH; b++) {
#pragma HLS PIPELINE II = 1
            ss.write(s.read());
        }
    }
}

// ---------------------------------------------------------------- writer (one per port)
// The o values and INT12 scales of head h are written after the state rows of head h+1: compute produces them in a
// later pipeline stage than the state words, so waiting for them right after head h's rows would let the ws FIFO fill
// up and deadlock (seen in co-sim). Write responses are collected two heads late (manual bursts, no stall).
#if SFMT
static void wr(mptr s, mptr c, mptr o, int t, int nh, hls::stream<word_t> &ws, hls::stream<word_t> &cw,
               hls::stream<word_t> &os) {
#else
static void wr(mptr s, mptr o, int t, int nh, hls::stream<word_t> &ws, hls::stream<word_t> &os) {
#endif
    const int ob = t * nh * OWP;
WR_HEAD:
    for (int h = 0; h <= nh; h++) {
#pragma HLS LOOP_TRIPCOUNT min = TCH + 1 max = TCH + 1
        if (h < nh) {
            s.write_request(h * SPH, SPH);
        WR_S:
            for (int b = 0; b < SPH; b++) {
#pragma HLS PIPELINE II = 1
                s.write(ws.read());
            }
        }
        if (h > 0) {
#if SFMT
            c.write_request((h - 1) * CPH, CPH);
        WR_C:
            for (int b = 0; b < CPH; b++) {
#pragma HLS PIPELINE II = 1
                c.write(cw.read());
            }
#endif
            o.write_request(ob + (h - 1) * OWP, OWP);
        WR_O:
            for (int b = 0; b < OWP; b++) {
#pragma HLS PIPELINE II = 1
                o.write(os.read());
            }
        }
        if (h > 1) {                                       // responses of s(h-2) and of o / c (h-2)
            s.write_response();
#if SFMT
            c.write_response();
#endif
            o.write_response();
        }
    }
    s.write_response();
#if SFMT
    c.write_response();
#endif
    o.write_response();
}

// ---------------------------------------------------------------- prep: INT16 block-FP quantisation of q, k, v
static void prep(int nh, hls::stream<word_t> xs[NP], hls::stream<word_t> &pw) {
PR_HEAD:
    for (int h = 0; h < nh; h++) {
#pragma HLS LOOP_TRIPCOUNT min = TCH max = TCH
        float q2[NP][DKP], k2[NP][DKP], v2[NP][DVP];
#pragma HLS ARRAY_PARTITION variable = q2 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = q2 cyclic factor = 4 dim = 2
#pragma HLS ARRAY_PARTITION variable = k2 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = k2 cyclic factor = 4 dim = 2
#pragma HLS ARRAY_PARTITION variable = v2 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = v2 cyclic factor = 4 dim = 2
        i16 qq_o[DK], qk_o[DK];
        float kh_o[DK], vh_o[DV];
#pragma HLS ARRAY_PARTITION variable = qq_o cyclic factor = 8
#pragma HLS ARRAY_PARTITION variable = qk_o cyclic factor = 8
#pragma HLS ARRAY_PARTITION variable = kh_o cyclic factor = 4
#pragma HLS ARRAY_PARTITION variable = vh_o cyclic factor = 4
        mag_t mq = 0, mk = 0, mv = 0;
        float al = 0.f, be = 0.f;
    PR_LOAD:
        for (int b = 0; b < XWP; b++) {
#pragma HLS PIPELINE II = 1
            mag_t tq[NP * 4], tk[NP * 4], tv[NP * 4];
#pragma HLS ARRAY_PARTITION variable = tq complete
#pragma HLS ARRAY_PARTITION variable = tk complete
#pragma HLS ARRAY_PARTITION variable = tv complete
            for (int p = 0; p < NP; p++) {
                word_t w = xs[p].read();
                for (int l = 0; l < 4; l++) {
                    float f = u2f((uint32_t)w.range(32 * l + 31, 32 * l));
                    tq[4 * p + l] = 0;
                    tk[4 * p + l] = 0;
                    tv[4 * p + l] = 0;
                    if (b < 8) {
                        q2[p][4 * b + l] = f;
                        tq[4 * p + l] = absbits(f);
                    } else if (b < 16) {
                        k2[p][4 * (b - 8) + l] = f;
                        tk[4 * p + l] = absbits(f);
                    } else if (b < 16 + DVP / 4) {
                        v2[p][4 * (b - 16) + l] = f;
                        tv[4 * p + l] = absbits(f);
                    }
                }
                if (p == 0 && b == XWP - 1) {
                    al = u2f((uint32_t)w.range(31, 0));
                    be = u2f((uint32_t)w.range(63, 32));
                }
            }
            mag_t a = Tr<NP * 4>::max(tq), bb = Tr<NP * 4>::max(tk), c = Tr<NP * 4>::max(tv);
            mq = a > mq ? a : mq;
            mk = bb > mk ? bb : mk;
            mv = c > mv ? c : mv;
        }
        // power-of-two block scales 2^(E-141), E = exponent of max|x|
        const ex_t Eq = mq >> 23, Ek = mk >> 23, Ev = mv >> 23;
        const float sq = pow2f((int)Eq - 14), sk = pow2f((int)Ek - 14), sv = pow2f((int)Ev - 14);
    PR_QUANT:
        for (int j0 = 0; j0 < DK; j0 += QU) {
#pragma HLS PIPELINE II = 1
            for (int u = 0; u < QU; u++) {
                int j = j0 + u, p = j / DKP, e = j % DKP;
                qq_o[j] = qp16(q2[p][e], Eq);
                i16 kq = qp16(k2[p][e], Ek);
                qk_o[j] = kq;
                kh_o[j] = (float)kq.to_int() * sk;
                if (j < DV) {
                    int pv = j / DVP, ev = j % DVP;
                    i16 vq = qp16(v2[pv][ev], Ev);
                    vh_o[j] = (float)vq.to_int() * sv;
                }
            }
        }
    PR_EMIT:
        for (int w = 0; w < XW; w++) {
#pragma HLS PIPELINE II = 1
            word_t o = 0;
#if ERASE
            if (w < W_QQ) {
                for (int l = 0; l < 8; l++) o.range(16 * l + 15, 16 * l) = qk_o[8 * (w - W_QK) + l].range(15, 0);
            } else
#endif
                if (w < W_KH) {
                for (int l = 0; l < 8; l++) o.range(16 * l + 15, 16 * l) = qq_o[8 * (w - W_QQ) + l].range(15, 0);
            } else if (w < W_VH) {
                for (int l = 0; l < 4; l++) o.range(32 * l + 31, 32 * l) = f2u(kh_o[4 * (w - W_KH) + l]);
            } else if (w < W_SC) {
                for (int l = 0; l < 4; l++) o.range(32 * l + 31, 32 * l) = f2u(vh_o[4 * (w - W_VH) + l]);
            } else {
                o.range(31, 0) = f2u(al);
                o.range(63, 32) = f2u(be);
                o.range(95, 64) = f2u(sq);
                o.range(127, 96) = f2u(sk);
            }
            pw.write(o);
        }
    }
}

// ---------------------------------------------------------------- compute
static void take(int w, word_t x, i16 qk_n[DK], i16 qq_n[DK], float kh_n[DK], float vh_n[DV], float sc_n[4]) {
#pragma HLS INLINE
#if ERASE
    if (w < W_QQ) {
        for (int l = 0; l < 8; l++) qk_n[8 * (w - W_QK) + l].range(15, 0) = x.range(16 * l + 15, 16 * l);
    } else
#endif
        if (w < W_KH) {
        for (int l = 0; l < 8; l++) qq_n[8 * (w - W_QQ) + l].range(15, 0) = x.range(16 * l + 15, 16 * l);
    } else if (w < W_VH) {
        for (int l = 0; l < 4; l++) kh_n[4 * (w - W_KH) + l] = u2f((uint32_t)x.range(32 * l + 31, 32 * l));
    } else if (w < W_SC) {
        for (int l = 0; l < 4; l++) vh_n[4 * (w - W_VH) + l] = u2f((uint32_t)x.range(32 * l + 31, 32 * l));
    } else {
        for (int l = 0; l < 4; l++) sc_n[l] = u2f((uint32_t)x.range(32 * l + 31, 32 * l));
    }
}

#if SFMT
static void compute(int nh, hls::stream<word_t> &pw, hls::stream<word_t> ss[NP], hls::stream<word_t> cs[NP],
                    hls::stream<word_t> ws[NP], hls::stream<word_t> cw[NP], hls::stream<word_t> os[NP]) {
#else
static void compute(int nh, hls::stream<word_t> &pw, hls::stream<word_t> ss[NP], hls::stream<word_t> ws[NP],
                    hls::stream<word_t> os[NP]) {
#endif
    i16 qk[DK], qq[DK], qk_n[DK], qq_n[DK];
    float kh[DK], vh[DV], kh_n[DK], vh_n[DV], sc[4], sc_n[4];
#pragma HLS ARRAY_PARTITION variable = qk complete
#pragma HLS ARRAY_PARTITION variable = qq complete
#pragma HLS ARRAY_PARTITION variable = qk_n complete
#pragma HLS ARRAY_PARTITION variable = qq_n complete
#pragma HLS ARRAY_PARTITION variable = kh complete
#pragma HLS ARRAY_PARTITION variable = vh complete
#pragma HLS ARRAY_PARTITION variable = kh_n complete
#pragma HLS ARRAY_PARTITION variable = vh_n complete
#pragma HLS ARRAY_PARTITION variable = sc complete
#pragma HLS ARRAY_PARTITION variable = sc_n complete
    word_t opk = 0;
#if SFMT
    word_t cin[NP], cpk[NP];
#pragma HLS ARRAY_PARTITION variable = cin complete
#pragma HLS ARRAY_PARTITION variable = cpk complete
    for (int p = 0; p < NP; p++) {
#pragma HLS UNROLL
        cin[p] = 0;
        cpk[p] = 0;
    }
#endif

CP_PRE:
    for (int w = 0; w < XW; w++) {
#pragma HLS PIPELINE II = 1
        take(w, pw.read(), qk_n, qq_n, kh_n, vh_n, sc_n);
    }

    int i = 0, h = 0;
CP_ROW:
    for (int r = 0; r < nh * DV; r++) {
#if ROW_FRP   // -DROW_FRP=1: free-running pipeline (no global stall-enable fan-out to the ~30-stage row pipeline)
#pragma HLS PIPELINE II = ROW_II style = frp
#else
#pragma HLS PIPELINE II = ROW_II
#endif
#pragma HLS LOOP_TRIPCOUNT min = TCH * DV max = TCH * DV
#pragma HLS ALLOCATION function instances = qp16 limit = 32
#if ERASE && SFMT
#pragma HLS ALLOCATION function instances = qi12to16 limit = 32
#endif
#if ERASE
#pragma HLS ALLOCATION function instances = qp16b limit = 32
#pragma HLS ALLOCATION function instances = max32 limit = 2
#pragma HLS ALLOCATION function instances = dot32 limit = 2
#else
#pragma HLS ALLOCATION function instances = max32 limit = 1
#pragma HLS ALLOCATION function instances = dot32 limit = 1
#endif
#if SFMT
#pragma HLS ALLOCATION function instances = qp12 limit = 32
#pragma HLS ALLOCATION function instances = i12pow limit = 32
#endif
        if (i == 0) {                                      // head boundary: swap in the prepared parameters
            for (int j = 0; j < DK; j++) {
                qk[j] = qk_n[j];
                qq[j] = qq_n[j];
                kh[j] = kh_n[j];
            }
            for (int j = 0; j < DV; j++) vh[j] = vh_n[j];
            for (int l = 0; l < 4; l++) sc[l] = sc_n[l];
        }
        for (int b = 0; b < XPR; b++) {
            int w = i * XPR + b;
            if (w < XW && h + 1 < nh) take(w, pw.read(), qk_n, qq_n, kh_n, vh_n, sc_n);
        }
        const float alpha = sc[0], beta = sc[1], sq = sc[2];

        // ---- state row (dequantised to FP32)
        float s[DK];
#pragma HLS ARRAY_PARTITION variable = s complete
#if SFMT
        i12 sm[DK];                                           // raw INT12 mantissas and group exponents (for qs)
        ex_t sce[NP];
#pragma HLS ARRAY_PARTITION variable = sm complete
#pragma HLS ARRAY_PARTITION variable = sce complete
        if ((i & 7) == 0)
            for (int p = 0; p < NP; p++) cin[p] = cs[p].read();
        for (int p = 0; p < NP; p++) {
            ap_uint<384> g;
            for (int b = 0; b < 3; b++) g.range(128 * b + 127, 128 * b) = ss[p].read();
            ex_t ce = cin[p].range(14, 7);                    // power-of-two group scale: BF16 exponent field
            sce[p] = ce;
            cin[p] = cin[p] >> 16;
            for (int l = 0; l < DKP; l++) {
                i12 m;
                m.range(11, 0) = g.range(12 * l + 11, 12 * l);
                sm[DKP * p + l] = m;
                s[DKP * p + l] = i12pow(m, ce);                    // exact m * 2^(ce-127)
            }
        }
#else
        ap_uint<16> sb[DK];
#pragma HLS ARRAY_PARTITION variable = sb complete
        for (int p = 0; p < NP; p++)
            for (int b = 0; b < 4; b++) {
                word_t w = ss[p].read();
                for (int l = 0; l < 8; l++) {
                    sb[DKP * p + 8 * b + l] = w.range(16 * l + 15, 16 * l);
                    s[DKP * p + 8 * b + l] = bf2f(sb[DKP * p + 8 * b + l]);
                }
            }
#endif

#if ERASE
        // ---- kv = (S k)_i with S row in INT16 block FP, then the delta-rule correction
        ex_t ma[NP][DKP], gs[NP];
        i16 qs[NP][DKP], qkp[NP][DKP];
        acc_t pk[NP];
#pragma HLS ARRAY_PARTITION variable = ma complete dim = 0
#pragma HLS ARRAY_PARTITION variable = gs complete
#pragma HLS ARRAY_PARTITION variable = qs complete dim = 0
#pragma HLS ARRAY_PARTITION variable = qkp complete dim = 0
#pragma HLS ARRAY_PARTITION variable = pk complete
        for (int p = 0; p < NP; p++) {
            for (int l = 0; l < DKP; l++) ma[p][l] = expo(s[DKP * p + l]);
            gs[p] = max32(ma[p]);
        }
        const ex_t Es = Tr<NP>::max(gs);
        const float ss_ = pow2f((int)Es - 14);
        for (int p = 0; p < NP; p++) {
            for (int l = 0; l < DKP; l++) {
#if SFMT
                qs[p][l] = qi12to16(sm[DKP * p + l], sce[p], Es);   // == qp16(s, Es), from the INT12 bits
#else
                qs[p][l] = qp16b(sb[DKP * p + l], Es);
#endif
                qkp[p][l] = qk[DKP * p + l];
            }
            pk[p] = dot32(qs[p], qkp[p]);
        }
        float kv = i2f(pk[0] + pk[1] + pk[2] + pk[3]) * (ss_ * sc[3]);
        float d = beta * (vh[i] - alpha * kv);
#else
        float d = beta * vh[i];
#endif
        // ---- state update, o = S_t q with S_t row in INT16 block FP
        float ns[DK];
        ex_t mn[NP][DKP], gm[NP];
        i16 qn[NP][DKP], qqp[NP][DKP];
        acc_t pq[NP];
#pragma HLS ARRAY_PARTITION variable = ns complete
#pragma HLS ARRAY_PARTITION variable = mn complete dim = 0
#pragma HLS ARRAY_PARTITION variable = gm complete
#pragma HLS ARRAY_PARTITION variable = qn complete dim = 0
#pragma HLS ARRAY_PARTITION variable = qqp complete dim = 0
#pragma HLS ARRAY_PARTITION variable = pq complete
        for (int p = 0; p < NP; p++) {
            for (int l = 0; l < DKP; l++) {
                ns[DKP * p + l] = alpha * s[DKP * p + l] + d * kh[DKP * p + l];
                mn[p][l] = expo(ns[DKP * p + l]);
            }
            gm[p] = max32(mn[p]);
        }
        const ex_t En = Tr<NP>::max(gm);
        const float sn = pow2f((int)En - 14);
        for (int p = 0; p < NP; p++) {
            for (int l = 0; l < DKP; l++) {
                qn[p][l] = qp16(ns[DKP * p + l], En);
                qqp[p][l] = qq[DKP * p + l];
            }
            pq[p] = dot32(qn[p], qqp[p]);
        }
        float o = i2f(pq[0] + pq[1] + pq[2] + pq[3]) * (sn * sq);

        // ---- o: 4 rows per beat, rows p*DVP.. go to port p
        opk = (opk >> 32);
        opk.range(127, 96) = f2u(o);
        if ((i & 3) == 3)
            for (int p = 0; p < NP; p++)
                if (p == i / DVP) os[p].write(opk);

        // ---- store the new state row
#if SFMT
        for (int p = 0; p < NP; p++) {
            const bool ok = gm[p] >= 11;                      // group scale 2^(Eg-137), BF16 exponent field Eg-10
            ap_uint<16> cb = ok ? (ap_uint<16>)((gm[p] - 10) << 7) : (ap_uint<16>)0;
            ap_uint<384> g;
            for (int l = 0; l < DKP; l++) {
                i12 m = qp12(ns[DKP * p + l], gm[p]);
                g.range(12 * l + 11, 12 * l) = ok ? m.range(11, 0) : (ap_uint<12>)0;
            }
            for (int b = 0; b < 3; b++) ws[p].write(g.range(128 * b + 127, 128 * b));
            cpk[p] = cpk[p] >> 16;
            cpk[p].range(127, 112) = cb;
            if ((i & 7) == 7) cw[p].write(cpk[p]);
        }
#else
        for (int p = 0; p < NP; p++)
            for (int b = 0; b < 4; b++) {
                word_t w;
                for (int l = 0; l < 8; l++) w.range(16 * l + 15, 16 * l) = f2bf(ns[DKP * p + 8 * b + l]);
                ws[p].write(w);
            }
#endif
        if (i == DV - 1) {
            i = 0;
            h++;
        } else
            i++;
    }
}

// ---------------------------------------------------------------- one token (dataflow region)
#if SFMT
static void token(mptr x0, mptr x1, mptr x2, mptr x3, mptr s0, mptr s1, mptr s2, mptr s3, mptr c0, mptr c1, mptr c2,
                  mptr c3, mptr o0, mptr o1, mptr o2, mptr o3, int t, int nh) {
#else
static void token(mptr x0, mptr x1, mptr x2, mptr x3, mptr s0, mptr s1, mptr s2, mptr s3, mptr o0, mptr o1, mptr o2,
                  mptr o3, int t, int nh) {
#endif
#pragma HLS INLINE off
#pragma HLS DATAFLOW
    hls::stream<word_t> xs[NP], ss[NP], ws[NP], os[NP], pw;
#pragma HLS STREAM variable = xs depth = 64
#pragma HLS STREAM variable = ss depth = 32
#pragma HLS STREAM variable = ws depth = 32
#pragma HLS STREAM variable = os depth = 32
#pragma HLS STREAM variable = pw depth = 256
#pragma HLS BIND_STORAGE variable = xs type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = ss type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = ws type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = os type = fifo impl = srl
#if SFMT
    hls::stream<word_t> cs[NP], cw[NP];
#pragma HLS STREAM variable = cs depth = 32
#pragma HLS STREAM variable = cw depth = 48
#pragma HLS BIND_STORAGE variable = cs type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = cw type = fifo impl = srl
    rd(x0, s0, c0, t, nh, xs[0], ss[0], cs[0]);
    rd(x1, s1, c1, t, nh, xs[1], ss[1], cs[1]);
    rd(x2, s2, c2, t, nh, xs[2], ss[2], cs[2]);
    rd(x3, s3, c3, t, nh, xs[3], ss[3], cs[3]);
    prep(nh, xs, pw);
    compute(nh, pw, ss, cs, ws, cw, os);
    wr(s0, c0, o0, t, nh, ws[0], cw[0], os[0]);
    wr(s1, c1, o1, t, nh, ws[1], cw[1], os[1]);
    wr(s2, c2, o2, t, nh, ws[2], cw[2], os[2]);
    wr(s3, c3, o3, t, nh, ws[3], cw[3], os[3]);
#else
    rd(x0, s0, t, nh, xs[0], ss[0]);
    rd(x1, s1, t, nh, xs[1], ss[1]);
    rd(x2, s2, t, nh, xs[2], ss[2]);
    rd(x3, s3, t, nh, xs[3], ss[3]);
    prep(nh, xs, pw);
    compute(nh, pw, ss, ws, os);
    wr(s0, o0, t, nh, ws[0], os[0]);
    wr(s1, o1, t, nh, ws[1], os[1]);
    wr(s2, o2, t, nh, ws[2], os[2]);
    wr(s3, o3, t, nh, ws[3], os[3]);
#endif
}

// ---------------------------------------------------------------- top
// depths are for co-sim only (maxima over the 4 builds; the testbench allocates at least this much). Each argument of a
// bundle is its own m_axi channel (required for several hls::burst_maxi arguments on one bundle).
#define STR_(x) #x
#define DO_PRAGMA(x) _Pragma(STR_(x))
#define MAXI(P, B, C, D) DO_PRAGMA(HLS INTERFACE m_axi port = P bundle = B channel = C offset = slave depth = D MAXI_OPTS)
#if SFMT
void eager_v3(mptr x0, mptr x1, mptr x2, mptr x3, mptr s0, mptr s1, mptr s2, mptr s3, mptr c0, mptr c1, mptr c2,
              mptr c3, mptr o0, mptr o1, mptr o2, mptr o3, int n_heads, int n_tok) {
#else
void eager_v3(mptr x0, mptr x1, mptr x2, mptr x3, mptr s0, mptr s1, mptr s2, mptr s3, mptr o0, mptr o1, mptr o2,
              mptr o3, int n_heads, int n_tok) {
#endif
    MAXI(x0, gmem0, 0, 3200) MAXI(x1, gmem1, 0, 3200) MAXI(x2, gmem2, 0, 3200) MAXI(x3, gmem3, 0, 3200)
    MAXI(s0, gmem0, 1, 8192) MAXI(s1, gmem1, 1, 8192) MAXI(s2, gmem2, 1, 8192) MAXI(s3, gmem3, 1, 8192)
    MAXI(o0, gmem0, 2, 1024) MAXI(o1, gmem1, 2, 1024) MAXI(o2, gmem2, 2, 1024) MAXI(o3, gmem3, 2, 1024)
#if SFMT
    MAXI(c0, gmem0, 3, 256) MAXI(c1, gmem1, 3, 256) MAXI(c2, gmem2, 3, 256) MAXI(c3, gmem3, 3, 256)
#endif
#pragma HLS INTERFACE s_axilite port = n_heads
#pragma HLS INTERFACE s_axilite port = n_tok
#pragma HLS INTERFACE s_axilite port = return
    int nh = n_heads < 1 ? 1 : (n_heads > H_MAX ? H_MAX : n_heads);
TOK:
    for (int t = 0; t < n_tok; t++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 1
#if SFMT
        token(x0, x1, x2, x3, s0, s1, s2, s3, c0, c1, c2, c3, o0, o1, o2, o3, t, nh);
#else
        token(x0, x1, x2, x3, s0, s1, s2, s3, o0, o1, o2, o3, t, nh);
#endif
    }
}
