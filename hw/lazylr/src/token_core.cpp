// token_core.cpp — LazyLR token engine. Every output comes from the rank-R factors plus an INT16 correction over the
// tokens buffered since the factors' window:
//   1. per-head commit schedule: correction length m_h = T - A_h (A_h = last window close before the call, tokens since
//      the factors in use), the token buffers K / V / meta are rings of MB = 2M tokens (token T in slot T % MB);
//   2. per-head factor slot p_h (ping-pong, layout (p * NHS + h) * FW words): the reader issues 1 token-record request and
//      1-2 factor-segment requests per token;
//   3. at a window close, corr streams the window (descriptor, a/b/ek/ev, k) and rproc streams v to the commit engine
//      (creq, cmeta, ck, cv), padded to M tokens with identity tokens (a = 1, b = 0, k = v = 0); after the last token
//      of the call U-padding windows for the scratch head NHMAX.
// Arithmetic: hw/golden/lowbit_core.py lazy read='lr' mac='int16'.
//
//   reader_i (gmem_i read) --xs_i--> corr --zs,zsc--> bunit --ys--> ynorm --yv--+
//                              |         \--cs,vs--> rproc --rs------------------+--> qunit --os_i--> writer_i (gmem_i)
//                              +--bq_i --> bunit                                 |
//                              +--qq_i ------------------------------------------+
//                corr --creq,cmeta,ck--> commit engine (TF1) <--cv-- rproc
#include "token_core.h"
#include <ap_fixed.h>

struct zsc_t {        // per head: z exponent and the alpha product P (u = P * z * 2^ez)
    int ez;
    float P;
};
struct yv_t {         // per head: y in INT16 BFP (value = y * 2^ey)
    ap_int<16> y[R];
    int ey;
};
struct rch_t {        // 32 elements of r (value = r * 2^er)
    ap_int<48> r[LN];
    int er;
};

// ------------------------------------------------------------------ helpers
static inline float u2f(uint32_t u) {
    union { uint32_t u; float f; } c;
    c.u = u;
    return c.f;
}
static inline uint32_t f2u(float f) {
    union { uint32_t u; float f; } c;
    c.f = f;
    return c.u;
}
// x * 2^e by exponent arithmetic (flush to zero on underflow; inputs never overflow here)
static inline float ldexp2(float x, int e) {
#pragma HLS INLINE
    ap_uint<32> b = f2u(x);
    int E = b(30, 23);
    int En = E + e;
    if (E == 0 || En <= 0) return 0.0f;
    if (En > 254) En = 254;
    b(30, 23) = En;
    return u2f(b.to_uint());
}
static inline int fexp(float x) {
#pragma HLS INLINE
    return (int)((f2u(x) >> 23) & 0xFF);
}
// float -> signed integer mantissa aligned to biased exponent Emax: round(m24 * 2^(E - Emax - sh0)), |.| < 2^(24-sh0)
template <int W, int SH0>
static inline ap_int<W> falign(float x, int Emax) {
#pragma HLS INLINE
    ap_uint<32> b = f2u(x);
    int E = b(30, 23);
    ap_uint<25> m = ((ap_uint<25>)1 << 23) | (ap_uint<25>)b(22, 0);
    int sh = Emax - E + SH0;
    ap_uint<25> mag = 0;
    if (E != 0 && sh < 25) mag = (sh == 0) ? m : (ap_uint<25>)((m + ((ap_uint<25>)1 << (sh - 1))) >> sh);
    const ap_uint<25> MX = ((ap_uint<25>)1 << (W - 1)) - 1;
    if (mag > MX) mag = MX;
    ap_int<W> r = (ap_int<W>)mag;
    return b[31] ? (ap_int<W>)(-r) : r;
}
template <int N>
struct MaxTree {
    static ap_uint<8> run(const ap_uint<8> *e) {
#pragma HLS INLINE
        ap_uint<8> a = MaxTree<N / 2>::run(e), b = MaxTree<N / 2>::run(e + N / 2);
        return a > b ? a : b;
    }
};
template <>
struct MaxTree<1> {
    static ap_uint<8> run(const ap_uint<8> *e) {
#pragma HLS INLINE
        return e[0];
    }
};
// N BF16 values -> INT16 block floating point: value = out * 2^(emax - 141) (emax = max biased exponent; BF16
// subnormals flush to zero). Exact for elements within 2^7 of the block maximum, rounded (half up) below that.
template <int N>
static inline void bf16_block(const ap_uint<16> in[N], ap_int<16> out[N], int &emax) {
#pragma HLS INLINE
    ap_uint<8> E[N];
#pragma HLS ARRAY_PARTITION variable = E complete
    for (int l = 0; l < N; l++) E[l] = in[l](14, 7);
    ap_uint<8> m = MaxTree<N>::run(E);
    for (int l = 0; l < N; l++) {
        ap_uint<8> d = m - E[l];
        ap_uint<17> v = (E[l] == 0) ? (ap_uint<17>)0 : (ap_uint<17>)(((ap_uint<17>)(0x80 | (int)in[l](6, 0))) << 7);
        ap_uint<17> mag = 0;
        if (d == 0) mag = v;
        else if (d < 16) mag = (v + ((ap_uint<17>)1 << (d - 1))) >> d;
        ap_int<16> s = (ap_int<16>)mag;
        out[l] = in[l][15] ? (ap_int<16>)(-s) : s;
    }
    emax = m;
}
static inline word_t read4(hls::stream<beat_t> s[4]) {
#pragma HLS INLINE
    word_t w;
    w(127, 0) = s[0].read();
    w(255, 128) = s[1].read();
    w(383, 256) = s[2].read();
    w(511, 384) = s[3].read();
    return w;
}
static inline ap_int<20> sat20(ap_int<27> v) {
#pragma HLS INLINE
    const int MX = (1 << 19) - 1;
    return v > MX ? (ap_int<20>)MX : v < -MX ? (ap_int<20>)(-MX) : (ap_int<20>)v;
}
// ERASE=1 w-update coefficient: t = beta * s * 2^(2 ek), as fixed point with TFRAC fractional bits
// (s = sum kI * wI; beta in UQ2.15; requires |k|_2 <= 1, i.e. L2-normalised k as in GDN)
static inline ap_int<27> calc_t(ap_int<44> s, ap_uint<17> bi, int ek) {
#pragma HLS INLINE
    const int sh = 15 - TFRAC - 2 * ek;            // >= 1 for normalised k (ek <= -15)
    ap_int<62> p = (ap_int<62>)s * (ap_int<18>)bi;
    ap_int<62> q;
    if (sh <= 0) q = p;                             // out of contract: saturates below
    else if (sh >= 61) q = 0;
    else q = (p + ((ap_int<62>)1 << (sh - 1))) >> sh;
    const ap_int<62> MX = (1 << 26) - 1;
    return q > MX ? (ap_int<27>)MX : q < -MX ? (ap_int<27>)(-MX) : (ap_int<27>)q;
}
static inline int bitlen20(ap_uint<20> v) {
#pragma HLS INLINE
    int L = 0;
    for (int b = 0; b < 20; b++)
        if (v[b]) L = b + 1;
    return L;
}

// ------------------------------------------------------------------ DDR readers / writers (one each per bundle)
// One read buffer per bundle (hls::burst_maxi): factor region at foff, token records at xoff (beats).
// All requests of the call are issued before the data loop. Factor slots: heads [0, hx) read slot p0, heads [hx, nh)
// slot 1 - p0 (the applied-commit count is non-increasing in h and differs by at most one, so at most two runs).
static void reader(hls::burst_maxi<beat_t> in, int xoff, int foff, int nh, int t0, int n_tok, hls::stream<beat_t> &xs,
                   hls::stream<beat_t> &bq, hls::stream<beat_t> &qq) {
    const int nx = nh * TW, nf = nh * FW, nt = nx + nf;
    const int p0 = lz_slot(0, t0);
    int hx = nh;
RD_RUN:
    for (int h = NHMAX - 1; h >= 1; h--) {
#pragma HLS PIPELINE II = 1
        if (h < nh && lz_slot(h, t0) != p0) hx = h;
    }
RD_REQ:
    for (int t = 0; t < n_tok; t++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = MM
        in.read_request(xoff + t * nx, nx);
        in.read_request(foff + p0 * LZ_NHS * FW, hx * FW);
        if (hx < nh) in.read_request(foff + ((1 - p0) * LZ_NHS + hx) * FW, (nh - hx) * FW);
    }
    int k = 0, p = 0;
RD_ALL:
    for (int i = 0; i < n_tok * nt; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = TW + FW max = MM * NHMAX * (TW + FW)
        beat_t b = in.read();
        if (k < nx) {
            xs.write(b);
            LZ_COUNT(LZC_X, 16);
        } else {
            if (p < BW) bq.write(b);
            else qq.write(b);
            p = (p == FW - 1) ? 0 : p + 1;
            LZ_COUNT(LZC_F, 16);
        }
        k = (k == nt - 1) ? 0 : k + 1;
    }
}

static void writer(beat_t *o, int nh, int n_tok, hls::stream<beat_t> &os) {
WR:
    for (int i = 0; i < n_tok * nh * OW; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = OW max = MM * NHMAX * OW
        o[i] = os.read();
        LZ_COUNT(LZC_O, 16);
    }
}

#if LZ_OSINGLE
// one writer for the four output beat streams; output (t, h, w) beat i at o[((t * nh + h) * OW + w) * 4 + i]
// (= row-major FP32 o[t][h][DV]). 256 B per token-head on one bundle is far below its bandwidth.
static void writer1(beat_t *o, int nh, int n_tok, hls::stream<beat_t> os[4]) {
WR1:
    for (int i = 0; i < n_tok * nh * OW * 4; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 4 * OW max = 4 * MM * NHMAX * OW
        o[i] = os[i & 3].read();
        LZ_COUNT(LZC_O, 16);
    }
}
#endif

// ------------------------------------------------------------------ correction unit (INT16, NG heads interleaved)
// Per head, with u = P * w (P = product of the alphas applied so far, a float scalar):
//   w = q;  for j = m-1 .. 0:  s = k_j . w;  c_j = P beta_j s;  [ERASE] w -= beta_j s k_j;  P *= alpha_j
// which is lowbit_core's  c = beta k.u; r += c v; u = alpha (u - c k)  with the alpha decay kept out of the vector.
// The fused loop runs (pass jj, head slot hh, 32-lane chunk ch); pass jj applies the w update of step j+1 and
// computes the dot of step j = m-1-jj, so one head's serial chain advances once every NG*KC cycles.
// Per head h the correction runs over the m_h = T - A_h tokens since the window whose commit produced the factors in
// use (A_h = last window close before the call, -1 = initial factors): m_h <= M + n_tok - 1 <= 2M - 1. Logical token
// j (0 = oldest) of head h is in ring slot (A_h + 1 + j) % MB. Slots of a group with different m_h run the same fused
// loop up to max m; a slot is idle in passes jj > m_h (no update, no dot).
static void corr(int nh, int t0, int n_tok, hls::stream<beat_t> xs[4], hls::stream<word_t> &zs,
                 hls::stream<zsc_t> &zsc, hls::stream<float> &cs, hls::stream<word_t> &vs,
                 hls::stream<lz_desc_t> &creq, hls::stream<beat_t> &cmeta, hls::stream<word_t> &ck) {
    static ap_int<16> K[NHMAX][MB][DK];     // token ring (k), persistent across calls; token T in slot T % MB
#pragma HLS ARRAY_PARTITION variable = K cyclic factor = 32 dim = 3
#pragma HLS BIND_STORAGE variable = K type = ram_t2p impl = TE_KVIMPL
    static float alB[NHMAX][MB], beB[NHMAX][MB];
    static ap_uint<17> biB[NHMAX][MB];
    static ap_int<10> ekB[NHMAX][MB], ekvB[NHMAX][MB];
    ap_int<20> w[NG][DK];
#pragma HLS ARRAY_PARTITION variable = w cyclic factor = 32 dim = 2
    ap_int<27> tr[NG];
    float P[NG];
    int ew[NG];
    ap_uint<20> wor[NG];
    float cb[NG][MB];
    // small per-slot arrays stay unpartitioned (LUTRAM) so that the DEPENDENCE inter false pragmas apply
#pragma HLS BIND_STORAGE variable = tr type = ram_2p impl = lutram
#pragma HLS BIND_STORAGE variable = P type = ram_2p impl = lutram
#pragma HLS BIND_STORAGE variable = cb type = ram_2p impl = lutram
    int A[NHMAX];
#pragma HLS ARRAY_PARTITION variable = A complete
C_PRE:
    for (int h = 0; h < NHMAX; h++) {
#pragma HLS UNROLL
        A[h] = lz_last_close(h, t0);
    }
    int ncm = 0;

C_TOK:
    for (int t = 0; t < n_tok; t++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = MM
        const int T = t0 + t, slot = T & (MB - 1);
    C_GRP:
        for (int h0 = 0; h0 < nh; h0 += NG) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = NHMAX / NG
            const int na = (nh - h0 < NG) ? nh - h0 : NG;
            int mh[NG], ab[NG];
#pragma HLS ARRAY_PARTITION variable = mh complete
#pragma HLS ARRAY_PARTITION variable = ab complete
            int mmax = 0, mtot = 0;
            for (int hh = 0; hh < NG; hh++) {
#pragma HLS UNROLL
                const int Ah = A[h0 + hh];
                const int m = (hh < na) ? T - Ah : 0;
                mh[hh] = m;
                ab[hh] = (Ah + 1) & (MB - 1);
                mmax = m > mmax ? m : mmax;
                mtot += m;
            }
            // ---- unpack the token records of this group: header, q -> w, k -> K ring, v -> rproc
            int hh = 0, wi = 0;
        C_UNP:
            for (int i = 0; i < na * TW; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = TW max = NG * TW
                word_t x = read4(xs);
                const int h = h0 + hh;
                if (wi == 0) {
                    const float a = u2f(x(31, 0).to_uint()), b = u2f(x(63, 32).to_uint());
                    const int eq = (int)(ap_int<32>)x(95, 64), ek = (int)(ap_int<32>)x(127, 96),
                              ev = (int)(ap_int<32>)x(159, 128);
                    alB[h][slot] = a;
                    beB[h][slot] = b;
                    ap_ufixed<17, 2, AP_RND, AP_SAT> bf = b;
                    biB[h][slot] = bf.range(16, 0);
                    ekB[h][slot] = ek;
                    ekvB[h][slot] = ek + ev;
                    ew[hh] = eq - 2;
                    P[hh] = 1.0f;
                } else if (wi <= KC) {
                    const int c = wi - 1;
                    for (int l = 0; l < LN; l++)
                        w[hh][c * LN + l] = ((ap_int<20>)(ap_int<16>)x(16 * l + 15, 16 * l)) << 2;
                } else if (wi <= 2 * KC) {
                    const int c = wi - 1 - KC;
                    for (int l = 0; l < LN; l++) K[h][slot][c * LN + l] = (ap_int<16>)x(16 * l + 15, 16 * l);
                } else {
                    vs.write(x);
                }
                if (wi == TW - 1) {
                    wi = 0;
                    hh++;
                } else {
                    wi++;
                }
            }
            // ---- window hand-off to the commit engine (heads of this group whose window closes at T)
        C_EMH:
            for (int he = 0; he < na; he++) {
#pragma HLS LOOP_TRIPCOUNT min = 0 max = NG
                const int h = h0 + he;
                if (lz_closes(h, T)) {
                    const int L = (T + 1 < MM) ? T + 1 : MM;            // first window of a head is short
                    const int s0 = (T + 1 - L) & (MB - 1);
                    lz_desc_t d = 0;
                    d(15, 0) = h;
                    d(30, 16) = L;
                    d[31] = lz_slot(h, t0);
                    creq.write(d);
                    ncm++;
                C_EMM:
                    for (int i = 0; i < MM; i++) {
#pragma HLS PIPELINE II = 1
                        const int s = (s0 + i) & (MB - 1);
                        beat_t mb = 0;
                        if (i < L) {
                            mb(31, 0) = f2u(alB[h][s]);
                            mb(63, 32) = f2u(beB[h][s]);
                            mb(79, 64) = (ap_uint<16>)(ap_int<16>)ekB[h][s];
                            mb(95, 80) = (ap_uint<16>)(ap_int<16>)(ekvB[h][s] - ekB[h][s]);
                        } else {                                         // identity token: a = 1, b = 0, k = v = 0
                            mb(31, 0) = f2u(1.0f);
                            mb(79, 64) = (ap_uint<16>)(ap_int<16>)LZ_ID_EK;
                        }
                        cmeta.write(mb);
                    }
                C_EMK:
                    for (int n = 0; n < MM * KC; n++) {
#pragma HLS PIPELINE II = 1
                        const int i = n / KC, c = n % KC;
                        const int s = (s0 + i) & (MB - 1);
                        word_t kw = 0;
                        if (i < L)
                            for (int l = 0; l < LN; l++) kw(16 * l + 15, 16 * l) = (ap_uint<16>)K[h][s][c * LN + l];
                        ck.write(kw);
                    }
                }
            }
            // ---- fused correction passes (all NG slots run; slots >= na and slots past their m_h are idle)
            ap_int<44> sacc = 0;
            ap_uint<20> oacc = 0;
            int jj = 0, sh_ = 0, ch = 0;
        C_STEP:
            for (int it = 0; it < (mmax + 1) * NG * KC; it++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 2 * NG * KC max = (MB) * NG * KC
#pragma HLS DEPENDENCE variable = w inter false
#pragma HLS DEPENDENCE variable = tr inter false
#pragma HLS DEPENDENCE variable = P inter false
#pragma HLS DEPENDENCE variable = cb inter false
#pragma HLS DEPENDENCE variable = wor inter false
#pragma HLS DEPENDENCE variable = K inter false
                const int hh2 = sh_;
                const int h = h0 + hh2;
                const int m = mh[hh2];
                const int j = m - 1 - jj;
                const int jr = j < 0 ? 0 : j;
                const int sr = (ab[hh2] + jr) & (MB - 1);        // ring slot of step j
                const int sp = (ab[hh2] + j + 1) & (MB - 1);     // ring slot of step j + 1 (update)
                ap_int<20> wc[LN];
#pragma HLS ARRAY_PARTITION variable = wc complete
                for (int l = 0; l < LN; l++) wc[l] = w[hh2][ch * LN + l];
                if (ERASE && jj > 0 && jj <= m) {
                    const ap_int<27> tt = tr[hh2];
                    for (int l = 0; l < LN; l++) {
                        ap_int<43> p = (ap_int<43>)tt * K[h][sp][ch * LN + l];
                        ap_int<25> d = (p + ((ap_int<43>)1 << (TFRAC - 1))) >> TFRAC;
                        wc[l] = sat20((ap_int<27>)wc[l] - d);
                        w[hh2][ch * LN + l] = wc[l];
                    }
                }
                if (jj < m) {
                    ap_int<41> part = 0;
                    for (int l = 0; l < LN; l++) part += (ap_int<36>)(K[h][sr][ch * LN + l] * wc[l]);
                    const ap_int<44> s = (ch == 0 ? (ap_int<44>)0 : sacc) + part;
                    sacc = s;
                    if (ch == KC - 1) {
                        if (ERASE) tr[hh2] = calc_t(s, biB[h][sr], ekB[h][sr]);
                        const float sf = (float)(long long)s.to_int64();
                        cb[hh2][jr] = ldexp2(P[hh2] * beB[h][sr] * sf, (int)ekvB[h][sr] + ew[hh2]);
                        P[hh2] = P[hh2] * alB[h][sr];
                    }
                } else if (jj == m) {
                    ap_uint<20> o = 0;
                    for (int l = 0; l < LN; l++) o |= (ap_uint<20>)(wc[l] < 0 ? (ap_int<21>)(-wc[l]) : (ap_int<21>)wc[l]);
                    const ap_uint<20> oo = (ch == 0 ? (ap_uint<20>)0 : oacc) | o;
                    oacc = oo;
                    if (ch == KC - 1) wor[hh2] = oo;
                }
                if (ch == KC - 1) {
                    ch = 0;
                    if (sh_ == NG - 1) {
                        sh_ = 0;
                        jj++;
                    } else {
                        sh_++;
                    }
                } else {
                    ch++;
                }
            }
            // ---- z = w normalised to INT16 (|z| < 2^15), exponent ez; then the c_j (m_h per head) for rproc
            // (8 lanes per cycle: the 32-lane version of this bidirectional shift cost ~17k LUT in csynth)
            int zh = 0, zi = 0;
            ap_int<16> zb[LN];
#pragma HLS ARRAY_PARTITION variable = zb complete
        C_ZOUT:
            for (int i = 0; i < na * (DK / ZL); i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = DK / ZL max = NG * DK / ZL
                const int L = bitlen20(wor[zh]);
                const int sh = L - 15;
                if (zi == 0) {
                    zsc_t s;
                    s.ez = ew[zh] + sh;
                    s.P = P[zh];
                    zsc.write(s);
                }
                for (int l = 0; l < ZL; l++) {
                    const ap_int<20> v = w[zh][zi * ZL + l];
                    ap_int<21> z;
                    if (sh > 0) z = ((ap_int<21>)v + ((ap_int<21>)1 << (sh - 1))) >> sh;
                    else z = (ap_int<21>)v << (-sh);
                    if (z > 32767) z = 32767;
                    if (z < -32767) z = -32767;
                    zb[(zi % (LN / ZL)) * ZL + l] = (ap_int<16>)z;
                }
                if (zi % (LN / ZL) == LN / ZL - 1) {
                    word_t zw;
                    for (int l = 0; l < LN; l++) zw(16 * l + 15, 16 * l) = (ap_uint<16>)zb[l];
                    zs.write(zw);
                }
                if (zi == DK / ZL - 1) {
                    zi = 0;
                    zh++;
                } else {
                    zi++;
                }
            }
            int ch2 = 0, cj = 0;
        C_COUT:
            for (int i = 0; i < mtot; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = NG * MB
                cs.write(cb[ch2][cj]);
                if (cj == mh[ch2] - 1) {
                    cj = 0;
                    ch2++;
                } else {
                    cj++;
                }
            }
        }
    }
    // ---- U-padding: dummy identity windows for the scratch head NHMAX (slot 0) so the commit groups are full
    const int np = lz_npad(ncm);
C_PAD:
    for (int i = 0; i < np; i++) {
#pragma HLS LOOP_TRIPCOUNT min = 0 max = LZ_U - 1
        lz_desc_t d = 0;
        d(15, 0) = NHMAX;
        creq.write(d);
    C_PADM:
        for (int j = 0; j < MM; j++) {
#pragma HLS PIPELINE II = 1
            beat_t mb = 0;
            mb(31, 0) = f2u(1.0f);
            mb(79, 64) = (ap_uint<16>)(ap_int<16>)LZ_ID_EK;
            cmeta.write(mb);
        }
    C_PADK:
        for (int n = 0; n < MM * KC; n++) {
#pragma HLS PIPELINE II = 1
            ck.write(0);
        }
    }
}

// ------------------------------------------------------------------ r = sum_j c_j v_j (owns the v ring)
static void rproc(int nh, int t0, int n_tok, hls::stream<word_t> &vs, hls::stream<float> &cs,
                  hls::stream<rch_t> &rs, hls::stream<word_t> &cv) {
    static ap_int<16> V[NHMAX][MB][DV];
#pragma HLS ARRAY_PARTITION variable = V cyclic factor = 32 dim = 3
#pragma HLS BIND_STORAGE variable = V type = ram_2p impl = TE_KVIMPL
    int A[NHMAX];
#pragma HLS ARRAY_PARTITION variable = A complete
R_PRE:
    for (int h = 0; h < NHMAX; h++) {
#pragma HLS UNROLL
        A[h] = lz_last_close(h, t0);
    }
    int ncm = 0;
R_TOK:
    for (int t = 0; t < n_tok; t++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = MM
        const int T = t0 + t, slot = T & (MB - 1);
    R_GRP:
        for (int h0 = 0; h0 < nh; h0 += NG) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = NHMAX / NG
            const int na = (nh - h0 < NG) ? nh - h0 : NG;
            int vh = 0, vc = 0;
        R_VAP:
            for (int i = 0; i < na * VC; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = VC max = NG * VC
                word_t x = vs.read();
                for (int l = 0; l < LN; l++) V[h0 + vh][slot][vc * LN + l] = (ap_int<16>)x(16 * l + 15, 16 * l);
                if (vc == VC - 1) {
                    vc = 0;
                    vh++;
                } else {
                    vc++;
                }
            }
        R_EMH:
            for (int he = 0; he < na; he++) {
#pragma HLS LOOP_TRIPCOUNT min = 0 max = NG
                const int h = h0 + he;
                if (lz_closes(h, T)) {
                    const int L = (T + 1 < MM) ? T + 1 : MM;
                    const int s0 = (T + 1 - L) & (MB - 1);
                    ncm++;
                R_EMV:
                    for (int n = 0; n < MM * VC; n++) {
#pragma HLS PIPELINE II = 1
                        const int i = n / VC, c = n % VC;
                        const int s = (s0 + i) & (MB - 1);
                        word_t vw = 0;
                        if (i < L)
                            for (int l = 0; l < LN; l++) vw(16 * l + 15, 16 * l) = (ap_uint<16>)V[h][s][c * LN + l];
                        cv.write(vw);
                    }
                }
            }
        R_HEAD:
            for (int hh = 0; hh < na; hh++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = NG
                const int h = h0 + hh;
                const int m = T - A[h], ab = (A[h] + 1) & (MB - 1);
                float cbv[MB];
#pragma HLS ARRAY_PARTITION variable = cbv complete
                int Em = 0;
            R_CRD:
                for (int j = 0; j < m; j++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = MB
                    const float c = cs.read();
                    cbv[j] = c;
                    const int E = fexp(c);
                    Em = E > Em ? E : Em;
                }
                const int er = Em - 149;            // c = g * 2^er with |g| < 2^23
                ap_int<48> acc[LN];
#pragma HLS ARRAY_PARTITION variable = acc complete
                for (int l = 0; l < LN; l++) acc[l] = 0;
                int j = 0, c = 0;
            R_MAC:  // accumulator cleared after the add (synchronous reset) instead of a select on the adder input;
                    // flushable pipeline (frp would add a 1.5 kbit prefetch FIFO, 2.4k LUT)
                for (int i = 0; i < VC * m; i++) {
#pragma HLS PIPELINE II = 1 style = flp
#pragma HLS LOOP_TRIPCOUNT min = VC max = VC * MB
                    const ap_int<25> g = falign<25, 1>(cbv[j], Em);
                    const int s = (ab + j) & (MB - 1);
                    const bool last = (j == m - 1);
                    rch_t o;
                    for (int l = 0; l < LN; l++) {
                        const ap_int<48> t = acc[l] + (ap_int<41>)(g * V[h][s][c * LN + l]);
                        o.r[l] = t;
                        acc[l] = last ? (ap_int<48>)0 : t;
                    }
                    if (last) {
                        o.er = er;
                        rs.write(o);
                        j = 0;
                        c++;
                    } else {
                        j++;
                    }
                }
            }
        }
    }
    const int np = lz_npad(ncm);
R_PAD:
    for (int n = 0; n < np * MM * VC; n++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 0 max = (LZ_U - 1) * MM * VC
        cv.write(0);
    }
}

// ------------------------------------------------------------------ B unit: y = P * (B z), FP32 per row
static void bunit(int nh, int n_tok, hls::stream<beat_t> bq[4], hls::stream<word_t> &zs, hls::stream<zsc_t> &zsc,
                  hls::stream<float> &ys) {
    ap_int<16> z[KC][LN];
#pragma HLS ARRAY_PARTITION variable = z complete dim = 0
    float pr[KC];
#pragma HLS ARRAY_PARTITION variable = pr complete
    int ez = 0;
    float P = 1.0f;
    int wd = 0;
B_LOOP:
    for (int i = 0; i < n_tok * nh * BW; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = BW max = MM * NHMAX * BW
        if (wd == 0) {
            zsc_t s = zsc.read();
            ez = s.ez;
            P = s.P;
        }
        const int ch = wd % KC;
        if (wd < KC) {
            word_t zw = zs.read();
            for (int l = 0; l < LN; l++) z[ch][l] = (ap_int<16>)zw(16 * l + 15, 16 * l);
        }
        word_t x = read4(bq);
        ap_uint<16> bin[LN];
        ap_int<16> bm[LN];
#pragma HLS ARRAY_PARTITION variable = bin complete
#pragma HLS ARRAY_PARTITION variable = bm complete
        for (int l = 0; l < LN; l++) bin[l] = x(16 * l + 15, 16 * l);
        int emax;
        bf16_block<LN>(bin, bm, emax);
        ap_int<41> part = 0;
        for (int l = 0; l < LN; l++) {
            ap_int<32> pr = bm[l] * z[ch][l];
#pragma HLS BIND_OP variable = pr op = mul impl = dsp
            part += pr;
        }
        const float pf = ldexp2((float)(long long)part.to_int64(), emax - 141 + ez);
        pr[ch] = pf;
        if (ch == KC - 1) {
            float s = 0.0f;
            // KC = 4: ((p0 + p1) + (p2 + p3))
            s = (pr[0] + pr[1]) + (pr[2] + pf);
            ys.write(P * s);
        }
        wd = (wd == BW - 1) ? 0 : wd + 1;
    }
}

// ------------------------------------------------------------------ y (FP32) -> INT16 BFP (one exponent per head)
static void ynorm(int nh, int n_tok, hls::stream<float> &ys, hls::stream<yv_t> &yv) {
Y_HEAD:
    for (int hd = 0; hd < n_tok * nh; hd++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = MM * NHMAX
        float yb[R];
#pragma HLS ARRAY_PARTITION variable = yb complete
        int Em = 0;
    Y_RD:
        for (int c = 0; c < R; c++) {
#pragma HLS PIPELINE II = 1
            const float y = ys.read();
            yb[c] = y;
            const int E = fexp(y);
            Em = E > Em ? E : Em;
        }
        yv_t o;
    Y_CV:
        for (int c = 0; c < R; c++) {               // one conversion per cycle (R parallel aligners cost ~28k LUT)
#pragma HLS PIPELINE II = 1
            o.y[c] = falign<16, 9>(yb[c], Em);    // y = o.y * 2^(Em - 141)
        }
        o.ey = Em - 141;
        yv.write(o);
    }
}

// ------------------------------------------------------------------ Q unit: o = Q y + r, FP32 out
#ifndef TE_QHALF
#define TE_QHALF (RPW == 2)   // one Q row (R lanes) per cycle when a word holds two rows (Mamba); see qunit
#endif
#if TE_QHALF
// Mamba (RPW = 2): one Q row per cycle (row 0 of a word = beats 0, 1; row 1 = beats 2, 3), R lanes instead of
// 2R. QW * 2 = 64 cycles per token-head, the same as bunit (BW = 64), so the token engine rate is unchanged.
// Same arithmetic per row as the general loop below (bit-identical outputs).
static_assert(RPW == 2 && 2 * R == LN, "TE_QHALF needs two rows per word");
static void qunit(int nh, int n_tok, hls::stream<beat_t> qq[4], hls::stream<yv_t> &yv, hls::stream<rch_t> &rs,
                  hls::stream<beat_t> os[4]) {
    ap_int<16> yy[R];
    ap_int<48> rr_[LN];
    int ey = 0, er = 0;
    float ob[16];
#pragma HLS ARRAY_PARTITION variable = yy complete
#pragma HLS ARRAY_PARTITION variable = rr_ complete
#pragma HLS ARRAY_PARTITION variable = ob complete
    int wd = 0;
Q_LOOP:
    for (int i = 0; i < n_tok * nh * QW * 2; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 2 * QW max = MM * NHMAX * QW * 2
        const int rr = wd & 1;              // row of the word
        const int row0 = (wd >> 1) * RPW;
        if (wd == 0) {
            yv_t y = yv.read();
            for (int c = 0; c < R; c++) yy[c] = y.y[c];
            ey = y.ey;
        }
        if (rr == 0 && (row0 % LN) == 0) {
            rch_t rc = rs.read();
            for (int l = 0; l < LN; l++) rr_[l] = rc.r[l];
            er = rc.er;
        }
        ap_uint<256> x;
        if (rr == 0) {
            x(127, 0) = qq[0].read();
            x(255, 128) = qq[1].read();
        } else {
            x(127, 0) = qq[2].read();
            x(255, 128) = qq[3].read();
        }
        ap_uint<16> qin[R];
        ap_int<16> qm[R];
#pragma HLS ARRAY_PARTITION variable = qin complete
#pragma HLS ARRAY_PARTITION variable = qm complete
        for (int c = 0; c < R; c++) qin[c] = x(16 * c + 15, 16 * c);
        int eq;
        bf16_block<R>(qin, qm, eq);
        ap_int<38> d = 0;
        for (int c = 0; c < R; c++) {
            ap_int<32> pr = qm[c] * yy[c];
#pragma HLS BIND_OP variable = pr op = mul impl = dsp
            d += pr;
        }
        const int row = row0 + rr;
        const float lr = ldexp2((float)(long long)d.to_int64(), eq - 141 + ey);
        const float rv = ldexp2((float)(long long)rr_[row % LN].to_int64(), er);
        ob[row % 16] = lr + rv;
        if (rr == 1 && ((row0 + RPW) % 16) == 0) {
            for (int b = 0; b < 4; b++) {
                beat_t bt;
                for (int e = 0; e < 4; e++) bt(32 * e + 31, 32 * e) = f2u(ob[4 * b + e]);
                os[b].write(bt);
            }
        }
        wd = (wd == 2 * QW - 1) ? 0 : wd + 1;
    }
}
#else
static void qunit(int nh, int n_tok, hls::stream<beat_t> qq[4], hls::stream<yv_t> &yv, hls::stream<rch_t> &rs,
                  hls::stream<beat_t> os[4]) {
    ap_int<16> yy[R];
    ap_int<48> rr_[LN];
    int ey = 0, er = 0;
    float ob[16];
#pragma HLS ARRAY_PARTITION variable = yy complete
#pragma HLS ARRAY_PARTITION variable = rr_ complete
#pragma HLS ARRAY_PARTITION variable = ob complete
    int wd = 0;
Q_LOOP:
    for (int i = 0; i < n_tok * nh * QW; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = QW max = MM * NHMAX * QW
        if (wd == 0) {
            yv_t y = yv.read();
            for (int c = 0; c < R; c++) yy[c] = y.y[c];
            ey = y.ey;
        }
        const int row0 = wd * RPW;
        if ((row0 % LN) == 0) {
            rch_t rc = rs.read();
            for (int l = 0; l < LN; l++) rr_[l] = rc.r[l];
            er = rc.er;
        }
        word_t x = read4(qq);
        for (int rr = 0; rr < RPW; rr++) {
            ap_uint<16> qin[R];
            ap_int<16> qm[R];
#pragma HLS ARRAY_PARTITION variable = qin complete
#pragma HLS ARRAY_PARTITION variable = qm complete
            for (int c = 0; c < R; c++) qin[c] = x(16 * (rr * R + c) + 15, 16 * (rr * R + c));
            int eq;
            bf16_block<R>(qin, qm, eq);
            ap_int<38> d = 0;
            for (int c = 0; c < R; c++) {
                ap_int<32> pr = qm[c] * yy[c];
#pragma HLS BIND_OP variable = pr op = mul impl = dsp
                d += pr;
            }
            const int row = row0 + rr;
            const float lr = ldexp2((float)(long long)d.to_int64(), eq - 141 + ey);
            const float rv = ldexp2((float)(long long)rr_[row % LN].to_int64(), er);
            ob[row % 16] = lr + rv;
        }
        if (((row0 + RPW) % 16) == 0) {
            for (int b = 0; b < 4; b++) {
                beat_t bt;
                for (int e = 0; e < 4; e++) bt(32 * e + 31, 32 * e) = f2u(ob[4 * b + e]);
                os[b].write(bt);
            }
        }
        wd = (wd == QW - 1) ? 0 : wd + 1;
    }
}

#endif

// ------------------------------------------------------------------ token engine (a DATAFLOW process of the top)
void token_core(hls::burst_maxi<beat_t> in0, hls::burst_maxi<beat_t> in1, hls::burst_maxi<beat_t> in2,
                hls::burst_maxi<beat_t> in3, beat_t *o0, beat_t *o1, beat_t *o2, beat_t *o3, int xoff, int foff, int nh,
                int t0, int n_tok, hls::stream<lz_desc_t> &creq, hls::stream<beat_t> &cmeta, hls::stream<word_t> &ck,
                hls::stream<word_t> &cv) {
#pragma HLS DATAFLOW
    hls::stream<beat_t> xs[4], bq[4], qq[4], os[4];
#pragma HLS STREAM variable = xs depth = 256
#pragma HLS STREAM variable = bq depth = TE_FDEPTH
#pragma HLS STREAM variable = qq depth = TE_FDEPTH
#pragma HLS STREAM variable = os depth = 32
#pragma HLS BIND_STORAGE variable = bq type = fifo impl = TE_FIMPL
#pragma HLS BIND_STORAGE variable = qq type = fifo impl = TE_FIMPL
#ifndef TE_XSIMPL
#define TE_XSIMPL bram      // BRAM (lutram = 4 x 770 LUT, vivado-synth)
#endif
#pragma HLS BIND_STORAGE variable = xs type = fifo impl = TE_XSIMPL
#pragma HLS BIND_STORAGE variable = os type = fifo impl = srl
    hls::stream<word_t> zs("zs"), vs("vs");
    hls::stream<zsc_t> zsc("zsc");
    hls::stream<float> cs("cs"), ys("ys");
    hls::stream<yv_t> yv("yv");
    hls::stream<rch_t> rs("rs");
#pragma HLS STREAM variable = zs depth = 32
#pragma HLS STREAM variable = vs depth = 32
#pragma HLS STREAM variable = zsc depth = 16
#pragma HLS STREAM variable = cs depth = 256
#pragma HLS STREAM variable = ys depth = 64
#pragma HLS STREAM variable = yv depth = 4
#pragma HLS STREAM variable = rs depth = 4
#pragma HLS BIND_STORAGE variable = zs type = fifo impl = lutram   // lutram (srl: 512 LUT per 512-bit FIFO)
#pragma HLS BIND_STORAGE variable = vs type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = zsc type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = cs type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = ys type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = yv type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = rs type = fifo impl = lutram   // lutram (srl: 1,568 LUT)

    reader(in0, xoff, foff, nh, t0, n_tok, xs[0], bq[0], qq[0]);
    reader(in1, xoff, foff, nh, t0, n_tok, xs[1], bq[1], qq[1]);
    reader(in2, xoff, foff, nh, t0, n_tok, xs[2], bq[2], qq[2]);
    reader(in3, xoff, foff, nh, t0, n_tok, xs[3], bq[3], qq[3]);
    corr(nh, t0, n_tok, xs, zs, zsc, cs, vs, creq, cmeta, ck);
    rproc(nh, t0, n_tok, vs, cs, rs, cv);
    bunit(nh, n_tok, bq, zs, zsc, ys);
    ynorm(nh, n_tok, ys, yv);
    qunit(nh, n_tok, qq, yv, rs, os);
#if LZ_OSINGLE
    writer1(o0, nh, n_tok, os);       // all outputs on gmem0 (one write path instead of four)
#else
    writer(o0, nh, n_tok, os[0]);
    writer(o1, nh, n_tok, os[1]);
    writer(o2, nh, n_tok, os[2]);
    writer(o3, nh, n_tok, os[3]);
#endif
}
