// commit_core.cpp — LazyLR commit engine (KR260-sized). When a head's commit window closes it replays the window on
// the checkpoint state S_c (BF16 in DDR) and refreshes that head's rank-R factors (shifted CholeskyQR 1+1), running
// concurrently with the token engine.
//   * TF1 reads the commit window from streams (cmeta, ck, cv: written by the token engine at the window close);
//   * QL / FW read / write the factor slots in the de-interleaved 4-part layout of the token engine (commit_core.h);
//   * top commit_core(): computes the commits of the call (lz_ncommit + U padding) and runs the GROUP loop.
// One DATAFLOW iteration = one group of UCH heads.
// Comments that mention the "reference engine" compare with the earlier, larger commit engine this one was derived
// from: same interface, same stages and bit-identical numerics; the changes reduce area (fewer quantizer lanes,
// FIFOs instead of PIPOs, LUTRAM / URAM binding) so that both engines fit the KR260.
// Stages: TF1 -> TF2 -> R -> Y -> G1 -> C1 -> W -> SW1 -> {G2 -> C2, SW2} -> QB -> FW.
#include "commit_core.h"
// lane knobs (powers of two dividing RR / MM)
#ifndef C4_QK
#define C4_QK 4        // quantizer lanes of QZ (G1), WQ (W)
#endif
#ifndef C4_QYL
#define C4_QYL 2       // lanes of the Y2 quantizer process (own process, reads Y2 rows from a FIFO)
#endif
#ifndef C4_ZQL
#define C4_ZQL 2       // lanes of the Z quantizer process (own process, reads Z2 rows from a FIFO)
#endif
typedef ap_uint<20 * RR> yh_t;        // half a Y1 row (Y1 PIPO as half rows: 10 URAM instead of 18)
typedef ap_uint<40 * C4_ZQL> zc_t;   // Z2 row chunk (ZQ lanes) on the SW2 -> ZQ FIFO
typedef ap_uint<40 * C4_QYL> yc_t;   // Y2 row chunk (QY lanes) on the SW1 -> QY FIFO
#ifndef C4_QK2
#define C4_QK2 8       // quantizer lanes of QY (SW1), ZQ (SW2), Q' (Y)
#endif
#ifndef C4_TQ
#define C4_TQ 2        // token lanes of the Mamba-2 D'' quantizer (TF2 DQ)
#endif
#ifndef C4_LQL
#define C4_LQL 1       // Linv quantizer lanes (lquant); 1 = one element per cycle
#endif
// i2f with one right shift and the rounding add on the shifted value (reference engine: 1 << (L-25) decoder + N+26-bit
// add + shift); identical results (checked on 12M random inputs incl. power-of-two edges, N = 16, 40, 48, 50). Shorter
// path: the reference form was the 7.2 ns critical path of the R stage (vivado-synth).
template <int N>
static inline float i2f1(ap_int<N> v, int e) {
#pragma HLS INLINE
    ap_uint<N> a = absu<N>(v);
    int L = blen<N>(a);
    if (L == 0) return 0.0f;
    ap_uint<26> m;
    if (L <= 24) m = (ap_uint<26>)(((ap_uint<N + 26>)a) << (24 - L));
    else m = (ap_uint<26>)((((ap_uint<N>)(a >> (L - 25))) + 1) >> 1);
    if (m[24]) { m >>= 1; L++; }
    int E = L - 1 + e + 127;
    if (E <= 0) return 0.0f;
    uint32_t u = ((uint32_t)(v < 0) << 31) | ((uint32_t)E << 23) | ((uint32_t)m & 0x7FFFFF);
    return u2f(u);
}
template <int N>
static inline bf_t i2bf1(ap_int<N> v, int e) {
#pragma HLS INLINE
    return f2bf(i2f1<N>(v, e));
}
// R-stage combine: the same conversion as a 2-cycle pipelined instance (vivado-synth: add -> CLZ -> shift ->
// round in one cycle = 5.24 ns)
static bf_t i2bf1_r(ap_int<50> v, int e) {
#pragma HLS INLINE off
#pragma HLS PIPELINE II = 1
#pragma HLS LATENCY min = 2 max = 3
    return f2bf(i2f1<50>(v, e));
}
#ifndef C4_KVS
#define C4_KVS 1       // Mamba-2: K, V, D'' as FIFOs (TF1 -> R, TF1 -> TF2, TF2 -> R); the R stage needs it
#endif
constexpr int QK = C4_QK, QK2 = C4_QK2, TQ = C4_TQ;
typedef ap_uint<24 * MM + 32> dmrow_t;   // Mamba-2 D'' row i (MM x 24 bit, token t at bits [24t, 24t+24)) + ed[i] on top
// qsh with one right barrel shifter (reference engine: left shifter + rounding decoder + adder + right shifter per
// lane). Same result for every input (incl. the reference's truncation to N+1 bits of large left shifts): checked
// against qsh<16,40> for 48.4M (v, sh) pairs, sh in [-60, 60].
template <int B, int N>
static inline ap_int<B> qsh1(ap_int<N> v, int sh) {
#pragma HLS INLINE
    ap_uint<N> a = absu<N>(v);
    ap_uint<N + 16> x = (ap_uint<N + 16>)a << 16;
    ap_uint<N + 1> q;
    if (sh <= -B) q = (a == 0) ? (ap_uint<N + 1>)0 : (ap_uint<N + 1>)((1 << (B - 1)) - 1);
    else if (sh >= N) q = 0;
    else {
        ap_uint<N + 16> t = x >> (15 + sh);          // a 2^(1-sh): exact (sh <= 1) or floor
        q = (ap_uint<N + 1>)((t + 1) >> 1);
    }
    if (q > (ap_uint<N + 1>)((1 << (B - 1)) - 1)) q = (1 << (B - 1)) - 1;
    ap_int<B> r = (ap_int<B>)q;
    return v < 0 ? (ap_int<B>)(-r) : r;
}
#include <hls_math.h>
#ifdef STAGE_TOP
#define SF            // stage functions visible: any of them can be the csynth top (per-stage runs, debugging)
#else
#define SF static
#endif
#ifndef __SYNTHESIS__
#include <cmath>
#define HSQRT(x) std::sqrt(x)
#else
#define HSQRT(x) hls::sqrt(x)
#endif

// ------------------------------------------------------------------ small packing helpers
static inline i16 rw_get(const rw_t& w, int c) {
#pragma HLS INLINE
    return (i16)w.range(16 * c + 15, 16 * c);
}
static inline void rw_set(rw_t& w, int c, i16 v) {
#pragma HLS INLINE
    w.range(16 * c + 15, 16 * c) = (ap_uint<16>)v;
}
static inline bf_t sw_get(const sw_t& w, int e) {
#pragma HLS INLINE
    return (bf_t)w.range(16 * e + 15, 16 * e);
}

// variable-index field access through an unpacked array (a mux), never a variable part-select of a wide word
// (Vitis HLS builds the latter as a full-width barrel shifter)
template <int N>
static inline ap_uint<16> fget(const ap_uint<16 * N>& w, int k) {
#pragma HLS INLINE
    ap_uint<16> v[N];
#pragma HLS ARRAY_PARTITION variable = v complete
    for (int e = 0; e < N; e++) v[e] = w.range(16 * e + 15, 16 * e);
    return v[k];
}
// field k (W bits) of a K-field word: K:1 mux through an unpacked array (cheaper than shifting the whole row
// register by W each cycle = a 2:1 mux on every row bit)
template <int W, int K>
static inline ap_uint<W> wsel(const ap_uint<W * K>& x, int k) {
#pragma HLS INLINE
    ap_uint<W> v[K];
#pragma HLS ARRAY_PARTITION variable = v complete
    for (int h = 0; h < K; h++) v[h] = x.range(W * h + W - 1, W * h);
    return v[k];
}
template <int N>
static inline beat_t bget(const ap_uint<128 * N>& w, int k) {
#pragma HLS INLINE
    beat_t v[N];
#pragma HLS ARRAY_PARTITION variable = v complete
    for (int e = 0; e < N; e++) v[e] = w.range(128 * e + 127, 128 * e);
    return v[k];
}
template <int N>
static inline void bset(ap_uint<128 * N>& w, int k, beat_t b) {
#pragma HLS INLINE
    for (int e = 0; e < N; e++)
        if (e == k) w.range(128 * e + 127, 128 * e) = b;
}

// ================================================================== TF1: tokens -> km, vm, KK
#if !ERASE && C4_KVS
// Mamba-2: K and V words go to R / TF2 as FIFOs in arrival order (reference: 16-way partitioned PIPOs, 20k LUT of LUTRAM
// and buffer muxes in Vivado); R and TF2 keep one local copy each.
SF void tf1(hls::stream<desc_t>& req, hls::stream<beat_t>& cmeta, hls::stream<lz_word_t>& ck,
                hls::stream<lz_word_t>& cv, hls::stream<sw_t>& kms, int ek1[UCH][MM],
                hls::stream<beat_t>& vms, int ev[UCH][MM], float aa[UCH][MM], float bb[UCH][MM],
                desc_t dsc[UCH], desc_t dsl[UCH], desc_t dsw[UCH], desc_t dsq[UCH]) {
#pragma HLS INLINE off
    static_assert(NSP == 1, "C4_KVS: one 128-bit S word per K beat");
    for (int u = 0; u < UCH; u++) {
        desc_t d = req.read();
        dsc[u] = d;
        dsl[u] = d;
        dsw[u] = d;
        dsq[u] = d;
    META:
        for (int t = 0; t < MM; t++) {
#pragma HLS PIPELINE II = 1
            beat_t w = cmeta.read();
            aa[u][t] = u2f((uint32_t)w.range(31, 0));
            bb[u][t] = u2f((uint32_t)w.range(63, 32));
            ek1[u][t] = (ap_int<16>)w.range(79, 64);
            ev[u][t] = (ap_int<16>)w.range(95, 80);
        }
        lz_word_t kwd = 0, vwd = 0;
    KIN:
        for (int n = 0; n < MM * DK / 8; n++) {
#pragma HLS PIPELINE II = 1
            if ((n & 3) == 0) kwd = ck.read();
            kms.write((sw_t)bget<4>(kwd, n & 3));
        }
    VIN:
        for (int n = 0; n < MM * DV / 8; n++) {
#pragma HLS PIPELINE II = 1
            if ((n & 3) == 0) vwd = cv.read();
            vms.write(bget<4>(vwd, n & 3));
        }
    }
}
#else
SF void tf1(hls::stream<desc_t>& req, hls::stream<beat_t>& cmeta, hls::stream<lz_word_t>& ck,
                hls::stream<lz_word_t>& cv, sw_t km[UCH][MM][NJR], int ek1[UCH][MM],
#if ERASE
                int ek2[UCH][MM],
#endif
                i16 vm[UCH][MM][DV], int ev[UCH][MM], float aa[UCH][MM], float bb[UCH][MM],
#if ERASE
                i40 kk[UCH][MM][MM],
#endif
                desc_t dsc[UCH], desc_t dsl[UCH], desc_t dsw[UCH], desc_t dsq[UCH]) {
#pragma HLS INLINE off
    for (int u = 0; u < UCH; u++) {
        desc_t d = req.read();
        dsc[u] = d;
        dsl[u] = d;                                     // to the S loader and the S writer directly: a descriptor
        dsw[u] = d;                                     // passed through R would only be committed when R ends
        dsq[u] = d;
    META:
        for (int t = 0; t < MM; t++) {
#pragma HLS PIPELINE II = 1
            beat_t w = cmeta.read();
            aa[u][t] = u2f((uint32_t)w.range(31, 0));
            bb[u][t] = u2f((uint32_t)w.range(63, 32));
            int e1 = (ap_int<16>)w.range(79, 64), e2 = (ap_int<16>)w.range(95, 80);
            ek1[u][t] = e1;
#if ERASE
            ek2[u][t] = e1;
#endif
            ev[u][t] = e2;
        }
        sw_t kl[MM][NJR];
#pragma HLS ARRAY_PARTITION variable = kl complete dim = 1
        lz_word_t kwd = 0, vwd = 0;
    KIN:
        for (int n = 0; n < MM * DK / 8; n++) {
#pragma HLS PIPELINE II = 1
            int t = n / (DK / 8), w = n % (DK / 8);
            if ((n & 3) == 0) kwd = ck.read();                 // 4 beats per 64-byte word (beat i = bits [128i, 128i+128))
            beat_t b = bget<4>(kwd, n & 3);
            int jb = (NSP == 2) ? (w % NJR) : w, half = (NSP == 2) ? (w / NJR) : 0;
            sw_t x = kl[t][jb];
            bset<NSP>(x, half, b);
            kl[t][jb] = x;
            km[u][t][jb] = x;
        }
    VIN:
        for (int n = 0; n < MM * DV / 8; n++) {
#pragma HLS PIPELINE II = 1
            int t = n / (DV / 8), w = n % (DV / 8);
            if ((n & 3) == 0) vwd = cv.read();
            beat_t b = bget<4>(vwd, n & 3);
            for (int e = 0; e < 8; e++) vm[u][t][w * 8 + e] = (i16)b.range(16 * e + 15, 16 * e);
        }
#if ERASE
        // KK[t][tau] = sum_j km[t][j] km[tau][j], tau < t (one S word per cycle)
        i40 acc = 0;
        int t = 1, tau = 0, jb = 0;
    KKL:
        for (int n = 0; n < (MM * (MM - 1) / 2) * NJR; n++) {
#pragma HLS PIPELINE II = 1
            sw_t x = kl[t][jb], y = kl[tau][jb];
            i40 s = 0;
            for (int e = 0; e < SWE; e++) s += (i16)x.range(16 * e + 15, 16 * e) * (i16)y.range(16 * e + 15, 16 * e);
            acc = (jb == 0 ? (i40)0 : acc) + s;
            if (jb == NJR - 1) kk[u][t][tau] = acc;
            if (jb == NJR - 1) {
                jb = 0;
                if (tau == t - 1) { tau = 0; t++; } else tau++;
            } else jb++;
        }
#endif
    }
}

#endif

// ================================================================== TF2: decay products, T' = diag(G_M/G_t 2^ek) (I+L)^-1  (GDN)
//                                                                     or D'' = (G_M/G_t) b_t 2^ek v_t  (Mamba)
#if ERASE
SF void tf2(const int ek[UCH][MM], const float aa[UCH][MM], const float bb[UCH][MM], const i40 kk[UCH][MM][MM],
                const i16 vm[UCH][MM][DV], const int ev[UCH][MM], i16 vmo[UCH][MM][DV], int evo[UCH][MM],
                ap_int<25> tm[UCH][MM][MM], int et[UCH], float gam[UCH][MM], float bo[UCH][MM],
                ap_int<25> gm[UCH], int xg[UCH]) {
#elif C4_KVS
SF void tf2(const int ek[UCH][MM], const float aa[UCH][MM], const float bb[UCH][MM],
                hls::stream<beat_t>& vms, const int ev[UCH][MM],
                hls::stream<dmrow_t>& dms, ap_int<25> gm[UCH], int xg[UCH]) {
#else
SF void tf2(const int ek[UCH][MM], const float aa[UCH][MM], const float bb[UCH][MM],
                const i16 vm[UCH][MM][DV], const int ev[UCH][MM],
                i24 dm[UCH][MM][DV], int ed[UCH][DV], ap_int<25> gm[UCH], int xg[UCH]) {
#endif
#pragma HLS INLINE off
    for (int u = 0; u < UCH; u++) {
        float g[MM], r[MM], ig[MM];
        float p = 1.0f;
    GAM:
        for (int t = 0; t < MM; t++) {
#pragma HLS PIPELINE II = 1
            p = p * aa[u][t];
            g[t] = p;
        }
        float q = 1.0f;
    RAT:
        for (int t = MM - 1; t >= 0; t--) {
            r[t] = q;                         // G_M / G_t = prod_{s>t} a_s
            q = q * aa[u][t];
        }
        float GM = g[MM - 1];
        int EG = fexp(GM);
        xg[u] = EG - 150;
        gm[u] = (ap_int<25>)((f2u(GM) & 0x7FFFFF) | 0x800000);
#if ERASE
    IGL:
        for (int t = 0; t < MM; t++) {
#pragma HLS PIPELINE II = 1
            ig[t] = 1.0f / g[t];
            gam[u][t] = g[t];
            bo[u][t] = bb[u][t];
            evo[u][t] = ev[u][t];
        }
    VF:
        for (int i = 0; i < DV; i++) {
#pragma HLS PIPELINE II = 1
            for (int t = 0; t < MM; t++) vmo[u][t][i] = vm[u][t][i];
        }
        // L (strictly lower) then T = (I + L)^-1 by row-wise forward substitution, T unit lower
        float L[MM][MM], T[MM][MM];
#pragma HLS ARRAY_PARTITION variable = T complete dim = 1
#pragma HLS ARRAY_PARTITION variable = L complete dim = 1
    LL:
        for (int n = 0; n < MM * MM; n++) {
#pragma HLS PIPELINE II = 1
            int t = n / MM, tau = n % MM;
            float v = bb[u][t] * g[t] * ig[tau] * i2f1<40>(kk[u][t][tau], ek[u][t] + ek[u][tau]);
            L[t][tau] = (tau < t) ? v : 0.0f;
            T[t][tau] = (tau == t) ? 1.0f : 0.0f;
        }
        // column sweep: step s subtracts L[t][s] T[s][:] from every row t > s (MM lanes over t, II = 1 over tau);
        // T[t][tau] receives its updates in the same order (s ascending) as the row-wise substitution
    TR:
        for (int s = 0; s < MM - 1; s++) {
        TT:
            for (int tau = 0; tau <= s; tau++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = MM
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = T inter false
                float ts = T[s][tau];
                for (int t = 0; t < MM; t++)
                    if (t > s) T[t][tau] = T[t][tau] - L[t][s] * ts;
            }
        }
        // T' = diag(r_t 2^ek_t) T, per-tensor 24-bit
        float Tp[MM][MM];
        int Em = 0;
    TP:
        for (int n = 0; n < MM * MM; n++) {
#pragma HLS PIPELINE II = 1
            int t = n / MM, tau = n % MM;
            float v = fscale(T[t][tau] * r[t], ek[u][t]);
            Tp[t][tau] = v;
            int E = fexp(v);
            Em = E > Em ? E : Em;
        }
        int e = qexp<24>(Em);
        et[u] = e;
    TQ:
        for (int n = 0; n < MM * MM; n++) {
#pragma HLS PIPELINE II = 1
            tm[u][n / MM][n % MM] = qf<24>(Tp[n / MM][n % MM], e);
        }
#else
        // D''[t][i] = c_t vm[t][i], c_t = r_t b_t 2^(ek_t + ev_t); per column i 24-bit
        float c[MM];
    CT:
        for (int t = 0; t < MM; t++) c[t] = fscale(r[t] * bb[u][t], ek[u][t] + ev[u][t]);
        float df[MM][DV];
#pragma HLS ARRAY_PARTITION variable = df complete dim = 1
#ifndef C4_NOLUTRAM
#pragma HLS BIND_STORAGE variable = df type = ram_s2p impl = lutram
#endif
        int Ei[DV];
        int erun = 0;
#pragma HLS ARRAY_PARTITION variable = c complete
#if C4_KVS
        beat_t vmw[MM * DV / 8];      // V of the window, one beat (8 x INT16) per entry, arrival order
#ifndef C4_NOLUTRAM
#pragma HLS BIND_STORAGE variable = vmw type = ram_s2p impl = lutram
#endif
    VL:
        for (int n = 0; n < MM * DV / 8; n++) {
#pragma HLS PIPELINE II = 1
            vmw[n] = vms.read();
        }
#endif
#if C4_KVS
        // DF + DQ fused: column i of D'' is computed one token per cycle; each value waits MM cycles in an SRL
        // delay line until its column exponent is known, then is quantized (no df[MM][DV] FP32 buffer)
        float dl[MM];
#pragma HLS ARRAY_PARTITION variable = dl complete
        int Ecol = 0, Elast = 0, eq = 0;
        ap_uint<24 * MM> f = 0;
    DFQ:
        for (int n = 0; n < DV * MM + MM; n++) {
#pragma HLS PIPELINE II = 1 style = flp   // no frp prefetch FIFO on the output streams
            int i = n / MM, t = n % MM;
            float v = 0.0f;
            if (n < DV * MM) {
                i16 vv = (i16)fget<8>(vmw[t * (DV / 8) + i / 8], i % 8);
                v = c[t] * i2f1<16>(vv, 0);
                int E = fexp(v);
                int Em = (t == 0) ? 0 : Ecol;
                Em = E > Em ? E : Em;
                Ecol = Em;
                if (t == MM - 1) Elast = Em;
            }
            float vq = dl[MM - 1];                       // value (i - 1, t)
            if (n >= MM) {
                if (t == 0) eq = qexp<24>(Elast);          // exponent of column i - 1
                f = (f >> 24) | ((ap_uint<24 * MM>)(ap_uint<24>)qf<24>(vq, eq) << (24 * (MM - 1)));
                if (t == MM - 1) {
                    dmrow_t drow;
                    drow.range(24 * MM - 1, 0) = f;
                    drow.range(24 * MM + 31, 24 * MM) = (ap_uint<32>)eq;
                    dms.write(drow);
                }
            }
            for (int k = MM - 1; k > 0; k--) dl[k] = dl[k - 1];
            dl[0] = v;
        }
#else
    DF:     // TL tokens per cycle (TL = P / 512)
        for (int n = 0; n < DV * MM / TL; n++) {
#pragma HLS PIPELINE II = 1
            int i = n / (MM / TL), t0 = (n % (MM / TL)) * TL;
            int Em = (t0 == 0) ? 0 : erun;                    // running max in a register
            for (int l = 0; l < TL; l++) {
                int t = t0 + l;
#if C4_KVS
                static_assert(TL == 1, "C4_KVS: one token per cycle in DF");
                i16 vv = (i16)fget<8>(vmw[t * (DV / 8) + i / 8], i % 8);
#else
                i16 vv = vm[u][t][i];
#endif
                float v = c[t] * i2f1<16>(vv, 0);
                df[t][i] = v;
                int E = fexp(v);
                Em = E > Em ? E : Em;
            }
            erun = Em;
            if (t0 == MM - TL) Ei[i] = Em;
        }
    DQ:     // TQ tokens per cycle
        for (int n = 0; n < DV * (MM / TQ); n++) {
#pragma HLS PIPELINE II = 1
            int i = n / (MM / TQ), tb = n % (MM / TQ);
            int e = qexp<24>(Ei[i]);
            if (tb == 0) ed[u][i] = e;
            for (int l = 0; l < TQ; l++) dm[u][tb * TQ + l][i] = qf<24>(df[tb * TQ + l][i], e);
        }
#endif
#endif
    }
}

// ================================================================== SL / SWR: S0 loader and S_c writer (DDR bursts)
// The R loop is not a burst-able access pattern (conditional reads and writes on the same port in one ~150-stage
// loop: single-beat requests, ~19k cycles per head in co-sim). The loader streams S0 of each head in row-major
// order (burst), the writer drains S_c (burst). The writer only writes words the loader of the same head has
// already read (it depends on them through R), so the shared region is write-after-read only.
SF void sload(const desc_t din[UCH], const beat_t* s0p, const beat_t* s1p, hls::stream<sw_t>& sq) {
#pragma HLS INLINE off
    for (int u = 0; u < UCH; u++) {
        int h = din[u].range(15, 0);
    SL:
        for (int n = 0; n < DV * NJR; n++) {
#pragma HLS PIPELINE II = 1
            sw_t w;
            w.range(127, 0) = s0p[h * SBEATS + n];
            if (NSP == 2) w.range(16 * SWE - 1, 128) = s1p[h * SBEATS + n];
            sq.write(w);
            LZ_COUNT(LZC_SR, 16 * NSP);
        }
    }
}
// SWR uses its own pointer arguments (s0w, s1w = the same buffers as s0p, s1p): with a shared argument HLS passes the
// offset from SL to SWR through a 3-deep FIFO, and SL (a start process) blocked once three groups were waiting for SWR
SF void swrite(const desc_t din[UCH], hls::stream<sw_t>& sq, beat_t* s0p, beat_t* s1p, hls::stream<ap_uint<1> >& sdone) {
#pragma HLS INLINE off
    for (int u = 0; u < UCH; u++) {
        int h = din[u].range(15, 0);
    SWB:
        for (int n = 0; n < DV * NJR; n++) {
#pragma HLS PIPELINE II = 1
            sw_t w = sq.read();
            s0p[h * SBEATS + n] = w.range(127, 0);
            if (NSP == 2) s1p[h * SBEATS + n] = w.range(16 * SWE - 1, 128);
            LZ_COUNT(LZC_SW, 16 * NSP);
        }
        sdone.write(1);
    }
}

// ================================================================== R: load S0, replay (X pass, D pass, GEMM2 pass), write S_c
// One pipelined loop shares the MM x JUR multipliers between the three passes.
#if !ERASE && !defined(C4_V3R)
// Mamba-2 R stage: GEMM2 only (S_c = G_M S0 + D''^T K), RH sub-iterations per S word (SWE / RH elements each):
// the multipliers, BF16 quantizers, combine shifters and i2bf lanes are SWE / RH wide (reference: SWE wide, half idle).
// row / matrix exponent bookkeeping of the R stage output, for the part produced one iteration earlier
template <int EH, int RH>
static inline void rexp_step(ap_uint<16 * EH> op, int hf, int jb, int rr, int& Ew, int& ErowO, int& Emx, ap_int<12> esr[DV]) {
#pragma HLS INLINE
    int E = (hf == 0) ? 0 : Ew;
    for (int e = 0; e < EH; e++) {
        int x = bexp((bf_t)op.range(16 * e + 15, 16 * e));
        E = x > E ? x : E;
    }
    Ew = E;
    if (hf == RH - 1) {
        int Eo = (jb == 0) ? 0 : ErowO;
        int Er = E > Eo ? E : Eo;
        ErowO = Er;
        if (jb == NJR - 1) {
            esr[rr] = qexp<16>(Er);
            Emx = Er > Emx ? Er : Emx;
        }
    }
}
#ifndef C4_RH
#define C4_RH 2
#endif
template <int EH>
static inline ap_uint<16 * EH> rpart(const sw_t& w, int hf) {
#pragma HLS INLINE
    ap_uint<16 * EH> r = 0;
    for (int h = 0; h < SWE / EH; h++)
        if (hf == h) r = w.range(16 * EH * h + 16 * EH - 1, 16 * EH * h);
    return r;
}
SF void rstage(const desc_t din[UCH], desc_t dout[UCH], hls::stream<sw_t>& kms, hls::stream<dmrow_t>& dms,
                   const ap_int<25> gm[UCH], const int xg[UCH], hls::stream<sw_t>& sq, hls::stream<sw_t>& sqo,
                   sw_t so[UCH][DV][NJR], ap_int<12> esr[UCH][DV], int esx[UCH]) {
#pragma HLS INLINE off
    constexpr int RH = C4_RH, EH = SWE / RH;
    for (int u = 0; u < UCH; u++) {
        desc_t d = din[u];
        dout[u] = d;
        sw_t km[MM][NJR];             // K of the window (local copy: the read needs all MM tokens per cycle)
#pragma HLS ARRAY_PARTITION variable = km complete dim = 1
#ifndef C4_NOLUTRAM
#pragma HLS BIND_STORAGE variable = km type = ram_s2p impl = lutram
#endif
    KL:
        for (int n = 0; n < MM * NJR; n++) {
#pragma HLS PIPELINE II = 1
            km[n / NJR][n % NJR] = kms.read();
        }
        int rowE[DV];
        sw_t rb[4][NJR];
#pragma HLS ARRAY_PARTITION variable = rb complete dim = 1
#ifndef C4_NOLUTRAM
#pragma HLS BIND_STORAGE variable = rb type = ram_s2p impl = lutram
#endif
        int gx = xg[u];
        ap_int<25> gmu = gm[u];
        const int NG = (DV + 2) * NJR;
        int Emx = 0;
        int ErowL = 0, ErowO = 0, Ew = 0;
        sw_t wo = 0;
        dmrow_t drr = 0;
        // output exponents one iteration late (registered part opd): the BF16 convert + exponent max + row max in
        // one cycle was the critical path (vivado-synth: 5.96 ns)
        ap_uint<16 * EH> opd = 0;
        bool vd = false;
        int hfd = 0, jbd = 0, rrd = 0;
    RL:
        for (int n = 0; n < NG * RH; n++) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = so inter RAW true distance = 2 * M_NJR * C4_RH
#pragma HLS DEPENDENCE variable = rowE inter RAW true distance = (M_NJR + 1) * C4_RH
#pragma HLS DEPENDENCE variable = rb inter RAW true distance = (M_NJR + 1) * C4_RH
            int m = n / RH, hf = n % RH;
            int i = m / NJR, jb = m % NJR;
            bool ld = i < DV && hf == 0;
            int rr = i - 2;
            bool mac = rr >= 0 && rr < DV;
            if (ld) {
                sw_t w = sq.read();                        // S0 word (i, jb) from the loader (row-major order)
                rb[i & 3][jb] = w;
                int E = 0;
                for (int e = 0; e < SWE; e++) {
                    int x = bexp(sw_get(w, e));
                    E = x > E ? x : E;
                }
                int Eo = (jb == 0) ? 0 : ErowL;
                ErowL = E > Eo ? E : Eo;
                if (jb == NJR - 1) rowE[i] = ErowL;
            }
            if (vd) {
                rexp_step<EH, RH>(opd, hfd, jbd, rrd, Ew, ErowO, Emx, esr[u]);
                if (hfd == RH - 1) {                       // S_c word (rrd, jbd) completed last iteration: write it
                    sqo.write(wo);                         // now from the register (BF16 convert -> URAM DIN
                    so[u][rrd][jbd] = wo;                  // was the critical path)
                }
            }
            vd = mac;
            if (mac) {
                sw_t wcur = rb[rr & 3][jb];
                int e0c = qexp<16>(rowE[rr]);
                if (jb == 0 && hf == 0) drr = dms.read();      // D'' row rr (rows arrive in order)
                int eD = (int)(ap_int<32>)drr.range(24 * MM + 31, 24 * MM);
                int b0 = e0c + gx;                         // unit of gm * m0
                int uu = b0 > eD ? b0 : eD;
                int dsh = b0 > eD ? b0 - eD : eD - b0;     // shift of the smaller-exponent term (the other is 0)
                // part hf of the S word and of the K words: RH:1 muxes with constant bit ranges (a variable range
                // select becomes a 128-bit barrel shifter per lane: 31k LUT in csynth for 80 of them)
                ap_uint<16 * EH> wp = rpart<EH>(wcur, hf);
                ap_uint<16 * EH> kp[MM];
#pragma HLS ARRAY_PARTITION variable = kp complete
                for (int t = 0; t < MM; t++) kp[t] = rpart<EH>(km[t][jb], hf);
                for (int e = 0; e < EH; e++) {
                    i16 m0 = qb16((bf_t)wp.range(16 * e + 15, 16 * e), e0c);
                    ap_int<48> s = 0;
                    for (int t = 0; t < MM; t++) s += (ap_int<48>)((i24)drr.range(24 * t + 23, 24 * t) * (i16)kp[t].range(16 * e + 15, 16 * e));
                    ap_int<42> s0t = gmu * m0;
                    // one of the two shifts is 0 (uu = max(b0, eD)): one barrel shifter on the smaller-exponent term
                    // (reference: two shifters; identical values)
                    ap_int<50> big = (b0 > eD) ? (ap_int<50>)s0t : (ap_int<50>)s;
                    ap_int<50> sml = (b0 > eD) ? (ap_int<50>)s : (ap_int<50>)s0t;
                    ap_int<50> tot = big + (sml >> dsh);
#pragma HLS BIND_OP variable = tot op = add impl = fabric latency = 1
                    bf_t o = i2bf1_r(tot, uu);
                    wo = (wo >> 16) | ((sw_t)o << (16 * (SWE - 1)));
                    opd.range(16 * e + 15, 16 * e) = o;
                }
                hfd = hf; jbd = jb; rrd = rr;
            }
        }
        if (vd) {
            rexp_step<EH, RH>(opd, hfd, jbd, rrd, Ew, ErowO, Emx, esr[u]);
            if (hfd == RH - 1) {
                sqo.write(wo);
                so[u][rrd][jbd] = wo;
            }
        }
        esx[u] = qexp<16>(Emx);
    }
}
#else
#if ERASE
SF void rstage(const desc_t din[UCH], desc_t dout[UCH], const sw_t km[UCH][MM][NJR], const int ek[UCH][MM],
                   const i16 vm[UCH][MM][DV], const int ev[UCH][MM], const ap_int<25> tm[UCH][MM][MM], const int et[UCH],
                   const float gam[UCH][MM], const float bo[UCH][MM],
                   const ap_int<25> gm[UCH], const int xg[UCH], hls::stream<sw_t>& sq, hls::stream<sw_t>& sqo, sw_t so[UCH][DV][NJR],
                   ap_int<12> esr[UCH][DV], int esx[UCH]) {
#else
SF void rstage(const desc_t din[UCH], desc_t dout[UCH], const sw_t km[UCH][MM][NJR], const i24 dmi[UCH][MM][DV],
                   const int edi[UCH][DV], const ap_int<25> gm[UCH], const int xg[UCH], hls::stream<sw_t>& sq, hls::stream<sw_t>& sqo,
                   sw_t so[UCH][DV][NJR], ap_int<12> esr[UCH][DV], int esx[UCH]) {
#endif
#pragma HLS INLINE off
    for (int u = 0; u < UCH; u++) {
        desc_t d = din[u];
        dout[u] = d;
        int rowE[DV];
#if ERASE
        i24 dm[MM][DV];
#pragma HLS ARRAY_PARTITION variable = dm complete dim = 1
        int ed[DV];
#else
        sw_t rb[4][NJR];
#pragma HLS ARRAY_PARTITION variable = rb complete dim = 1
#endif
        int gx = xg[u];
        ap_int<25> gmu = gm[u];
#if ERASE
        ap_int<18> zm[MM][DV];
#pragma HLS ARRAY_PARTITION variable = zm complete dim = 1
        int ez[DV];
        i40 xr[4][MM];
#pragma HLS ARRAY_PARTITION variable = xr complete dim = 0
        float zf[4][MM];
#pragma HLS ARRAY_PARTITION variable = zf complete dim = 0
        int zE[4];
#pragma HLS ARRAY_PARTITION variable = zE complete
        int e0r[4];
#pragma HLS ARRAY_PARTITION variable = e0r complete
        const int NA = (DV + 6) * NJR;
        constexpr int NTB = (MM + JUR - 1) / JUR;
        const int ND = DV * NTB;
#else
        const int NA = 0, ND = 0;
#endif
        const int NG = (ERASE ? DV : DV + 2) * NJR;
        i40 xacc[MM];
#pragma HLS ARRAY_PARTITION variable = xacc complete
        i48 dacc[MM];
#pragma HLS ARRAY_PARTITION variable = dacc complete
        int Emx = 0;
        int ErowL = 0, ErowO = 0, zrun = 0;
    RL:
        for (int n = 0; n < NA + ND + NG; n++) {
#pragma HLS PIPELINE II = 1
// The loop is ~150 stages deep (DDR read latency), so every array carried between rows declares its true minimum
// RAW distance in iterations (rows are consumed 2 rows after they are produced: distance >= NJR + 1).
// 'inter false' here would let a consumer read before the producer's write lands (co-sim mismatch).
#pragma HLS DEPENDENCE variable = so inter RAW true distance = 2 * M_NJR
#pragma HLS DEPENDENCE variable = rowE inter RAW true distance = M_NJR + 1
#if ERASE
#pragma HLS DEPENDENCE variable = xr inter RAW true distance = M_NJR + 1
#pragma HLS DEPENDENCE variable = e0r inter RAW true distance = M_NJR + 1
#pragma HLS DEPENDENCE variable = zf inter RAW true distance = M_NJR + 1
#pragma HLS DEPENDENCE variable = zE inter RAW true distance = M_NJR + 1
// zm/ez: written for row r at iteration (r+6) NJR, read in ph 1 at NA + r NTB: distance >= NJR + (DV-1) NTB
// dm/ed: written in ph 1 at NA + r NTB + NTB-1, read in ph 2 at NA + ND + r NJR: distance >= (DV-1) NTB + 1
#pragma HLS DEPENDENCE variable = zm inter RAW true distance = M_NJR + DV - 1
#pragma HLS DEPENDENCE variable = ez inter RAW true distance = M_NJR + DV - 1
#pragma HLS DEPENDENCE variable = dm inter RAW true distance = DV
#pragma HLS DEPENDENCE variable = ed inter RAW true distance = DV
#else
#pragma HLS DEPENDENCE variable = rb inter RAW true distance = M_NJR + 1
#endif
            int ph = n < NA ? 0 : (n < NA + ND ? 1 : 2);
            int m = ph == 0 ? n : (ph == 1 ? n - NA : n - NA - ND);
            // ---- operands of the shared grid
            ap_int<25> av[MM][JUR];
            ap_int<18> bv[MM][JUR];
#pragma HLS ARRAY_PARTITION variable = av complete dim = 0
#pragma HLS ARRAY_PARTITION variable = bv complete dim = 0
            int i = 0, jb = 0, tb = 0;
            sw_t wcur = 0, wsel = 0;
            int rr = 0;
            bool ld = false, mac = false;
            if (ph == 0) {
                i = m / NJR; jb = m % NJR;
                ld = i < DV;
                rr = i - 2;                                // X of row i-2 (S0 row and rowE complete)
                mac = rr >= 0 && rr < DV;
            } else if (ph == 1) {
#if ERASE
                i = m / NTB; tb = m % NTB;
                mac = true;
#endif
            } else {
                i = m / NJR; jb = m % NJR;
                ld = !ERASE && i < DV;
                rr = ERASE ? i : i - 2;
                mac = rr >= 0 && rr < DV;
            }
            // ---- load S0 word (row i) from DDR into so[] (X pass, or Mamba skewed GEMM2 pass)
            if (ld) {
                sw_t w = sq.read();                        // S0 word (i, jb) from the loader (row-major order)
#if ERASE
                wsel = w;                                  // S0 word -> so (single write port use per iteration)
#else
                rb[i & 3][jb] = w;
#endif
                int E = 0;
                for (int e = 0; e < SWE; e++) {
                    int x = bexp(sw_get(w, e));
                    E = x > E ? x : E;
                }
                int Eo = (jb == 0) ? 0 : ErowL;
                ErowL = E > Eo ? E : Eo;
                if (jb == NJR - 1) rowE[i] = ErowL;
            }
            int e0c = 0;
            if (mac && ph != 1) {
#if ERASE
                wcur = so[u][rr][jb];
#else
                wcur = rb[rr & 3][jb];
#endif
                e0c = qexp<16>(rowE[rr]);
            }
            i16 m0[JUR];
#pragma HLS ARRAY_PARTITION variable = m0 complete
            for (int e = 0; e < SWE; e++) m0[e] = qb16(sw_get(wcur, e), e0c);
            for (int t = 0; t < MM; t++)
                for (int e = 0; e < SWE; e++) {
                    if (ph == 0) {
                        av[t][e] = m0[e];
                        bv[t][e] = (i16)km[u][t][jb].range(16 * e + 15, 16 * e);
                    }
#if ERASE
                    else if (ph == 1) {
                        int tau = tb * JUR + e;
                        av[t][e] = tau < MM ? tm[u][t][tau < MM ? tau : 0] : (ap_int<25>)0;
                        bv[t][e] = tau < MM ? zm[tau < MM ? tau : 0][i] : (ap_int<18>)0;
                    }
#endif
                    else {
#if ERASE
                        av[t][e] = dm[t][rr < DV && rr >= 0 ? rr : 0];
#else
                        av[t][e] = dmi[u][t][rr < DV && rr >= 0 ? rr : 0];
#endif
                        bv[t][e] = (i16)km[u][t][jb].range(16 * e + 15, 16 * e);
                    }
                }
            ap_int<43> pr[MM][JUR];
#pragma HLS ARRAY_PARTITION variable = pr complete dim = 0
            for (int t = 0; t < MM; t++)
                for (int e = 0; e < SWE; e++) pr[t][e] = av[t][e] * bv[t][e];
            // ---- X pass (ph 0) and D pass (ph 1): reduce over e, accumulate over blocks
            if (ph == 0 && mac) {
                for (int t = 0; t < MM; t++) {
                    i40 s = 0;
                    for (int e = 0; e < SWE; e++) s += (i40)pr[t][e];
                    xacc[t] = (jb == 0 ? (i40)0 : xacc[t]) + s;
                }
#if ERASE
                if (jb == NJR - 1)
                    for (int t = 0; t < MM; t++) xr[rr & 3][t] = xacc[t];
                if (jb == NJR - 1) e0r[rr & 3] = e0c;
#endif
            }
#if ERASE
            if (ph == 0) {
                // Z for row r2 = i - 4 (X of r2 complete since row i - 2): ZL tokens per cycle
                int r2 = i - 4;
                if (r2 >= 0 && r2 < DV) {
                    int Ez = (jb == 0) ? 0 : zrun;          // running max exponent of Z row r2 (register)
                    for (int zl = 0; zl < ZL; zl++) {
                        int t = jb * ZL + zl;
                        if (t < MM) {
                            float x = i2f1<40>(xr[r2 & 3][t], e0r[r2 & 3] + ek[u][t]);
                            float v = i2f1<16>(vm[u][t][r2], ev[u][t]);
                            float z = bo[u][t] * (v - gam[u][t] * x);
                            zf[r2 & 3][t] = z;
                            int E = fexp(z);
                            Ez = E > Ez ? E : Ez;
                        }
                    }
                    zrun = Ez;
                    if (jb == NJR - 1) zE[r2 & 3] = Ez;
                }
                // quantize Z row r3 = i - 6 (Z of r3 complete since row i - 2; per column of Z over t: 18 bit)
                int r3 = i - 6;
                if (r3 >= 0 && r3 < DV && jb == 0) {
                    int e = qexp<18>(zE[r3 & 3]);
                    ez[r3] = e;
                    for (int t = 0; t < MM; t++) zm[t][r3] = qf<18>(zf[r3 & 3][t], e);
                }
            }
            if (ph == 1) {
                for (int t = 0; t < MM; t++) {
                    i48 s = 0;
                    for (int e = 0; e < SWE; e++) s += (i48)pr[t][e];
                    dacc[t] = (tb == 0 ? (i48)0 : dacc[t]) + s;
                }
                if (tb == NTB - 1) {
                    ap_uint<48> o = 0;
                    for (int t = 0; t < MM; t++) o |= absu<48>(dacc[t]);
                    int sh = blen<48>(o) - 23;
                    ed[i] = et[u] + ez[i] + sh;
                    for (int t = 0; t < MM; t++) dm[t][i] = qsh<24, 48>(dacc[t], sh);
                }
            }
#endif
            // ---- GEMM2 pass (ph 2): reduce over t, add G_M S0, BF16 out
            if (ph == 2 && mac) {
#if ERASE
                int eD = ed[rr];
#else
                int eD = edi[u][rr];
#endif
                int b0 = e0c + gx;                         // unit of gm * m0
                int uu = b0 > eD ? b0 : eD;
                int dsh = b0 > eD ? b0 - eD : eD - b0;     // shift of the smaller-exponent term (the other is 0)
                sw_t wo = 0;
                int E = 0;
                for (int e = 0; e < SWE; e++) {
                    ap_int<48> s = 0;
                    for (int t = 0; t < MM; t++) s += (ap_int<48>)pr[t][e];
                    ap_int<42> s0t = gmu * m0[e];
                    // one of the two shifts is 0 (uu = max(b0, eD)): one barrel shifter on the smaller-exponent term
                    // (reference: two shifters; identical values)
                    ap_int<50> big = (b0 > eD) ? (ap_int<50>)s0t : (ap_int<50>)s;
                    ap_int<50> sml = (b0 > eD) ? (ap_int<50>)s : (ap_int<50>)s0t;
                    ap_int<50> tot = big + (sml >> dsh);
#pragma HLS BIND_OP variable = tot op = add impl = fabric latency = 1
                    bf_t o = i2bf1_r(tot, uu);
                    wo.range(16 * e + 15, 16 * e) = o;
                    int x = bexp(o);
                    E = x > E ? x : E;
                }
                wsel = wo;
                sqo.write(wo);                             // S_c word (rr, jb) to the writer (row-major order)
                int Eo = (jb == 0) ? 0 : ErowO;
                int Er = E > Eo ? E : Eo;
                ErowO = Er;
                if (jb == NJR - 1) {
                    esr[u][rr] = qexp<16>(Er);
                    Emx = Er > Emx ? Er : Emx;
                }
            }
            if (ph == 0 ? (ld && ERASE) : (ph == 2 && mac)) so[u][ph == 0 ? i : rr][jb] = wsel;
        }
        esx[u] = qexp<16>(Emx);   // (end of RL loop above)
    }
}
#endif

// ================================================================== QL: load Q_prev (slot p) rows
// Separate early process: a process that reads a top-level argument is a start process of the DATAFLOW region, and
// the region accepts the next head only when every start process is ready (Y would serialize TF1..Y).
SF void qload(const desc_t din[UCH], const beat_t* fq, const beat_t* fq3, int foff, int psz, rw_t qraw[UCH][DV]) {
#pragma HLS INLINE off
    // Q_prev of slot (h, p), de-interleaved: Q beat q (flat beat BBEATS + q) is in part q % 4 at word (BBEATS + q) / 4.
    // One burst per part; a row (RR/8 beats) is assembled across the parts by read-modify-write of qraw.
    // Parts 0, 1 through fq (gmem2), parts 2, 3 through fq3 (gmem3): m_axi adapter fix (see lazylr.cpp).
    for (int u = 0; u < UCH; u++) {
        desc_t d = din[u];
        int h = d.range(15, 0), p = d[31];
        const int base = foff + (p * NSLOT + h) * FWORDS + BBEATS / 4;
    QLP01:  // one unconditional access per port and loop (burst inference)
        for (int i = 0; i < 2; i++) {
        QLB01:
            for (int n = 0; n < QBEATS / 4; n++) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = qraw inter false
                const int q = 4 * n + i, row = q / (RR / 8), w = q % (RR / 8);
                beat_t b = fq[i * psz + base + n];
                rw_t x = (w == 0) ? (rw_t)0 : qraw[u][row];
                bset<RR / 8>(x, w, b);
                qraw[u][row] = x;
                LZ_COUNT(LZC_QR, 16);
            }
        }
    QLP23:
        for (int i = 2; i < 4; i++) {
        QLB23:
            for (int n = 0; n < QBEATS / 4; n++) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = qraw inter false
                const int q = 4 * n + i, row = q / (RR / 8), w = q % (RR / 8);
                beat_t b = fq3[i * psz + base + n];
                rw_t x = (w == 0) ? (rw_t)0 : qraw[u][row];
                bset<RR / 8>(x, w, b);
                qraw[u][row] = x;
                LZ_COUNT(LZC_QR, 16);
            }
        }
    }
}

#ifndef C4_QPL
#define C4_QPL 2       // column lanes of the QP stage (Q' exponents and quantization)
#endif
// ================================================================== QP: Q' = Q_prev with the S row exponents folded in,
// quantized per column (its own stage so that Y is Y1L only), QPL lanes.
SF void qpstage(const ap_int<12> esr[UCH][DV], const int esx[UCH], const rw_t qb[UCH][DV], rw_t qq[UCH][DV],
                    int ey1[UCH][RR], ap_int<12> esro[UCH][DV], int esxo[UCH]) {
#pragma HLS INLINE off
    constexpr int QPL = C4_QPL;
    for (int u = 0; u < UCH; u++) {
        int ex = esx[u];
        esxo[u] = ex;
        int Ec[RR];
#pragma HLS ARRAY_PARTITION variable = Ec complete
        int er[DV];
        rw_t qsr = 0;
    QLD:    // column exponents of Q' (QPL columns per cycle)
        for (int n = 0; n < DV * (RR / QPL); n++) {
#pragma HLS PIPELINE II = 1
            int i = n / (RR / QPL), cb = n % (RR / QPL);
            rw_t x = (cb == 0) ? qb[u][i] : qsr;
            int eri = esr[u][i];
            int off = eri - ex;                     // <= 0
            if (cb == 0) {
                er[i] = eri;
                esro[u][i] = eri;
            }
            for (int l = 0; l < QPL; l++) {
                int c = cb * QPL + l;
                int E = bexp((bf_t)x.range(16 * l + 15, 16 * l));
                int Ee = E == 0 ? 0 : E + off;
                int Eo = (i == 0) ? 0 : Ec[c];
                Ec[c] = Ee > Eo ? Ee : Eo;
            }
            qsr = x >> (16 * QPL);
        }
        int eq[RR];
#pragma HLS ARRAY_PARTITION variable = eq complete
        for (int c = 0; c < RR; c++) {
            eq[c] = qexp<16>(Ec[c]);
            ey1[u][c] = ex + eq[c];
        }
        rw_t qr = 0;
    QQ:
        for (int n = 0; n < DV * (RR / QPL); n++) {
#pragma HLS PIPELINE II = 1
            int i = n / (RR / QPL), cb = n % (RR / QPL);
            rw_t x = (cb == 0) ? qb[u][i] : qsr;
            int d = er[i] - ex;
            for (int l = 0; l < QPL; l++) {
                ap_uint<16> q = (ap_uint<16>)qb16((bf_t)x.range(16 * l + 15, 16 * l), eq[cb * QPL + l] - d);
                qr = (qr >> 16) | ((rw_t)q << (16 * (RR - 1)));
            }
            qsr = x >> (16 * QPL);
            if (cb == RR / QPL - 1) qq[u][i] = qr;
        }
    }
}

// ================================================================== Y: Y1 = So^T Q' (Q' from QP)
SF void ystage(const desc_t din[UCH], desc_t dout[UCH], const sw_t so[UCH][DV][NJR], const ap_int<12> esr[UCH][DV],
                   const int esx[UCH], const rw_t qq[UCH][DV], yh_t y1[UCH][2 * DK], sw_t sob[UCH][DV][NJR],
                   ap_int<12> esrb[UCH][DV], int esxb[UCH]) {
#pragma HLS INLINE off
    static i40 acc[RR][JUY];   // accumulators: zero at start, reset at every block end (persist across heads)
#pragma HLS ARRAY_PARTITION variable = acc complete dim = 0
    for (int u = 0; u < UCH; u++) {
        desc_t d = din[u];
        dout[u] = d;
        int ex = esx[u];
        esxb[u] = ex;
        int er[DV];
    ER:
        for (int i = 0; i < DV; i++) {
#pragma HLS PIPELINE II = 1
            int eri = esr[u][i];
            er[i] = eri;
            esrb[u][i] = eri;
        }
        i40 hold[RR][JUY];
#pragma HLS ARRAY_PARTITION variable = hold complete dim = 0
    Y1L:    // + JUY drain iterations (no separate drain loop)
        for (int n = 0; n < NJY * DV + 2 * JUY; n++) {
#pragma HLS PIPELINE II = 1
            int jb = n / DV, i = n % DV;
            bool act = jb < NJY;
            int jw = act ? jb : NJY - 1;
            sw_t w = so[u][i][jw / SUBY];
            if (act && jb % SUBY == 0) sob[u][i][jw / SUBY] = w;
            int sub = jw % SUBY;
            int eri = er[i];
            rw_t qrow = qq[u][i];
            i16 sv[JUY];
#pragma HLS ARRAY_PARTITION variable = sv complete
            for (int e = 0; e < JUY; e++) sv[e] = qb16(fget<SWE>(w, sub * JUY + e), eri);
            // rows of the previous block leave the hold registers one per cycle (no JUY x R write port)
            if (jb > 0 && i < 2 * JUY) {             // half a row per cycle
                int rr = i / 2, hw = i % 2;
                yh_t half;
                for (int c = 0; c < RR / 2; c++) half.range(40 * c + 39, 40 * c) = (ap_uint<40>)hold[hw * (RR / 2) + c][rr];
                y1[u][2 * ((jb - 1) * JUY + rr) + hw] = half;
            }
            if (act)
                for (int c = 0; c < RR; c++) {
                    i16 q = rw_get(qrow, c);
                    for (int e = 0; e < JUY; e++) {
                        // reset after the add (register D = 0 at the block end = synchronous reset), not a select on
                        // the adder input: microbench accrst 3.9k -> 2.6k LUT per 64 MACs [vivado-synth]
                        i40 t = acc[c][e] + sv[e] * q;
                        if (i == DV - 1) {
                            hold[c][e] = t;
                            acc[c][e] = 0;
                        } else acc[c][e] = t;
                    }
                }
        }
    }
}

// ================================================================== Gram helper: per-column quantized rows -> FP32 G (+ shift)
// Lower triangle only: pair p covers column p (rows e <= p) and column R-1-p (rows e <= R-1-p), R+1 lanes in all.
template <int NR, int GP, int ID>    // ID: one static accumulator set per caller (G1, G2)
static void gram(const rw_t ym[NR], const int ey[RR], float G[RR][RR]) {
#pragma HLS INLINE
    constexpr int NP = RR / 2, NL = RR + 1;
    i40 gp[NP][NL];
#pragma HLS ARRAY_PARTITION variable = gp complete dim = 2
#pragma HLS ARRAY_PARTITION variable = gp cyclic factor = GP dim = 1
    i40 acc[GP][NL];          // (reset-after-add was larger here: +0.65k LUT)
#pragma HLS ARRAY_PARTITION variable = acc complete dim = 0
GR:
    for (int n = 0; n < (NP / GP) * NR; n++) {
#pragma HLS PIPELINE II = 1
        int pb = n / NR, j = n % NR;
        rw_t r = ym[j];
        i16 rv[RR];
#pragma HLS ARRAY_PARTITION variable = rv complete
        for (int c = 0; c < RR; c++) rv[c] = rw_get(r, c);
        for (int g = 0; g < GP; g++) {
            int p = pb * GP + g;
            for (int e = 0; e < NL; e++) {
                bool lo = e <= p;
                int ca = lo ? p : RR - 1 - p;
                int cb = lo ? e : e - p - 1;
                ap_int<32> pp = rv[ca] * rv[cb];
#pragma HLS BIND_OP variable = pp op = mul impl = SMALL_IMPL
                acc[g][e] = (j == 0 ? (i40)0 : acc[g][e]) + pp;
                if (j == NR - 1) gp[p][e] = acc[g][e];
            }
        }
    }
GC:
    for (int n = 0; n < NP * NL; n++) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = G inter false
        int p = n / NL, e = n % NL;
        bool lo = e <= p;
        int c = lo ? p : RR - 1 - p;
        int x = lo ? e : e - p - 1;
        float v = i2f1<40>(gp[p][e], ey[c] + ey[x]);
        G[c][x] = v;
        G[x][c] = v;
    }
    // shift 1e-6 * max diag + 1e-30 (as lowbit_core.cholqr on the first pass of each call)
    // diagonal entries are >= 0: compare the FP32 bit patterns as integers (no fcmp on the loop-carried path)
    ap_uint<32> mdb = 0;
GD:
    for (int c = 0; c < RR; c++) {
#pragma HLS PIPELINE II = 1
        float v = G[c][c];
        uint32_t vb;
        memcpy(&vb, &v, 4);
        ap_uint<32> vbi = vb;
        mdb = vbi > mdb ? vbi : mdb;
    }
    uint32_t mdu = mdb;
    float md;
    memcpy(&md, &mdu, 4);
    float sh = 1e-6f * md + 1e-30f;
GS:
    for (int c = 0; c < RR; c++) {
#pragma HLS PIPELINE II = 1
        G[c][c] = G[c][c] + sh;
    }
}

// ================================================================== G1: quantize Y1 per column, Gram
SF void g1stage(const yh_t y1[UCH][2 * DK], const int ey1[UCH][RR], hls::stream<rw_t>& ym, int ey[UCH][RR], float g[UCH][RR][RR]) {
#pragma HLS INLINE off
    for (int u = 0; u < UCH; u++) {
        ap_uint<40> o[RR];
#pragma HLS ARRAY_PARTITION variable = o complete
        constexpr int CPH = (RR / 2) / QK2, CPQ = (RR / 2) / QK;   // cycles per half row
        static_assert((RR / 2) % QK2 == 0 && (RR / 2) % QK == 0, "Y1 half rows");
        yh_t msr = 0;
    MX:     // column OR of |Y1|, QK2 columns per cycle
        for (int n = 0; n < DK * (RR / QK2); n++) {
#pragma HLS PIPELINE II = 1
            int j = n / (RR / QK2), cb = n % (RR / QK2);
            yh_t r = (cb % CPH == 0) ? y1[u][2 * j + cb / CPH] : msr;
            for (int l = 0; l < QK2; l++) {
                int c = cb * QK2 + l;
                o[c] = (j == 0 ? (ap_uint<40>)0 : o[c]) | absu<40>((i40)r.range(40 * l + 39, 40 * l));
            }
            msr = r >> (40 * QK2);
        }
        int sh[RR], eyl[RR];
#pragma HLS ARRAY_PARTITION variable = sh complete
#pragma HLS ARRAY_PARTITION variable = eyl complete
    SHL:    // one column per cycle (not R lanes unrolled)
        for (int c = 0; c < RR; c++) {
#pragma HLS PIPELINE II = 1
            int shc = blen<40>(o[c]) - 15;
            sh[c] = shc;
            eyl[c] = ey1[u][c] + shc;
            ey[u][c] = ey1[u][c] + shc;
        }
        rw_t yl[DK];
        yh_t ash = 0;
        rw_t r = 0;
    QZ:     // QK columns per cycle: row j in a shift register (low QK fields first), output shifts in at the top
        for (int n = 0; n < DK * (RR / QK); n++) {
#pragma HLS PIPELINE II = 1
            int j = n / (RR / QK), cb = n % (RR / QK);
            yh_t a = (cb % CPQ == 0) ? y1[u][2 * j + cb / CPQ] : ash;
            for (int l = 0; l < QK; l++) {
                ap_uint<16> q = (ap_uint<16>)qsh1<16, 40>((i40)a.range(40 * l + 39, 40 * l), sh[cb * QK + l]);
                r = (r >> 16) | ((rw_t)q << (16 * (RR - 1)));
            }
            ash = a >> (40 * QK);
            if (cb == RR / QK - 1) {
                yl[j] = r;
                ym.write(r);
            }
        }
        gram<DK, GP1, 1>(yl, eyl, g[u]);
    }
}

// ================================================================== Cholesky unit: G = L D L^T, Linv = D^-1/2 Lu^-1
// Right-looking elimination applied to [G | I] in one R x R array (A trailing part and N = Lu^-1 share it),
// CL lanes over rows, one column per iteration; last step scales by D^-1/2 on the same lanes.
SF void chol_unit(const float G[RR][RR], float Li[RR][RR]) {
#pragma HLS INLINE off
    constexpr int NH = RR / CL;
    float A[RR][RR];
#pragma HLS ARRAY_PARTITION variable = A cyclic factor = M_CL dim = 1
#ifndef C4_NOLUTRAM
#pragma HLS BIND_STORAGE variable = A type = ram_s2p impl = lutram
#endif
    float Dg[RR], rs[RR];
    float cj[RR];
#pragma HLS ARRAY_PARTITION variable = cj complete
    float sx[RR];
CP:
    for (int n = 0; n < NH * RR; n++) {
#pragma HLS PIPELINE II = 1
        int h = n / RR, x = n % RR;
        for (int l = 0; l < CL; l++) A[h * CL + l][x] = G[h * CL + l][x];
    }
STEP:
    for (int j = 0; j <= RR; j++) {
        float ej = 1.0f;
        if (j < RR) {
        CJ:
            for (int hh = 0; hh < NH; hh++) {
#pragma HLS PIPELINE II = 1
                for (int l = 0; l < CL; l++) cj[hh * CL + l] = A[hh * CL + l][j];
            }
            float dj = cj[j];
            Dg[j] = dj;
            ej = 1.0f / dj;
        } else {
        RS:
            for (int i = 0; i < RR; i++) {
#pragma HLS PIPELINE II = 1
                rs[i] = 1.0f / HSQRT(Dg[i]);
            }
        }
        int h0 = (j < RR) ? j / CL : 0;
    MAIN:   // row groups h0..NH-1 only (rows below the pivot group are final)
        for (int n = 0; n < (NH - h0) * RR; n++) {
#pragma HLS LOOP_TRIPCOUNT min = RR max = NH * RR
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = A inter false
#pragma HLS DEPENDENCE variable = sx inter RAW true distance = RR
            int hh = n / RR, x = n % RR;
            int h = hh + h0;
            float mv[CL];
#pragma HLS ARRAY_PARTITION variable = mv complete
            for (int l = 0; l < CL; l++) mv[l] = A[h * CL + l][x];
            float s = 0.0f;
            if (j < RR) {
                if (hh == 0) {
                    float nj = mv[j % CL];
                    float src = x < j ? nj : (x == j ? 1.0f : cj[x]);
                    s = ej * src;
                    sx[x] = s;
                } else s = sx[x];
            }
            for (int l = 0; l < CL; l++) {
                int i = h * CL + l;
                bool fin = j == RR;
                float nv = x < i ? mv[l] : (x == i ? 1.0f : 0.0f);
                float base = (fin || x == j) ? 0.0f : mv[l];
                float fa = fin ? nv : cj[i];
                float fb = fin ? -rs[i] : s;
                float r = base - fa * fb;
                if (!fin && i > j && x <= i) A[i][x] = r;
                if (fin) Li[i][x] = r;
            }
        }
    }
}

SF void cstage(const float g[UCH][RR][RR], float li[UCH][RR][RR]) {
#pragma HLS INLINE off
    for (int u = 0; u < UCH; u++) {
#pragma HLS UNROLL
        chol_unit(g[u], li[u]);
    }
}

#ifndef C4_G2SPLIT
// Default: split. Merged, the process runs gram (~1k) and Cholesky (~2.4k: CP 130 + 17 steps x (CJ + fdiv + MAIN
// fill + rows)) in series = ~3.4k > rstage 2.4k (co-sim: 71,155 vs 70,473 cycles per call) and saves no LUT
// (vivado-synth: g2 3.5k + chol 3.6k vs g2c 7.3k).
#define C4_G2SPLIT 1
#endif
// G2 + Cholesky 2 in one process: 951 + 1323 cycles per head fit the engine interval; saves the G2 PIPO
// and a process. Same arithmetic as g2stage + cstage.
SF void g2cstage(hls::stream<rw_t>& y2, const int ey2[UCH][RR], float li[UCH][RR][RR]) {
#pragma HLS INLINE off
    for (int u = 0; u < UCH; u++) {
        rw_t yl[DV];
        int eyl[RR];
        for (int c = 0; c < RR; c++) eyl[c] = ey2[u][c];
        for (int i = 0; i < DV; i++) {
#pragma HLS PIPELINE II = 1
            yl[i] = y2.read();
        }
        float g[RR][RR];
#pragma HLS ARRAY_PARTITION variable = g cyclic factor = M_CL dim = 1
#ifndef C4_NOLUTRAM
#pragma HLS BIND_STORAGE variable = g type = ram_2p impl = lutram
#endif
        gram<DV, GP2, 2>(yl, eyl, g);
        chol_unit(g, li[u]);
    }
}

// ================================================================== Linv row quantization with the Y column exponents folded in
#if C4_LQL == 1
// one element per cycle (row d, column x); E[d] is a running max in a register (row-major order)
static void lquant(const float Li[RR][RR], const int ey[RR], rw_t lm[RR], int el[RR]) {
#pragma HLS INLINE
    int Er = 0;
LQ1:
    for (int n = 0; n < RR * RR; n++) {
#pragma HLS PIPELINE II = 1
        int d = n / RR, x = n % RR;
        float v = (x <= d) ? fscale(Li[d][x], ey[x]) : 0.0f;
        int f = fexp(v);
        int Eo = (x == 0) ? 0 : Er;
        Er = f > Eo ? f : Eo;
        if (x == RR - 1) el[d] = qexp<16>(Er);
    }
    rw_t sr = 0;
LQ2:
    for (int n = 0; n < RR * RR; n++) {
#pragma HLS PIPELINE II = 1
        int d = n / RR, x = n % RR;
        float v = (x <= d) ? fscale(Li[d][x], ey[x]) : 0.0f;
        ap_uint<16> q = (ap_uint<16>)qf<16>(v, el[d]);
        sr = (sr >> 16) | ((rw_t)q << (16 * (RR - 1)));   // field x enters at the top, ends at x
        if (x == RR - 1) lm[d] = sr;
    }
}
#else
static void lquant(const float Li[RR][RR], const int ey[RR], rw_t lm[RR], int el[RR]) {
#pragma HLS INLINE
    constexpr int NH = RR / CL;
    int E[RR];
#pragma HLS ARRAY_PARTITION variable = E complete
    for (int d = 0; d < RR; d++) E[d] = 0;
LQ1:
    for (int n = 0; n < NH * RR; n++) {
#pragma HLS PIPELINE II = 1
        int h = n / RR, x = n % RR;
        for (int l = 0; l < CL; l++) {
            int d = h * CL + l;
            float v = (x <= d) ? fscale(Li[d][x], ey[x]) : 0.0f;
            int f = fexp(v);
            E[d] = f > E[d] ? f : E[d];
        }
    }
    for (int d = 0; d < RR; d++) el[d] = qexp<16>(E[d]);
    rw_t sr[CL];
#pragma HLS ARRAY_PARTITION variable = sr complete
LQ2:
    for (int n = 0; n < NH * RR; n++) {
#pragma HLS PIPELINE II = 1
        int h = n / RR, x = n % RR;
        for (int l = 0; l < CL; l++) {
            int d = h * CL + l;
            float v = (x <= d) ? fscale(Li[d][x], ey[x]) : 0.0f;
            ap_uint<16> q = (ap_uint<16>)qf<16>(v, el[d]);
            rw_t t = (sr[l] >> 16) | ((rw_t)q << (16 * (RR - 1)));   // field x enters at the top, ends at x
            sr[l] = t;
            if (x == RR - 1) lm[d] = t;
        }
    }
}
#endif

// ================================================================== W: W = Yo1 Linv1'^T, quantize per column
SF void wstage(hls::stream<rw_t>& ym, const int ey[UCH][RR], const float li[UCH][RR][RR], hls::stream<rw_t>& wm, int ew[UCH][RR]) {
#pragma HLS INLINE off
    for (int u = 0; u < UCH; u++) {
        rw_t lm[RR];        // L^-1 rows: WU LUTRAM banks read by the lane index (not registers + 256-bit (R/WU):1 muxes)
#pragma HLS ARRAY_PARTITION variable = lm cyclic factor = M_WU
#ifndef C4_NOLUTRAM
#pragma HLS BIND_STORAGE variable = lm type = ram_s2p impl = lutram
#endif
        int el[RR];
#pragma HLS ARRAY_PARTITION variable = el complete
        int eyl[RR];
        for (int c = 0; c < RR; c++) eyl[c] = ey[u][c];
#ifndef WV_NOLQ
        lquant(li[u], eyl, lm, el);
#else
        for (int c = 0; c < RR; c++) { lm[c] = 0; el[c] = eyl[c]; }
#endif
        // W rows leave WL as QK-lane chunks through a local FIFO (instead of yw_t wa[DK] = 9 BRAM36 and a
        // 640-bit shift register in WQ)
        static_assert(QK % WU == 0, "W chunking: one chunk write per WL iteration at most");
        hls::stream<ap_uint<40 * QK> > wq("wq");
#pragma HLS STREAM variable = wq depth = DK * (RR / QK)
        ap_uint<40> o[RR];
#pragma HLS ARRAY_PARTITION variable = o complete
        for (int c = 0; c < RR; c++) o[c] = 0;
        yw_t wrow = 0;
        rw_t yrr = 0;
    WL:
        for (int n = 0; n < DK * (RR / WU); n++) {
#pragma HLS PIPELINE II = 1 style = flp   // no frp prefetch FIFO on the output streams
            int j = n / (RR / WU), db = n % (RR / WU);
            if (db == 0) yrr = ym.read();
            rw_t yr = yrr;
            for (int w = 0; w < WU; w++) {
                int dd = db * WU + w;
                i40 s = 0;
                for (int c = 0; c < RR; c++) {
                    ap_int<32> pp = rw_get(yr, c) * rw_get(lm[dd], c);
#pragma HLS BIND_OP variable = pp op = mul impl = SMALL_IMPL
                    s += pp;
                }
                wrow = (wrow >> 40) | ((yw_t)(ap_uint<40>)s << (40 * (RR - 1)));
                o[dd] |= absu<40>(s);
            }
            if (((db + 1) * WU) % QK == 0) wq.write((ap_uint<40 * QK>)wrow.range(40 * RR - 1, 40 * (RR - QK)));
        }
        int sh[RR];
#pragma HLS ARRAY_PARTITION variable = sh complete
    SHW:    // one column per cycle
        for (int c = 0; c < RR; c++) {
#pragma HLS PIPELINE II = 1
            int shc = blen<40>(o[c]) - 15;
            sh[c] = shc;
            ew[u][c] = el[c] + shc;
        }
        rw_t r = 0;
    WQ:     // QK columns per cycle (as QZ in G1)
        for (int n = 0; n < DK * (RR / QK); n++) {
#pragma HLS PIPELINE II = 1
            int j = n / (RR / QK), cb = n % (RR / QK);
            ap_uint<40 * QK> a = wq.read();
            for (int l = 0; l < QK; l++) {
                ap_uint<16> q = (ap_uint<16>)qsh1<16, 40>((i40)a.range(40 * l + 39, 40 * l), sh[cb * QK + l]);
                r = (r >> 16) | ((rw_t)q << (16 * (RR - 1)));
            }
            if (cb == RR / QK - 1) wm.write(r);
        }
    }
}

static_assert(NJY >= RR, "SW1 deferred column exponents need NJY >= R");
// ================================================================== SW1: Y2 = So(per row) W, quantize per column
SF void sw1stage(const sw_t so[UCH][DV][NJR], const ap_int<12> esr[UCH][DV], const int esx[UCH], hls::stream<rw_t>& wm,
                     const int ew[UCH][RR], hls::stream<yc_t>& yr2, hls::stream<int>& yer, hls::stream<int>& bq,
                     int ey2a[UCH][RR], int ey2b[UCH][RR], sw_t soc[UCH][DV][NJR], int esxc[UCH]) {
#pragma HLS INLINE off
    for (int u = 0; u < UCH; u++) {
        esxc[u] = esx[u];
        rw_t wl[DK];
#pragma HLS ARRAY_PARTITION variable = wl cyclic factor = M_JUY
#ifndef C4_NOLUTRAM
#pragma HLS BIND_STORAGE variable = wl type = ram_s2p impl = lutram
#endif
        for (int j = 0; j < DK; j++) {
#pragma HLS PIPELINE II = 1
            wl[j] = wm.read();
        }
        int Bm[RR];
#pragma HLS ARRAY_PARTITION variable = Bm complete
        for (int c = 0; c < RR; c++) Bm[c] = -100000;
        i40 acc[RR];
#pragma HLS ARRAY_PARTITION variable = acc complete
        yw_t pend = 0;      // last completed row: its column exponents are folded into Bm one column per cycle
        int pe = 0;         // during the next row (not R blen lanes at the row end)
        bool pv = false;
        int pc = 0;
    Y2L:    // + RR iterations for the last row's exponents
        for (int n = 0; n < DV * NJY + RR; n++) {
#pragma HLS PIPELINE II = 1
            int i = n / NJY, jb = n % NJY;
            bool act = i < DV;
            int ia = act ? i : DV - 1;
            int sub = jb % SUBY;
            sw_t w = so[u][ia][jb / SUBY];
            if (act && sub == 0) soc[u][ia][jb / SUBY] = w;
            int eri = esr[u][ia];
            if (pv) {
                if (pc % C4_QYL == 0) yr2.write((yc_t)pend.range(40 * C4_QYL - 1, 0));   // QY chunk (column pc)
                int B = blen<40>(absu<40>((i40)pend.range(39, 0)));
                B = B == 0 ? -100000 : B + pe;
                Bm[pc] = B > Bm[pc] ? B : Bm[pc];
                pend = pend >> 40;
                pv = pc != RR - 1;
                pc = pc + 1;
            }
            i16 s[JUY];
#pragma HLS ARRAY_PARTITION variable = s complete
            for (int e = 0; e < JUY; e++) s[e] = qb16(fget<SWE>(w, sub * JUY + e), eri);
            yw_t row;
            for (int c = 0; c < RR; c++) {
                i40 t = 0;
                for (int e = 0; e < JUY; e++) t += s[e] * rw_get(wl[jb * JUY + e], c);
                i40 a = (jb == 0 ? (i40)0 : acc[c]) + t;   // (reset-after-add was larger here: +0.3k LUT)
                if (act) acc[c] = a;
                row.range(40 * c + 39, 40 * c) = (ap_uint<40>)a;
            }
            if (act && jb == NJY - 1) {
                yer.write(eri);                    // row chunks follow from pend (FIFO holds a whole head: QY
                                                   // needs the column exponents)
                pend = row;
                pe = eri;
                pv = true;
                pc = 0;
            }
        }
        int ey2[RR];
#pragma HLS ARRAY_PARTITION variable = ey2 complete
        for (int c = 0; c < RR; c++) {
            if (Bm[c] < -50000) Bm[c] = 0;
            ey2[c] = Bm[c] - 15 + ew[u][c];
            ey2a[u][c] = ey2[c];
            ey2b[u][c] = ey2[c];
        }
        for (int c = 0; c < RR; c++) {
#pragma HLS PIPELINE II = 1
            bq.write(Bm[c] - 15);
        }
    }
}

// ================================================================== QY: quantize Y2 rows (own process, QYL lanes)
SF void qystage(hls::stream<yc_t>& yr2, hls::stream<int>& yer, hls::stream<int>& bq, hls::stream<rw_t>& y2a, rw_t y2b[UCH][DV]) {
#pragma HLS INLINE off
    constexpr int YL = C4_QYL;
    for (int u = 0; u < UCH; u++) {
        int bm[RR];
#pragma HLS ARRAY_PARTITION variable = bm complete
        for (int c = 0; c < RR; c++) {
#pragma HLS PIPELINE II = 1
            bm[c] = bq.read();
        }
        rw_t r = 0;
        int eri = 0;
    QY:
        for (int n = 0; n < DV * (RR / YL); n++) {
#pragma HLS PIPELINE II = 1
            int i = n / (RR / YL), cb = n % (RR / YL);
            if (cb == 0) eri = yer.read();
            yc_t a = yr2.read();
            for (int l = 0; l < YL; l++) {
                ap_uint<16> q = (ap_uint<16>)qsh1<16, 40>((i40)a.range(40 * l + 39, 40 * l), bm[cb * YL + l] - eri);
                r = (r >> 16) | ((rw_t)q << (16 * (RR - 1)));
            }
            if (cb == RR / YL - 1) {
                y2a.write(r);
                y2b[u][i] = r;
            }
        }
    }
}

// ================================================================== SW2: Z2 = So(per tensor)^T Yo2, quantize per row
SF void sw2stage(const sw_t so[UCH][DV][NJR], const int esx[UCH], const rw_t y2[UCH][DV], const int ey2[UCH][RR],
                     hls::stream<zc_t>& zr, hls::stream<int>& zsh, hls::stream<rw_t>& y2c, int ey2c[UCH][RR], int esxd[UCH]) {
#pragma HLS INLINE off
    static i40 acc[RR][JUY];   // accumulators: zero at start, reset at every block end (persist across heads)
#pragma HLS ARRAY_PARTITION variable = acc complete dim = 0
    for (int u = 0; u < UCH; u++) {
        int ex = esx[u];
        esxd[u] = ex;
        for (int c = 0; c < RR; c++) ey2c[u][c] = ey2[u][c];
        i40 hold[RR][JUY];
#pragma HLS ARRAY_PARTITION variable = hold complete dim = 0
        constexpr int ZL = C4_ZQL, NCK = RR / ZL;   // chunks per row
        static_assert(JUY * NCK <= DV, "Z2 drain must fit in one block");
        ap_uint<40> zor = 0;
    Z2L:    // + JUY * NCK drain iterations (no separate drain loop)
        for (int n = 0; n < NJY * DV + JUY * NCK; n++) {
#pragma HLS PIPELINE II = 1 style = flp   // no frp prefetch FIFO on the output streams
            int jb = n / DV, i = n % DV;
            bool act = jb < NJY;
            int jw = act ? jb : NJY - 1;
            sw_t w = so[u][i][jw / SUBY];
            int sub = jw % SUBY;
            rw_t yr = y2[u][i];
            if (jb == 0) y2c.write(yr);
            i16 sv[JUY];
#pragma HLS ARRAY_PARTITION variable = sv complete
            for (int e = 0; e < JUY; e++) sv[e] = qb16(fget<SWE>(w, sub * JUY + e), ex);
            if (jb > 0 && i < JUY * NCK) {           // previous block's rows leave the hold registers, one ZL-lane chunk
                int rr = i / NCK, k = i % NCK;       // per cycle (rows in order (jb - 1) * JUY + rr)
                zc_t ch;
                ap_uint<40> o = (k == 0) ? (ap_uint<40>)0 : zor;
                for (int l = 0; l < ZL; l++) {
                    i40 v = hold[k * ZL + l][rr];
                    ch.range(40 * l + 39, 40 * l) = (ap_uint<40>)v;
                    o |= absu<40>(v);
                }
                zor = o;
                zr.write(ch);
                if (k == NCK - 1) zsh.write(blen<40>(o) - 15);   // row exponent from the OR of |row|
            }
            if (act)
                for (int c = 0; c < RR; c++)
                    for (int e = 0; e < JUY; e++) {
                        i40 t = acc[c][e] + sv[e] * rw_get(yr, c);      // reset after the add (as Y1L)
                        if (i == DV - 1) {
                            hold[c][e] = t;
                            acc[c][e] = 0;
                        } else acc[c][e] = t;
                    }
        }
    }
}

// ================================================================== ZQ: quantize Z2 rows (own process, ZQL lanes)
SF void zqstage(hls::stream<zc_t>& zr, hls::stream<int>& zsh, hls::stream<rw_t>& zm, hls::stream<int>& ez) {
#pragma HLS INLINE off
    constexpr int ZL = C4_ZQL, NCK = RR / ZL;
    for (int u = 0; u < UCH; u++) {
        yw_t srg = 0;       // the last NCK chunks: a chunk is quantized NCK cycles after it arrived (its row's
        rw_t r = 0;         // exponent is known by then)
        int sh = 0;
    ZQ:
        for (int n = 0; n < DK * NCK + NCK; n++) {
#pragma HLS PIPELINE II = 1
            zc_t ch = 0;
            if (n < DK * NCK) ch = zr.read();
            if (n >= NCK) {
                int k = (n - NCK) % NCK;
                if (k == 0) {
                    sh = zsh.read();
                    ez.write(sh);
                }
                for (int l = 0; l < ZL; l++) {
                    ap_uint<16> q = (ap_uint<16>)qsh1<16, 40>((i40)srg.range(40 * l + 39, 40 * l), sh);
                    r = (r >> 16) | ((rw_t)q << (16 * (RR - 1)));
                }
                if (k == NCK - 1) zm.write(r);
            }
            srg = (srg >> (40 * ZL)) | ((yw_t)ch << (40 * (RR - ZL)));
        }
    }
}

// ================================================================== G2
SF void g2stage(hls::stream<rw_t>& y2, const int ey2[UCH][RR], float g[UCH][RR][RR]) {
#pragma HLS INLINE off
    for (int u = 0; u < UCH; u++) {
        rw_t yl[DV];
        int eyl[RR];
        for (int c = 0; c < RR; c++) eyl[c] = ey2[u][c];
        for (int i = 0; i < DV; i++) {
#pragma HLS PIPELINE II = 1
            yl[i] = y2.read();
        }
        gram<DV, GP2, 2>(yl, eyl, g[u]);
    }
}

// ================================================================== QB: B^T = Z2q Linv2'^T, Q = Yo2 Linv2'^T (BF16 out)
SF void qbstage(const float li[UCH][RR][RR], hls::stream<rw_t>& y2, const int ey2[UCH][RR], hls::stream<rw_t>& zm,
                    hls::stream<int>& ez, const int esx[UCH], bf_t bo[UCH][RR][DK], rw_t qo[UCH][DV]) {
#pragma HLS INLINE off
    for (int u = 0; u < UCH; u++) {
        rw_t lm[RR];        // L^-1 rows: QU LUTRAM banks read by the lane index (not registers + 256-bit (R/QU):1 muxes)
#pragma HLS ARRAY_PARTITION variable = lm cyclic factor = M_QU
#ifndef C4_NOLUTRAM
#pragma HLS BIND_STORAGE variable = lm type = ram_s2p impl = lutram
#endif
        int el[RR];
#pragma HLS ARRAY_PARTITION variable = el complete
        int eyl[RR];
        for (int c = 0; c < RR; c++) eyl[c] = ey2[u][c];
        lquant(li[u], eyl, lm, el);
        int ex = esx[u];
        i16 cur[RR];
#pragma HLS ARRAY_PARTITION variable = cur complete
        rw_t srcr = 0;
        int ezr = 0;
    QL:
        for (int n = 0; n < (DK + DV) * (RR / QU); n++) {
#pragma HLS PIPELINE II = 1
            int r = n / (RR / QU), db = n % (RR / QU);
            bool isb = r < DK;
            int j = isb ? r : 0, i = isb ? 0 : r - DK;
            if (db == 0) {
                if (isb) {
                    srcr = zm.read();
                    ezr = ez.read();
                } else srcr = y2.read();
            }
            rw_t src = srcr;
            int ezj = isb ? ezr + ex : 0;
            // internal column j (S-word order) -> natural column of B (differs for NSP = 2)
            int jb = j / SWE, e8 = j % SWE;
            int jt = (NSP == 2) ? ((e8 / 8) * (DK / 2) + jb * 8 + (e8 % 8)) : j;
            for (int w = 0; w < QU; w++) {
                int dd = db * QU + w;
                i40 s = 0;
                for (int c = 0; c < RR; c++) {
                    ap_int<32> pp = rw_get(src, c) * rw_get(lm[dd], c);
#pragma HLS BIND_OP variable = pp op = mul impl = SMALL_IMPL
                    s += pp;
                }
                bf_t o = i2bf1<40>(s, el[dd] + ezj);
                if (isb) bo[u][dd][jt] = o;
                else cur[dd] = (i16)o;
            }
            if (!isb && db == RR / QU - 1) {
                rw_t row;
                for (int c = 0; c < RR; c++) row.range(16 * c + 15, 16 * c) = (ap_uint<16>)cur[c];
                qo[u][i] = row;
            }
        }
    }
}

// ================================================================== FW: write the new factors (B then Qb) to slot 1-p
// De-interleaved layout (commit_core.h): one burst of FWORDS beats per bundle part; part i holds flat beats 4w + i.
SF void fwstage(const desc_t din[UCH], const bf_t bb[UCH][RR][DK], const rw_t qb[UCH][DV], beat_t* fw, int foff, int psz,
                    hls::stream<ap_uint<1> >& sdone) {
#pragma HLS INLINE off
    for (int u = 0; u < UCH; u++) {
        desc_t d = din[u];
        sdone.read();                               // S_c of this head is in DDR (writer finished, responses in)
        int h = d.range(15, 0), p = d[31];
        const int fo = foff + ((1 - p) * NSLOT + h) * FWORDS;
    WP:
        for (int i = 0; i < 4; i++) {
        WB:
            for (int w4 = 0; w4 < FWORDS; w4++) {
#pragma HLS PIPELINE II = 1
                const int k = 4 * w4 + i;
                beat_t b;
                if (k < BBEATS) {
                    int dd = k / (DK / 8), w = k % (DK / 8);
                    for (int e = 0; e < 8; e++) b.range(16 * e + 15, 16 * e) = bb[u][dd][w * 8 + e];
                } else {
                    int q = k - BBEATS, ii = q / (RR / 8), w = q % (RR / 8);
                    b = bget<RR / 8>(qb[u][ii], w);
                }
                fw[i * psz + fo + w4] = b;
                LZ_COUNT(LZC_FW, 16);
            }
        }
    }
}

// ================================================================== top
#ifndef SKIP
#define SKIP 0      // debug only: bit k removes stage k from the DATAFLOW body (front-end memory bisection)
#endif
// Commit engine as one process of the integrated top (lazylr.cpp holds the INTERFACE pragmas). Commits of the call:
// lz_ncommit (window closes in [t0, t0 + n_tok)) + U padding, in the order the token engine streams them.
// The GROUP loop bound must be a function argument for the dataflow-in-loop (HLS 214-110): commit_groups() holds the
// loop, commit_core() computes the bound.
static void commit_groups(int n_groups, hls::stream<lz_desc_t>& req, hls::stream<beat_t>& cmeta, hls::stream<lz_word_t>& ck,
                          hls::stream<lz_word_t>& cv, const beat_t* s0p, const beat_t* s1p, beat_t* s0w, beat_t* s1w,
                          const beat_t* fq, const beat_t* fq3, beat_t* fw, int foff, int psz) {
#pragma HLS INLINE off
GROUP:
    for (int gi = 0; gi < n_groups; gi++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = (LZ_NHMAX + LZ_U - 1) / LZ_U
#pragma HLS DATAFLOW
#if !ERASE && C4_KVS
        hls::stream<sw_t> kms("kms");
        hls::stream<beat_t> vms("vms");
#pragma HLS STREAM variable = kms depth = MM * DK / 8
#pragma HLS STREAM variable = vms depth = MM * DV / 8
        hls::stream<dmrow_t> dms("dms");
#pragma HLS STREAM variable = dms depth = 2 * DV
#endif
        sw_t km[UCH][MM][NJR];
#pragma HLS ARRAY_PARTITION variable = km complete dim = 2
#ifndef C4_NOLUTRAM
#pragma HLS BIND_STORAGE variable = km type = ram_s2p impl = lutram
#endif
        int ek1[UCH][MM], ev[UCH][MM];
#if ERASE
        int ek2[UCH][MM];
#endif
        i16 vm[UCH][MM][DV];
#pragma HLS ARRAY_PARTITION variable = vm complete dim = 2
#ifndef C4_NOLUTRAM
#pragma HLS BIND_STORAGE variable = vm type = ram_s2p impl = lutram
#endif
        float aa[UCH][MM], bb[UCH][MM];
        desc_t d1[UCH], dl[UCH], dw[UCH], dq[UCH], d2[UCH], d3[UCH];
        hls::stream<sw_t> sq("sq"), sqo("sqo");
        hls::stream<ap_uint<1> > sdone("sdone");
        rw_t qraw[UCH][DV];
#ifndef C4_NOLUTRAM
#pragma HLS BIND_STORAGE variable = qraw type = ram_s2p impl = lutram
#endif
        // sq holds one head (UCH heads) of S0, so SL finishes after its burst and does not wait for R (SL is a start
        // process: the next head enters the region only when SL is ready)
#pragma HLS STREAM variable = sq depth = M_SQD
#pragma HLS BIND_STORAGE variable = sq type = fifo impl = uram
// sqo holds SQO_GROUPS groups: SWR writes a top-level argument, so (like FW) it starts group g+1 only after the
// region has completed group g (FW done). R of group g+k must not wait for it: the S_c of all groups between R
// and FW (latency / interval, about 6) is buffered here (URAM)
#pragma HLS STREAM variable = sqo depth = M_SQO
#pragma HLS BIND_STORAGE variable = sqo type = fifo impl = uram
#pragma HLS STREAM variable = sdone depth = 8
#if ERASE
#pragma HLS STREAM variable = ek2 type = pipo depth = 3
#endif
#if ERASE
        i40 kk[UCH][MM][MM];
        ap_int<25> tm[UCH][MM][MM];
#pragma HLS ARRAY_PARTITION variable = tm complete dim = 2
#pragma HLS ARRAY_PARTITION variable = tm complete dim = 3
        int et[UCH];
        float gam[UCH][MM], bo[UCH][MM];
        i16 vm2[UCH][MM][DV];
#pragma HLS ARRAY_PARTITION variable = vm2 complete dim = 2
        int ev2[UCH][MM];
#else
        i24 dm[UCH][MM][DV];
#pragma HLS ARRAY_PARTITION variable = dm complete dim = 2
#ifndef C4_NOLUTRAM
#pragma HLS BIND_STORAGE variable = dm type = ram_s2p impl = lutram
#endif
        int ed[UCH][DV];
#ifndef C4_NOLUTRAM
#pragma HLS BIND_STORAGE variable = ed type = ram_s2p impl = lutram
#endif
#endif
        ap_int<25> gm[UCH];
        int xg[UCH];
        sw_t soa[UCH][DV][NJR], sob[UCH][DV][NJR], soc[UCH][DV][NJR];
#pragma HLS STREAM variable = sob type = pipo depth = SOB_DEPTH
#pragma HLS BIND_STORAGE variable = soa type = ram_s2p impl = uram
#pragma HLS BIND_STORAGE variable = sob type = ram_s2p impl = uram
#pragma HLS BIND_STORAGE variable = soc type = ram_s2p impl = uram
        ap_int<12> esra[UCH][DV], esrb[UCH][DV], esrq[UCH][DV];
        int esxq[UCH];
        rw_t qq4[UCH][DV];
#ifndef C4_NOLUTRAM
#pragma HLS BIND_STORAGE variable = qq4 type = ram_s2p impl = lutram
#pragma HLS BIND_STORAGE variable = esrq type = ram_s2p impl = lutram
#endif
#pragma HLS STREAM variable = soa type = pipo depth = 3
        int esxa[UCH], esxb[UCH], esxc[UCH], esxe[UCH];
        yh_t y1[UCH][2 * DK];
#pragma HLS BIND_STORAGE variable = y1 type = ram_s2p impl = uram
        int ey1[UCH][RR], ey[UCH][RR], ew[UCH][RR], ey2a[UCH][RR], ey2b[UCH][RR], ey2c[UCH][RR];
        rw_t y2b[UCH][DV];
        // row-sequential channels as FIFOs (not PIPOs); depth = one head
        hls::stream<rw_t> ym("ym"), wm("wm"), y2a("y2a"), y2c("y2c"), zm("zm");
        hls::stream<int> ez("ez");
        hls::stream<zc_t> zr("zr");
        hls::stream<yc_t> yr2("yr2");
        hls::stream<int> yer("yer"), bq("bq");
#pragma HLS STREAM variable = yr2 depth = DV * (RR / C4_QYL)
#pragma HLS STREAM variable = yer depth = DV
#pragma HLS STREAM variable = bq depth = RR
        hls::stream<int> zsh("zsh");
#pragma HLS STREAM variable = zr depth = 16
#pragma HLS STREAM variable = zsh depth = 2 * M_JUY
#pragma HLS STREAM variable = ym depth = 3 * DK
#pragma HLS STREAM variable = wm depth = 2 * DK
#pragma HLS STREAM variable = y2a depth = 2 * DV
#pragma HLS STREAM variable = y2c depth = 3 * DV
#pragma HLS STREAM variable = zm depth = 3 * DK
#pragma HLS STREAM variable = ez depth = 3 * DK
#pragma HLS STREAM variable = ey type = pipo depth = 3
// Channels that bypass stages need one buffer per group in flight across the bypassed stages (co-sim timeline:
// with depth 2 on esrb, Y waited for SW1 and the m512 steady state was 2670 cycles/head); depths as recommended
// by HLS 200-1019/1020
#pragma HLS STREAM variable = d3 type = pipo depth = SQO_GROUPS + 1
// depth 3 where HLS 200-1019 recommends it
#pragma HLS STREAM variable = qraw type = pipo depth = 3
#pragma HLS STREAM variable = ey1 type = pipo depth = 3
#pragma HLS STREAM variable = ey2a type = pipo depth = 3
#pragma HLS STREAM variable = ey2b type = pipo depth = 3
// SWR starts group g+1 only after FW(g) (it writes a top-level argument), i.e. about one pipeline latency after
// TF1(g+1): its descriptor channel must hold one entry per group in flight, as sqo does (q512 co-sim timeline: with
// the default depth TF1 blocked on dw once 3 groups were queued and the engine stalled ~18k cycles every few heads)
#pragma HLS STREAM variable = dw type = pipo depth = SQO_GROUPS + 1
#pragma HLS STREAM variable = esrb type = pipo depth = 5
#pragma HLS STREAM variable = esxb depth = 5
#pragma HLS STREAM variable = km type = pipo depth = 3
#pragma HLS STREAM variable = d1 depth = 3
#pragma HLS STREAM variable = ey2c type = pipo depth = 3
        bf_t bfo[UCH][RR][DK];
#pragma HLS ARRAY_PARTITION variable = bfo cyclic factor = M_QU dim = 2
#pragma HLS ARRAY_PARTITION variable = bfo cyclic factor = 8 dim = 3
        rw_t qo[UCH][DV];
#pragma HLS STREAM variable = esxe type = pipo depth = 4
#ifndef C4_NOLUTRAM
// small channels in LUTRAM (instead of one BRAM18 or more each)
#pragma HLS BIND_STORAGE variable = esra type = ram_s2p impl = lutram
#pragma HLS BIND_STORAGE variable = esrb type = ram_s2p impl = lutram
#pragma HLS BIND_STORAGE variable = ey1 type = ram_s2p impl = lutram
#pragma HLS BIND_STORAGE variable = ey type = ram_s2p impl = lutram
#pragma HLS BIND_STORAGE variable = ew type = ram_s2p impl = lutram
#pragma HLS BIND_STORAGE variable = ey2a type = ram_s2p impl = lutram
#pragma HLS BIND_STORAGE variable = ey2b type = ram_s2p impl = lutram
#pragma HLS BIND_STORAGE variable = ey2c type = ram_s2p impl = lutram
#pragma HLS BIND_STORAGE variable = bfo type = ram_s2p impl = lutram
#pragma HLS BIND_STORAGE variable = y2b type = ram_s2p impl = lutram
#pragma HLS BIND_STORAGE variable = qo type = ram_s2p impl = lutram
#pragma HLS BIND_STORAGE variable = aa type = ram_s2p impl = lutram
#pragma HLS BIND_STORAGE variable = bb type = ram_s2p impl = lutram
#endif
        float g1[UCH][RR][RR], li1[UCH][RR][RR], g2[UCH][RR][RR], li2[UCH][RR][RR];
#pragma HLS ARRAY_PARTITION variable = g1 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = g1 cyclic factor = M_CL dim = 2
#pragma HLS ARRAY_PARTITION variable = li1 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = li1 cyclic factor = M_CL dim = 2
#pragma HLS ARRAY_PARTITION variable = g2 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = g2 cyclic factor = M_CL dim = 2
#pragma HLS ARRAY_PARTITION variable = li2 complete dim = 1
#pragma HLS ARRAY_PARTITION variable = li2 cyclic factor = M_CL dim = 2
#ifndef C4_NOLUTRAM
#pragma HLS BIND_STORAGE variable = g1 type = ram_2p impl = lutram
#endif
#ifndef C4_NOLUTRAM
#pragma HLS BIND_STORAGE variable = li1 type = ram_s2p impl = lutram
#endif
#ifndef C4_NOLUTRAM
#pragma HLS BIND_STORAGE variable = g2 type = ram_2p impl = lutram
#endif
#ifndef C4_NOLUTRAM
#pragma HLS BIND_STORAGE variable = li2 type = ram_s2p impl = lutram
#endif

#if ERASE
        if (!((SKIP >> 0) & 1)) tf1(req, cmeta, ck, cv, km, ek1, ek2, vm, ev, aa, bb, kk, d1, dl, dw, dq);
        if (!((SKIP >> 1) & 1)) tf2(ek1, aa, bb, kk, vm, ev, vm2, ev2, tm, et, gam, bo, gm, xg);
        sload(dl, s0p, s1p, sq);
        if (!((SKIP >> 2) & 1)) rstage(d1, d2, km, ek2, vm2, ev2, tm, et, gam, bo, gm, xg, sq, sqo, soa, esra, esxa);
        swrite(dw, sqo, s0w, s1w, sdone);
        qload(dq, fq, fq3, foff, psz, qraw);
#else
#if C4_KVS
        tf1(req, cmeta, ck, cv, kms, ek1, vms, ev, aa, bb, d1, dl, dw, dq);
        tf2(ek1, aa, bb, vms, ev, dms, gm, xg);
        sload(dl, s0p, s1p, sq);
        rstage(d1, d2, kms, dms, gm, xg, sq, sqo, soa, esra, esxa);
#else
        if (!((SKIP >> 0) & 1)) tf1(req, cmeta, ck, cv, km, ek1, vm, ev, aa, bb, d1, dl, dw, dq);
        if (!((SKIP >> 1) & 1)) tf2(ek1, aa, bb, vm, ev, dm, ed, gm, xg);
        sload(dl, s0p, s1p, sq);
        if (!((SKIP >> 2) & 1)) rstage(d1, d2, km, dm, ed, gm, xg, sq, sqo, soa, esra, esxa);
#endif
        swrite(dw, sqo, s0w, s1w, sdone);
        qload(dq, fq, fq3, foff, psz, qraw);
#endif
        qpstage(esra, esxa, qraw, qq4, ey1, esrq, esxq);
        if (!((SKIP >> 3) & 1)) ystage(d2, d3, soa, esrq, esxq, qq4, y1, sob, esrb, esxb);
        if (!((SKIP >> 4) & 1)) g1stage(y1, ey1, ym, ey, g1);
        if (!((SKIP >> 5) & 1)) cstage(g1, li1);
        if (!((SKIP >> 6) & 1)) wstage(ym, ey, li1, wm, ew);
        if (!((SKIP >> 7) & 1)) sw1stage(sob, esrb, esxb, wm, ew, yr2, yer, bq, ey2a, ey2b, soc, esxc);
        qystage(yr2, yer, bq, y2a, y2b);
#if C4_G2SPLIT
        if (!((SKIP >> 8) & 1)) g2stage(y2a, ey2a, g2);
#endif
        if (!((SKIP >> 9) & 1)) sw2stage(soc, esxc, y2b, ey2b, zr, zsh, y2c, ey2c, esxe);
        zqstage(zr, zsh, zm, ez);
#if C4_G2SPLIT
        if (!((SKIP >> 5) & 1)) cstage(g2, li2);
#else
        g2cstage(y2a, ey2a, li2);
#endif
        if (!((SKIP >> 10) & 1)) qbstage(li2, y2c, ey2c, zm, ez, esxe, bfo, qo);
        if (!((SKIP >> 11) & 1)) fwstage(d3, bfo, qo, fw, foff, psz, sdone);
    }
}

void commit_core(hls::stream<lz_desc_t>& req, hls::stream<beat_t>& cmeta, hls::stream<lz_word_t>& ck,
                 hls::stream<lz_word_t>& cv, const beat_t* s0p, const beat_t* s1p, beat_t* s0w, beat_t* s1w,
                 const beat_t* fq, const beat_t* fq3, beat_t* fw, int foff, int psz, int nh, int t0, int n_tok) {
    const int nc = lz_ncommit(t0, n_tok, nh);
    const int n_groups = (nc + lz_npad(nc)) / UCH;
    commit_groups(n_groups, req, cmeta, ck, cv, s0p, s1p, s0w, s1w, fq, fq3, fw, foff, psz);
}
