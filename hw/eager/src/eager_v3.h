// eager_v3.h — fair eager decode kernel, the baseline for LazyLR (KR260, Vitis HLS 2023.1).
//
// One call = n_tok decode tokens of one layer, n_heads heads streamed back-to-back per token:
//   GDN (ERASE=1):     S <- alpha S + d k^T,  d = beta (v - alpha S k),  o = S q
//   Mamba-2 (ERASE=0): h <- a h + dt x B^T,   y = h C     with (q, k, v, alpha, beta) -> (C, B, x, a, dt)
// Arithmetic = hw/golden/lowbit_core.py mac='int16' (INT16 block floating point, one scale per row / vector, exact integer
// accumulation); the exact bit-level definition is the "hw" model in hw/eager/eager_golden.py, which the
// kernel matches bit for bit (C-sim and co-sim pass criterion).
//
// Ports: 4 x 128-bit m_axi bundles gmem0..gmem3 (the 4 KR260 HP ports). Port p carries column quarter p of every
// state row (columns 32p..32p+31 = INT12 group p), quarter p of q / k / v and quarter p of o. Each port has exactly
// one reader process and one writer process (Vitis HLS allows one of each per bundle in a dataflow region).
//
// DDR layouts, all per port p (beats of 128 bits; the host splits / joins the quarters):
//   x_p [tok][head][XWP] : 8 beats q[32p..32p+31], 8 beats k[32p..], DVP/4 beats v[p*DVP..], 1 beat (alpha, beta, 0, 0)
//                          FP32, 4 per beat, lane l at bits 32l. alpha/beta are taken from port 0 (host replicates).
//   o_p [tok][head][OWP] : o[p*DVP .. p*DVP + DVP - 1], FP32, 4 per beat
//   SFMT=0 (BF16)      s_p [head][row][4] : 32 BF16, element l of the quarter at bits 16*(l%8) of beat l/8
//   SFMT=1 (INT12g32)  s_p [head][row][3] : 32 x 12-bit two's complement, element l at bits 12*l of the 384-bit group
//                      c_p [head][row/8]  : BF16 group scale of row r at bits 16*(r%8)
//                      bytes per element = (48 + 2) / 32 = 1.5 + 2/32, identical to lowbit_core BYTES['int12g32']
// State is updated in place (s_p / c_p read by the reader and written by the writer of the same bundle).
#pragma once
#include <ap_fixed.h>
#include <ap_int.h>
#include <hls_stream.h>
#include <hls_burst_maxi.h>
#include <stdint.h>

#ifndef ERASE
#define ERASE 1                 // 1: Qwen3.5 GDN, 0: Mamba-2
#endif
#ifndef GDN_DV
#define GDN_DV 128              // rows (Qwen d_v = 128, Mamba-2 P = 64)
#endif
#ifndef GDN_H
#define GDN_H 16                // max heads per call (Qwen 16 per layer; Mamba-2 runs 16 of its 48 per call)
#endif
#ifndef SFMT
#define SFMT 0                  // 0: BF16 state, 1: INT12 with one BF16 scale per 32 elements
#endif
#ifndef ROW_II
#define ROW_II 4                // cycles per state row (= 4 BF16 beats per port)
#endif
#ifndef TC_HEADS
#define TC_HEADS 16             // LOOP_TRIPCOUNT only (csynth report = one token of TC_HEADS heads)
#endif
#ifndef TOK_DEPTH
#define TOK_DEPTH 8             // m_axi depth (co-sim only): tokens per call the testbench may use
#endif
#ifndef MAXI_OPTS
#define MAXI_OPTS max_read_burst_length = 64 num_read_outstanding = 16 max_write_burst_length = 64 num_write_outstanding = 8
#endif

constexpr int NP = 4, DK = 128, DV = GDN_DV, H_MAX = GDN_H, TCH = TC_HEADS;
constexpr int DKP = DK / NP;                       // 32 columns per port
constexpr int DVP = DV / NP;                       // rows of v / o per port
constexpr int XWP = 2 * DKP / 4 + DVP / 4 + 1;     // x beats per head per port (Qwen 25, Mamba 21)
constexpr int OWP = DVP / 4;                       // o beats per head per port (Qwen 8, Mamba 4)
constexpr int SBR = SFMT ? 3 : 4;                  // state beats per row per port
constexpr int CPH = DV / 8;                        // INT12 scale beats per head per port
constexpr int SPH = DV * SBR;                      // state beats per head per port
// prepared parameter words (prep -> compute): [qk int16 (ERASE only)] [qq int16] [khat f32] [vhat f32] [scalars]
constexpr int W_QK = 0, W_QQ = ERASE ? 16 : 0, W_KH = W_QQ + 16, W_VH = W_KH + 32, W_SC = W_VH + DV / 4;
constexpr int XW = W_SC + 1;                       // Qwen 97, Mamba 65
constexpr int XPR = (XW + DV - 1) / DV;            // words taken per row while the previous head runs
constexpr int QU = 4;                              // prep quantisation lanes

static_assert(DV % 16 == 0 && DV <= DK, "bad DV");
static_assert(ROW_II == 4, "ALLOCATION limits in eager_v3.cpp assume ROW_II = 4");

typedef ap_uint<128> word_t;
typedef ap_int<16> i16;
typedef ap_int<12> i12;
typedef ap_int<40> acc_t;
typedef ap_uint<31> mag_t;                         // |float| bits (monotonic in the value for non-NaN)

typedef hls::burst_maxi<word_t> mptr;              // m_axi argument with manual bursts
#if SFMT
void eager_v3(mptr x0, mptr x1, mptr x2, mptr x3, mptr s0, mptr s1, mptr s2, mptr s3, mptr c0, mptr c1, mptr c2,
              mptr c3, mptr o0, mptr o1, mptr o2, mptr o3, int n_heads, int n_tok);
#else
void eager_v3(mptr x0, mptr x1, mptr x2, mptr x3, mptr s0, mptr s1, mptr s2, mptr s3, mptr o0, mptr o1, mptr o2,
              mptr o3, int n_heads, int n_tok);
#endif

// ---------------------------------------------------------------- scalar helpers (kernel + tb)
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
static inline float bf2f(ap_uint<16> b) { return u2f((uint32_t)b << 16); }
static inline ap_uint<16> f2bf(float f) {           // round to nearest even (= lowbit_core bf16)
    uint32_t u = f2u(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (ap_uint<16>)(u >> 16);
}
static inline ap_uint<16> f2bf_up(float f) {        // f >= 0: smallest BF16 >= f
    uint32_t u = f2u(f);
    return (ap_uint<16>)((u >> 16) + ((u & 0xFFFFu) != 0));
}
// float -> signed integer, rint (half to even), saturate to +-(2^B - 1). Bit-level (cheap in hardware); equal to
// numpy clip(rint(x), -(2^B-1), 2^B-1) for every finite x (subnormals -> 0, as the FP cores flush them anyway).
template <int B>
static inline ap_int<B + 1> qint(float x) {
#pragma HLS INLINE
    uint32_t u = f2u(x);
    ap_uint<8> e = (u >> 23) & 0xFF;
    bool neg = (u >> 31) & 1;
    ap_uint<B + 1> mag;
    if (e < 126) {
        mag = 0;                                             // |x| < 0.5
    } else if (e >= 127 + B) {
        mag = (1 << B) - 1;                                  // |x| >= 2^B
    } else {
        ap_uint<4> k = e - 126;                              // integer bits, 0..B
        ap_uint<24 + B> t = (ap_uint<24 + B>)((u & 0x7FFFFFu) | 0x800000u) << k;
        ap_uint<B> ip = t >> 24;
        bool g = t[23], st = t.range(22, 0) != 0;
        ap_uint<B + 1> r = (ap_uint<B + 1>)ip + (ap_uint<B + 1>)(g && (st || ip[0]));
        mag = r > (ap_uint<B + 1>)((1 << B) - 1) ? (ap_uint<B + 1>)((1 << B) - 1) : r;
    }
    ap_int<B + 1> v = mag;
    return neg ? (ap_int<B + 1>)(-v) : v;
}
// q16 / q12 / i12xbf are kept as separate (non-inlined) modules so that HLS shares them ROW_II ways in the row pipeline
static i16 q16(float x) {
#pragma HLS INLINE off
    ap_int<16> r = qint<15>(x);
    return r;
}
static i12 q12(float x) {
#pragma HLS INLINE off
    ap_int<12> r = qint<11>(x);
    return r;
}
// exact f32(m) * bf16 c for m in [-2047, 2047], c >= 0 BF16 (normal or zero): normalise |m| (11-bit LZC + shift),
// multiply the 11-bit and 8-bit significands (exact 19-bit product in [2^17, 2^19)), 1-bit renormalise.
static float i12xbf(i12 m, ap_uint<16> c) {
#pragma HLS INLINE off
    bool neg = m < 0;
    ap_uint<11> a = neg ? (ap_uint<11>)(-m) : (ap_uint<11>)m;
    ap_uint<8> ce = c.range(14, 7);
    uint32_t bits = 0;
    if (a != 0 && ce != 0) {
        int n = 0;                                          // index of the leading one of a
        for (int b = 0; b < 11; b++)
            if (a[b]) n = b;
        ap_uint<11> an = a << (10 - n);
        ap_uint<19> P = (ap_uint<19>)an * (ap_uint<19>)(ap_uint<8>)(0x80 | c.range(6, 0));
        uint32_t man, ex;
        if (P[18]) {
            man = (uint32_t)P.range(17, 0) << 5;
            ex = n + (int)ce + 1;
        } else {
            man = (uint32_t)P.range(16, 0) << 6;
            ex = n + (int)ce;
        }
        bits = (ex << 23) | man;
    }
    return u2f(bits | ((uint32_t)neg << 31));
}
static inline mag_t absbits(float x) { return (mag_t)(f2u(x) & 0x7FFFFFFFu); }

// f32 constants, bit patterns identical to numpy float32(1/32767), float32(1/2047), float32(1e-30)
static inline float C1() { return u2f(0x38000100u); }
static inline float C2() { return u2f(0x3a001002u); }
static inline float EPS30() { return u2f(0x0da24260u); }

// ---------------------------------------------------------------- power-of-two block scales (shifts)
typedef ap_uint<8> ex_t;                             // biased f32 exponent
static inline ex_t expo(float x) { return (ex_t)((f2u(x) >> 23) & 0xFF); }
static inline float pow2f(int e) {                   // 2^(e-127) for a biased exponent e; 0 if e < 1
#pragma HLS INLINE
    return e >= 1 ? u2f((uint32_t)(e > 254 ? 254 : e) << 23) : 0.f;
}
// clip(rint(x * 2^(S - E)), +-(2^B - 1)), one rounding, for |x| <= 2^(E-126) (E = max exponent of the block);
// subnormal x -> 0, E = 0 -> 0.  S = 141 (B = 15, INT16 operands) or 137 (B = 11, INT12 state).
// value = mant24 * 2^(e - 150 + S - E): with k = E - e the integer part is (mant24 << 16 >> k) >> (16 + 150 - S + ...)
template <int B>
static inline ap_int<B + 1> qpow(float x, ex_t E) {
#pragma HLS INLINE
    const int S = B == 15 ? 141 : 137;
    const int R = 150 - S + 16;                      // integer LSB position in w (B=15: 25, B=11: 29)
    uint32_t u = f2u(x);
    ex_t e = (u >> 23) & 0xFF;
    bool neg = (u >> 31) & 1;
    ap_uint<B + 1> mag = 0;
    ap_uint<8> k = E - e;
    if (e != 0 && E != 0 && k <= R - 1) {
        ap_uint<40> w = (ap_uint<40>)((u & 0x7FFFFFu) | 0x800000u) << 16;
        w >>= (ap_uint<5>)k;                         // k <= R - 1 <= 28 here (5-bit shifter instead of 8-bit)
        ap_uint<B + 1> ip = w >> R;
        bool g = w[R - 1], st = (w & ((((ap_uint<40>)1) << (R - 1)) - 1)) != 0;
        ap_uint<B + 1> r = ip + (ap_uint<B + 1>)(g && (st || ip[0]));
        mag = r > (ap_uint<B + 1>)((1 << B) - 1) ? (ap_uint<B + 1>)((1 << B) - 1) : r;
    }
    ap_int<B + 1> v = mag;
    return neg ? (ap_int<B + 1>)(-v) : v;
}
static i16 qp16(float x, ex_t E) {                   // INT16 operand of a block with max exponent E
#pragma HLS INLINE off
    ap_int<16> r = qpow<15>(x, E);
    return r;
}
static i12 qp12(float x, ex_t E) {                   // INT12 state element of a group with max exponent E
#pragma HLS INLINE off
    ap_int<12> r = qpow<11>(x, E);
    return r;
}
static i16 qp16b(ap_uint<16> b, ex_t E) {            // BF16 state element -> INT16 operand (8-bit significand)
#pragma HLS INLINE off
    ex_t e = b.range(14, 7);
    bool neg = b[15];
    ap_uint<16> mag = 0;
    ap_uint<8> k = E - e;                            // value = mant8 * 2^(7 - k)
    if (e != 0 && E != 0 && k <= 15) {
        ap_uint<24> w = (ap_uint<24>)(ap_uint<8>)(0x80 | b.range(6, 0)) << 16;   // integer LSB at bit 9 for k = 0
        w >>= (ap_uint<4>)k;                         // k <= 15 here (4-bit shifter)
        ap_uint<16> ip = w >> 9;
        bool g = w[8], st = w.range(7, 0) != 0;
        ap_uint<16> r = ip + (ap_uint<16>)(g && (st || ip[0]));
        mag = r > 32767 ? (ap_uint<16>)32767 : r;
    }
    ap_int<17> v = mag;
    return (i16)(neg ? (ap_int<17>)(-v) : v);
}
// exact f32(m) * 2^(ce - 127) (INT12 state element with power-of-two group scale, ce = BF16 exponent field of c)
static float i12pow(i12 m, ex_t ce) {
#pragma HLS INLINE off
    bool neg = m < 0;
    ap_uint<11> a = neg ? (ap_uint<11>)(-m) : (ap_uint<11>)m;
    uint32_t bits = 0;
    if (a != 0 && ce != 0) {
        int n = 0;
        for (int b = 0; b < 11; b++)
            if (a[b]) n = b;
        ap_uint<23> man = (ap_uint<23>)a << (23 - n);
        bits = ((uint32_t)(n + (int)ce) << 23) | (uint32_t)man;
    }
    return u2f(bits | ((uint32_t)neg << 31));
}
// INT16 operand of an INT12 state element directly from (m, ce): rint(m * 2^(ce - 127) * 2^(141 - Es)) =
// rint(m * 2^(ce + 14 - Es)), saturated to +-32767; bit-identical to qp16(i12pow(m, ce), Es) whenever Es >= the
// element's exponent (Es is the row max; checked exhaustively). An 11-bit shifter instead of 40-bit.
static i16 qi12to16(i12 m, ex_t ce, ex_t Es) {
#pragma HLS INLINE off
    bool neg = m < 0;
    ap_uint<11> a = neg ? (ap_uint<11>)(-m) : (ap_uint<11>)m;
    ap_uint<16> mag = 0;
    ap_int<10> sh = (ap_int<10>)ce + 14 - (ap_int<10>)Es;
    if (a != 0 && ce != 0 && Es != 0) {
        if (sh >= 0) {                                // Es >= exponent of m*2^(ce-127) => sh <= 14 - msb(a): no overflow
            ap_uint<26> v = (ap_uint<26>)a << (ap_uint<4>)(sh > 15 ? 15 : (int)sh);
            mag = (sh > 15 || v > 32767) ? (ap_uint<16>)32767 : (ap_uint<16>)v;
        } else if (sh >= -11) {
            ap_uint<4> r = -sh;                       // 1..11
            ap_uint<22> w = (ap_uint<22>)a << 11;     // integer LSB at bit 11
            w >>= r;
            ap_uint<16> ip = w >> 11;
            bool g = w[10], st = w.range(9, 0) != 0;
            mag = ip + (ap_uint<16>)(g && (st || ip[0]));
        }
    }
    ap_int<17> v = mag;
    return (i16)(neg ? (ap_int<17>)(-v) : v);
}
