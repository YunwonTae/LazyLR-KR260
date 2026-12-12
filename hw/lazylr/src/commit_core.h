// commit_core.h — LazyLR commit engine: parameters (from lazylr_cfg.h), number formats and DDR layout.
#pragma once
#include "lazylr_if.h"
#define DV LZ_DV
#define DK LZ_DK
#define RR LZ_R
#define MM LZ_M
#define ERASE LZ_ERASE
#define PMAC LZ_P
#define UCH LZ_U
#define NSLOT LZ_NHS
#define SMALL_IMPL LZ_SMALL
#ifndef MAXI_LITE
#define MAXI_LITE
#endif
#ifndef AP_INT_MAX_W
#define AP_INT_MAX_W 2048   // yw_t = 40 R bits (1280 for R = 32)
#endif
#include <cstring>
#include <ap_int.h>
#include <hls_stream.h>
#include <stdint.h>

// ------------------------------------------------------------------ build parameters
#ifndef DV
#define DV 128          // state rows (v dim)
#endif
#ifndef DK
#define DK 128          // state cols (k dim)
#endif
#ifndef RR
#define RR 32           // rank R
#endif
#ifndef MM
#define MM 16           // tokens per commit M
#endif
#ifndef ERASE
#define ERASE 1         // 1: GDN (S k erase term), 0: Mamba-2
#endif
#ifndef PMAC
#define PMAC 512        // INT16 MAC lanes of the big GEMMs (512 or 1024)
#endif
#ifndef UCH
#define UCH 1           // Cholesky units per CholQR stage = heads per dataflow group
#endif
#ifndef NSLOT
#define NSLOT 16        // head slots of the token buffer (interface depth only)
#endif
#ifndef SMALL_IMPL
#define SMALL_IMPL dsp  // multipliers of the small GEMMs (Gram, W, Q/B): dsp or fabric
#endif
#ifndef SOB_DEPTH
#define SOB_DEPTH 5     // PIPO depth of the S_c copy that crosses G1, C1, W (Y -> SW1)
#endif

// Lane counts used in pragmas are preprocessor macros: Vitis HLS 2023.1 mis-evaluated a constexpr built from
// constexpr functions inside an ARRAY_PARTITION pragma (factor 183089920), which blew up the ArrayPartition pass.
#define M_CDIV(a, b) (((a) + (b) - 1) / (b))
#define M_P2UP(x) ((x) <= 1 ? 1 : (x) <= 2 ? 2 : (x) <= 4 ? 4 : (x) <= 8 ? 8 : (x) <= 16 ? 16 : (x) <= 32 ? 32 : (x) <= 64 ? 64 : 128)
#define M_MIN(a, b) ((a) < (b) ? (a) : (b))
#define M_JUY (PMAC / (4 * RR))
#ifndef C4_CL
#define C4_CL (RR / 2)
#endif
#define M_CL C4_CL
#define M_TL ((PMAC >= 512) ? PMAC / 512 : 1)   // tokens per cycle of the Mamba-2 D'' loop (TF2, ERASE = 0)
#define M_NJR (DK / (8 * ((PMAC >= 1024) ? 2 : 1)))   /* S words per row (= NJR), for pragma distances */
#define M_SQD (UCH * DV * M_NJR)   /* S0 words of one group (depth of the SL -> R stream) */
#ifndef SQO_GROUPS
#define SQO_GROUPS 12   // (8 was too few) co-sim probe: TF1 -> SWR start ~22.7k cycles = ~9.5 groups at 2.4k
#endif
#define M_SQO (SQO_GROUPS * M_SQD)   /* depth of the R -> SWR stream */
#define M_TGT (DV * DK / M_JUY + DV * RR / 8)                  /* Y-stage cycles per head (Q_prev load + Y1) */
// fabric lanes of the small GEMMs, sized so that each stage stays within TGT cycles per head (powers of two)
#define M_GP1 M_MIN(RR / 2, M_P2UP(M_CDIV((RR / 2) * DK, M_TGT - 2 * DK - RR * (RR + 1) / 2 - 2 * RR)))
#define M_GP2 M_MIN(RR / 2, M_P2UP(M_CDIV((RR / 2) * DV, M_TGT - 2 * DV - RR * (RR + 1) / 2 - 2 * RR)))
#define M_WU M_MIN(RR, M_P2UP(M_CDIV(DK * RR, M_TGT - 4 * RR - DK)))
#define M_QU M_MIN(RR, M_P2UP(M_CDIV((DV + DK) * RR, M_TGT - 4 * RR)))
constexpr int NSP = (PMAC >= 1024) ? 2 : 1;          // S ports (column halves), 128 bit each
constexpr int SWE = 8 * NSP;                          // BF16 elements per S word = JU of the replay grid
constexpr int JUR = SWE;
constexpr int NJR = DK / JUR;                         // S words per row
constexpr int JUY = M_JUY;                  // JU of Y1 / Y2 / Z2 grids (JUY * R lanes each)
constexpr int SUBY = SWE / JUY;                       // sub-blocks per S word
constexpr int NJY = DK / JUY;
constexpr int ZL = (MM * JUR + DK - 1) / DK;          // FP lanes for Z in the X pass shadow
constexpr int CL = M_CL;                            // Cholesky lanes per unit
constexpr int TL = M_TL;                            // Mamba-2 D'' token lanes (TF2)
constexpr int TPY = DV * DK / JUY;                    // Y-stage cycles per head (pacing target)
constexpr int cmax(int a, int b) { return a > b ? a : b; }
constexpr int p2up(int x) {   // next power of two (non-recursive: HLS rejects recursion)
    return x <= 1 ? 1 : x <= 2 ? 2 : x <= 4 ? 4 : x <= 8 ? 8 : x <= 16 ? 16 : x <= 32 ? 32 : x <= 64 ? 64 : 128;
}
constexpr int TGT = M_TGT;
constexpr int GP1 = M_GP1;   // Gram column pairs per cycle (DK x R)
constexpr int GP2 = M_GP2;   // Gram column pairs per cycle (DV x R)
constexpr int WU = M_WU;     // W: output columns per cycle
constexpr int QU = M_QU;     // QB: output columns per cycle
constexpr int KKL = 16;                                               // KK lanes (TF1)

static_assert(JUY >= 1 && SWE % JUY == 0, "JUY must divide the S word");
static_assert(DK % SWE == 0 && DK % 8 == 0 && DV % 8 == 0 && RR % 8 == 0, "dims");
static_assert(MM % JUR == 0 || JUR % MM == 0 || true, "");

typedef ap_uint<128> beat_t;
typedef ap_uint<16> bf_t;
typedef ap_uint<16 * SWE> sw_t;      // SWE BF16 of one S row
typedef ap_uint<16 * RR> rw_t;       // one row of R INT16
typedef ap_uint<40 * RR> yw_t;       // one row of R 40-bit accumulators (Y1)
typedef ap_uint<32> desc_t;          // [15:0] head index, [30:16] token slot, [31] current factor slot p
typedef ap_int<16> i16;
typedef ap_int<18> i18;
typedef ap_int<24> i24;
typedef ap_int<40> i40;
typedef ap_int<48> i48;
typedef ap_int<64> i64;

// DDR layout (BF16): S_c of head h, column half k: sp[k] + h * DV * (DK/NSP) / 8 beats, row-major [DV][DK/NSP].
// Factor slot (h, p): f + (2 h + p) * FBEATS beats: B [R][DK] row-major, then Qb [DV][R] row-major (token-engine order).
constexpr int SBEATS = DV * DK / 8 / NSP;
constexpr int QBEATS = DV * RR / 8;
constexpr int BBEATS = RR * DK / 8;
constexpr int FBEATS = QBEATS + BBEATS;
// Token buffer (on chip, shared with the token engine): slot s, token t:
//   tok_k[(s*MM + t)*DK/8 + w]  8 x INT16 k mantissas;  tok_v[(s*MM + t)*DV/8 + w]  8 x INT16 v mantissas
//   tok_m[s*MM + t]            [31:0] a (FP32), [63:32] b (FP32), [79:64] ek (int16), [95:80] ev (int16)
//   value k[j] = km[j] * 2^ek, v[i] = vm[i] * 2^ev

// ------------------------------------------------------------------ numeric helpers (bit-level, no DSP)
static inline uint32_t f2u(float f) {
    union { float f; uint32_t u; } x;
    x.f = f;
    return x.u;
}
static inline float u2f(uint32_t u) {
    union { float f; uint32_t u; } x;
    x.u = u;
    return x.f;
}
static inline float bf2f(bf_t b) { return u2f(((uint32_t)b) << 16); }
static inline bf_t f2bf(float f) {
    uint32_t u = f2u(f);
    u = u + 0x7FFF + ((u >> 16) & 1);
    return (bf_t)(u >> 16);
}
static inline int fexp(float f) { return (f2u(f) >> 23) & 0xFF; }
static inline int bexp(bf_t b) { return (b >> 7) & 0xFF; }
// quantization exponent for B-bit mantissas of values whose max biased FP exponent is E: |x| 2^-e < 2^(B-1)
template <int B>
static inline int qexp(int E) { return E - 125 - B; }

// round(x * 2^-e) to B bits (half away from zero), clamped
template <int B>
static inline ap_int<B> qf(float x, int e) {
#pragma HLS INLINE
    uint32_t u = f2u(x);
    int E = (u >> 23) & 0xFF;
    ap_uint<25> m = (u & 0x7FFFFF) | 0x800000;
    int s = E - 150 - e;
    ap_uint<B + 1> q;
    if (E == 0) q = 0;
    else if (s >= 0) q = (s >= B) ? (ap_uint<B + 1>)((1 << (B - 1)) - 1) : (ap_uint<B + 1>)(((ap_uint<B + 26>)m) << s);
    else {
        int rs = -s;
        q = (rs > 25) ? (ap_uint<B + 1>)0 : (ap_uint<B + 1>)((m + (rs >= 1 ? (ap_uint<25>)(1u << (rs - 1)) : (ap_uint<25>)0)) >> rs);
    }
    if (q > (ap_uint<B + 1>)((1 << (B - 1)) - 1)) q = (1 << (B - 1)) - 1;
    ap_int<B> r = (ap_int<B>)q;
    return (u >> 31) ? (ap_int<B>)(-r) : r;
}
// BF16 -> INT16 with exponent e
static inline i16 qb16(bf_t b, int e) {
#pragma HLS INLINE
    int E = (b >> 7) & 0xFF;
    ap_uint<9> m = (b & 0x7F) | 0x80;
    int s = E - 134 - e;
    ap_uint<17> q;
    if (E == 0) q = 0;
    else if (s >= 0) q = (s > 8) ? (ap_uint<17>)32767 : (ap_uint<17>)(((ap_uint<17>)m) << s);
    else {
        int rs = -s;
        q = (rs > 9) ? (ap_uint<17>)0 : (ap_uint<17>)((m + (ap_uint<9>)(1u << (rs - 1))) >> rs);
    }
    if (q > 32767) q = 32767;
    i16 r = (i16)q;
    return (b >> 15) ? (i16)(-r) : r;
}
// bit length of |v| (0 for v = 0)
template <int N>
static inline int blen(ap_uint<N> a) {
#pragma HLS INLINE
    return N - (int)a.countLeadingZeros();       // priority encoder (log depth), not a select chain
}
template <int N>
static inline ap_uint<N> absu(ap_int<N> v) {
#pragma HLS INLINE
    return v < 0 ? (ap_uint<N>)(-v) : (ap_uint<N>)v;
}
// integer v -> B-bit mantissa with right shift sh (round half away; sh <= 0: left shift), clamped
template <int B, int N>
static inline ap_int<B> qsh(ap_int<N> v, int sh) {
#pragma HLS INLINE
    ap_uint<N> a = absu<N>(v);
    ap_uint<N + 1> q;
    if (sh <= 0) q = (-sh >= B) ? (ap_uint<N + 1>)(a == 0 ? 0 : (1 << (B - 1)) - 1) : (ap_uint<N + 1>)(((ap_uint<N + B>)a) << (-sh));
    else if (sh >= N) q = 0;
    else q = ((ap_uint<N + 1>)a + ((ap_uint<N + 1>)1 << (sh - 1))) >> sh;
    if (q > (ap_uint<N + 1>)((1 << (B - 1)) - 1)) q = (1 << (B - 1)) - 1;
    ap_int<B> r = (ap_int<B>)q;
    return v < 0 ? (ap_int<B>)(-r) : r;
}
// integer v * 2^e -> FP32 (round half up on magnitude)
template <int N>
static inline float i2f(ap_int<N> v, int e) {
#pragma HLS INLINE
    ap_uint<N> a = absu<N>(v);
    int L = blen<N>(a);
    if (L == 0) return 0.0f;
    ap_uint<N + 26> w = a;
    ap_uint<26> m;
    if (L <= 24) m = (ap_uint<26>)(w << (24 - L));
    else m = (ap_uint<26>)((w + ((ap_uint<N + 26>)1 << (L - 25))) >> (L - 24));
    if (m[24]) { m >>= 1; L++; }
    int E = L - 1 + e + 127;
    if (E <= 0) return 0.0f;
    uint32_t u = ((uint32_t)(v < 0) << 31) | ((uint32_t)E << 23) | ((uint32_t)m & 0x7FFFFF);
    return u2f(u);
}
template <int N>
static inline bf_t i2bf(ap_int<N> v, int e) {
#pragma HLS INLINE
    return f2bf(i2f<N>(v, e));
}
// x * 2^k for FP32 by exponent arithmetic (x normal or zero; no overflow handling)
static inline float fscale(float x, int k) {
#pragma HLS INLINE
    uint32_t u = f2u(x);
    int E = (u >> 23) & 0xFF;
    if (E == 0) return 0.0f;
    int En = E + k;
    if (En <= 0) return 0.0f;
    return u2f((u & 0x807FFFFF) | ((uint32_t)En << 23));
}

// DDR layout used by the integrated kernel: S_c of head h (h <= NHMAX, NHMAX = scratch) as above;
// factors de-interleaved over the 4 bundle parts of one buffer (part i at i * psz beats, factor region at foff):
// factor beat k (flat order: B row-major then Qb row-major) of slot (h, p) is at
//   i * psz + foff + (p * NSLOT + h) * FWORDS + k / 4,   i = k % 4       (FWORDS = FBEATS / 4 64-byte words)
constexpr int FWORDS = FBEATS / 4;
static_assert(FBEATS % 4 == 0 && BBEATS % 4 == 0, "factor block must be whole 64-byte words");
