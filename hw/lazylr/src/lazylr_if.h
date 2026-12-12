// lazylr_if.h — what the token engine (token_core.cpp), the commit engine (commit_core.cpp) and the top (lazylr.cpp)
// share: stream types, the commit schedule (pure functions of the global token index), and the C-sim byte counters.
// Kept free of the engines' own short macro names (DV, DK, MM, ...), which differ between the two translation units.
#pragma once
#ifndef LZ_OSINGLE
#define LZ_OSINGLE 1   // token outputs on gmem0 only, row-major FP32 [t][h][DV] (0: 4 de-interleaved buffers)
#endif
#ifndef AP_INT_MAX_W
#define AP_INT_MAX_W 2048   // commit engine: yw_t = 40 R bits (1280 for R = 32); must precede every ap_int.h include
#endif
#include "lazylr_cfg.h"
#include <ap_int.h>
#include <hls_stream.h>
#include <stdint.h>

typedef ap_uint<128> lz_beat_t;   // one m_axi beat (16 B)
typedef ap_uint<512> lz_word_t;   // one 64-B logical word (4 beats; beat i = bits [128 i, 128 i + 128))
typedef ap_uint<32> lz_desc_t;    // commit descriptor: [15:0] head h, [30:16] window length L (info), [31] factor slot p

// ------------------------------------------------------------------ commit schedule (identical in every process and
// in the golden hw/golden/lowbit_core.py LazyLRv3): head h's window closes after global token T when (T - tau_h) % M == 0,
// tau_h = floor(h TAUSPAN / NHMAX). Its commit runs in the call of T; the token engine uses the new factors from the next call.
static inline int lz_tau(int h) {
#pragma HLS INLINE
    return (h * LZ_TAUSPAN) / LZ_NHMAX;   // window closes in the first LZ_TAUSPAN tokens of each period
}
// last window close strictly before global token t0 (-1: none, initial factors still in use)
static inline int lz_last_close(int h, int t0) {
#pragma HLS INLINE
    const int tau = lz_tau(h);
    if (t0 <= tau) return -1;
    return tau + (((t0 - 1 - tau) / LZ_M) * LZ_M);
}
// factor slot read by the token engine in the call starting at t0 (= number of applied commits, mod 2)
static inline int lz_slot(int h, int t0) {
#pragma HLS INLINE
    const int a = lz_last_close(h, t0);
    return a < 0 ? 0 : (((a - lz_tau(h)) / LZ_M) + 1) & 1;
}
static inline bool lz_closes(int h, int T) {
#pragma HLS INLINE
    return ((T - lz_tau(h)) & (LZ_M - 1)) == 0;
}
// commits in the call [t0, t0 + n_tok) (n_tok <= M: at most one per head)
static inline int lz_ncommit(int t0, int n_tok, int nh) {
#pragma HLS INLINE
    int n = 0;
LZ_NC:
    for (int h = 0; h < LZ_NHMAX; h++) {
#pragma HLS PIPELINE II = 1
        if (h < nh && ((lz_tau(h) - t0) & (LZ_M - 1)) < n_tok) n++;
    }
    return n;
}
// k exponent of the identity tokens that pad a short window: tiny, so that the commit engine's per-tensor 24-bit
// quantization of T' = diag(Gamma_M / Gamma_t 2^ek_t) (I + L)^-1 is not dominated by the identity rows (with ek = 0
// they were 2^15 x the real rows and S_c lost ~15 bits: rel. err up to 1.2e-2, found in C-sim). k = 0, so the value
// does not matter mathematically.
#define LZ_ID_EK (-100)
static inline int lz_npad(int nc) { return (LZ_U - nc % LZ_U) % LZ_U; }   // U-padding (dummy) commits

// ------------------------------------------------------------------ C-sim DDR byte counters (per category)
enum { LZC_X = 0, LZC_F, LZC_O, LZC_SR, LZC_SW, LZC_QR, LZC_FW, LZC_N };
#ifndef __SYNTHESIS__
extern unsigned long long lz_bytes[LZC_N];
#define LZ_COUNT(c, n) (lz_bytes[c] += (unsigned long long)(n))
#else
#define LZ_COUNT(c, n)
#endif

// ------------------------------------------------------------------ engines
#include <hls_burst_maxi.h>
void token_core(hls::burst_maxi<lz_beat_t> in0, hls::burst_maxi<lz_beat_t> in1, hls::burst_maxi<lz_beat_t> in2,
                hls::burst_maxi<lz_beat_t> in3, lz_beat_t *o0, lz_beat_t *o1, lz_beat_t *o2, lz_beat_t *o3, int xoff,
                int foff, int nh, int t0, int n_tok, hls::stream<lz_desc_t> &creq, hls::stream<lz_beat_t> &cmeta,
                hls::stream<lz_word_t> &ck, hls::stream<lz_word_t> &cv);
void commit_core(hls::stream<lz_desc_t> &creq, hls::stream<lz_beat_t> &cmeta, hls::stream<lz_word_t> &ck,
                 hls::stream<lz_word_t> &cv, const lz_beat_t *s0p, const lz_beat_t *s1p, lz_beat_t *s0w, lz_beat_t *s1w,
                 const lz_beat_t *fq, const lz_beat_t *fq3, lz_beat_t *fw, int foff, int psz, int nh, int t0, int n_tok);
void lazylr(hls::burst_maxi<lz_beat_t> in0, hls::burst_maxi<lz_beat_t> in1, hls::burst_maxi<lz_beat_t> in2,
            hls::burst_maxi<lz_beat_t> in3, lz_beat_t *o0, lz_beat_t *o1, lz_beat_t *o2, lz_beat_t *o3,
            const lz_beat_t *s0p, const lz_beat_t *s1p, lz_beat_t *s0w, lz_beat_t *s1w, const lz_beat_t *fq, lz_beat_t *fw,
            const lz_beat_t *fq3, int xoff, int foff, int psz, int nh, int t0, int n_tok);
