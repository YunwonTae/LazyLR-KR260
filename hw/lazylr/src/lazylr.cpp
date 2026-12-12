// lazylr.cpp — top of the LazyLR kernel: token engine (token_core.cpp) and commit engine (commit_core.cpp) as two
// concurrent processes of one DATAFLOW region, connected by the commit window streams. One call = n_tok tokens
// (global index t0 .. t0 + n_tok - 1) x nh heads.
//
// Bundles (hw/vivado/bd.tcl: gmem<i> -> S_AXI_HP<i>_FPD, 128-bit, offset=slave, s_axilite control):
//   gmem0: in0 (token records + factors, part 0, read)  o0 (outputs, write)  s0p (S_c read)   s0w (S_c write)
//   gmem1: in1 (part 1)                                 o1                   s1p, s1w (S_c column half 1, P=1024 only)
//   gmem2: in2 (part 2)                                 o2                   fq  (Q_prev read, all 4 parts)
//   gmem3: in3 (part 3)                                 o3                   fw  (new factors write, all 4 parts)
// Each bundle has two m_axi channels (HLS 200-1013: one bundle cannot be read / written by several DATAFLOW processes,
// channels can): channel 0 = token engine (in_i read, o_i write), channel 1 = commit engine (s0p/s1p/fq read, s0w/s1w/fw
// write). One AXI port per bundle towards the PS.
// in_i = big + i * psz, fq = fw = big (the same buffer). Within one call no process reads what another writes
// (factor slot p is read, slot 1-p written; S_c of a head is read once and then overwritten, write-after-read).
#include "lazylr_if.h"

#ifndef __SYNTHESIS__
unsigned long long lz_bytes[LZC_N];
#endif

#ifndef LZ_BURST
#define LZ_BURST 32      // 32-beat bursts (not 64) -> 256-entry m_axi buffers (1 BRAM36 instead of 2 per unit)
#endif
// S_c port bundles. NSP = 1 (P < 1024) uses only s0p / s0w: on gmem1, whose read channel otherwise carries only the
// token records of part 1 (gmem0 also carries token part 0 and all outputs). NSP = 2 puts the halves on gmem0 / gmem1.
#ifndef LZ_SBUND0
#if LZ_P >= 1024
#define LZ_SBUND0 gmem0
#define LZ_SBUND1 gmem1
#else
#define LZ_SBUND0 gmem1
#define LZ_SBUND1 gmem0
#endif
#endif
#define LZ_MAXI latency = 64 num_read_outstanding = 8 num_write_outstanding = 8 max_read_burst_length = LZ_BURST \
                max_write_burst_length = LZ_BURST
// co-sim depths (beats): one bundle part of `big` (factors of NHS heads x 2 slots + token records of the TB run),
// outputs of one call, S_c of NHS heads
#ifndef LZ_TB_T
#define LZ_TB_T (4 * LZ_M)                         // tokens of the TB run (sizes the token-record region)
#endif
#define LZ_FW ((LZ_DV + LZ_DK) * LZ_R / 32)
#define LZ_TW (1 + (2 * LZ_DK + LZ_DV) / 32)
#define LZ_PSZ (2 * LZ_NHS * LZ_FW + LZ_TB_T * LZ_NHMAX * LZ_TW)
#define LZ_ODEPTH (LZ_M * LZ_NHMAX * (LZ_DV / 16) * (LZ_OSINGLE ? 4 : 1))
#define LZ_NSP ((LZ_P >= 1024) ? 2 : 1)
#define LZ_SDEPTH (LZ_NHS * LZ_DV * LZ_DK / 8 / LZ_NSP)

void lazylr(hls::burst_maxi<lz_beat_t> in0, hls::burst_maxi<lz_beat_t> in1, hls::burst_maxi<lz_beat_t> in2,
            hls::burst_maxi<lz_beat_t> in3, lz_beat_t *o0, lz_beat_t *o1, lz_beat_t *o2, lz_beat_t *o3,
            const lz_beat_t *s0p, const lz_beat_t *s1p, lz_beat_t *s0w, lz_beat_t *s1w, const lz_beat_t *fq, lz_beat_t *fw,
            const lz_beat_t *fq3, int xoff, int foff, int psz, int nh, int t0, int n_tok) {
#pragma HLS INTERFACE m_axi port = in0 bundle = gmem0 channel = 0 offset = slave depth = LZ_PSZ LZ_MAXI
#pragma HLS INTERFACE m_axi port = o0 bundle = gmem0 channel = 0 offset = slave depth = LZ_ODEPTH LZ_MAXI
#pragma HLS INTERFACE m_axi port = s0p bundle = LZ_SBUND0 channel = 1 offset = slave depth = LZ_SDEPTH LZ_MAXI
#pragma HLS INTERFACE m_axi port = s0w bundle = LZ_SBUND0 channel = 1 offset = slave depth = LZ_SDEPTH LZ_MAXI
#pragma HLS INTERFACE m_axi port = in1 bundle = gmem1 channel = 0 offset = slave depth = LZ_PSZ LZ_MAXI
#pragma HLS INTERFACE m_axi port = o1 bundle = gmem1 channel = 0 offset = slave depth = LZ_ODEPTH LZ_MAXI
#pragma HLS INTERFACE m_axi port = s1p bundle = LZ_SBUND1 channel = 1 offset = slave depth = LZ_SDEPTH LZ_MAXI
#pragma HLS INTERFACE m_axi port = s1w bundle = LZ_SBUND1 channel = 1 offset = slave depth = LZ_SDEPTH LZ_MAXI
#pragma HLS INTERFACE m_axi port = in2 bundle = gmem2 channel = 0 offset = slave depth = LZ_PSZ LZ_MAXI
#pragma HLS INTERFACE m_axi port = o2 bundle = gmem2 channel = 0 offset = slave depth = LZ_ODEPTH LZ_MAXI
#pragma HLS INTERFACE m_axi port = fq bundle = gmem2 channel = 1 offset = slave depth = 4 * LZ_PSZ LZ_MAXI
#pragma HLS INTERFACE m_axi port = in3 bundle = gmem3 channel = 0 offset = slave depth = LZ_PSZ LZ_MAXI
#pragma HLS INTERFACE m_axi port = o3 bundle = gmem3 channel = 0 offset = slave depth = LZ_ODEPTH LZ_MAXI
#pragma HLS INTERFACE m_axi port = fw bundle = gmem3 channel = 1 offset = slave depth = 4 * LZ_PSZ LZ_MAXI
// m_axi adapter fix: a second read channel on gmem3. With one read
// channel the 2023.1 m_axi adapter of a multi-channel bundle uses burst_sequential and drops the remaining 4 KB
// sections of a request when the next one is queued (co-sim hang). qload reads Q_prev parts 2, 3 through fq3.
#pragma HLS INTERFACE m_axi port = fq3 bundle = gmem3 channel = 1 offset = slave depth = 4 * LZ_PSZ LZ_MAXI
#pragma HLS INTERFACE s_axilite port = xoff
#pragma HLS INTERFACE s_axilite port = foff
#pragma HLS INTERFACE s_axilite port = psz
#pragma HLS INTERFACE s_axilite port = nh
#pragma HLS INTERFACE s_axilite port = t0
#pragma HLS INTERFACE s_axilite port = n_tok
#pragma HLS INTERFACE s_axilite port = return
#pragma HLS DATAFLOW
    // commit windows: per commit 1 descriptor, M meta beats, M*DK/32 k words, M*DV/32 v words. Depth: two windows,
    // so the token engine runs up to two commits ahead of the commit engine before it stalls
    hls::stream<lz_desc_t> creq("creq");
    hls::stream<lz_beat_t> cmeta("cmeta");
    hls::stream<lz_word_t> ck("ck"), cv("cv");
#pragma HLS STREAM variable = creq depth = 4
#pragma HLS STREAM variable = cmeta depth = 2 * LZ_M
#pragma HLS STREAM variable = ck depth = 2 * LZ_M * LZ_DK / 32
#pragma HLS STREAM variable = cv depth = 2 * LZ_M * LZ_DV / 32
#pragma HLS BIND_STORAGE variable = creq type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = cmeta type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = ck type = fifo impl = bram
#pragma HLS BIND_STORAGE variable = cv type = fifo impl = bram
    token_core(in0, in1, in2, in3, o0, o1, o2, o3, xoff, foff, nh, t0, n_tok, creq, cmeta, ck, cv);
    commit_core(creq, cmeta, ck, cv, s0p, s1p, s0w, s1w, fq, fq3, fw, foff, psz, nh, t0, n_tok);
}
