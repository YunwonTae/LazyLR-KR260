// lazylr_cmodel_wrap.cpp — C-callable wrapper of the LazyLR C model (same sources as the bitstream) so the board host
// script can be tested off-board with a mock PYNQ Board (test_lazylr_host.py). Addresses are raw pointers.
#include "lazylr_if.h"
#include <cstdint>
extern "C" int lz_beat_size() { return (int)sizeof(lz_beat_t); }
extern "C" void lz_call(uintptr_t in0, uintptr_t in1, uintptr_t in2, uintptr_t in3, uintptr_t o0, uintptr_t o1, uintptr_t o2,
                        uintptr_t o3, uintptr_t s0p, uintptr_t s1p, uintptr_t s0w, uintptr_t s1w, uintptr_t fq, uintptr_t fw,
                        uintptr_t fq3, int xoff, int foff, int psz, int nh, int t0, int n_tok) {
#define P(a) ((lz_beat_t *)(a))
    lazylr(P(in0), P(in1), P(in2), P(in3), P(o0), P(o1), P(o2), P(o3), P(s0p), P(s1p), P(s0w), P(s1w), P(fq), P(fw), P(fq3),
           xoff, foff, psz, nh, t0, n_tok);
}
