// tb_eager.cpp — C-sim / co-sim testbench for eager_v3.
//   argv: <data dir> <out dir> [n_tok]
// Reads the golden data written by eager_golden.py gen, packs it into the per-port DDR layout of eager_v3.h,
// runs ONE kernel call of n_tok tokens x H heads, unpacks o and the final state, writes <out>/o_k.bin and
// <out>/s_k.bin (same formats as o_hw.bin / one token of s_hw.bin) and compares them bit for bit with the hw model.
// Exit code 0 only if every o and every final state byte matches.
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "../src/eager_v3.h"

static std::vector<char> slurp(const std::string &f) {
    FILE *fp = fopen(f.c_str(), "rb");
    if (!fp) {
        printf("cannot open %s\n", f.c_str());
        exit(2);
    }
    fseek(fp, 0, SEEK_END);
    long n = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    std::vector<char> b(n);
    if (fread(b.data(), 1, n, fp) != (size_t)n) exit(2);
    fclose(fp);
    return b;
}
static void dump(const std::string &f, const void *p, size_t n) {
    FILE *fp = fopen(f.c_str(), "wb");
    if (!fp) {
        printf("cannot write %s\n", f.c_str());
        exit(2);
    }
    fwrite(p, 1, n, fp);
    fclose(fp);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        printf("usage: tb <data dir> <out dir> [n_tok]\n");
        return 2;
    }
    std::string dd = argv[1], od = argv[2];
    std::vector<char> mb = slurp(dd + "/meta.bin");
    const int32_t *meta = (const int32_t *)mb.data();
    int H = meta[0], dk = meta[1], dv = meta[2], T = meta[3], er = meta[4], fm = meta[5];
    if (dk != DK || dv != DV || er != ERASE || fm != SFMT || H > H_MAX) {
        printf("data (H=%d dk=%d dv=%d erase=%d fmt=%d) does not match the build (DV=%d ERASE=%d SFMT=%d H_MAX=%d)\n",
               H, dk, dv, er, fm, DV, ERASE, SFMT, H_MAX);
        return 2;
    }
    int nt = T;
    if (argc > 3) nt = atoi(argv[3]);
    if (nt > T) nt = T;
    if (nt > TOK_DEPTH) nt = TOK_DEPTH;
    const int XL = 2 * DK + DV + 2;
    printf("eager_v3 tb: H=%d DV=%d ERASE=%d SFMT=%d tokens=%d (data has %d)\n", H, DV, ERASE, SFMT, nt, T);

    std::vector<char> xb = slurp(dd + "/x.bin");
    const float *X = (const float *)xb.data();
    std::vector<char> s0b = slurp(dd + "/s0_0.bin");
    const uint16_t *S0 = (const uint16_t *)s0b.data();
    std::vector<char> c0b;
    const uint16_t *C0 = nullptr;
    if (SFMT) {
        c0b = slurp(dd + "/s0_1.bin");
        C0 = (const uint16_t *)c0b.data();
    }
    std::vector<char> ohb = slurp(dd + "/o_hw.bin");
    const float *OH = (const float *)ohb.data();
    std::vector<char> shb = slurp(dd + "/s_hw.bin");

    // ---- pack (array sizes >= the m_axi depths in eager_v3.cpp)
    const int XD = 3200, SD = 8192, OD = 1024, CD = 256;
    std::vector<word_t> xp[NP], sp[NP], op[NP], cp[NP];
    for (int p = 0; p < NP; p++) {
        xp[p].assign(std::max(XD, nt * H * XWP), 0);
        sp[p].assign(std::max(SD, H * SPH), 0);
        op[p].assign(std::max(OD, nt * H * OWP), 0);
        cp[p].assign(CD, 0);
    }
    for (int t = 0; t < nt; t++)
        for (int h = 0; h < H; h++) {
            const float *xr = X + ((size_t)t * H + h) * XL;
            for (int p = 0; p < NP; p++) {
                word_t *dst = &xp[p][(t * H + h) * XWP];
                for (int b = 0; b < XWP; b++) {
                    word_t w = 0;
                    for (int l = 0; l < 4; l++) {
                        float f = 0.f;
                        if (b < 8) f = xr[DKP * p + 4 * b + l];
                        else if (b < 16) f = xr[DK + DKP * p + 4 * (b - 8) + l];
                        else if (b < 16 + DVP / 4) f = xr[2 * DK + DVP * p + 4 * (b - 16) + l];
                        else if (l < 2) f = xr[2 * DK + DV + l];
                        w.range(32 * l + 31, 32 * l) = f2u(f);
                    }
                    dst[b] = w;
                }
            }
        }
    for (int h = 0; h < H; h++)
        for (int r = 0; r < DV; r++) {
            const uint16_t *row = S0 + ((size_t)h * DV + r) * DK;
            for (int p = 0; p < NP; p++) {
#if SFMT
                ap_uint<384> g = 0;
                for (int l = 0; l < DKP; l++) g.range(12 * l + 11, 12 * l) = (ap_uint<12>)(row[DKP * p + l] & 0xFFF);
                for (int b = 0; b < 3; b++) sp[p][(h * DV + r) * 3 + b] = g.range(128 * b + 127, 128 * b);
                cp[p][h * CPH + r / 8].range(16 * (r % 8) + 15, 16 * (r % 8)) = C0[((size_t)h * DV + r) * NP + p];
#else
                for (int b = 0; b < 4; b++) {
                    word_t w = 0;
                    for (int l = 0; l < 8; l++) w.range(16 * l + 15, 16 * l) = row[DKP * p + 8 * b + l];
                    sp[p][(h * DV + r) * 4 + b] = w;
                }
#endif
            }
        }

    // ---- run: one call, nt tokens
#if SFMT
    eager_v3(xp[0].data(), xp[1].data(), xp[2].data(), xp[3].data(), sp[0].data(), sp[1].data(), sp[2].data(),
             sp[3].data(), cp[0].data(), cp[1].data(), cp[2].data(), cp[3].data(), op[0].data(), op[1].data(),
             op[2].data(), op[3].data(), H, nt);
#else
    eager_v3(xp[0].data(), xp[1].data(), xp[2].data(), xp[3].data(), sp[0].data(), sp[1].data(), sp[2].data(),
             sp[3].data(), op[0].data(), op[1].data(), op[2].data(), op[3].data(), H, nt);
#endif

    // ---- unpack + compare
    std::vector<float> O((size_t)nt * H * DV);
    for (int t = 0; t < nt; t++)
        for (int h = 0; h < H; h++)
            for (int p = 0; p < NP; p++)
                for (int w = 0; w < OWP; w++)
                    for (int l = 0; l < 4; l++)
                        O[((size_t)t * H + h) * DV + DVP * p + 4 * w + l] =
                            u2f((uint32_t)op[p][(t * H + h) * OWP + w].range(32 * l + 31, 32 * l));
    size_t nw = (size_t)H * DV * DK;
    std::vector<uint16_t> SK(nw + (SFMT ? (size_t)H * DV * NP : 0));
    for (int h = 0; h < H; h++)
        for (int r = 0; r < DV; r++)
            for (int p = 0; p < NP; p++) {
                uint16_t *row = &SK[((size_t)h * DV + r) * DK];
#if SFMT
                ap_uint<384> g;
                for (int b = 0; b < 3; b++) g.range(128 * b + 127, 128 * b) = sp[p][(h * DV + r) * 3 + b];
                for (int l = 0; l < DKP; l++) {
                    ap_int<12> m;
                    m.range(11, 0) = g.range(12 * l + 11, 12 * l);
                    row[DKP * p + l] = (uint16_t)(int16_t)m.to_int();
                }
                SK[nw + ((size_t)h * DV + r) * NP + p] =
                    (uint16_t)cp[p][h * CPH + r / 8].range(16 * (r % 8) + 15, 16 * (r % 8));
#else
                for (int b = 0; b < 4; b++)
                    for (int l = 0; l < 8; l++)
                        row[DKP * p + 8 * b + l] = (uint16_t)sp[p][(h * DV + r) * 4 + b].range(16 * l + 15, 16 * l);
#endif
            }
    dump(od + "/o_k.bin", O.data(), O.size() * 4);
    dump(od + "/s_k.bin", SK.data(), SK.size() * 2);

    long bad_o = 0, bad_s = 0;
    double maxe = 0;
    for (size_t n = 0; n < O.size(); n++) {
        if (f2u(O[n]) != f2u(OH[n])) {
            bad_o++;
            double e = O[n] - OH[n];
            if (e < 0) e = -e;
            if (e > maxe) maxe = e;
        }
    }
    const char *shw = shb.data() + (size_t)(nt - 1) * SK.size() * 2;
    const char *sk = (const char *)SK.data();
    for (size_t n = 0; n < SK.size() * 2; n++) bad_s += (sk[n] != shw[n]);
    printf("o mismatches vs hw model: %ld of %zu (max abs diff %.3g); final state byte mismatches: %ld of %zu\n",
           bad_o, O.size(), maxe, bad_s, SK.size() * 2);
    printf("%s\n", (bad_o == 0 && bad_s == 0) ? "TB PASS (bit-exact vs hw model)" : "TB FAIL");
    return (bad_o == 0 && bad_s == 0) ? 0 : 1;
}
