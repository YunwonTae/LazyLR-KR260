// tb_lazylr.cpp — C-sim / co-sim testbench of the LazyLR kernel.
//   usage: tb <datadir>            (gen_data.py output; config must match the build, -DLZ_CFG)
//   env LZ_NTOK  tokens per call (default: the golden's call_len = M; must equal it, the golden depends on it)
//       LZ_NCALL calls to run (default T / n_tok: warm-up call + >= 2 full commit periods for T = 4M)
//       LZ_TOL   pass threshold (see below), LZ_OUT output file (default <datadir>/o_csim.bin)
// Runs the calls back to back (t0 = c * n_tok), compares every output (token, head) with the INT16 golden (o16) and
// the FP32-MAC golden (o32), and the final S_c with s16; prints DDR bytes per token per head (C-sim counters).
// Pass (accuracy reference = the FP32-MAC golden o32; the INT16 golden o16 uses lowbit_core's non-hardware INT16 axes and
// is itself 1e-3..7e-3 away from o32 on the real Qwen traces):
//   per (token, head): e32 = |o - o32| / |o32| <= max(2 |o16 - o32| / |o32|, 2 TOL) and e16 = |o - o16| / |o16| <= 5 TOL
//   (single tokens read mostly through fresh rank-R factors scatter around the golden's own error: seen 8.8e-3);
//   per call: mean e32 <= max(mean |o16 - o32| / |o32|, TOL / 5);   final S_c vs s16 <= 2e-3 (BF16 state).
// TOL = 5e-3 by default (env LZ_TOL). Exit 0 = PASS.
#include "../src/lazylr_if.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using std::vector;

#ifndef LZ_TB_T
#define LZ_TB_T (4 * LZ_M)
#endif
static const int DK = LZ_DK, DV = LZ_DV, R = LZ_R, M = LZ_M, NHMAX = LZ_NHMAX, NHS = LZ_NHS;
static const int FW = (DV + DK) * R / 32, TW = 1 + (2 * DK + DV) / 32, OW = DV / 16;
static const int NSP = (LZ_P >= 1024) ? 2 : 1, SB = DV * DK / 8 / NSP;
static const int PSZ_MAX = 2 * NHS * FW + LZ_TB_T * NHMAX * TW;       // = co-sim depth LZ_PSZ in lazylr.cpp

template <class T>
static bool rd(const std::string &f, vector<T> &v, size_t n) {
    v.assign(n, T());
    FILE *fp = fopen(f.c_str(), "rb");
    if (!fp) { printf("cannot open %s\n", f.c_str()); return false; }
    size_t k = fread(v.data(), sizeof(T), n, fp);
    fclose(fp);
    if (k != n) { printf("%s: %zu of %zu elements\n", f.c_str(), k, n); return false; }
    return true;
}
static float bf(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
static lz_beat_t beat_of(const uint16_t *p) {        // 8 x 16-bit -> one beat (element e in bits [16e, 16e+16))
    lz_beat_t b = 0;
    for (int e = 0; e < 8; e++) b(16 * e + 15, 16 * e) = p[e];
    return b;
}

int main(int argc, char **argv) {
    std::string dir = argc > 1 ? argv[1] : "data/Q";
    int H, T, dk, dv, r, m, er, CL;
    {
        FILE *fp = fopen((dir + "/cfg.txt").c_str(), "r");
        if (!fp || fscanf(fp, "%d %d %d %d %d %d %d %d", &H, &T, &dk, &dv, &r, &m, &er, &CL) != 8) {
            printf("bad %s/cfg.txt\n", dir.c_str());
            return 2;
        }
        fclose(fp);
    }
    if (dk != DK || dv != DV || r != R || m != M || er != LZ_ERASE || H > NHMAX) {
        printf("data %s (DV %d R %d M %d ERASE %d H %d) does not match the build (DV %d R %d M %d ERASE %d)\n", dir.c_str(),
               dv, r, m, er, H, DV, R, M, LZ_ERASE);
        return 2;
    }
    const int ntok = getenv("LZ_NTOK") ? atoi(getenv("LZ_NTOK")) : CL;
    if (ntok != CL) { printf("LZ_NTOK %d != golden call_len %d (regenerate the golden)\n", ntok, CL); return 2; }
    const int ncall = getenv("LZ_NCALL") ? atoi(getenv("LZ_NCALL")) : T / ntok;
    const double TOL = getenv("LZ_TOL") ? atof(getenv("LZ_TOL")) : 5e-3;
    const int Tr = ncall * ntok;
    if (Tr > T || Tr > LZ_TB_T) { printf("run of %d tokens > data %d / LZ_TB_T %d\n", Tr, T, LZ_TB_T); return 2; }

    vector<uint16_t> x, f0, s0;
    vector<float> o16, o32, s16;
    if (!rd(dir + "/x.bin", x, (size_t)T * H * TW * 32) || !rd(dir + "/f0.bin", f0, (size_t)H * FW * 32) ||
        !rd(dir + "/s0.bin", s0, (size_t)H * DV * DK) || !rd(dir + "/o16.bin", o16, (size_t)T * H * DV) ||
        !rd(dir + "/o32.bin", o32, (size_t)T * H * DV) || !rd(dir + "/s16.bin", s16, (size_t)H * DV * DK))
        return 2;

    // ---- DDR images. big: 4 bundle parts of psz beats: [factors: 2 slots x NHS heads x FW words | token records]
    const int xbase = 2 * NHS * FW;
    const int psz = xbase + Tr * H * TW;
    vector<lz_beat_t> big((size_t)4 * PSZ_MAX, 0);
    for (int h = 0; h < H; h++)
        for (int w = 0; w < FW; w++)
            for (int i = 0; i < 4; i++) big[(size_t)i * psz + (0 * NHS + h) * FW + w] = beat_of(&f0[((size_t)h * FW + w) * 32 + 8 * i]);
    for (int t = 0; t < Tr; t++)
        for (int h = 0; h < H; h++)
            for (int w = 0; w < TW; w++)
                for (int i = 0; i < 4; i++)
                    big[(size_t)i * psz + xbase + ((size_t)t * H + h) * TW + w] =
                        beat_of(&x[(((size_t)t * H + h) * TW + w) * 32 + 8 * i]);
    vector<lz_beat_t> sb0((size_t)NHS * SB, 0), sb1((size_t)NHS * SB, 0);   // S_c (gmem0 / gmem1 halves)
    for (int h = 0; h < H; h++)
        for (int n = 0; n < SB; n++) {
            const int row = n / (DK / NSP / 8), wc = n % (DK / NSP / 8);
            for (int k = 0; k < NSP; k++) {
                const uint16_t *p = &s0[((size_t)h * DV + row) * DK + k * (DK / NSP) + wc * 8];
                (k ? sb1 : sb0)[(size_t)h * SB + n] = beat_of(p);
            }
        }
    const int ODEP = M * NHMAX * OW;
    vector<lz_beat_t> ob[4];
    for (int i = 0; i < 4; i++) ob[i].assign(LZ_OSINGLE ? 4 * ODEP : ODEP, 0);

    vector<float> o((size_t)Tr * H * DV, 0.f);
    memset(lz_bytes, 0, sizeof(lz_bytes));
    for (int c = 0; c < ncall; c++) {
        const int t0 = c * ntok, xoff = xbase + t0 * H * TW;
        // Written arguments get their own buffers (copies of the inputs) and the TB copies back exactly the regions the
        // call wrote (S_c and new factor slot of every head whose window closed in the call): this does not depend on
        // how the co-sim wrapper treats write-only m_axi arguments (hence separate output buffers).
        vector<lz_beat_t> bigw(big), sw0(sb0), sw1(sb1);
        lazylr(&big[0], &big[(size_t)psz], &big[(size_t)2 * psz], &big[(size_t)3 * psz], ob[0].data(), ob[1].data(),
               ob[2].data(), ob[3].data(), sb0.data(), sb1.data(), sw0.data(), sw1.data(), big.data(), bigw.data(), big.data(), xoff, 0,
               psz, H, t0, ntok);
        for (int h = 0; h < H; h++) {
            if (((lz_tau(h) - t0) & (M - 1)) >= ntok) continue;          // no window close of head h in this call
            const int pn = 1 - lz_slot(h, t0);
            for (int i = 0; i < 4; i++)
                for (int w = 0; w < FW; w++) {
                    const size_t k = (size_t)i * psz + (pn * NHS + h) * FW + w;
                    big[k] = bigw[k];
                }
            for (int n = 0; n < SB; n++) {
                sb0[(size_t)h * SB + n] = sw0[(size_t)h * SB + n];
                sb1[(size_t)h * SB + n] = sw1[(size_t)h * SB + n];
            }
        }
        if (getenv("LZ_DUMP")) {   // debug: factor slots (logical words, [slot][head][FW*32] uint16) and S_c after call c
            std::string fn = std::string(getenv("LZ_DUMP")) + "/dump_c" + std::to_string(c) + "_f.bin";
            FILE *fp = fopen(fn.c_str(), "wb");
            for (int sl = 0; sl < 2; sl++)
                for (int h = 0; h < H; h++)
                    for (int w = 0; w < FW; w++)
                        for (int i = 0; i < 4; i++) {
                            lz_beat_t b = big[(size_t)i * psz + (sl * NHS + h) * FW + w];
                            for (int e = 0; e < 8; e++) { uint16_t u = (uint16_t)b(16 * e + 15, 16 * e); fwrite(&u, 2, 1, fp); }
                        }
            fclose(fp);
            fn = std::string(getenv("LZ_DUMP")) + "/dump_c" + std::to_string(c) + "_s.bin";
            fp = fopen(fn.c_str(), "wb");
            for (int h = 0; h < H; h++)
                for (int k = 0; k < NSP; k++)
                    for (int n = 0; n < SB; n++) {
                        lz_beat_t b = (k ? sb1 : sb0)[(size_t)h * SB + n];
                        for (int e = 0; e < 8; e++) { uint16_t u = (uint16_t)b(16 * e + 15, 16 * e); fwrite(&u, 2, 1, fp); }
                    }
            fclose(fp);
        }
        for (int t = 0; t < ntok; t++)
            for (int h = 0; h < H; h++)
                for (int w = 0; w < OW; w++)
                    for (int i = 0; i < 4; i++) {
                        lz_beat_t b = LZ_OSINGLE ? ob[0][(((size_t)t * H + h) * OW + w) * 4 + i]
                                                 : ob[i][((size_t)t * H + h) * OW + w];
                        for (int e = 0; e < 4; e++) {
                            uint32_t u = (uint32_t)b(32 * e + 31, 32 * e);
                            float fv;
                            memcpy(&fv, &u, 4);
                            o[((size_t)(t0 + t) * H + h) * DV + w * 16 + 4 * i + e] = fv;
                        }
                    }
    }
    {
        const char *of = getenv("LZ_OUT");
        std::string fn = of ? of : dir + "/o_csim.bin";
        FILE *fp = fopen(fn.c_str(), "wb");
        if (fp) { fwrite(o.data(), sizeof(float), o.size(), fp); fclose(fp); }
    }

    // ---- outputs vs goldens
    int bad = 0;
    double e16max = 0, e32max = 0, gmax = 0;
    printf("call  tokens   |o-o16|/|o16| max   mean  |  |o-o32|/|o32| max   mean  |  |o16-o32|/|o32| max   mean  (per token, head)\n");
    for (int c = 0; c < ncall; c++) {
        double a16 = 0, m16 = 0, a32 = 0, m32 = 0, ag = 0, sg = 0;
        for (int t = c * ntok; t < (c + 1) * ntok; t++)
            for (int h = 0; h < H; h++) {
                double d16 = 0, d32 = 0, n16 = 0, n32 = 0, dg = 0;
                for (int i = 0; i < DV; i++) {
                    const size_t k = ((size_t)t * H + h) * DV + i;
                    d16 += (o[k] - o16[k]) * (double)(o[k] - o16[k]);
                    d32 += (o[k] - o32[k]) * (double)(o[k] - o32[k]);
                    dg += (o16[k] - o32[k]) * (double)(o16[k] - o32[k]);
                    n16 += o16[k] * (double)o16[k];
                    n32 += o32[k] * (double)o32[k];
                }
                const double e16 = std::sqrt(d16 / (n16 + 1e-300)), e32 = std::sqrt(d32 / (n32 + 1e-300)),
                             g = std::sqrt(dg / (n32 + 1e-300));
                const bool ok = std::isfinite(e16) && e32 <= std::fmax(2 * g, 2 * TOL) && e16 <= 5 * TOL;
                if (!ok) {
                    if (bad < 10) printf("  FAIL t=%d h=%d e16 %.3e e32 %.3e g %.3e\n", t, h, e16, e32, g);
                    bad++;
                }
                m16 = std::fmax(m16, e16); a16 += e16; m32 = std::fmax(m32, e32); a32 += e32; ag = std::fmax(ag, g); sg += g;
            }
        const int n = ntok * H;
        const bool cok = a32 / n <= std::fmax(sg / n, TOL / 5);
        if (!cok) bad++;
        printf("%4d  %3d..%-3d   %.3e  %.3e  |  %.3e  %.3e  |  %.3e  %.3e %s\n", c, c * ntok, (c + 1) * ntok - 1, m16,
               a16 / n, m32, a32 / n, ag, sg / n, cok ? "" : "FAIL (call mean)");
        e16max = std::fmax(e16max, m16); e32max = std::fmax(e32max, m32); gmax = std::fmax(gmax, ag);
    }
    // ---- final S_c vs the INT16 golden (only meaningful when the run covers the golden's T tokens)
    double smax = 0;
    if (Tr == T)
        for (int h = 0; h < H; h++) {
            double d = 0, nn = 0;
            for (int n = 0; n < SB; n++) {
                const int row = n / (DK / NSP / 8), wc = n % (DK / NSP / 8);
                for (int k = 0; k < NSP; k++) {
                    lz_beat_t b = (k ? sb1 : sb0)[(size_t)h * SB + n];
                    for (int e = 0; e < 8; e++) {
                        const float hv = bf((uint16_t)b(16 * e + 15, 16 * e));
                        const float gv = s16[((size_t)h * DV + row) * DK + k * (DK / NSP) + wc * 8 + e];
                        d += (hv - gv) * (double)(hv - gv);
                        nn += gv * (double)gv;
                    }
                }
            }
            const double e = std::sqrt(d / (nn + 1e-300));
            smax = std::fmax(smax, e);
            if (!(e <= 2e-3)) { printf("  FAIL S_c head %d rel err %.3e\n", h, e); bad++; }
        }
    // ---- DDR traffic (C-sim byte counters), per token per head
    const double tn = (double)Tr * H;
    const char *nm[LZC_N] = {"token records (rd)", "factors (rd)", "outputs (wr)", "S_c (rd)", "S_c (wr)", "Q_prev (rd)",
                             "new factors (wr)"};
    double rdb = 0, wrb = 0;
    printf("DDR bytes per token per head (C-sim counters, %d tokens x %d heads, %d calls):\n", Tr, H, ncall);
    for (int k = 0; k < LZC_N; k++) {
        printf("  %-20s %10.1f\n", nm[k], lz_bytes[k] / tn);
        if (k == LZC_O || k == LZC_SW || k == LZC_FW) wrb += lz_bytes[k]; else rdb += lz_bytes[k];
    }
    printf("  read %.1f  write %.1f  total %.1f\n", rdb / tn, wrb / tn, (rdb + wrb) / tn);
    printf("BYTES rd_x %.1f rd_f %.1f wr_o %.1f rd_s %.1f wr_s %.1f rd_q %.1f wr_f %.1f\n", lz_bytes[LZC_X] / tn,
           lz_bytes[LZC_F] / tn, lz_bytes[LZC_O] / tn, lz_bytes[LZC_SR] / tn, lz_bytes[LZC_SW] / tn, lz_bytes[LZC_QR] / tn,
           lz_bytes[LZC_FW] / tn);
    printf("SUMMARY e16_max %.3e e32_max %.3e g_max %.3e S_max %.3e bad %d\n", e16max, e32max, gmax, smax, bad);
    printf(bad ? "FAIL\n" : "PASS\n");
    return bad ? 1 : 0;
}
