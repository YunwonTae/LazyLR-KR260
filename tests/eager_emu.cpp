// eager_emu.cpp — off-board self-test of the eager board host script (board/common/eager_run.py --emulate).
//   usage: emu_eager_<fmt> <dir> <n_heads> <n_tok>
// <dir> holds the raw per-port DDR buffers exactly as the host script fills its pynq buffers (16-byte beats,
// little-endian): x<p>.bin, s<p>.bin, [c<p>.bin], o<p>.bin, p = 0..3. This program loads them, runs ONE call of the
// kernel's C++ source (hw/eager/src/eager_v3.cpp, the code that was synthesised; compiled natively with the
// build's -D defines) and writes s<p>.bin, [c<p>.bin], o<p>.bin back (in-place state update, as on the board).
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "../hw/eager/src/eager_v3.h"

static std::vector<word_t> load(const std::string &f) {
    FILE *fp = fopen(f.c_str(), "rb");
    if (!fp) { printf("cannot open %s\n", f.c_str()); exit(2); }
    fseek(fp, 0, SEEK_END); long n = ftell(fp); fseek(fp, 0, SEEK_SET);
    std::vector<unsigned char> b(n);
    if (fread(b.data(), 1, n, fp) != (size_t)n) exit(2);
    fclose(fp);
    std::vector<word_t> w(n / 16 + 1, 0);
    for (long i = 0; i < n / 16; i++)
        for (int j = 0; j < 16; j++) w[i].range(8 * j + 7, 8 * j) = b[16 * i + j];
    return w;
}
static void save(const std::string &f, const std::vector<word_t> &w, long nbytes) {
    std::vector<unsigned char> b(nbytes);
    for (long i = 0; i < nbytes / 16; i++)
        for (int j = 0; j < 16; j++) b[16 * i + j] = (unsigned char)w[i].range(8 * j + 7, 8 * j).to_uint();
    FILE *fp = fopen(f.c_str(), "wb");
    if (!fp) { printf("cannot write %s\n", f.c_str()); exit(2); }
    fwrite(b.data(), 1, nbytes, fp); fclose(fp);
}
static long fsize(const std::string &f) {
    FILE *fp = fopen(f.c_str(), "rb"); if (!fp) return 0;
    fseek(fp, 0, SEEK_END); long n = ftell(fp); fclose(fp); return n;
}

int main(int argc, char **argv) {
    if (argc < 4) { printf("usage: emu <dir> <n_heads> <n_tok>\n"); return 2; }
    std::string d = argv[1]; int nh = atoi(argv[2]), nt = atoi(argv[3]);
    std::vector<word_t> x[NP], s[NP], c[NP], o[NP];
    for (int p = 0; p < NP; p++) {
        std::string P = std::to_string(p);
        x[p] = load(d + "/x" + P + ".bin"); s[p] = load(d + "/s" + P + ".bin"); o[p] = load(d + "/o" + P + ".bin");
        if (SFMT) c[p] = load(d + "/c" + P + ".bin");
    }
    printf("emu_eager: DV=%d ERASE=%d SFMT=%d n_heads=%d n_tok=%d\n", DV, ERASE, SFMT, nh, nt);
#if SFMT
    eager_v3(x[0].data(), x[1].data(), x[2].data(), x[3].data(), s[0].data(), s[1].data(), s[2].data(), s[3].data(),
             c[0].data(), c[1].data(), c[2].data(), c[3].data(), o[0].data(), o[1].data(), o[2].data(), o[3].data(), nh, nt);
#else
    eager_v3(x[0].data(), x[1].data(), x[2].data(), x[3].data(), s[0].data(), s[1].data(), s[2].data(), s[3].data(),
             o[0].data(), o[1].data(), o[2].data(), o[3].data(), nh, nt);
#endif
    for (int p = 0; p < NP; p++) {
        std::string P = std::to_string(p);
        save(d + "/s" + P + ".bin", s[p], fsize(d + "/s" + P + ".bin"));
        save(d + "/o" + P + ".bin", o[p], fsize(d + "/o" + P + ".bin"));
        if (SFMT) save(d + "/c" + P + ".bin", c[p], fsize(d + "/c" + P + ".bin"));
    }
    return 0;
}
