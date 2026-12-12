// token_core.h — LazyLR token engine: knobs (from lazylr_cfg.h); the token buffer is a per-head ring of 2M tokens.
#pragma once
#include "lazylr_if.h"

constexpr int DK = LZ_DK, DV = LZ_DV, R = LZ_R, MM = LZ_M, NG = LZ_NG, NHMAX = LZ_NHMAX;
constexpr int MB = LZ_MB;                 // ring depth (tokens) per head
constexpr int ERASE = LZ_ERASE;
constexpr int LN = 32;                    // BF16 / INT16 elements per 64-byte logical word (4 bundles x 128 bit)
constexpr int KC = DK / LN;               // 64-B chunks per DK vector (4)
constexpr int VC = DV / LN;               // chunks per DV vector (Qwen 4, Mamba 2)
constexpr int BW = R * DK / LN;           // B words per head (Qwen 128, Mamba 64)
constexpr int QW = DV * R / LN;           // Q words per head (Qwen 128, Mamba 32)
constexpr int FW = BW + QW;               // factor words per head (Qwen 256, Mamba 96)
constexpr int TW = 1 + 2 * KC + VC;       // token-record words per head (Qwen 13, Mamba 11)
constexpr int OW = DV / 16;               // output words per head (FP32; Qwen 8, Mamba 4)
constexpr int RPW = LN / R;               // Q rows per word (Qwen 1, Mamba 2)
constexpr int TFRAC = 19;                 // fractional bits of the w-update coefficient t (ERASE=1)
constexpr int ZL = 8;                     // lanes per cycle of the z normalisation (corr output)
static_assert(NHMAX % NG == 0, "NHMAX must be a multiple of NG");
static_assert(LN % R == 0 && DV % LN == 0, "unsupported R / DV");

#ifndef TE_FDEPTH
#define TE_FDEPTH 1024       // depth (128-bit beats) of each per-bundle B / Q factor FIFO (absorbs the correction prologue)
#endif
#ifndef TE_FIMPL
#define TE_FIMPL uram        // storage of those 8 FIFOs
#endif
#ifndef TE_KVIMPL
#define TE_KVIMPL bram       // storage of the K / V token rings (bram | uram)
#endif

typedef lz_beat_t beat_t;
typedef lz_word_t word_t;
