// lazylr_cfg.h — build knobs of the LazyLR kernel. The board build is -DLZ_CFG=5 -DLZ_P=256 -DC4_CL=2 -DLZ_TAUSPAN=8
// (Mamba-2 head: DV=64 DK=128 ERASE=0 R=16 M=16). Configurations (defaults, each knob can be overridden):
//   -DLZ_CFG=1  Qwen3.5 GDN  DV=128 DK=128 ERASE=1 R=32 M=16 P=512  U=1
//   -DLZ_CFG=2  Qwen3.5 GDN  DV=128 DK=128 ERASE=1 R=32 M=16 P=1024 U=2
//   -DLZ_CFG=3  Mamba-2      DV=64  DK=128 ERASE=0 R=16 M=8  P=512  U=1
//   -DLZ_CFG=4  Mamba-2      DV=64  DK=128 ERASE=0 R=16 M=16 P=1024 U=2
//   -DLZ_CFG=5  Mamba-2      DV=64  DK=128 ERASE=0 R=16 M=16 P=512  U=1   (board build, with LZ_P=256)
//   -DLZ_CFG=6  Qwen3.5 GDN  DV=128 DK=128 ERASE=1 R=32 M=16 P=512  U=1   (does not fit the KR260)
// Every knob can also be set individually (-DLZ_R=..., overrides the config default):
//   LZ_DV, LZ_DK       state rows (v) / columns (k); DK must be 128 (token engine: 4 x 32 lanes)
//   LZ_ERASE           1: GDN (S k erase term), 0: Mamba-2
//   LZ_R, LZ_M         rank, tokens per commit window (power of two)
//   LZ_P, LZ_U         commit-engine INT16 MAC lanes of the big GEMMs (512 | 1024), Cholesky units = heads per group
//   LZ_QRW, LZ_QRQ     CholeskyQR passes for W and for Q: the commit engine implements 1 + 1 only (one C1 and one C2
//                      stage); other values are rejected at compile time
//   LZ_NHMAX           heads per call (token-buffer capacity, 16), LZ_NG heads interleaved in the token correction
//   LZ_SMALL           dsp | fabric: multipliers of the commit engine's small GEMMs (SMALL_IMPL)
#pragma once
#ifndef LZ_CFG
#define LZ_CFG 1
#endif
#if LZ_CFG == 1 || LZ_CFG == 2 || LZ_CFG == 6
#define LZ_D_DV 128
#define LZ_D_ERASE 1
#define LZ_D_R 32
#define LZ_D_M 16
#define LZ_D_NG 8
#else
#define LZ_D_DV 64
#define LZ_D_ERASE 0
#define LZ_D_R 16
#define LZ_D_NG 2
#if LZ_CFG == 3
#define LZ_D_M 8
#else
#define LZ_D_M 16
#endif
#endif
#if LZ_CFG == 1 || LZ_CFG == 3 || LZ_CFG >= 5
#define LZ_D_P 512
#define LZ_D_U 1
#else
#define LZ_D_P 1024
#define LZ_D_U 2
#endif
#ifndef LZ_DV
#define LZ_DV LZ_D_DV
#endif
#ifndef LZ_DK
#define LZ_DK 128
#endif
#ifndef LZ_ERASE
#define LZ_ERASE LZ_D_ERASE
#endif
#ifndef LZ_R
#define LZ_R LZ_D_R
#endif
#ifndef LZ_M
#define LZ_M LZ_D_M
#endif
#ifndef LZ_TAUSPAN
#define LZ_TAUSPAN LZ_M      // tau_h = h * LZ_TAUSPAN / NHMAX (default: closes spread over the whole period)
#endif
#ifndef LZ_P
#define LZ_P LZ_D_P
#endif
#ifndef LZ_U
#define LZ_U LZ_D_U
#endif
#ifndef LZ_NG
#define LZ_NG LZ_D_NG
#endif
#ifndef LZ_QRW
#define LZ_QRW 1
#endif
#ifndef LZ_QRQ
#define LZ_QRQ 1
#endif
#ifndef LZ_NHMAX
#define LZ_NHMAX 16
#endif
#ifndef LZ_SMALL
#define LZ_SMALL dsp
#endif
#define LZ_MB (2 * LZ_M)          // token ring depth per head (window being committed + window being filled)
#define LZ_NHS (LZ_NHMAX + 1)     // head slots in DDR (S_c, factors): + 1 scratch head for U-padding commits

#if LZ_DK != 128
#error "LZ_DK must be 128 (token engine works on 4 x 32-lane chunks)"
#endif
#if LZ_QRW != 1 || LZ_QRQ != 1
#error "only CholeskyQR 1+1 is implemented in the commit engine (one Gram/Cholesky stage per basis)"
#endif
#if (LZ_M & (LZ_M - 1)) != 0 || (LZ_NHMAX & (LZ_NHMAX - 1)) != 0
#error "LZ_M and LZ_NHMAX must be powers of two"
#endif
