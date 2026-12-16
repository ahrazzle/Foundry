/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tensix_sfpu_e2m1_lut.h
 * @brief One SFPLUTFP32 maps a BFP4_B-unpacked e2m1 code (+-code/4 under exponent 127) to the e2m1 value,
 *   in place over a Dst tile (fp32 Dst): the decode step of the NVFP4 route R1 (Inkling p150 spec §5.1).
 *
 * Input x = +-m/4, m = 0..7 (the code's magnitude bits). FP16 6-entry table 2 (mode 3), sign retained
 * (mode 4), on |x|: [0, 0.5) and [0.5, 1) slope 2, [1, 1.5) 4x - 2, [1.5, 2) 8x - 8, so
 * {0, .25, .5, .75, 1, 1.25, 1.5, 1.75} -> {0, .5, 1, 1.5, 2, 3, 4, 6}, every product and sum exact.
 * Coefficients are LUT16 halves (SFPLUTFP32.md: exponent 31 reads as +0, exponent 0 is NOT zero):
 * L0 = L1-slopes {2, 2}, L1 = {4, 8}, L4 = intercepts {0, 0}, L5 = {-2, -8}; L2 / L6 (|x| >= 2) = 0.
 * The code 0x8 datum (e2m1 -0) unpacks as -Infinity (BFP sign + 0; the LUT alone gives 0 x inf = NaN,
 * measured 12-15). So x = max(x, -2) first (one SFPSWAP against a -2 in LReg7): -inf becomes -2, which
 * lands in the |x| >= 2 piece (0 x 2 + 0) and keeps its sign: -0, the release value. Every other code is
 * >= -1.75 and passes unchanged. Raw instructions with explicit LRegs: nothing compiler-allocated is live.
 * `FT_E2M1_LUT_RED` (a red build) puts 7 in place of the 8 slope, so codes 6 / 14 come out wrong.
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 0.2).
 * @issues None
 * @todo None
 */
#ifndef FT_TENSIX_SFPU_E2M1_LUT_H
#define FT_TENSIX_SFPU_E2M1_LUT_H

#include <stdint.h>

#include "ft_tensix_math_eltwise_sfpu.h"

#ifdef FT_TRISC_MATH

#define FT_E2M1_LOADI_USHORT 2u /* low 16 bits, high cleared (SFPLOADI.md) */
#define FT_E2M1_LOADI_UPPER 8u  /* high 16 bits, low kept */
#define FT_E2M1_LUT_MODE 7u     /* FP16 6-entry table 2 | sign retain (SFPLUTFP32.md) */
#define FT_E2M1_LUT16_ZERO 0x7C00u
#define FT_E2M1_LOADI_FLOATB 0u /* bf16 immediate */
#define FT_E2M1_MINUS_TWO_BF16 0xC000u
#define FT_E2M1_SWAP_MIN_MAX 1u /* VD = min, VC = max (SFPSWAP.md) */
#ifdef FT_E2M1_LUT_RED
#define FT_E2M1_LUT16_SLOPE_HI 0x4700u /* 7.0: the red */
#else
#define FT_E2M1_LUT16_SLOPE_HI 0x4800u /* 8.0 */
#endif

#define FT_E2M1_LOAD32(lreg, hi, lo)                                                           \
    do {                                                                                       \
        FT_BH_TTINSN_SFPLOADI((lreg), FT_E2M1_LOADI_USHORT, (lo));                             \
        FT_BH_TTINSN_SFPLOADI((lreg), FT_E2M1_LOADI_UPPER, (hi));                              \
    } while (0)

/** One face: the coefficients, then 8 x (load LReg3 <- Dst, clamp, LUT -> LReg7, store, advance). */
static FT_BH_INLINE void ft_sfpu_calculate_e2m1_lut(void)
{
    int row;

    FT_E2M1_LOAD32(0, 0x4000u, 0x4000u);
    FT_E2M1_LOAD32(1, FT_E2M1_LUT16_SLOPE_HI, 0x4400u);
    FT_E2M1_LOAD32(2, FT_E2M1_LUT16_ZERO, FT_E2M1_LUT16_ZERO);
    FT_E2M1_LOAD32(4, FT_E2M1_LUT16_ZERO, FT_E2M1_LUT16_ZERO);
    FT_E2M1_LOAD32(5, 0xC800u, 0xC000u);
    FT_E2M1_LOAD32(6, FT_E2M1_LUT16_ZERO, FT_E2M1_LUT16_ZERO);
#pragma GCC unroll 0
    for (row = 0; row < 8; row++) {
        FT_BH_TTINSN_SFPLOAD(3, 0, 7, 0);
        FT_BH_TTINSN_SFPLOADI(7, FT_E2M1_LOADI_FLOATB, FT_E2M1_MINUS_TWO_BF16);
        FT_BH_TTINSN_SFPSWAP(0, 3, 7, FT_E2M1_SWAP_MIN_MAX); /* LReg3 = max(x, -2) */
        FT_BH_TTINSN(FT_BH_ENC_SFPNOP);
        FT_BH_TTINSN_SFPLUTFP32(7, FT_E2M1_LUT_MODE);
        FT_BH_TTINSN(FT_BH_ENC_SFPNOP); /* the MAD result is not readable the next cycle */
        FT_BH_TTINSN_SFPSTORE(7, 0, 7, 0);
        FT_BH_TTINSN_INCRWC(0, 2, 0, 0);
    }
}

static FT_BH_INLINE void ft_tensix_math_e2m1_lut_tile_init(void)
{
    ft_tensix_math_sfpu_generic_init();
}

/** Dst tile `dst_index`: every word, an e2m1 code read as +-code/4, becomes its e2m1 value. */
static FT_BH_INLINE void ft_tensix_math_e2m1_lut_tile(uint32_t dst_index)
{
    FT_TENSIX_MATH_SFPU_UNARY_TILE_RC(dst_index, ft_sfpu_calculate_e2m1_lut());
}

#endif /* FT_TRISC_MATH */

#endif /* FT_TENSIX_SFPU_E2M1_LUT_H */
