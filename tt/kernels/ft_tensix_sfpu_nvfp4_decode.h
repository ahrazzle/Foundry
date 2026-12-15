/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tensix_sfpu_nvfp4_decode.h
 * @brief The SFPU half of NVFP4 decode route R1 (Inkling p150 spec §5.1): Dst tile 0 holds the codes
 *   (+-code/4, a BFP4_B tile under exponent 127), Dst tile 1 the scale tile (2^(S-127) on every datum of
 *   a face row); afterwards Dst tile 0 holds e2m1(code) x e4m3(S), the release value with T out.
 *
 * Per 32 datums (one SFPU row): the e2m1 step of ft_tensix_sfpu_e2m1_lut.h (load, max(x, -2), LUT),
 * then the scale: load, SFPSHFT >> 3 (the fp32 bits S << 23 become S << 20: exponent field = the
 * e4m3 exponent E, mantissa = its 3 bits), SFPDIVP2 + 120 (2^(E-127) x 1.mmm -> 2^(E-7) x 1.mmm, the
 * e4m3 value), SFPMUL with -0 added (LReg 9 negated: keeps the -0 of code 0x8), store. Every product
 * has <= 6 significant bits, so it is exact in fp32 and in bf16. Measured 12-15: packed Float32 the tile
 * is the definition bit for bit, -0 included; packed bf16, the packer writes every -0 as +0 (value-
 * identical; the matmul over it is byte-identical to the one over -0 tiles, the bench's E2 gate).
 *
 * Valid for NORMAL e4m3 scales only (E >= 1, S = 0x08..0x7e). S = 0x00..0x07 decode wrong (measured
 * 12-15): a subnormal shifts to an fp32 denormal, and S = 0's zero becomes 2^-7 under SFPDIVP2. The
 * release has none (census, spec §14); the converter is the place to refuse them for this route.
 *
 * LRegs: 0, 1, 2, 4, 5, 6 the LUT coefficients (loaded once a tile), 3 input / scale, 7 output.
 * Cycles a row: 12 (SFPSWAP takes two; the MUL -> STORE stall is the NOP), 384 a tile.
 * Raw instructions with explicit LRegs: nothing compiler-allocated is live.
 * Red builds: FT_E2M1_LUT_RED (the LUT's 8 slope as 7), FT_NVFP4_DECODE_RED_SCALE (rebias 121: x 2).
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 0.3).
 * @issues None
 * @todo None
 */
#ifndef FT_TENSIX_SFPU_NVFP4_DECODE_H
#define FT_TENSIX_SFPU_NVFP4_DECODE_H

#include <stdint.h>

#include "ft_tensix_sfpu_e2m1_lut.h"

#ifdef FT_TRISC_MATH

#define FT_NVFP4_SCALE_TILE_OFFSET 64u /* Dst tile 1, in SFPLOAD address units */
#define FT_NVFP4_SHFT_IMMEDIATE 1u     /* SFPSHFT_MOD1_ARG_IMM: logical, by Imm12 */
#define FT_NVFP4_DIVP2_ADD 1u          /* SFPDIVP2_MOD1_ADD */
#define FT_NVFP4_MUL_NEGATE_VC 2u      /* SFPMAD_MOD1_NEGATE_VC: + (-0) */
#define FT_NVFP4_LREG_ZERO 9u
#ifdef FT_NVFP4_DECODE_RED_SCALE
#define FT_NVFP4_REBIAS 121u /* the red: every value doubled */
#else
#define FT_NVFP4_REBIAS 120u /* e4m3 bias 7 -> fp32 bias 127 */
#endif

/** One face: 8 x (codes -> e2m1, scale -> e4m3, multiply, store). */
static FT_BH_INLINE void ft_sfpu_calculate_nvfp4_decode(void)
{
    int row;

#pragma GCC unroll 0
    for (row = 0; row < 8; row++) {
        FT_BH_TTINSN_SFPLOAD(3, 0, 7, 0);
        FT_BH_TTINSN_SFPLOADI(7, FT_E2M1_LOADI_FLOATB, FT_E2M1_MINUS_TWO_BF16);
        FT_BH_TTINSN_SFPSWAP(0, 3, 7, FT_E2M1_SWAP_MIN_MAX); /* LReg3 = max(x, -2) */
        FT_BH_TTINSN(FT_BH_ENC_SFPNOP);
        FT_BH_TTINSN_SFPLUTFP32(7, FT_E2M1_LUT_MODE);
        FT_BH_TTINSN_SFPLOAD(3, 0, 7, FT_NVFP4_SCALE_TILE_OFFSET);
        FT_BH_TTINSN_SFPSHFT(-3, 0, 3, FT_NVFP4_SHFT_IMMEDIATE);
        FT_BH_TTINSN_SFPDIVP2(FT_NVFP4_REBIAS, 3, 3, FT_NVFP4_DIVP2_ADD);
        FT_BH_TTINSN_SFPMUL(7, 3, FT_NVFP4_LREG_ZERO, 7, FT_NVFP4_MUL_NEGATE_VC);
        FT_BH_TTINSN(FT_BH_ENC_SFPNOP); /* the MAD result is not readable the next cycle */
        FT_BH_TTINSN_SFPSTORE(7, 0, 7, 0);
        FT_BH_TTINSN_INCRWC(0, 2, 0, 0);
    }
}

static FT_BH_INLINE void ft_tensix_math_nvfp4_decode_tile_init(void)
{
    ft_tensix_math_sfpu_generic_init();
}

/** Dst tile 0 (codes) x Dst tile 1 (scales) -> Dst tile 0 (values). */
static FT_BH_INLINE void ft_tensix_math_nvfp4_decode_tile(void)
{
    ft_tensix_math_sfpu_start(0);
    FT_E2M1_LOAD32(0, 0x4000u, 0x4000u);
    FT_E2M1_LOAD32(1, FT_E2M1_LUT16_SLOPE_HI, 0x4400u);
    FT_E2M1_LOAD32(2, FT_E2M1_LUT16_ZERO, FT_E2M1_LUT16_ZERO);
    FT_E2M1_LOAD32(4, FT_E2M1_LUT16_ZERO, FT_E2M1_LUT16_ZERO);
    FT_E2M1_LOAD32(5, 0xC800u, 0xC000u);
    FT_E2M1_LOAD32(6, FT_E2M1_LUT16_ZERO, FT_E2M1_LUT16_ZERO);
    FT_TENSIX_MATH_SFPU_APPLY_VECTOR_MODE_RC(ft_sfpu_calculate_nvfp4_decode());
    ft_tensix_math_sfpu_done();
}

#endif /* FT_TRISC_MATH */

#endif /* FT_TENSIX_SFPU_NVFP4_DECODE_H */
