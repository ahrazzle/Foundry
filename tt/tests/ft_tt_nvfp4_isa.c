/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_nvfp4_isa.c
 * @brief Inputs and definition-level expectations of the NVFP4 card ISA probe (ft_tt_nvfp4_isa.h).
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 0.2).
 * @issues None
 * @todo None
 */
#include "ft_tt_nvfp4_isa.h"

#include <math.h>
#include <string.h>

#include "../convert/ft_nvfp4.h"

#define SCALE_BYTES 64u   /* BFP4_B / NVFP4_IN: one exponent byte a face row */
#define FACE_ROW 16u
#define NVFP4_ROWS 32u
#define NVFP4_COLS 128u   /* 4 tiles along K */

size_t ft_tt_nvfp4_isa_input_bytes(ft_tt_nvfp4_isa_set set)
{
    return set == FT_TT_NVFP4_ISA_FP8 ? FT_TT_NVFP4_ISA_FP8_TILES * FT_TT_NVFP4_ISA_FP8_TILE_BYTES
                                      : FT_TT_NVFP4_ISA_BFP4_TILES * FT_TT_NVFP4_ISA_BFP4_TILE_BYTES;
}

uint32_t ft_tt_nvfp4_isa_tiles(ft_tt_nvfp4_isa_set set)
{
    return set == FT_TT_NVFP4_ISA_FP8 ? FT_TT_NVFP4_ISA_FP8_TILES : FT_TT_NVFP4_ISA_BFP4_TILES;
}

static uint64_t rng = 0xA0761D6478BD642Full;

static uint8_t rnd8(void)
{
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    return (uint8_t)((rng * 0x2545F4914F6CDD1Dull) >> 56);
}

/** A matrix in the release's range (scales 0x4c..0x7e) packed as NVFP4_IN tiles. */
static int nvfp4_tiles(unsigned char *out)
{
    uint8_t codes[NVFP4_ROWS * NVFP4_COLS / 2], scales[NVFP4_ROWS * NVFP4_COLS / 16];

    rng = 0xA0761D6478BD642Full;
    for (size_t i = 0; i < sizeof codes; i++)
        codes[i] = rnd8();
    for (size_t i = 0; i < sizeof scales; i++)
        scales[i] = (uint8_t)(0x4cu + rnd8() % 51u);
    return ft_nvfp4_pack_in_tiles(codes, scales, NVFP4_ROWS, NVFP4_COLS, NULL, out) == FT_NVFP4_OK ? 0 : -1;
}

int ft_tt_nvfp4_isa_input(ft_tt_nvfp4_isa_set set, void *out)
{
    unsigned char *b = out;

    if (set == FT_TT_NVFP4_ISA_LUT)
        set = FT_TT_NVFP4_ISA_CODES;
    if (set == FT_TT_NVFP4_ISA_NVFP4)
        return nvfp4_tiles(b);
    if (set == FT_TT_NVFP4_ISA_FP8) {
        for (uint32_t k = 0; k < FT_TT_NVFP4_ISA_FP8_TILE_BYTES; k++)
            b[k] = (unsigned char)(k % 256u);
        return 0;
    }
    for (uint32_t t = 0; t < FT_TT_NVFP4_ISA_BFP4_TILES; t++) {
        unsigned char *tile = b + t * FT_TT_NVFP4_ISA_BFP4_TILE_BYTES;

        for (uint32_t r = 0; r < SCALE_BYTES; r++)
            tile[r] = (unsigned char)(set == FT_TT_NVFP4_ISA_CODES ? 127u : 64u * t + r);
        for (uint32_t k = 0; k < FT_TT_NVFP4_ISA_TILE_VALUES; k += 2) {
            unsigned lo = set == FT_TT_NVFP4_ISA_CODES ? (k + t) % 16u : 4u;
            unsigned hi = set == FT_TT_NVFP4_ISA_CODES ? (k + 1u + t) % 16u : 4u;

            tile[SCALE_BYTES + k / 2] = (unsigned char)(lo | (hi << 4));
        }
    }
    return 0;
}

static uint32_t bits_of(double value, int negative)
{
    float f = (float)value;
    uint32_t b;

    memcpy(&b, &f, sizeof(b));
    return value == 0.0 ? (negative ? 0x80000000u : 0u) : b;
}

/** e4m3fn value (NaN for 0x7f / 0xff), from the definition. */
static double e4m3(uint32_t byte, int flush_subnormals)
{
    uint32_t e = (byte >> 3) & 15u, m = byte & 7u;
    double v;

    if ((byte & 0x7fu) == 0x7fu)
        return NAN;
    v = e ? ldexp(1.0 + m / 8.0, (int)e - 7) : (flush_subnormals ? 0.0 : ldexp((double)m, -9));
    return (byte & 0x80u) ? -v : v;
}

uint32_t ft_tt_nvfp4_isa_expect(ft_tt_nvfp4_isa_set set, const void *input, uint32_t index, ft_tt_nvfp4_isa_red red,
                                int *gated)
{
    const unsigned char *b = input;

    *gated = 1;
    if (set == FT_TT_NVFP4_ISA_FP8) {
        uint32_t byte = b[index];
        double v = e4m3(byte, red == FT_TT_NVFP4_ISA_RED_SUBNORMAL_FLUSH);

        *gated = (byte & 0x7fu) != 0x7fu;
        return *gated ? bits_of(v, (byte & 0x80u) != 0) : 0x7fc00000u;
    }
    {
        const unsigned char *tile = b + (index / FT_TT_NVFP4_ISA_TILE_VALUES) * FT_TT_NVFP4_ISA_BFP4_TILE_BYTES;
        const uint32_t k = index % FT_TT_NVFP4_ISA_TILE_VALUES;
        const unsigned char byte = tile[SCALE_BYTES + k / 2];
        const int swap = red == FT_TT_NVFP4_ISA_RED_NIBBLE_ORDER;
        const uint32_t code = ((k & 1u) != (uint32_t)swap) ? (uint32_t)byte >> 4 : byte & 15u;
        const uint32_t exponent = tile[k / FACE_ROW] + (red == FT_TT_NVFP4_ISA_RED_EXPONENT_PLUS_1 ? 1u : 0u);

        if (set == FT_TT_NVFP4_ISA_LUT) {
            static const double e2m1[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
            /* the red: 7x - 8 in place of 8x - 8 on [1.5, 2) (codes 6, 7 and 14, 15) */
            double m = red == FT_TT_NVFP4_ISA_RED_LUT_SLOPE && (code & 6u) == 6u ? 7.0 * (code & 7u) / 4.0 - 8.0
                                                                                  : e2m1[code & 7u];

            *gated = code != 8u;
            return bits_of((code & 8u) ? -m : m, (code & 8u) != 0);
        }
        double v = ldexp((code & 7u) / 4.0, (int)exponent - 127);

        *gated = tile[k / FACE_ROW] != 0u && tile[k / FACE_ROW] != 255u;
        if (code == 8u) /* sign set, magnitude 0: -Infinity in every BFP format (FloatBitPatterns.md) */
            return 0xff800000u;
        return bits_of((code & 8u) ? -v : v, (code & 8u) != 0);
    }
}

uint32_t ft_tt_nvfp4_isa_mismatches(ft_tt_nvfp4_isa_set set, const void *input, const uint32_t *card,
                                    ft_tt_nvfp4_isa_red red)
{
    const uint32_t n = ft_tt_nvfp4_isa_tiles(set) * FT_TT_NVFP4_ISA_TILE_VALUES;
    uint32_t bad = 0;

    for (uint32_t i = 0; i < n; i++) {
        int gated;
        uint32_t want = ft_tt_nvfp4_isa_expect(set, input, i, red, &gated);

        bad += gated && card[i] != want;
    }
    return bad;
}
