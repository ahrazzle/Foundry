/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_nvfp4_isa_model.c
 * @brief No card: the NVFP4 ISA probe's expectations (ft_tt_nvfp4_isa.c) against an independent
 *   decode — foundry's BFP4_B codec (ft_bfp.c, card-proven on BFP4_B tiles; its -0 for a sign + 0
 *   datum is mapped to the ISA's -Infinity) and the e4m3 codec (ft_nvfp4.c) — and its reds: a perfect card scored against each deliberately wrong
 *   expectation (nibble order, exponent + 1, subnormal flush) must DIFFER.
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 0.2).
 * @issues None
 * @todo None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../convert/ft_bfp.h"
#include "../convert/ft_nvfp4.h"
#include "ft_tt_nvfp4_isa.h"
#include "ft_tt_test_report.h"

/** Row-major index of face-order element k of a 32x32 tile. */
static uint32_t row_major(uint32_t k)
{
    uint32_t face = k / 256u, r = (face / 2u) * 16u + (k % 256u) / 16u, c = (face % 2u) * 16u + k % 16u;

    return r * 32u + c;
}

static uint32_t f_bits(float f)
{
    uint32_t b;

    memcpy(&b, &f, sizeof(b));
    return b;
}

/** The set decoded by the codecs, as a card would return it (face order). */
static void codec_decode(ft_tt_nvfp4_isa_set set, const unsigned char *in, uint32_t *out)
{
    const uint32_t tiles = ft_tt_nvfp4_isa_tiles(set);
    float rows[FT_TT_NVFP4_ISA_BFP4_TILES * FT_TT_NVFP4_ISA_TILE_VALUES];

    if (set == FT_TT_NVFP4_ISA_FP8) {
        for (uint32_t i = 0; i < FT_TT_NVFP4_ISA_TILE_VALUES; i++)
            out[i] = f_bits(ft_e4m3_to_float(in[i]));
        return;
    }
    ft_bfp_unpack_tiles(FT_BFP_BFP4_B, in, tiles, rows);
    for (uint32_t t = 0; t < tiles; t++)
        for (uint32_t k = 0; k < FT_TT_NVFP4_ISA_TILE_VALUES; k++)
            out[t * FT_TT_NVFP4_ISA_TILE_VALUES + k] = f_bits(rows[t * FT_TT_NVFP4_ISA_TILE_VALUES + row_major(k)]);
}

/** A perfect card: the definition itself. */
static void definition(ft_tt_nvfp4_isa_set set, const unsigned char *in, uint32_t *out)
{
    for (uint32_t i = 0; i < ft_tt_nvfp4_isa_tiles(set) * FT_TT_NVFP4_ISA_TILE_VALUES; i++) {
        int gated;

        out[i] = ft_tt_nvfp4_isa_expect(set, in, i, FT_TT_NVFP4_ISA_RED_NONE, &gated);
    }
}

int main(void)
{
    static const char *names[5] = {"codes (all 16 at every nibble position, E = 127)", "scales (2^(S-127), all 256 S)",
                                   "NVFP4_IN tiles unpacked as BFP4_B", "Fp8_e4m3 (all 256 bytes)",
                                   "e2m1 SFPLUTFP32 (the definition only)"};
    static const ft_tt_nvfp4_isa_red reds[5] = {FT_TT_NVFP4_ISA_RED_NIBBLE_ORDER, FT_TT_NVFP4_ISA_RED_EXPONENT_PLUS_1,
                                                FT_TT_NVFP4_ISA_RED_EXPONENT_PLUS_1, FT_TT_NVFP4_ISA_RED_SUBNORMAL_FLUSH,
                                                FT_TT_NVFP4_ISA_RED_LUT_SLOPE};
    unsigned char in[FT_TT_NVFP4_ISA_BFP4_TILES * FT_TT_NVFP4_ISA_BFP4_TILE_BYTES];
    uint32_t card[FT_TT_NVFP4_ISA_BFP4_TILES * FT_TT_NVFP4_ISA_TILE_VALUES];

    for (int s = 0; s < 5; s++) {
        const ft_tt_nvfp4_isa_set set = (ft_tt_nvfp4_isa_set)s;
        uint32_t codec_bad, red_bad, perfect_bad;

        ft_tt_test_check_fmt("input built", ft_tt_nvfp4_isa_input(set, in) == 0, "%s", names[s]);
        codec_decode(set == FT_TT_NVFP4_ISA_LUT ? FT_TT_NVFP4_ISA_CODES : set, in, card);
        if (set != FT_TT_NVFP4_ISA_FP8)
            for (uint32_t i = 0; i < ft_tt_nvfp4_isa_tiles(set) * FT_TT_NVFP4_ISA_TILE_VALUES; i++)
                if (card[i] == 0x80000000u) /* the host codec's -0 for sign + 0: the ISA's -Infinity */
                    card[i] = 0xff800000u;
        codec_bad = ft_tt_nvfp4_isa_mismatches(set == FT_TT_NVFP4_ISA_LUT ? FT_TT_NVFP4_ISA_CODES : set, in, card,
                                               FT_TT_NVFP4_ISA_RED_NONE);
        ft_tt_test_check_fmt("expectation == the codec's decode", codec_bad == 0u, "%s: %u differ", names[s], codec_bad);
        definition(set, in, card);
        perfect_bad = ft_tt_nvfp4_isa_mismatches(set, in, card, FT_TT_NVFP4_ISA_RED_NONE);
        red_bad = ft_tt_nvfp4_isa_mismatches(set, in, card, reds[s]);
        ft_tt_test_check_fmt("RED: a perfect card scored against a wrong expectation DIFFERS",
                             perfect_bad == 0u && red_bad > 0u, "%s: %u differ", names[s], red_bad);
    }
    return ft_tt_test_finish();
}
