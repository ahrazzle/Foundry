/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_nvfp4_decode_model.c
 * @brief No card: the NVFP4 decode bench's expectations (ft_tt_nvfp4_decode.c) against foundry's codec
 *   (ft_nvfp4_expand_tiles, the host reference of every on-card route), the GATE set's coverage (every
 *   normal S with every code), and its reds: each red expectation DIFFERS from the definition, where predicted.
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 0.3).
 * @issues None
 * @todo None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../convert/ft_nvfp4.h"
#include "ft_tt_nvfp4_decode.h"
#include "ft_tt_test_report.h"

#define TILES 64u

int main(void)
{
    unsigned char *in = malloc(TILES * FT_TT_NVFP4_DECODE_IN_BYTES);
    uint16_t *codec = malloc(TILES * FT_TT_NVFP4_DECODE_OUT_BYTES), *want = malloc(TILES * FT_TT_NVFP4_DECODE_OUT_BYTES);
    uint16_t *red = malloc(TILES * FT_TT_NVFP4_DECODE_OUT_BYTES);
    static uint8_t seen[128][16];
    size_t pairs = 0, big = 0, nonzero = 0, bad;

    if (!in || !codec || !want || !red)
        return 1;
    ft_tt_test_check("GATE set builds", ft_tt_nvfp4_decode_input(FT_TT_NVFP4_DECODE_GATE, TILES, in) == 0, "");
    ft_tt_test_check("ft_nvfp4_expand_tiles takes it", ft_nvfp4_expand_tiles(in, TILES, codec) == FT_NVFP4_OK, "");
    ft_tt_nvfp4_decode_expect(in, TILES, FT_TT_NVFP4_DECODE_RED_NONE, want);
    bad = ft_tt_nvfp4_decode_mismatches(want, codec, TILES);
    ft_tt_test_check_fmt("expectation == ft_nvfp4_expand_tiles, bit for bit", bad == 0u, "%zu differ", bad);
    for (uint32_t t = 0; t < TILES; t++)
        for (uint32_t k = 0; k < FT_TT_NVFP4_DECODE_TILE_VALUES; k++) {
            const unsigned char *tile = in + (size_t)t * FT_TT_NVFP4_DECODE_IN_BYTES;
            uint32_t s = tile[k / 16u], code = (tile[64u + k / 2u] >> (k % 2u ? 4 : 0)) & 15u;

            pairs += !seen[s & 127u][code];
            seen[s & 127u][code] = 1;
            big += (code & 7u) >= 6u;
            nonzero += (code & 7u) != 0u;
        }
    ft_tt_test_check_fmt("coverage: every normal S (0x08..0x7e) with every code", pairs == 119u * 16u,
                         "%zu (S, code) pairs of %u", pairs, 119u * 16u);
    ft_tt_nvfp4_decode_expect(in, TILES, FT_TT_NVFP4_DECODE_RED_LUT, red);
    bad = ft_tt_nvfp4_decode_mismatches(want, red, TILES);
    ft_tt_test_check_fmt("RED lut: differs on exactly the |code| 6 / 7 datums", bad == big, "%zu differ, %zu predicted",
                         bad, big);
    ft_tt_nvfp4_decode_expect(in, TILES, FT_TT_NVFP4_DECODE_RED_SCALE, red);
    bad = ft_tt_nvfp4_decode_mismatches(want, red, TILES);
    ft_tt_test_check_fmt("RED scale: differs on exactly the nonzero datums", bad == nonzero, "%zu differ, %zu predicted",
                         bad, nonzero);
    ft_tt_nvfp4_decode_expect(in, TILES, FT_TT_NVFP4_DECODE_RED_S_PLUS_1, red);
    bad = ft_tt_nvfp4_decode_mismatches(want, red, TILES);
    ft_tt_test_check_fmt("RED S + 1: differs", bad > 0u, "%zu differ", bad);
    ft_tt_nvfp4_decode_transpose_tiles(want, TILES, red);
    bad = ft_tt_nvfp4_decode_mismatches(want, red, TILES);
    ft_tt_test_check_fmt("transpose: changes the tiles (red)", bad > 0u, "%zu differ", bad);
    ft_tt_nvfp4_decode_transpose_tiles(red, TILES, codec);
    bad = ft_tt_nvfp4_decode_mismatches(want, codec, TILES);
    ft_tt_test_check_fmt("transpose twice == identity", bad == 0u, "%zu differ", bad);
    bad = 0;
    for (uint32_t r = 0; r < 32u; r++)
        for (uint32_t col = 0; col < 32u; col++)
            bad += red[ft_tt_nvfp4_decode_face_index(r, col)] != want[ft_tt_nvfp4_decode_face_index(col, r)];
    ft_tt_test_check_fmt("transpose: (r, c) holds (c, r)", bad == 0u, "%zu differ", bad);
    {
        unsigned char *matrix = malloc((size_t)16u * 72u * FT_TT_NVFP4_DECODE_IN_BYTES);
        uint16_t *a = malloc((size_t)16u * 72u * FT_TT_NVFP4_DECODE_OUT_BYTES);
        uint16_t *b = malloc((size_t)16u * 72u * FT_TT_NVFP4_DECODE_OUT_BYTES);

        ft_tt_test_check("Nt x Kt matrix (16 x 72) builds and expands",
                         matrix && a && b && ft_tt_nvfp4_decode_matrix(FT_TT_NVFP4_DECODE_GATE, 16u, 72u, matrix) == 0 &&
                             ft_nvfp4_expand_tiles(matrix, 16u * 72u, a) == FT_NVFP4_OK, "");
        if (matrix && a && b) {
            ft_tt_nvfp4_decode_expect(matrix, 16u * 72u, FT_TT_NVFP4_DECODE_RED_NONE, b);
            bad = ft_tt_nvfp4_decode_mismatches(a, b, 16u * 72u);
            ft_tt_test_check_fmt("Nt x Kt matrix: expectation == ft_nvfp4_expand_tiles", bad == 0u, "%zu differ", bad);
        }
        free(matrix);
        free(a);
        free(b);
    }
    ft_tt_test_check("SUBNORMAL set builds", ft_tt_nvfp4_decode_input(FT_TT_NVFP4_DECODE_SUBNORMAL, 4u, in) == 0, "");
    ft_tt_nvfp4_decode_expect(in, 4u, FT_TT_NVFP4_DECODE_RED_NONE, want);
    ft_tt_test_check("SUBNORMAL set: ft_nvfp4_expand_tiles takes it", ft_nvfp4_expand_tiles(in, 4u, codec) == FT_NVFP4_OK, "");
    bad = ft_tt_nvfp4_decode_mismatches(want, codec, 4u);
    ft_tt_test_check_fmt("SUBNORMAL expectation == ft_nvfp4_expand_tiles", bad == 0u, "%zu differ", bad);
    free(in);
    free(codec);
    free(want);
    free(red);
    return ft_tt_test_finish();
}
