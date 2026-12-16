/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_nvfp4_decode.c
 * @brief Inputs and expectations of the NVFP4 decode route bench (ft_tt_nvfp4_decode.h).
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 0.3).
 * @issues None
 * @todo None
 */
#include "ft_tt_nvfp4_decode.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../convert/ft_nvfp4.h"

#define SCALE_BYTES 64u
#define NORMAL_SCALES 119u /* e4m3 0x08..0x7e */

static uint64_t rng;

static uint8_t rnd8(void)
{
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    return (uint8_t)((rng * 0x2545F4914F6CDD1Dull) >> 56);
}

int ft_tt_nvfp4_decode_input(ft_tt_nvfp4_decode_set set, uint32_t tiles, void *out)
{
    uint32_t side = 1;

    while (side * side < tiles)
        side *= 2u;
    if (tiles == 0u || side * side != tiles)
        return -1;
    return ft_tt_nvfp4_decode_matrix(set, side, side, out);
}

int ft_tt_nvfp4_decode_matrix(ft_tt_nvfp4_decode_set set, uint32_t nt, uint32_t kt, void *out)
{
    const uint64_t rows = (uint64_t)nt * 32u, cols = (uint64_t)kt * 32u;
    uint8_t *codes, *scales;
    int rc;

    if (!out || nt == 0u || kt == 0u)
        return -1;
    codes = malloc((size_t)(rows * cols / 2u));
    scales = malloc((size_t)(rows * cols / 16u));
    if (!codes || !scales) {
        free(codes);
        free(scales);
        return -1;
    }
    rng = 0xA0761D6478BD642Full;
    for (size_t i = 0; i < rows * cols / 2u; i++)
        codes[i] = rnd8();
    for (size_t g = 0; g < rows * cols / 16u; g++)
        scales[g] = set == FT_TT_NVFP4_DECODE_GATE ? (uint8_t)(0x08u + g % NORMAL_SCALES) : (uint8_t)(g % 8u);
    rc = ft_nvfp4_pack_in_tiles(codes, scales, rows, cols, NULL, out) == FT_NVFP4_OK ? 0 : -1;
    free(codes);
    free(scales);
    return rc;
}

/** e4m3 (bias 7) as a double; S < 0x80, no NaN here. */
static double e4m3(uint32_t s)
{
    uint32_t e = (s >> 3) & 15u, m = s & 7u;

    return e ? ldexp(1.0 + m / 8.0, (int)e - 7) : ldexp(m / 8.0, -6);
}

static double e2m1(uint32_t code, ft_tt_nvfp4_decode_red red)
{
    static const double mag[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    static const double mag_red[8] = {0, 0.5, 1, 1.5, 2, 3, 2.5, 4.25};
    double v = (red == FT_TT_NVFP4_DECODE_RED_LUT ? mag_red : mag)[code & 7u];

    return code & 8u ? -v : v;
}

static uint16_t bf16_of(double v)
{
    float f = (float)v;
    uint32_t b;

    memcpy(&b, &f, sizeof(b));
    return (uint16_t)(b >> 16);
}

void ft_tt_nvfp4_decode_expect(const void *tiles, uint32_t count, ft_tt_nvfp4_decode_red red, uint16_t *out)
{
    const uint8_t *in = tiles;

    for (uint32_t t = 0; t < count; t++) {
        const uint8_t *tile = in + (size_t)t * FT_TT_NVFP4_DECODE_IN_BYTES;

        for (uint32_t k = 0; k < FT_TT_NVFP4_DECODE_TILE_VALUES; k++) {
            uint32_t s = tile[k / 16u] + (red == FT_TT_NVFP4_DECODE_RED_S_PLUS_1 ? 1u : 0u);
            uint32_t code = (tile[SCALE_BYTES + k / 2u] >> (k % 2u ? 4 : 0)) & 15u;
            double v = e2m1(code, red) * e4m3(s & 0x7Fu);

            out[(size_t)t * FT_TT_NVFP4_DECODE_TILE_VALUES + k] = bf16_of(red == FT_TT_NVFP4_DECODE_RED_SCALE ? 2 * v : v);
        }
    }
}

void ft_tt_nvfp4_decode_bf16_packed(uint16_t *values, uint32_t count)
{
    for (size_t i = 0; i < (size_t)count * FT_TT_NVFP4_DECODE_TILE_VALUES; i++)
        values[i] = values[i] == 0x8000u ? 0u : values[i];
}

size_t ft_tt_nvfp4_decode_mismatches(const uint16_t *a, const uint16_t *b, uint32_t count)
{
    size_t bad = 0;

    for (size_t i = 0; i < (size_t)count * FT_TT_NVFP4_DECODE_TILE_VALUES; i++)
        bad += a[i] != b[i];
    return bad;
}

uint32_t ft_tt_nvfp4_decode_face_index(uint32_t r, uint32_t c)
{
    return (r / 16u) * 512u + (c / 16u) * 256u + (r % 16u) * 16u + c % 16u;
}

void ft_tt_nvfp4_decode_transpose_tiles(const uint16_t *in, uint32_t count, uint16_t *out)
{
    for (uint32_t t = 0; t < count; t++)
        for (uint32_t r = 0; r < 32u; r++)
            for (uint32_t c = 0; c < 32u; c++)
                out[(size_t)t * FT_TT_NVFP4_DECODE_TILE_VALUES + ft_tt_nvfp4_decode_face_index(r, c)] =
                    in[(size_t)t * FT_TT_NVFP4_DECODE_TILE_VALUES + ft_tt_nvfp4_decode_face_index(c, r)];
}
