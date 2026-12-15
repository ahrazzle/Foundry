/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_nvfp4.c
 * @brief Off-device gates for the NVFP4_IN codec (ft_nvfp4.c) and the MXFP8 codec (ft_mxfp8.c):
 *   every code x scale against a definition written here from the format spec, packed tiles
 *   against a definition-level decode of the source slab (row map included), the split pair
 *   decoded through ft_bfp.c equal to the expansion bit for bit (-0 included), and refusals.
 *
 * REDS, in the same binary: the comparison must FAIL on tiles with nibble order swapped, on a
 * scale byte off by one, on T applied twice, and on the split's low tile dropped.
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 0.1).
 * @issues None
 * @todo None
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ft_bfp.h"
#include "ft_mxfp8.h"
#include "ft_nvfp4.h"
#include "ft_tt_tilize.h"

#define ROWS 64u
#define COLS 96u
#define TILES ((ROWS / 32u) * (COLS / 32u))

static int checks_run;
static int checks_failed;

static void check(int condition, const char *what)
{
    checks_run++;
    if (!condition)
        checks_failed++;
    printf("  %s  %s\n", condition ? "ok  " : "FAIL", what);
}

static uint64_t random_state = 0x9E3779B97F4A7C15ull;

static uint32_t random_u32(void)
{
    random_state ^= random_state >> 12;
    random_state ^= random_state << 25;
    random_state ^= random_state >> 27;
    return (uint32_t)((random_state * 0x2545F4914F6CDD1Dull) >> 32);
}

static uint32_t bits_of(float value)
{
    uint32_t bits;

    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

/* ---- the definitions, written from the format spec, independent of the codec ---- */

/** e2m1: sign, 2-bit exponent (bias 1), 1-bit mantissa; exponent 0 is subnormal (0 or 0.5). */
static double def_e2m1(uint32_t code)
{
    uint32_t e = (code >> 1) & 3u, m = code & 1u;
    double v = e == 0 ? 0.5 * m : (1.0 + 0.5 * m) * pow(2.0, (double)e - 1.0);

    return (code & 8u) ? -v : v;
}

/** e4m3fn: sign, 4-bit exponent (bias 7), 3-bit mantissa; exponent 0 is subnormal. */
static double def_e4m3(uint32_t byte)
{
    uint32_t e = (byte >> 3) & 15u, m = byte & 7u;
    double v = e == 0 ? (m / 8.0) * pow(2.0, -6.0) : (1.0 + m / 8.0) * pow(2.0, (double)e - 7.0);

    return (byte & 0x80u) ? -v : v;
}

/** The release's own value of W[row][col] (T out), from the source slab, as fp32 bits. */
static uint32_t def_nvfp4_source_bits(const uint8_t *codes, const uint8_t *scales, uint32_t cols, uint32_t row,
                                      uint32_t col)
{
    uint8_t byte = codes[row * (cols / 2u) + col / 2u];
    uint32_t code = (col & 1u) ? (uint32_t)byte >> 4 : byte & 15u;
    double value = def_e2m1(code) * def_e4m3(scales[row * (cols / 16u) + col / 16u]);
    float f = (float)value;

    if (value == 0.0 && (code & 8u))
        f = -0.0f;
    return bits_of(f);
}

/* ---- fixtures ---- */

static uint8_t random_valid_scale(void)
{
    uint32_t pick = random_u32() % 16u;

    if (pick == 0)
        return 0;                                   /* zero scale */
    if (pick < 3u)
        return (uint8_t)(1u + random_u32() % 7u);  /* e4m3 subnormal */
    return (uint8_t)(8u + random_u32() % 0x76u);   /* normal, 0x08..0x7d */
}

static void fill_nvfp4_slab(uint8_t *codes, uint8_t *scales)
{
    for (uint32_t i = 0; i < ROWS * COLS / 2u; i++)
        codes[i] = (uint8_t)random_u32();
    for (uint32_t i = 0; i < ROWS * COLS / 16u; i++)
        scales[i] = random_valid_scale();
    scales[0] = 0x7e; /* the largest scale, with the largest code below */
    codes[0] = 0x77;
}

/** Gate/up de-interleave: tile rows [0, n/2) take even source rows, [n/2, n) odd ones. */
static void deinterleave_map(uint32_t *map, uint32_t rows)
{
    for (uint32_t r = 0; r < rows; r++)
        map[r] = r < rows / 2u ? 2u * r : 2u * (r - rows / 2u) + 1u;
}

/** Count elements of expanded tiles (row-major grid of the IN matrix) unlike the definition. */
static uint64_t mismatches_vs_definition(const uint16_t *bf16, const uint8_t *codes, const uint8_t *scales,
                                         const uint32_t *map, double t_factor)
{
    uint64_t bad = 0;

    for (uint32_t nt = 0; nt < ROWS / 32u; nt++)
        for (uint32_t kt = 0; kt < COLS / 32u; kt++)
            for (uint32_t r = 0; r < 32u; r++)
                for (uint32_t c = 0; c < 32u; c++) {
                    uint32_t tile = nt * (COLS / 32u) + kt;
                    uint32_t want = def_nvfp4_source_bits(codes, scales, COLS, map[nt * 32u + r], kt * 32u + c);
                    uint32_t got = (uint32_t)bf16[tile * 1024u + ft_tt_tile_face_index(r, c)] << 16;
                    float wf, gf;

                    memcpy(&wf, &want, 4);
                    memcpy(&gf, &got, 4);
                    if (t_factor != 1.0) {
                        float tf = (float)t_factor;
                        float a = wf * tf, b = gf * tf * tf; /* `b` is the "T applied twice" read */

                        bad += bits_of(a) != bits_of(b);
                    } else {
                        bad += want != got;
                    }
                }
    return bad;
}

static void test_every_code_and_scale(void)
{
    uint64_t bad = 0;
    int refused_ok = 1;
    unsigned char tile[FT_NVFP4_TILE_BYTES];

    printf("every code x every scale\n");
    for (uint32_t s = 0; s < 256u; s++) {
        if (!ft_nvfp4_scale_valid((uint8_t)s)) {
            refused_ok &= (s & 0x80u) || s == 0x7fu;
            continue;
        }
        for (uint32_t code = 0; code < 16u; code++) {
            memset(tile, 0, sizeof(tile));
            tile[0] = (unsigned char)s;
            tile[FT_NVFP4_TILE_SCALE_BYTES] = (unsigned char)code;
            float got = ft_nvfp4_tile_value(tile, 0, 0);
            double want = def_e2m1(code) * def_e4m3(s);
            float wf = (want == 0.0 && (code & 8u)) ? -0.0f : (float)want;

            bad += bits_of(got) != bits_of(wf);
            bad += (double)wf != want; /* exact in fp32 */
            bad += (bits_of(wf) & 0xffffu) != 0; /* exact in bf16 */
        }
    }
    check(bad == 0, "16 codes x 128 valid scales: value == definition, exact in fp32 and bf16");
    check(refused_ok, "invalid scales are exactly the negative ones and 0x7f");
    bad = 0;
    for (uint32_t s = 0; s < 256u; s++)
        bad += !isnan(ft_e4m3_to_float((uint8_t)s)) && bits_of(ft_e4m3_to_float((uint8_t)s)) !=
                                                           bits_of((float)def_e4m3(s));
    check(bad == 0, "e4m3 decode == definition for all 256 bytes");
}

static void test_known_answers(void)
{
    unsigned char tile[FT_NVFP4_TILE_BYTES] = {0};
    uint16_t bf16[1024];

    printf("hand-worked values\n");
    tile[0] = 0x7e;                             /* 448 */
    tile[FT_NVFP4_TILE_SCALE_BYTES] = 0xb7;     /* col 0: 6 (0x7), col 1: -1.5 (0xb) */
    tile[1] = 0x01;                             /* 2^-9 */
    tile[FT_NVFP4_TILE_SCALE_BYTES + 8] = 0x01; /* row 1 col 0: 0.5 */
    check(ft_nvfp4_expand_tiles(tile, 1, bf16) == FT_NVFP4_OK, "expand one tile");
    check(bf16[0] == 0x4528, "6 x 448 = 2688 -> bf16 0x4528");
    check(bf16[1] == 0xc428, "-1.5 x 448 = -672 -> bf16 0xc428");
    check(bf16[16] == 0x3a80, "0.5 x 2^-9 = 2^-10 -> bf16 0x3a80 (subnormal scale)");
}

static void test_pack_and_expand(void)
{
    static uint8_t codes[ROWS * COLS / 2u], scales[ROWS * COLS / 16u];
    static unsigned char tiles[TILES * FT_NVFP4_TILE_BYTES], mutated[TILES * FT_NVFP4_TILE_BYTES];
    static uint16_t bf16[TILES * 1024u];
    uint32_t map[ROWS], identity[ROWS];

    printf("pack + expand vs the source slab\n");
    fill_nvfp4_slab(codes, scales);
    deinterleave_map(map, ROWS);
    for (uint32_t r = 0; r < ROWS; r++)
        identity[r] = r;

    check(ft_nvfp4_pack_in_tiles(codes, scales, ROWS, COLS, NULL, tiles) == FT_NVFP4_OK, "pack, identity");
    check(ft_nvfp4_expand_tiles(tiles, TILES, bf16) == FT_NVFP4_OK, "expand");
    check(mismatches_vs_definition(bf16, codes, scales, identity, 1.0) == 0, "0 mismatches, identity rows");

    check(ft_nvfp4_pack_in_tiles(codes, scales, ROWS, COLS, map, tiles) == FT_NVFP4_OK, "pack, de-interleaved");
    ft_nvfp4_expand_tiles(tiles, TILES, bf16);
    check(mismatches_vs_definition(bf16, codes, scales, map, 1.0) == 0, "0 mismatches, de-interleaved rows");
    check(mismatches_vs_definition(bf16, codes, scales, identity, 1.0) > 0, "RED: wrong row map DIFFERS");

    memcpy(mutated, tiles, sizeof(tiles));
    for (size_t i = 0; i < TILES; i++)
        for (size_t b = FT_NVFP4_TILE_SCALE_BYTES; b < FT_NVFP4_TILE_BYTES; b++) {
            unsigned char *p = &mutated[i * FT_NVFP4_TILE_BYTES + b];
            *p = (unsigned char)((*p << 4) | (*p >> 4));
        }
    ft_nvfp4_expand_tiles(mutated, TILES, bf16);
    check(mismatches_vs_definition(bf16, codes, scales, map, 1.0) > 0, "RED: nibble order swapped DIFFERS");

    memcpy(mutated, tiles, sizeof(tiles));
    mutated[5 * FT_NVFP4_TILE_BYTES + 9] = (unsigned char)(mutated[5 * FT_NVFP4_TILE_BYTES + 9] + 1u);
    ft_nvfp4_expand_tiles(mutated, TILES, bf16);
    check(mismatches_vs_definition(bf16, codes, scales, map, 1.0) > 0, "RED: one scale byte + 1 DIFFERS");

    ft_nvfp4_expand_tiles(tiles, TILES, bf16);
    check(mismatches_vs_definition(bf16, codes, scales, map, 0.8125) > 0, "RED: T applied twice DIFFERS");
}

static void test_split(void)
{
    static uint8_t codes[ROWS * COLS / 2u], scales[ROWS * COLS / 16u];
    static unsigned char tiles[TILES * FT_NVFP4_TILE_BYTES];
    static unsigned char high[TILES * FT_NVFP4_SPLIT_HIGH_TILE_BYTES], low[TILES * FT_NVFP4_SPLIT_LOW_TILE_BYTES];
    static uint16_t bf16[TILES * 1024u];
    static float high_f[TILES * 1024u], low_f[TILES * 1024u];
    uint64_t bad = 0, bad_high_only = 0;

    printf("split == expand\n");
    fill_nvfp4_slab(codes, scales);
    ft_nvfp4_pack_in_tiles(codes, scales, ROWS, COLS, NULL, tiles);
    ft_nvfp4_expand_tiles(tiles, TILES, bf16);
    check(ft_nvfp4_split_tiles(tiles, TILES, high, low) == FT_NVFP4_OK, "split");
    check(ft_bfp_unpack_tiles(FT_BFP_BFP8_B, high, TILES, high_f) == FT_BFP_OK, "high decodes as BFP8_B");
    check(ft_bfp_unpack_tiles(FT_BFP_BFP2_B, low, TILES, low_f) == FT_BFP_OK, "low decodes as BFP2_B");
    for (uint32_t t = 0; t < TILES; t++)
        for (uint32_t r = 0; r < 32u; r++)
            for (uint32_t c = 0; c < 32u; c++) {
                uint32_t rm = t * 1024u + r * 32u + c;
                uint32_t want = (uint32_t)bf16[t * 1024u + ft_tt_tile_face_index(r, c)] << 16;

                bad += bits_of(high_f[rm] + low_f[rm]) != want;
                bad_high_only += bits_of(high_f[rm]) != want;
            }
    check(bad == 0, "decode(high) + decode(low) == expand, bit for bit (-0 included)");
    check(bad_high_only > 0, "RED: the low tile dropped DIFFERS");
}

static void test_refusals(void)
{
    static uint8_t codes[ROWS * COLS / 2u], scales[ROWS * COLS / 16u];
    static unsigned char tiles[TILES * FT_NVFP4_TILE_BYTES];
    uint32_t map[ROWS];

    printf("refusals\n");
    fill_nvfp4_slab(codes, scales);
    scales[7] = 0x7f;
    check(ft_nvfp4_pack_in_tiles(codes, scales, ROWS, COLS, NULL, tiles) == FT_NVFP4_ESCALE, "NaN scale refused");
    scales[7] = 0x85;
    check(ft_nvfp4_pack_in_tiles(codes, scales, ROWS, COLS, NULL, tiles) == FT_NVFP4_ESCALE,
          "negative scale refused");
    scales[7] = 0x30;
    check(ft_nvfp4_pack_in_tiles(codes, scales, ROWS, COLS - 16u, NULL, tiles) == FT_NVFP4_EINVAL,
          "cols not a multiple of 32 refused");
    deinterleave_map(map, ROWS);
    map[3] = ROWS;
    check(ft_nvfp4_pack_in_tiles(codes, scales, ROWS, COLS, map, tiles) == FT_NVFP4_EINVAL,
          "row map out of range refused");
}

static void test_mxfp8(void)
{
    static uint8_t values[ROWS * COLS], scales[ROWS * COLS / 32u];
    static unsigned char data[TILES * FT_MXFP8_TILE_DATA_BYTES], sc[TILES * FT_MXFP8_TILE_SCALE_BYTES];
    static uint16_t bf16[TILES * 1024u];
    uint32_t map[ROWS];
    uint64_t bad = 0, bad_red = 0;

    printf("MXFP8\n");
    for (uint32_t i = 0; i < ROWS * COLS; i++) {
        values[i] = (uint8_t)random_u32();
        if ((values[i] & 0x7fu) == 0x7fu)
            values[i] = 0x3e;
    }
    for (uint32_t i = 0; i < ROWS * COLS / 32u; i++)
        scales[i] = (uint8_t)(110u + random_u32() % 30u);
    deinterleave_map(map, ROWS);
    check(ft_mxfp8_pack_in_tiles(values, scales, ROWS, COLS, map, data, sc) == FT_MXFP8_OK, "pack");
    check(ft_mxfp8_expand_tiles(data, sc, TILES, bf16) == FT_MXFP8_OK, "expand");
    for (uint32_t nt = 0; nt < ROWS / 32u; nt++)
        for (uint32_t kt = 0; kt < COLS / 32u; kt++)
            for (uint32_t r = 0; r < 32u; r++)
                for (uint32_t c = 0; c < 32u; c++) {
                    uint32_t src = map[nt * 32u + r], col = kt * 32u + c;
                    double want = def_e4m3(values[src * COLS + col]) *
                                  pow(2.0, (double)scales[src * (COLS / 32u) + col / 32u] - 127.0);
                    float wf = (want == 0.0 && (values[src * COLS + col] & 0x80u)) ? -0.0f : (float)want;
                    uint16_t got = bf16[(nt * (COLS / 32u) + kt) * 1024u + ft_tt_tile_face_index(r, c)];

                    bad += ((uint32_t)got << 16) != bits_of(wf);
                    if (want != 0.0) /* RED: the scale read one step high */
                        bad_red += ((uint32_t)got << 16) != bits_of((float)(want * 2.0));
                }
    check(bad == 0, "expand == e4m3 x 2^(k-127) definition, de-interleaved rows");
    check(bad_red > 0, "RED: scale + 1 DIFFERS");
    check(ft_mxfp8_expert_bytes(2304, 2304) == 5184u * 1056u, "expert bytes: 5184 tiles x 1056");
    sc[3] = 0;
    check(ft_mxfp8_expand_tiles(data, sc, TILES, bf16) == FT_MXFP8_ERANGE, "bf16 subnormal refused");
    values[5] = 0x7f;
    check(ft_mxfp8_pack_in_tiles(values, scales, ROWS, COLS, NULL, data, sc) == FT_MXFP8_ENAN, "NaN datum refused");
}

int main(void)
{
    test_every_code_and_scale();
    test_known_answers();
    test_pack_and_expand();
    test_split();
    test_refusals();
    test_mxfp8();
    printf("%d checks, %d failed\n", checks_run, checks_failed);
    return checks_failed ? 1 : 0;
}
