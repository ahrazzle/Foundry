/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_nvfp4.c
 * @brief NVFP4_IN tile packer, exact bf16 expansion and exact BFP8_B + BFP2_B split
 *   (format and arithmetic in ft_nvfp4.h).
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 0.1).
 * @issues None
 * @todo None
 */

#include "ft_nvfp4.h"

#include <math.h>
#include <string.h>

#include "ft_tt_tilize.h"

/** Tile geometry. */
#define TILE_SIDE 32u
#define FACE_SIDE 16u
#define TILE_VALUES 1024u
#define CODE_BYTES_PER_GROUP 8u

/** 2 x |e2m1| for the 3 magnitude bits of a code. */
static const uint32_t E2M1_DOUBLED[8] = {0u, 1u, 2u, 3u, 4u, 6u, 8u, 12u};

float ft_nvfp4_e2m1_to_float(uint8_t code)
{
    float magnitude = (float)E2M1_DOUBLED[code & 7u] * 0.5f;

    return (code & 8u) ? -magnitude : magnitude;
}

float ft_e4m3_to_float(uint8_t byte)
{
    int exponent = (byte >> 3) & 15;
    int mantissa = byte & 7;
    float magnitude;

    if ((byte & 0x7fu) == 0x7fu)
        return NAN;
    if (exponent == 0)
        magnitude = ldexpf((float)mantissa, -9);
    else
        magnitude = ldexpf((float)(8 + mantissa), exponent - 10);
    return (byte & 0x80u) ? -magnitude : magnitude;
}

int ft_nvfp4_scale_valid(uint8_t scale)
{
    return (scale & 0x80u) == 0 && scale != 0x7fu;
}

/** Face-ordered element index of (row, col) — also the BFP datum index. */
static uint32_t datum_index(uint32_t row, uint32_t col)
{
    return ft_tt_tile_face_index(row, col);
}

/** Pack the tile (kt, nt) of a validated matrix. */
static void pack_one_tile(const uint8_t *codes, const uint8_t *scales, uint64_t cols, const uint32_t *row_map,
                          uint64_t kt, uint64_t nt, unsigned char *tile)
{
    for (uint32_t row = 0; row < TILE_SIDE; row++) {
        uint64_t out_row = nt * TILE_SIDE + row;
        uint64_t source_row = row_map ? row_map[out_row] : out_row;

        for (uint32_t half = 0; half < 2u; half++) {
            uint64_t col0 = kt * TILE_SIDE + half * FACE_SIDE;
            uint32_t first = datum_index(row, half * FACE_SIDE);

            tile[first / FACE_SIDE] = scales[source_row * (cols / FT_NVFP4_GROUP_VALUES) + col0 / FT_NVFP4_GROUP_VALUES];
            memcpy(tile + FT_NVFP4_TILE_SCALE_BYTES + first / 2u, codes + source_row * (cols / 2u) + col0 / 2u,
                   CODE_BYTES_PER_GROUP);
        }
    }
}

int ft_nvfp4_pack_in_tiles(const uint8_t *codes, const uint8_t *scales, uint64_t rows, uint64_t cols,
                           const uint32_t *row_map, void *out)
{
    uint64_t kt_count = cols / TILE_SIDE, nt_count = rows / TILE_SIDE;
    unsigned char *tiles = out;

    if (!codes || !scales || !out || rows == 0 || cols == 0 || rows % TILE_SIDE || cols % TILE_SIDE)
        return FT_NVFP4_EINVAL;
    if (row_map)
        for (uint64_t row = 0; row < rows; row++)
            if (row_map[row] >= rows)
                return FT_NVFP4_EINVAL;
    for (uint64_t index = 0; index < rows * (cols / FT_NVFP4_GROUP_VALUES); index++)
        if (!ft_nvfp4_scale_valid(scales[index]))
            return FT_NVFP4_ESCALE;
    for (uint64_t nt = 0; nt < nt_count; nt++)
        for (uint64_t kt = 0; kt < kt_count; kt++)
            pack_one_tile(codes, scales, cols, row_map, kt, nt, tiles + (nt * kt_count + kt) * FT_NVFP4_TILE_BYTES);
    return FT_NVFP4_OK;
}

int ft_nvfp4_pack_gguf_rows(const uint8_t *codes, const uint8_t *scales, uint64_t rows, uint64_t cols,
                            const uint32_t *row_map, void *out)
{
    const uint64_t groups = cols / FT_NVFP4_GROUP_VALUES, blocks = cols / FT_NVFP4_GGUF_BLOCK_VALUES;
    unsigned char *block = out;

    if (!codes || !scales || !out || rows == 0 || cols == 0 || cols % FT_NVFP4_GGUF_BLOCK_VALUES)
        return FT_NVFP4_EINVAL;
    if (row_map)
        for (uint64_t row = 0; row < rows; row++)
            if (row_map[row] >= rows)
                return FT_NVFP4_EINVAL;
    for (uint64_t index = 0; index < rows * groups; index++)
        if (!ft_nvfp4_scale_valid(scales[index]))
            return FT_NVFP4_ESCALE;
    for (uint64_t row = 0; row < rows; row++) {
        const uint64_t source = row_map ? row_map[row] : row;

        for (uint64_t b = 0; b < blocks; b++, block += FT_NVFP4_GGUF_BLOCK_BYTES)
            for (uint32_t s = 0; s < 4u; s++) {
                const uint64_t group = b * 4u + s;
                /* the group's 16 codes: value i in byte i/2 of its 8, low nibble when i is even */
                const uint8_t *packed = codes + source * (cols / 2u) + group * CODE_BYTES_PER_GROUP;

                block[s] = scales[source * groups + group];
                for (uint32_t j = 0; j < 8u; j++) {
                    uint8_t low = (uint8_t)((j & 1u) ? packed[j / 2u] >> 4 : packed[j / 2u] & 15u);
                    uint8_t high = (uint8_t)((j & 1u) ? packed[4u + j / 2u] >> 4 : packed[4u + j / 2u] & 15u);

                    block[4u + s * 8u + j] = (uint8_t)(low | (high << 4));
                }
            }
    }
    return FT_NVFP4_OK;
}

float ft_nvfp4_gguf_value(const void *block, uint32_t index)
{
    const unsigned char *b = block;
    const uint32_t s = (index / FT_NVFP4_GROUP_VALUES) & 3u, j = index % FT_NVFP4_GROUP_VALUES;
    const uint8_t byte = b[4u + s * 8u + (j & 7u)];

    return ft_nvfp4_e2m1_to_float((uint8_t)(j < 8u ? byte & 15u : byte >> 4)) * ft_e4m3_to_float(b[s]);
}

/** Code of datum `index` of a tile. */
static uint8_t tile_code(const unsigned char *tile, uint32_t index)
{
    uint8_t byte = tile[FT_NVFP4_TILE_SCALE_BYTES + index / 2u];

    return (uint8_t)((index & 1u) ? byte >> 4 : byte & 15u);
}

/** The value of a datum as I x 2^q (see the header). */
static void datum_integer(uint8_t code, uint8_t scale, uint32_t *integer, int *exponent)
{
    uint32_t e = (uint32_t)(scale >> 3) & 15u, m = scale & 7u;

    if (e == 0) {
        *integer = E2M1_DOUBLED[code & 7u] * m;
        *exponent = -10;
    } else {
        *integer = E2M1_DOUBLED[code & 7u] * (8u + m);
        *exponent = (int)e - 11;
    }
}

float ft_nvfp4_tile_value(const void *tile, uint32_t row, uint32_t col)
{
    const unsigned char *bytes = tile;
    uint32_t index = datum_index(row, col), integer;
    uint8_t code = tile_code(bytes, index);
    int exponent;
    float magnitude;

    datum_integer(code, bytes[index / FACE_SIDE], &integer, &exponent);
    magnitude = ldexpf((float)integer, exponent);
    return (code & 8u) ? -magnitude : magnitude;
}

/** 1 when every scale byte of the tile is valid. */
static int tile_scales_valid(const unsigned char *tile)
{
    for (uint32_t block = 0; block < FT_NVFP4_TILE_SCALE_BYTES; block++)
        if (!ft_nvfp4_scale_valid(tile[block]))
            return 0;
    return 1;
}

int ft_nvfp4_expand_tiles(const void *tiles, size_t tile_count, uint16_t *bf16_out)
{
    const unsigned char *in = tiles;

    if ((!tiles || !bf16_out) && tile_count)
        return FT_NVFP4_EINVAL;
    for (size_t t = 0; t < tile_count; t++) {
        const unsigned char *tile = in + t * FT_NVFP4_TILE_BYTES;

        if (!tile_scales_valid(tile))
            return FT_NVFP4_ESCALE;
        for (uint32_t row = 0; row < TILE_SIDE; row++)
            for (uint32_t col = 0; col < TILE_SIDE; col++) {
                float value = ft_nvfp4_tile_value(tile, row, col);
                uint32_t bits;

                memcpy(&bits, &value, sizeof(bits));
                bf16_out[t * TILE_VALUES + datum_index(row, col)] = (uint16_t)(bits >> 16);
            }
    }
    return FT_NVFP4_OK;
}

/** Split one face row (block) of a tile into its BFP8_B high and BFP2_B low datums. */
static void split_block(const unsigned char *tile, uint32_t block, unsigned char *high, unsigned char *low)
{
    uint8_t scale = tile[block];
    int exponent = 0;

    for (uint32_t j = 0; j < FACE_SIDE; j++) {
        uint32_t index = block * FACE_SIDE + j, integer;
        uint8_t code = tile_code(tile, index);
        uint32_t sign = (code >> 3) & 1u;

        datum_integer(code, scale, &integer, &exponent);
        high[FT_NVFP4_TILE_SCALE_BYTES + index] = (unsigned char)((sign << 7) | (integer >> 1));
        low[FT_NVFP4_TILE_SCALE_BYTES + index / 4u] |=
            (unsigned char)(((sign << 1) | (integer & 1u)) << (2u * (index % 4u)));
    }
    high[block] = (unsigned char)(exponent + 134);
    low[block] = (unsigned char)(exponent + 127);
}

int ft_nvfp4_split_tiles(const void *tiles, size_t tile_count, void *high_out, void *low_out)
{
    const unsigned char *in = tiles;
    unsigned char *high = high_out, *low = low_out;

    if ((!tiles || !high_out || !low_out) && tile_count)
        return FT_NVFP4_EINVAL;
    for (size_t t = 0; t < tile_count; t++) {
        const unsigned char *tile = in + t * FT_NVFP4_TILE_BYTES;
        unsigned char *high_tile = high + t * FT_NVFP4_SPLIT_HIGH_TILE_BYTES;
        unsigned char *low_tile = low + t * FT_NVFP4_SPLIT_LOW_TILE_BYTES;

        if (!tile_scales_valid(tile))
            return FT_NVFP4_ESCALE;
        memset(low_tile, 0, FT_NVFP4_SPLIT_LOW_TILE_BYTES);
        for (uint32_t block = 0; block < FT_NVFP4_TILE_SCALE_BYTES; block++)
            split_block(tile, block, high_tile, low_tile);
    }
    return FT_NVFP4_OK;
}
