/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_mxfp8.c
 * @brief MXFP8 tile packer and exact bf16 expansion (format in ft_mxfp8.h).
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 0.1).
 * @issues None
 * @todo None
 */

#include "ft_mxfp8.h"

#include <math.h>
#include <string.h>

#include "ft_nvfp4.h"
#include "ft_tt_tilize.h"

#define TILE_SIDE 32u
#define FACE_SIDE 16u
#define TILE_VALUES 1024u

/** Smallest bf16 normal, 2^-126, as fp32 bits. */
#define BF16_MIN_NORMAL_BITS 0x00800000u

uint64_t ft_mxfp8_expert_bytes(uint64_t rows, uint64_t cols)
{
    return (rows / TILE_SIDE) * (cols / TILE_SIDE) * (FT_MXFP8_TILE_DATA_BYTES + FT_MXFP8_TILE_SCALE_BYTES);
}

uint64_t ft_mxfp8_column_bytes(uint64_t kt)
{
    return kt * (FT_MXFP8_TILE_DATA_BYTES + FT_MXFP8_TILE_SCALE_BYTES);
}

static int e4m3_is_nan(uint8_t byte)
{
    return (byte & 0x7fu) == 0x7fu;
}

int ft_mxfp8_pack_in_tiles(const uint8_t *values, const uint8_t *scales, uint64_t rows, uint64_t cols,
                           const uint32_t *row_map, void *data_out, void *scale_out)
{
    uint64_t kt_count = cols / TILE_SIDE, nt_count = rows / TILE_SIDE;
    unsigned char *data = data_out, *scale_bytes = scale_out;

    if (!values || !scales || !data_out || !scale_out || rows == 0 || cols == 0 || rows % TILE_SIDE ||
        cols % TILE_SIDE)
        return FT_MXFP8_EINVAL;
    if (row_map)
        for (uint64_t row = 0; row < rows; row++)
            if (row_map[row] >= rows)
                return FT_MXFP8_EINVAL;
    for (uint64_t index = 0; index < rows * cols; index++)
        if (e4m3_is_nan(values[index]))
            return FT_MXFP8_ENAN;
    for (uint64_t index = 0; index < rows * (cols / FT_MXFP8_GROUP_VALUES); index++)
        if (scales[index] == 0xffu)
            return FT_MXFP8_ENAN;
    for (uint64_t nt = 0; nt < nt_count; nt++)
        for (uint64_t kt = 0; kt < kt_count; kt++) {
            uint64_t tile = nt * kt_count + kt;

            for (uint32_t row = 0; row < TILE_SIDE; row++) {
                uint64_t out_row = nt * TILE_SIDE + row;
                uint64_t source_row = row_map ? row_map[out_row] : out_row;
                const uint8_t *source = values + source_row * cols + kt * TILE_SIDE;

                scale_bytes[tile * FT_MXFP8_TILE_SCALE_BYTES + row] =
                    scales[source_row * (cols / FT_MXFP8_GROUP_VALUES) + kt];
                for (uint32_t half = 0; half < 2u; half++)
                    memcpy(data + tile * FT_MXFP8_TILE_DATA_BYTES + ft_tt_tile_face_index(row, half * FACE_SIDE),
                           source + half * FACE_SIDE, FACE_SIDE);
            }
        }
    return FT_MXFP8_OK;
}

float ft_mxfp8_value(uint8_t byte, uint8_t scale)
{
    if (scale == 0xffu)
        return NAN;
    return ldexpf(ft_e4m3_to_float(byte), (int)scale - 127);
}

/** bf16 bits of an exactly representable in-range value, or a status. */
static int bf16_exact(float value, uint16_t *out)
{
    uint32_t bits, magnitude;

    if (isnan(value))
        return FT_MXFP8_ENAN;
    memcpy(&bits, &value, sizeof(bits));
    magnitude = bits & 0x7fffffffu;
    if (isinf(value) || (magnitude != 0 && magnitude < BF16_MIN_NORMAL_BITS) || (bits & 0xffffu) != 0)
        return FT_MXFP8_ERANGE;
    *out = (uint16_t)(bits >> 16);
    return FT_MXFP8_OK;
}

int ft_mxfp8_expand_tiles(const void *data, const void *scales, size_t tile_count, uint16_t *bf16_out)
{
    const unsigned char *datums = data, *scale_bytes = scales;

    if ((!data || !scales || !bf16_out) && tile_count)
        return FT_MXFP8_EINVAL;
    for (size_t t = 0; t < tile_count; t++)
        for (uint32_t row = 0; row < TILE_SIDE; row++)
            for (uint32_t col = 0; col < TILE_SIDE; col++) {
                uint32_t index = ft_tt_tile_face_index(row, col);
                float value = ft_mxfp8_value(datums[t * FT_MXFP8_TILE_DATA_BYTES + index],
                                             scale_bytes[t * FT_MXFP8_TILE_SCALE_BYTES + row]);
                int status = bf16_exact(value, &bf16_out[t * TILE_VALUES + index]);

                /* a nonzero datum that underflowed fp32 to zero is out of range, not zero */
                if (status == FT_MXFP8_OK && value == 0.0f && (datums[t * FT_MXFP8_TILE_DATA_BYTES + index] & 0x7fu))
                    status = FT_MXFP8_ERANGE;

                if (status != FT_MXFP8_OK)
                    return status;
            }
    return FT_MXFP8_OK;
}
