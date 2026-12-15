/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_mxfp8.h
 * @brief Host codec for MXFP8 weights on Blackhole: the MXFP8 tile (1024 B of e4m3 datums plus
 *   32 B of ue8m0 scales) and its exact bf16 expansion, the host reference of the on-card decode.
 *
 * SOURCE (one matrix W [rows = out x cols = in], row-major):
 *   values  rows x cols e4m3fn bytes (bias 7, subnormals, 0x7f / 0xff NaN)
 *   scales  rows x cols/32 ue8m0 bytes, one per 32 consecutive columns of a row: 2^(k - 127);
 *           k = 0xff is NaN
 *   value = e4m3 x 2^(k - 127). No second-level scale.
 *
 * THE TILE, IN orientation like ft_nvfp4.h: tile (kt, nt) of the N-major grid (index
 * nt * Kt + kt) holds W[nt*32 + r][kt*32 + c]. Its 32 columns are one scale group, so a tile
 * needs 32 scales, one per tile row (r). Stored as two streams so every tile stays 64-byte
 * aligned on the card:
 *   data    1024 B a tile, face-ordered (ft_tt_tilize.h), the e4m3 bytes unchanged
 *   scales  32 B a tile, scale of tile row r at byte r, the ue8m0 bytes unchanged
 * An artifact (convert/ft_tt_release_convert.h) groups them per TILE COLUMN: column nt's Kt data
 * tiles, then their Kt x 32 scale bytes (ft_mxfp8_column_bytes()), so a column starts at
 * nt x Kt x 1056 and stays 64-byte aligned for an even Kt; an expert is Nt such columns.
 *
 * EXACT IN BF16 when in range: an e4m3 value has at most 4 significant bits. A value whose
 * magnitude is nonzero and below 2^-126 (a bf16 subnormal, flushed by the card) or above the
 * bf16 maximum is refused (FT_MXFP8_ERANGE) rather than rounded.
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 0.1). Pinned by tests/test_nvfp4.c.
 * @issues None
 * @todo None
 */

#ifndef FT_MXFP8_H
#define FT_MXFP8_H

#include <stddef.h>
#include <stdint.h>

/** Bytes of one tile's datums and of its scales. */
#define FT_MXFP8_TILE_DATA_BYTES 1024u
#define FT_MXFP8_TILE_SCALE_BYTES 32u

/** Values sharing one ue8m0 scale. */
#define FT_MXFP8_GROUP_VALUES 32u

/** Status codes. */
enum {
    FT_MXFP8_OK = 0,
    FT_MXFP8_EINVAL = -3,
    FT_MXFP8_ENAN = -21,  /**< an e4m3 NaN datum or a 0xff ue8m0 scale */
    FT_MXFP8_ERANGE = -22 /**< a value outside the bf16 normal range */
};

/** Bytes one expert's (rows x cols) tiles take, scales included. */
uint64_t ft_mxfp8_expert_bytes(uint64_t rows, uint64_t cols);

/** Bytes of one tile column of `kt` tiles in an artifact: data tiles, then their scales. */
uint64_t ft_mxfp8_column_bytes(uint64_t kt);

/**
 * Pack one matrix into MXFP8 tiles.
 *
 * @param values     rows x cols e4m3 bytes
 * @param scales     rows x cols/32 ue8m0 bytes
 * @param rows       a multiple of 32
 * @param cols       a multiple of 32
 * @param row_map    tile row nt*32 + r takes source row row_map[nt*32 + r]; NULL = identity
 * @param data_out   (rows/32)(cols/32) x 1024 B, N-major tile order
 * @param scale_out  (rows/32)(cols/32) x 32 B, same order
 * @return FT_MXFP8_OK, FT_MXFP8_EINVAL, or FT_MXFP8_ENAN
 *
 * Thread-safe: yes    Reentrant: yes    Signal-safe: yes
 */
int ft_mxfp8_pack_in_tiles(const uint8_t *values, const uint8_t *scales, uint64_t rows, uint64_t cols,
                           const uint32_t *row_map, void *data_out, void *scale_out);

/** Value of one datum: e4m3(byte) x 2^(scale - 127), fp32 (exact for every in-range input). */
float ft_mxfp8_value(uint8_t byte, uint8_t scale);

/**
 * Expand tiles to face-ordered bf16 tiles (2048 B each), same orientation.
 *
 * @return FT_MXFP8_OK, FT_MXFP8_EINVAL, FT_MXFP8_ENAN or FT_MXFP8_ERANGE
 */
int ft_mxfp8_expand_tiles(const void *data, const void *scales, size_t tile_count, uint16_t *bf16_out);

#endif /* FT_MXFP8_H */
