/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_nvfp4.h
 * @brief Host codec for NVFP4 weights on Blackhole: the NVFP4_IN tile (576 B) the card keeps
 *   in DRAM and decodes on the core, its exact bf16 expansion, and its exact BFP8_B + BFP2_B
 *   split. The host references every card decode is byte-compared against.
 *
 * SOURCE (an NVFP4 checkpoint, one matrix W [rows = out x cols = in], row-major):
 *   codes   rows x cols/2 bytes, two e2m1 codes a byte, the EVEN column in the LOW nibble;
 *           a code is sign (bit 3) + 2-bit exponent + 1-bit mantissa:
 *           magnitude {0, 0.5, 1, 1.5, 2, 3, 4, 6}
 *   scales  rows x cols/16 bytes, one e4m3 (e4m3fn: bias 7, no infinities, 0x7f / 0xff NaN) per
 *           16 consecutive columns of a row (a group along the input dim)
 *   T       one f32 per matrix (the checkpoint's second-level scale). NOT part of the tile:
 *           every value here is e2m1 x e4m3 with T factored out; T is applied to the matmul
 *           output by the caller.
 *
 * THE NVFP4_IN TILE. The tile grid of a matrix is Kt = cols/32 by Nt = rows/32, stored
 * N-major (tile index nt * Kt + kt, the FTTW expert-stack order). Tile (kt, nt) holds
 * W[nt*32 + r][kt*32 + c] at tile row r, column c: IN orientation, a face row runs ALONG K, so
 * one face row of 16 is exactly one NVFP4 group. The bytes are BFP4_B-shaped (ft_bfp.h): 64
 * "exponent" bytes, one per face row in face order (faces TL, TR, BL, BR; rows in a face), each
 * holding that group's e4m3 scale byte S unchanged; then 512 datum bytes in the same order,
 * two codes a byte, low nibble first, each the e2m1 code unchanged. Packing is a byte copy.
 * A card that unpacks the tile as BFP4_B under a forced shared exponent of 127 reads each datum
 * as +-code/4 (the code's 3 low bits as a magnitude), the starting point of the decode.
 *
 * VALUE of a datum: e2m1(code) x e4m3(S). Every such value has at most 6 significant bits and
 * lies in [2^-10, 2688], so it is EXACT in bf16 and in fp32. As integers: with h = 2 x |e2m1|
 * (0..12) and S = e:m (4:3 bits), the value is I x 2^q with I = h * (8 + m), q = e - 11 for
 * e >= 1, and I = h * m, q = -10 for the e4m3 subnormals (e = 0). I <= 180.
 *
 * SPLIT (the exact native pair, plan item 0.1): per face row, high = BFP8_B datum I >> 1 under
 * shared exponent q + 134 (unit 2^(q+1)), low = BFP2_B datum I & 1 under q + 127 (unit 2^q),
 * both carrying the code's sign. high + low == the value exactly, also for -0 (code 0x8).
 *
 * GGUF ROWS (GGML type 40, the release-exact GGUF the CPU oracle reads): a row of `cols` values is
 * cols/64 blocks of 36 bytes. Block b holds groups 4b..4b+3: first their 4 e4m3 scale bytes S
 * unchanged, then 8 bytes a group, byte j of group g = code j (low nibble) | code j+8 (high
 * nibble) of that group. Same values, same T factored out; ft_nvfp4_pack_gguf_rows() writes it.
 *
 * REFUSED: a NaN scale (0x7f, 0xff) and a negative scale (bit 7 set). NVFP4 scales are
 * positive and finite; a checkpoint holding anything else is not NVFP4 as defined here.
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 0.1). Pinned by tests/test_nvfp4.c.
 * @issues None
 * @todo None
 */

#ifndef FT_NVFP4_H
#define FT_NVFP4_H

#include <stddef.h>
#include <stdint.h>

/** Bytes of one NVFP4_IN tile: 64 scale bytes + 512 code bytes. */
#define FT_NVFP4_TILE_BYTES 576u

/** Scale bytes at the head of a tile (one per face row). */
#define FT_NVFP4_TILE_SCALE_BYTES 64u

/** Values sharing one e4m3 scale. */
#define FT_NVFP4_GROUP_VALUES 16u

/** Bytes of the split's BFP8_B high tile and BFP2_B low tile. */
#define FT_NVFP4_SPLIT_HIGH_TILE_BYTES 1088u
#define FT_NVFP4_SPLIT_LOW_TILE_BYTES 320u

/** Status codes. */
enum {
    FT_NVFP4_OK = 0,
    FT_NVFP4_EINVAL = -3,
    FT_NVFP4_ESCALE = -20 /**< a NaN or negative e4m3 scale */
};

/** e2m1 code (low 4 bits used) as a float: +-{0, 0.5, 1, 1.5, 2, 3, 4, 6}; code 0x8 is -0. */
float ft_nvfp4_e2m1_to_float(uint8_t code);

/** e4m3fn byte as a float, subnormals included; NaN for 0x7f and 0xff. */
float ft_e4m3_to_float(uint8_t byte);

/** 1 when `scale` is a valid NVFP4 group scale (positive or zero, finite), else 0. */
int ft_nvfp4_scale_valid(uint8_t scale);

/**
 * Pack one matrix into NVFP4_IN tiles.
 *
 * @param codes    rows x cols/2 bytes, release layout (see the header)
 * @param scales   rows x cols/16 e4m3 bytes
 * @param rows     output features; a multiple of 32
 * @param cols     input features; a multiple of 32
 * @param row_map  tile row nt*32 + r takes source row row_map[nt*32 + r]; NULL = identity.
 *                 A de-interleave (gate rows first, then up rows) is a row map.
 * @param out      (rows/32) * (cols/32) * FT_NVFP4_TILE_BYTES bytes, N-major tile order
 * @return FT_NVFP4_OK, FT_NVFP4_EINVAL (NULL buffer, unaligned shape, row_map out of range),
 *         or FT_NVFP4_ESCALE (nothing useful in `out`)
 *
 * Thread-safe: yes    Reentrant: yes    Signal-safe: yes
 */
int ft_nvfp4_pack_in_tiles(const uint8_t *codes, const uint8_t *scales, uint64_t rows, uint64_t cols,
                           const uint32_t *row_map, void *out);

/**
 * The exact bf16 expansion: each NVFP4_IN tile becomes a face-ordered 32x32 bf16 tile
 * (2048 B) of e2m1 x e4m3, same orientation (row = output, column = input), T not applied.
 * The host reference of every on-card decode route.
 *
 * @return FT_NVFP4_OK, FT_NVFP4_EINVAL, or FT_NVFP4_ESCALE
 */
int ft_nvfp4_expand_tiles(const void *tiles, size_t tile_count, uint16_t *bf16_out);

/**
 * The exact BFP8_B + BFP2_B split of each NVFP4_IN tile (see the header): `high_out` gets
 * tile_count x 1088 B, `low_out` tile_count x 320 B, both in ft_bfp.h's tile layout, same
 * orientation. decode(high) + decode(low) == ft_nvfp4_expand_tiles() value for value.
 *
 * @return FT_NVFP4_OK, FT_NVFP4_EINVAL, or FT_NVFP4_ESCALE
 */
int ft_nvfp4_split_tiles(const void *tiles, size_t tile_count, void *high_out, void *low_out);

/** Bytes of one GGUF NVFP4 block (64 values) and its value count. */
#define FT_NVFP4_GGUF_BLOCK_BYTES 36u
#define FT_NVFP4_GGUF_BLOCK_VALUES 64u

/**
 * Pack one matrix into GGUF NVFP4 rows (see the header), row r taking source row row_map[r]
 * (NULL = identity): out = rows x (cols/64) x 36 bytes. Same arguments and refusals as
 * ft_nvfp4_pack_in_tiles(), but rows need not be whole tiles and cols must be a multiple of 64.
 *
 * Thread-safe: yes    Reentrant: yes    Signal-safe: yes
 */
int ft_nvfp4_pack_gguf_rows(const uint8_t *codes, const uint8_t *scales, uint64_t rows, uint64_t cols,
                            const uint32_t *row_map, void *out);

/** Value `index` (0..63) of one GGUF NVFP4 block, as fp32 (T out). */
float ft_nvfp4_gguf_value(const void *block, uint32_t index);

/** Value at tile row `row`, column `col` (0..31) of one NVFP4_IN tile, as fp32 (T out). */
float ft_nvfp4_tile_value(const void *tile, uint32_t row, uint32_t col);

#endif /* FT_NVFP4_H */
