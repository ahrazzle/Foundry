/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_nvfp4_decode.h
 * @brief Host half of the NVFP4 decode route bench (Inkling-2-Mini on p150, plan 0.3): the input tiles and
 *   the bf16 tile every on-card decode of them must write, from the byte definition of NVFP4_IN
 *   (ft_nvfp4.h), independent of ft_nvfp4_expand_tiles() (the model test checks the two agree).
 *
 * Sets (NVFP4_IN tiles, N-major, a square matrix of `tiles` tiles, tiles = a square of a power of 2):
 *   GATE       codes from a fixed xorshift stream; the S of group g is 0x08 + g % 119: every normal e4m3
 *              scale with every e2m1 code many times over (the release uses 0x4c..0x7e)
 *   SUBNORMAL  the S of face row b is b % 8 (0 and the e4m3 subnormals 1..7): reported, not gated —
 *              route R1 is specified for normal scales only (ft_tensix_sfpu_nvfp4_decode.h)
 *
 * Expectations (bf16 bits, face order, the card's pack order), under `red`:
 *   NONE      e2m1(code) x e4m3(S): the release value, T out
 *   LUT       the FT_E2M1_LUT_RED build: |e2m1| 4 -> 2.5 and 6 -> 4.25 ((7x - 8) on [1.5, 2))
 *   SCALE     the FT_NVFP4_DECODE_RED_SCALE build: every value x 2
 *   S_PLUS_1  a comparator red: the value under S + 1 (the card must DIFFER from it)
 * Every expected value has <= 8 significant bits, so its bf16 is the top half of its fp32, exactly.
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 0.3).
 * @issues None
 * @todo None
 */
#ifndef FT_TT_NVFP4_DECODE_H
#define FT_TT_NVFP4_DECODE_H

#include <stddef.h>
#include <stdint.h>

#define FT_TT_NVFP4_DECODE_TILE_VALUES 1024u
#define FT_TT_NVFP4_DECODE_IN_BYTES 576u
#define FT_TT_NVFP4_DECODE_OUT_BYTES 2048u

typedef enum ft_tt_nvfp4_decode_set {
    FT_TT_NVFP4_DECODE_GATE = 0,
    FT_TT_NVFP4_DECODE_SUBNORMAL = 1
} ft_tt_nvfp4_decode_set;

typedef enum ft_tt_nvfp4_decode_red {
    FT_TT_NVFP4_DECODE_RED_NONE = 0,
    FT_TT_NVFP4_DECODE_RED_LUT = 1,
    FT_TT_NVFP4_DECODE_RED_SCALE = 2,
    FT_TT_NVFP4_DECODE_RED_S_PLUS_1 = 3
} ft_tt_nvfp4_decode_red;

/** Write `tiles` NVFP4_IN tiles of `set` (tiles x 576 B). 0, or -1 (bad count or a codec refusal). */
int ft_tt_nvfp4_decode_input(ft_tt_nvfp4_decode_set set, uint32_t tiles, void *out);

/** The same for an Nt x Kt tile matrix (rows = 32 Nt output, columns = 32 Kt input), N-major. */
int ft_tt_nvfp4_decode_matrix(ft_tt_nvfp4_decode_set set, uint32_t nt, uint32_t kt, void *out);

/** Each face-order bf16 tile transposed (element (r, c) <- (c, r)): the host-transposed operand. */
void ft_tt_nvfp4_decode_transpose_tiles(const uint16_t *in, uint32_t count, uint16_t *out);

/** Face-order index of tile row r, column c (0..31). */
uint32_t ft_tt_nvfp4_decode_face_index(uint32_t r, uint32_t c);

/** The bf16 tile (2048 B, face order) the decode of each input tile must write, under `red`. */
void ft_tt_nvfp4_decode_expect(const void *tiles, uint32_t count, ft_tt_nvfp4_decode_red red, uint16_t *out);

/** The bf16 packer's form of `count` tiles in place: -0 (0x8000) as +0 (measured 12-15, spec §14). */
void ft_tt_nvfp4_decode_bf16_packed(uint16_t *values, uint32_t count);

/** bf16 values of `count` tiles that differ, bit for bit. */
size_t ft_tt_nvfp4_decode_mismatches(const uint16_t *a, const uint16_t *b, uint32_t count);

#endif /* FT_TT_NVFP4_DECODE_H */
