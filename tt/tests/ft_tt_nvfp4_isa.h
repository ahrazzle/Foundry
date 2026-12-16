/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_nvfp4_isa.h
 * @brief Host half of the NVFP4 card ISA probe (Inkling-2-Mini on p150, plan 0.2): the crafted input
 *   tiles and the value each element must unpack to, by the format definitions. The card side is a
 *   plain unpack -> Dst (fp32) -> pack Float32 copy (kernels/bfp6_sfpu_floor_compute.c), so every
 *   output element is exactly what the unpacker made of its input datum.
 *
 * Tile sets (element order = face order, the order both the input datums and the Float32 output
 *   use; ft_tt_tilize.h):
 *   CODES   4 BFP4_B tiles, every exponent 127, datum k of tile t = code (k + t) % 16: every e2m1
 *           code at every nibble position. A BFP4_B datum is sign (bit 3) + 3-bit magnitude, read as
 *           +-mag/4 x 2^(E-127): under E = 127, +-code/4 (code 0x8 = -0).
 *   SCALES  4 BFP4_B tiles, every datum magnitude 4 (1.0), face row b of tile t has exponent
 *           S = 64t + b: 2^(S-127) for all 256 bytes (the scale tile of route S-a).
 *   NVFP4   4 NVFP4_IN tiles (ft_nvfp4.h) unpacked as BFP4_B unchanged: +-mag/4 x 2^(S-127) with the
 *           tile's own e4m3 scale bytes S in the exponent slots (the "normal" half of route S-b).
 *   LUT     the CODES tiles after kernels/ft_tensix_sfpu_e2m1_lut.h: each code's e2m1 value
 *           {0, .5, 1, 1.5, 2, 3, 4, 6} with its sign, code 0x8 (read as -Infinity) -> -0 by the step's clamp.
 *   FP8     1 Fp8_e4m3 tile (1024 B), datum k = byte k % 256 (each byte 4 times): the e4m3 value,
 *           subnormals included (MXFP8 experts hold 295,170 of them).
 *
 * Expected values follow the definitions; the card's are recorded, never assumed. NaN encodings
 * (e4m3 0x7f / 0xff) and the exponent extremes (S = 0, 255) are reported, not gated.
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 0.2).
 * @issues None
 * @todo None
 */
#ifndef FT_TT_NVFP4_ISA_H
#define FT_TT_NVFP4_ISA_H

#include <stddef.h>
#include <stdint.h>

#define FT_TT_NVFP4_ISA_TILE_VALUES 1024u
#define FT_TT_NVFP4_ISA_BFP4_TILE_BYTES 576u
#define FT_TT_NVFP4_ISA_FP8_TILE_BYTES 1024u
#define FT_TT_NVFP4_ISA_BFP4_TILES 4u
#define FT_TT_NVFP4_ISA_FP8_TILES 1u

/** Which set; RED_* are deliberately wrong expectations (the comparator must call them DIFFERENT). */
typedef enum ft_tt_nvfp4_isa_set {
    FT_TT_NVFP4_ISA_CODES = 0,
    FT_TT_NVFP4_ISA_SCALES = 1,
    FT_TT_NVFP4_ISA_NVFP4 = 2,
    FT_TT_NVFP4_ISA_FP8 = 3,
    FT_TT_NVFP4_ISA_LUT = 4 /**< the CODES tiles through the e2m1 SFPLUTFP32 step: the e2m1 value */
} ft_tt_nvfp4_isa_set;

typedef enum ft_tt_nvfp4_isa_red {
    FT_TT_NVFP4_ISA_RED_NONE = 0,
    FT_TT_NVFP4_ISA_RED_NIBBLE_ORDER = 1, /**< codes: high nibble first */
    FT_TT_NVFP4_ISA_RED_EXPONENT_PLUS_1 = 2, /**< scales / nvfp4: S + 1 */
    FT_TT_NVFP4_ISA_RED_SUBNORMAL_FLUSH = 3, /**< fp8: e4m3 subnormals as 0 */
    FT_TT_NVFP4_ISA_RED_LUT_SLOPE = 4        /**< lut: 7x - 8 for the [1.5, 2) piece */
} ft_tt_nvfp4_isa_red;

/** Bytes of the set's input tiles. */
size_t ft_tt_nvfp4_isa_input_bytes(ft_tt_nvfp4_isa_set set);

/** Tiles in the set. */
uint32_t ft_tt_nvfp4_isa_tiles(ft_tt_nvfp4_isa_set set);

/** Write the set's input tiles (ft_tt_nvfp4_isa_input_bytes() bytes). 0, or -1 on a codec refusal. */
int ft_tt_nvfp4_isa_input(ft_tt_nvfp4_isa_set set, void *out);

/**
 * fp32 bits element `index` (tile t = index / 1024, face-order element index % 1024) must unpack to,
 * under `red` (RED_NONE = the definition). `*gated` = 0 for an element only reported (NaN inputs,
 * S = 0 or 255).
 */
uint32_t ft_tt_nvfp4_isa_expect(ft_tt_nvfp4_isa_set set, const void *input, uint32_t index, ft_tt_nvfp4_isa_red red,
                                int *gated);

/** Gated elements whose card bits differ from the expectation under `red`. */
uint32_t ft_tt_nvfp4_isa_mismatches(ft_tt_nvfp4_isa_set set, const void *input, const uint32_t *card,
                                    ft_tt_nvfp4_isa_red red);

#endif /* FT_TT_NVFP4_ISA_H */
