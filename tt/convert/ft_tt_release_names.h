/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_release_names.h
 * @brief What the release converters share: the release -> GGUF name table of the 2-D BF16
 *   matmul weights, and reading one routed-expert tensor (NVFP4 or MXFP8) of a release.
 *   Internal to tt/convert (ft_tt_release_convert.c, ft_tt_release_gguf.c).
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plans 3.2 and 3.3).
 * @issues None
 * @todo None
 */

#ifndef FT_TT_RELEASE_NAMES_H
#define FT_TT_RELEASE_NAMES_H

#include <stddef.h>
#include <stdint.h>

#include "../../safetensors/safetensors.h"
#include "ft_tt_precision_ledger.h"

/** Every release tensor name starts with this. */
#define FT_TT_RELEASE_PREFIX "model.llm."

/** Name buffers: a base name leaves room for the longest suffix (`_outer_scale_denominator`). */
#define FT_TT_RELEASE_NAME_BYTES 192
#define FT_TT_RELEASE_BASE_NAME_BYTES 128

/** A 2-D BF16 matmul weight: release suffix after `model.llm.layers.L.`, GGUF suffix, role. */
typedef struct {
    const char *release;
    const char *gguf;
    ft_tt_tensor_role role;
} ft_tt_release_bf16_name;

extern const ft_tt_release_bf16_name FT_TT_RELEASE_LAYER_BF16[];
extern const size_t FT_TT_RELEASE_LAYER_BF16_COUNT;

/** One routed-expert tensor of the release (w13 or w2 of one layer), mapped. */
typedef struct {
    const uint8_t *w, *scale;
    const float *amax;
    float denominator;
    uint64_t experts, rows, cols; /* rows = N (out), cols = K (in), logical */
    int nvfp4, w13;
    char gguf[FT_TT_RELEASE_BASE_NAME_BYTES]; /* blk.L.ffn_{gate_up,down}_exps.weight */
} ft_tt_release_experts;

/** Fill `t` for layer L, w2 = 0 (w13) / 1. Returns 1 found, 0 absent, or FT_TT_RELEASE_EFORMAT. */
int ft_tt_release_find_experts(fs_file *f, uint32_t layer, int w2, ft_tt_release_experts *t);

/** Row map of a w13 de-interleave (gate = even source rows first), or identity; caller frees. */
uint32_t *ft_tt_release_row_map(const ft_tt_release_experts *t);

/** Source bytes of one expert: codes / values, and scales. */
uint64_t ft_tt_release_expert_w_bytes(const ft_tt_release_experts *t);
uint64_t ft_tt_release_expert_scale_bytes(const ft_tt_release_experts *t);

/** T = amax / denominator in fp32, as the release defines it. */
float ft_tt_release_expert_t(const ft_tt_release_experts *t, uint64_t e);

/** `<name minus .weight>.scale`: the T table's name. */
void ft_tt_release_t_name(const ft_tt_release_experts *t, char *out, size_t out_bytes);

/** Drop the pages of a consumed mmap range (whole pages inside it only). */
void ft_tt_release_drop_pages(const void *data, uint64_t bytes);

#endif /* FT_TT_RELEASE_NAMES_H */
