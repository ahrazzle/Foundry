/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_release_convert.h
 * @brief A low-bit model release (safetensors: NVFP4 and MXFP8 routed experts, BF16 matmul
 *   weights) to a Blackhole weight artifact (FTTW v4) that holds the RELEASED values exactly:
 *   NVFP4 experts stay NVFP4 (FT_TT_FORMAT_NVFP4_IN), MXFP8 experts stay MXFP8, BF16 stays BF16.
 *   Nothing is requantized. First model: Inkling-2-Mini (`inkling2_loop`).
 *
 * WHAT IT WRITES, by GGUF name (the names the engine binds; llama.cpp's mapping):
 *   blk.L.ffn_gate_up_exps.weight  NVFP4_IN or MXFP8, layout MATMUL_IN, dims {K, N, E}: the
 *                                  release's row-interleaved w13 de-interleaved (gate rows, then
 *                                  up rows), one expert at a time
 *   blk.L.ffn_down_exps.weight     the same for w2
 *   blk.L.ffn_{gate_up,down}_exps.scale  fp32 [E], untiled: T = amax / denominator (NVFP4 only),
 *                                  the factor the caller applies to the matmul output
 *   every other 2-D BF16 matmul weight (attention, gates, router, loop controllers, unembed)
 *                                  BF16, layout MATMUL_NMAJOR, N zero-padded to whole tiles
 * The embedding and the 1-D / small tensors are not written: they come from the model's
 * metadata GGUF, as for every FTTW.
 *
 * MEMORY. The release is mmap'd; one expert is packed and written at a time and the pages
 * behind it are dropped, so peak RSS is a few expert slices, not the model.
 *
 * VERIFY. ft_tt_release_verify() re-reads the written artifact and compares every value of
 * every tile with the release value computed from its definition (e2m1 x e4m3, e4m3 x 2^(k-127),
 * bf16), plus every T bit for bit. Mismatches are counted, never repaired.
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 3.2).
 * @issues None
 * @todo None
 */

#ifndef FT_TT_RELEASE_CONVERT_H
#define FT_TT_RELEASE_CONVERT_H

#include <stdint.h>

/** Status codes (shared numbering with ft_tt_weight_convert.h). */
enum {
    FT_TT_RELEASE_OK = 0,
    FT_TT_RELEASE_ERROR = -1,
    FT_TT_RELEASE_ENOMEM = -2,
    FT_TT_RELEASE_EINVAL = -3,
    FT_TT_RELEASE_EIO = -4,
    FT_TT_RELEASE_EFORMAT = -5 /**< a tensor the release should hold is missing or misshapen */
};

/** What a conversion or a verify did. */
typedef struct {
    uint32_t entries;          /**< directory entries written / read */
    uint32_t nvfp4_tensors;
    uint32_t mxfp8_tensors;
    uint32_t bf16_tensors;
    uint64_t bytes;            /**< artifact bytes */
    uint64_t values_checked;   /**< verify only */
    uint64_t value_mismatches; /**< verify only */
    uint64_t t_mismatches;     /**< verify only */
} ft_tt_release_report;

/**
 * Convert a release. `layers` = number of decoder layers (`model.llm.layers.L`).
 *
 * @return FT_TT_RELEASE_OK or a negative status; on failure `fttw_path` may hold a partial file
 * Thread-safe: yes (no shared state)    Reentrant: yes    Signal-safe: no
 */
int ft_tt_release_convert(const char *safetensors_path, uint32_t layers, const char *fttw_path,
                          ft_tt_release_report *report);

/**
 * Re-read `fttw_path` and compare it with the release, value for value.
 *
 * @return FT_TT_RELEASE_OK when the files could be compared (look at the mismatch counts), or a
 *         negative status
 */
int ft_tt_release_verify(const char *safetensors_path, uint32_t layers, const char *fttw_path,
                         ft_tt_release_report *report);

#endif /* FT_TT_RELEASE_CONVERT_H */
