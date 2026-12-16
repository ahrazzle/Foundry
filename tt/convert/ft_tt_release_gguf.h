/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_release_gguf.h
 * @brief The release-exact GGUF of a low-bit release (Inkling-2-Mini) for the CPU oracle, and the
 *   metadata GGUF that sits beside its FTTW artifact.
 *
 * RELEASE GGUF. A published GGUF of the model (the TEMPLATE) gives the key/value section (config,
 * tokenizer) and the tensor table: names, shapes, order. Every tensor the release holds is then
 * written with the RELEASED values, never the template's:
 *   2-D BF16 matmul weights (ft_tt_release_names.h), token_embd (model.llm.embed), output
 *                         (model.llm.unembed)                       BF16, the release bytes
 *   blk.L.ffn_{gate_up,down}_exps.weight, NVFP4 layers               GGML NVFP4 (type 40), w13
 *                         de-interleaved (gate rows, then up rows)   (ft_nvfp4_pack_gguf_rows)
 *   blk.L.ffn_{gate_up,down}_exps.scale, NVFP4 layers               F32 T = amax / denominator
 *                         (appended when the template has none)
 *   blk.L.ffn_{gate_up,down}_exps.weight, MXFP8 layers               BF16 (every e4m3 x 2^(k-127)
 *                         is exact in bf16; refused otherwise), de-interleaved
 * The rest (norms, convs, clips, queries, biases: llama.cpp's own layout of them) is copied from
 * the template, which must hold each in an exact type (F32, F16, BF16); a lossy one (Q8_0, ...)
 * is refused. Those with a known release twin (norms, router bias, residual queries) are compared
 * value for value against the release and the differing ones counted (CHECK).
 *
 * METADATA GGUF. ft_tt_release_meta_gguf(): a GGUF minus every tensor an FTTW artifact holds,
 * same key/value section. A loader that attaches the artifact to it sees the same tensor set.
 *
 * MEMORY. Both inputs are mmap'd; the experts are repacked one at a time and their source pages
 * dropped, so peak RSS stays a few expert slices.
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 3.3).
 * @issues None
 * @todo None
 */

#ifndef FT_TT_RELEASE_GGUF_H
#define FT_TT_RELEASE_GGUF_H

#include <stdint.h>

/** What a write did. */
typedef struct {
    uint32_t tensors;          /**< written */
    uint32_t from_release;     /**< values taken from the release */
    uint32_t from_template;    /**< copied from the template */
    uint32_t appended;         /**< T tables the template lacked */
    uint64_t bytes;            /**< file bytes */
    uint32_t checked;          /**< template copies compared with their release twin */
    uint32_t check_mismatches; /**< ... that differ (named on stderr) */
} ft_tt_release_gguf_report;

/**
 * Write the release-exact GGUF (see the header). `layers` = decoder layers of the release.
 *
 * @return FT_TT_RELEASE_OK (look at check_mismatches) or a negative FT_TT_RELEASE_* status
 * Thread-safe: yes    Reentrant: yes    Signal-safe: no
 */
int ft_tt_release_gguf(const char *safetensors_path, uint32_t layers, const char *template_gguf,
                       const char *gguf_out, ft_tt_release_gguf_report *report);

/**
 * Write `meta_out`: `gguf_path` without the tensors named in `fttw_path`'s directory.
 *
 * @param kept  receives the tensor count written (may be NULL)
 * @return FT_TT_RELEASE_OK or a negative status
 */
int ft_tt_release_meta_gguf(const char *gguf_path, const char *fttw_path, const char *meta_out, uint32_t *kept);

#endif /* FT_TT_RELEASE_GGUF_H */
