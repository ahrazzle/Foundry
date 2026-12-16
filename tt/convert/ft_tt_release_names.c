/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_release_names.c
 * @brief The release name table and the routed-expert reader (ft_tt_release_names.h).
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plans 3.2 and 3.3).
 * @issues None
 * @todo None
 */

#define _DEFAULT_SOURCE

#include "ft_tt_release_names.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "ft_mxfp8.h"
#include "ft_nvfp4.h"
#include "ft_tt_release_convert.h"

#define TILE 32u

const ft_tt_release_bf16_name FT_TT_RELEASE_LAYER_BF16[] = {
    {"attn.wq_du.weight", "attn_q.weight", FT_TT_ROLE_ATTENTION},
    {"attn.wk_dv.weight", "attn_k.weight", FT_TT_ROLE_ATTENTION},
    {"attn.wv_dv.weight", "attn_v.weight", FT_TT_ROLE_ATTENTION},
    {"attn.wo_ud.weight", "attn_output.weight", FT_TT_ROLE_ATTENTION},
    {"attn.gate_attn.weight", "attn_gate.weight", FT_TT_ROLE_PROJECTION},
    {"attn.wr_du.weight", "attn_rel.weight", FT_TT_ROLE_PROJECTION},
    {"attn.attn_sink_proj.weight", "attn_sink_proj.weight", FT_TT_ROLE_PROJECTION},
    {"attn.k_sconv.weight_proj", "attn_k_conv_proj.weight", FT_TT_ROLE_PROJECTION},
    {"attn.v_sconv.weight_proj", "attn_v_conv_proj.weight", FT_TT_ROLE_PROJECTION},
    {"mlp.gate.weight", "ffn_gate_inp.weight", FT_TT_ROLE_ROUTER},
    {"controllers.attn.down_weight", "loop_q_ctrl_down.weight", FT_TT_ROLE_PROJECTION},
    {"controllers.attn.forget_weight", "loop_q_ctrl_forget.weight", FT_TT_ROLE_PROJECTION},
    {"controllers.attn.gain_weight", "loop_q_ctrl_gain.weight", FT_TT_ROLE_PROJECTION},
    {"controllers.k.down_weight", "loop_k_ctrl_down.weight", FT_TT_ROLE_PROJECTION},
    {"controllers.k.forget_weight", "loop_k_ctrl_forget.weight", FT_TT_ROLE_PROJECTION},
    {"controllers.k.gain_weight", "loop_k_ctrl_gain.weight", FT_TT_ROLE_PROJECTION},
    {"controllers.v.down_weight", "loop_v_ctrl_down.weight", FT_TT_ROLE_PROJECTION},
    {"controllers.v.forget_weight", "loop_v_ctrl_forget.weight", FT_TT_ROLE_PROJECTION},
    {"controllers.v.gain_weight", "loop_v_ctrl_gain.weight", FT_TT_ROLE_PROJECTION},
    {"controllers.mlp.down_weight", "loop_ffn_ctrl_down.weight", FT_TT_ROLE_PROJECTION},
    {"controllers.mlp.forget_weight", "loop_ffn_ctrl_forget.weight", FT_TT_ROLE_PROJECTION},
    {"controllers.mlp.gain_weight", "loop_ffn_ctrl_gain.weight", FT_TT_ROLE_PROJECTION},
};

const size_t FT_TT_RELEASE_LAYER_BF16_COUNT = sizeof(FT_TT_RELEASE_LAYER_BF16) / sizeof(FT_TT_RELEASE_LAYER_BF16[0]);

int ft_tt_release_find_experts(fs_file *f, uint32_t layer, int w2, ft_tt_release_experts *t)
{
    char wn[FT_TT_RELEASE_BASE_NAME_BYTES], sn[FT_TT_RELEASE_NAME_BYTES], an[FT_TT_RELEASE_NAME_BYTES],
        dn[FT_TT_RELEASE_NAME_BYTES];
    fs_tensor_info *info;

    snprintf(wn, sizeof wn, FT_TT_RELEASE_PREFIX "layers.%u.mlp.experts.%s_weight", layer, w2 ? "w2" : "w13");
    snprintf(sn, sizeof sn, "%s_scale", wn);
    snprintf(an, sizeof an, "%s_amax", wn);
    snprintf(dn, sizeof dn, "%s_outer_scale_denominator", wn);
    info = fs_get_info(f, wn);
    if (!info)
        return 0;
    memset(t, 0, sizeof(*t));
    t->nvfp4 = fs_has_tensor(f, an);
    t->w13 = !w2;
    if (info->ndim != 3) {
        fs_free_info(info);
        return FT_TT_RELEASE_EFORMAT;
    }
    t->experts = (uint64_t)info->shape[0];
    t->rows = (uint64_t)info->shape[1];
    t->cols = (uint64_t)info->shape[2] * (t->nvfp4 ? 2u : 1u);
    fs_free_info(info);
    t->w = fs_get_data(f, wn);
    t->scale = fs_get_data(f, sn);
    if (t->nvfp4) {
        const float *denominator = fs_get_data(f, dn);

        t->amax = fs_get_data(f, an);
        if (!denominator || !t->amax)
            return FT_TT_RELEASE_EFORMAT;
        t->denominator = denominator[0];
    }
    if (!t->w || !t->scale || t->rows % TILE || t->cols % TILE || (t->w13 && t->rows % 2u))
        return FT_TT_RELEASE_EFORMAT;
    snprintf(t->gguf, sizeof t->gguf, "blk.%u.ffn_%s_exps.weight", layer, w2 ? "down" : "gate_up");
    return 1;
}

uint32_t *ft_tt_release_row_map(const ft_tt_release_experts *t)
{
    uint32_t *map = malloc((size_t)t->rows * sizeof(uint32_t));

    if (!map)
        return NULL;
    for (uint64_t r = 0; r < t->rows; r++)
        map[r] = (uint32_t)(!t->w13 ? r : (r < t->rows / 2u ? 2u * r : 2u * (r - t->rows / 2u) + 1u));
    return map;
}

uint64_t ft_tt_release_expert_w_bytes(const ft_tt_release_experts *t)
{
    return t->rows * (t->nvfp4 ? t->cols / 2u : t->cols);
}

uint64_t ft_tt_release_expert_scale_bytes(const ft_tt_release_experts *t)
{
    return t->rows * (t->cols / (t->nvfp4 ? FT_NVFP4_GROUP_VALUES : FT_MXFP8_GROUP_VALUES));
}

float ft_tt_release_expert_t(const ft_tt_release_experts *t, uint64_t e)
{
    volatile float value = t->amax[e] / t->denominator;

    return value;
}

void ft_tt_release_t_name(const ft_tt_release_experts *t, char *out, size_t out_bytes)
{
    snprintf(out, out_bytes, "%.*s.scale", (int)(strlen(t->gguf) - strlen(".weight")), t->gguf);
}

void ft_tt_release_drop_pages(const void *data, uint64_t bytes)
{
    uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
    uintptr_t begin = ((uintptr_t)data + page - 1u) / page * page;
    uintptr_t end = ((uintptr_t)data + (uintptr_t)bytes) / page * page;

    if (end > begin)
        madvise((void *)begin, (size_t)(end - begin), MADV_DONTNEED);
}
