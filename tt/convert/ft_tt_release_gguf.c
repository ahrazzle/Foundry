/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_release_gguf.c
 * @brief The release-exact GGUF and the artifact's metadata GGUF (ft_tt_release_gguf.h): a plan
 *   per template tensor (release BF16, release experts, T table or template copy), the streamed
 *   expert repacks, the twin check, and the directory-driven metadata copy.
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 3.3).
 * @issues None
 * @todo None
 */

#define _DEFAULT_SOURCE

#include "ft_tt_release_gguf.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "ft_gguf_dequant.h"
#include "ft_gguf_map.h"
#include "ft_gguf_write.h"
#include "ft_mxfp8.h"
#include "ft_nvfp4.h"
#include "ft_tt_release_convert.h"
#include "ft_tt_release_names.h"
#include "ft_tt_weight_convert.h"

#define PREFIX FT_TT_RELEASE_PREFIX
#define NAME_BYTES FT_TT_RELEASE_NAME_BYTES

/** Where one written tensor's bytes come from. */
typedef enum { SRC_TEMPLATE, SRC_BF16, SRC_EXPERTS, SRC_T } source_kind;

typedef struct {
    source_kind kind;
    ft_tt_release_experts experts; /* SRC_EXPERTS, SRC_T */
    char name[NAME_BYTES];         /* SRC_T appended (the template has no such tensor) */
} source;

/* ---------- names ---------- */

/** The release twin of a 2-D BF16 template tensor, or 0 when it has none. */
static int bf16_twin(const char *gguf, char *release, size_t bytes)
{
    unsigned layer;
    int used = 0;

    if (!strcmp(gguf, "token_embd.weight"))
        return snprintf(release, bytes, PREFIX "embed.weight"), 1;
    if (!strcmp(gguf, "output.weight"))
        return snprintf(release, bytes, PREFIX "unembed.weight"), 1;
    if (sscanf(gguf, "blk.%u.%n", &layer, &used) != 1 || used == 0)
        return 0;
    for (size_t i = 0; i < FT_TT_RELEASE_LAYER_BF16_COUNT; i++)
        if (!strcmp(gguf + used, FT_TT_RELEASE_LAYER_BF16[i].gguf))
            return snprintf(release, bytes, PREFIX "layers.%u.%s", layer, FT_TT_RELEASE_LAYER_BF16[i].release), 1;
    return 0;
}

/** blk.L.ffn_{gate_up,down}_exps.{weight,scale}: 1 with layer / w2 / is_scale, else 0. */
static int expert_name(const char *gguf, uint32_t *layer, int *w2, int *is_scale)
{
    static const char *suffix[4] = {"ffn_gate_up_exps.weight", "ffn_down_exps.weight", "ffn_gate_up_exps.scale",
                                    "ffn_down_exps.scale"};
    unsigned l;
    int used = 0;

    if (sscanf(gguf, "blk.%u.%n", &l, &used) != 1 || used == 0)
        return 0;
    for (int i = 0; i < 4; i++)
        if (!strcmp(gguf + used, suffix[i])) {
            *layer = l;
            *w2 = i & 1;
            *is_scale = i >= 2;
            return 1;
        }
    return 0;
}

/** A template tensor's release twin for the value check (llama.cpp name -> release name), or 0. */
static int check_twin(const char *gguf, char *release, size_t bytes)
{
    static const char *pairs[][2] = {
        {"attn_norm.weight", "attn_norm.weight"},        {"ffn_norm.weight", "mlp_norm.weight"},
        {"attn_q_inp_norm.weight", "q_input_norm.weight"}, {"attn_k_inp_norm.weight", "k_input_norm.weight"},
        {"attn_v_inp_norm.weight", "v_input_norm.weight"}, {"exp_probs_b.bias", "mlp.gate.bias"},
    };
    unsigned layer;
    int used = 0;

    if (!strcmp(gguf, "token_embd_norm.weight"))
        return snprintf(release, bytes, PREFIX "embed_norm.weight"), 1;
    if (!strcmp(gguf, "output_norm.weight"))
        return snprintf(release, bytes, PREFIX "norm.weight"), 1;
    if (!strcmp(gguf, "output_res_query.weight"))
        return snprintf(release, bytes, PREFIX "attn_res.output_query"), 1;
    if (sscanf(gguf, "blk.%u.%n", &layer, &used) != 1 || used == 0)
        return 0;
    if (!strcmp(gguf + used, "ffn_res_query.weight"))
        return snprintf(release, bytes, PREFIX "attn_res.mlp_queries.%u", layer), 1;
    if (!strcmp(gguf + used, "attn_res_query.weight") && layer > 0) /* layer 0 has none */
        return snprintf(release, bytes, PREFIX "attn_res.attn_queries.%u", layer - 1u), 1;
    for (size_t i = 0; i < sizeof(pairs) / sizeof(pairs[0]); i++)
        if (!strcmp(gguf + used, pairs[i][0]))
            return snprintf(release, bytes, PREFIX "layers.%u.%s", layer, pairs[i][1]), 1;
    return 0;
}

/* ---------- streamed expert bytes ---------- */

/** One MXFP8 expert's rows (row-mapped) as BF16: every value is exact in bf16 or refused. */
static int mxfp8_expert_bf16(const ft_tt_release_experts *t, uint64_t x, const uint32_t *map, uint16_t *row,
                             FILE *out)
{
    const uint8_t *w = t->w + x * ft_tt_release_expert_w_bytes(t);
    const uint8_t *s = t->scale + x * ft_tt_release_expert_scale_bytes(t);

    for (uint64_t r = 0; r < t->rows; r++) {
        const uint64_t src = map[r];

        for (uint64_t c = 0; c < t->cols; c++) {
            float value = ft_mxfp8_value(w[src * t->cols + c], s[src * (t->cols / FT_MXFP8_GROUP_VALUES) + c / 32u]);
            uint32_t bits;

            memcpy(&bits, &value, sizeof(bits));
            if ((bits & 0xffffu) || ((bits & 0x7f800000u) == 0u && (bits & 0x7fffffffu)) ||
                (bits & 0x7f800000u) == 0x7f800000u) {
                fprintf(stderr, "ft_tt_release_gguf: %s expert %llu: a value not exact in bf16\n", t->gguf,
                        (unsigned long long)x);
                return -1;
            }
            row[c] = (uint16_t)(bits >> 16);
        }
        if (fwrite(row, 2u, (size_t)t->cols, out) != (size_t)t->cols)
            return -1;
    }
    return 0;
}

/** fill: every expert of a stack, NVFP4 as GGML NVFP4 rows, MXFP8 as BF16 rows. */
static int fill_experts(void *user, FILE *out)
{
    const ft_tt_release_experts *t = &((const source *)user)->experts;
    const size_t nv_bytes = (size_t)(t->rows * (t->cols / FT_NVFP4_GGUF_BLOCK_VALUES) * FT_NVFP4_GGUF_BLOCK_BYTES);
    uint32_t *map = ft_tt_release_row_map(t);
    void *buffer = malloc(t->nvfp4 ? nv_bytes : (size_t)t->cols * 2u);
    int rc = map && buffer ? 0 : -1;

    for (uint64_t x = 0; x < t->experts && rc == 0; x++) {
        const uint8_t *w = t->w + x * ft_tt_release_expert_w_bytes(t);
        const uint8_t *s = t->scale + x * ft_tt_release_expert_scale_bytes(t);

        if (t->nvfp4)
            rc = ft_nvfp4_pack_gguf_rows(w, s, t->rows, t->cols, map, buffer) == FT_NVFP4_OK &&
                         fwrite(buffer, 1, nv_bytes, out) == nv_bytes ? 0 : -1;
        else
            rc = mxfp8_expert_bf16(t, x, map, buffer, out);
        ft_tt_release_drop_pages(w, ft_tt_release_expert_w_bytes(t));
        ft_tt_release_drop_pages(s, ft_tt_release_expert_scale_bytes(t));
    }
    free(map);
    free(buffer);
    return rc;
}

/** fill: the T table of an NVFP4 stack. */
static int fill_t(void *user, FILE *out)
{
    const ft_tt_release_experts *t = &((const source *)user)->experts;

    for (uint64_t x = 0; x < t->experts; x++) {
        float value = ft_tt_release_expert_t(t, x);

        if (fwrite(&value, sizeof(value), 1, out) != 1)
            return -1;
    }
    return 0;
}

/* ---------- planning one template tensor ---------- */

static uint64_t info_numel(const fs_tensor_info *info)
{
    uint64_t n = 1;

    for (int d = 0; d < info->ndim; d++)
        n *= (uint64_t)info->shape[d];
    return n;
}

static int dims_are(const ft_gguf_tensor *g, uint32_t n_dims, uint64_t d0, uint64_t d1, uint64_t d2)
{
    return g->n_dims == n_dims && g->dims[0] == d0 && (n_dims < 2 || g->dims[1] == d1) && (n_dims < 3 || g->dims[2] == d2);
}

/** Point `w` at the release BF16 twin `release` of template tensor `g`. */
static int plan_bf16(fs_file *f, const char *release, const ft_gguf_tensor *g, ft_gguf_write_tensor *w)
{
    fs_tensor_info *info = fs_get_info(f, release);
    int ok = info && info->dtype == FS_DTYPE_BF16 && info->ndim == 2 &&
             dims_are(g, 2, (uint64_t)info->shape[1], (uint64_t)info->shape[0], 1);

    if (ok) {
        w->ggml_type = FT_GGML_TYPE_BF16;
        w->data = fs_get_data(f, release);
        w->byte_count = (uint64_t)info->shape[0] * (uint64_t)info->shape[1] * 2u;
    }
    fs_free_info(info);
    if (!ok || !w->data)
        fprintf(stderr, "ft_tt_release_gguf: %s: release %s is not a BF16 [%llu x %llu]\n", g->name, release,
                (unsigned long long)g->dims[1], (unsigned long long)g->dims[0]);
    return ok && w->data ? FT_TT_RELEASE_OK : FT_TT_RELEASE_EFORMAT;
}

/** An expert stack or its T table. */
static int plan_experts(fs_file *f, const ft_gguf_tensor *g, uint32_t layer, int w2, int is_scale, source *src,
                        ft_gguf_write_tensor *w)
{
    ft_tt_release_experts *t = &src->experts;

    if (ft_tt_release_find_experts(f, layer, w2, t) != 1 || (is_scale && !t->nvfp4) ||
        !(is_scale ? dims_are(g, 1, t->experts, 1, 1) : dims_are(g, 3, t->cols, t->rows, t->experts)) ||
        (!is_scale && t->nvfp4 && t->cols % FT_NVFP4_GGUF_BLOCK_VALUES)) {
        fprintf(stderr, "ft_tt_release_gguf: %s: no matching release expert tensor\n", g->name);
        return FT_TT_RELEASE_EFORMAT;
    }
    src->kind = is_scale ? SRC_T : SRC_EXPERTS;
    w->fill = is_scale ? fill_t : fill_experts;
    w->user = src;
    if (is_scale) {
        w->ggml_type = FT_GGML_TYPE_F32;
        w->byte_count = t->experts * 4u;
    } else if (t->nvfp4) {
        w->ggml_type = FT_GGML_TYPE_NVFP4;
        w->byte_count = t->experts * t->rows * (t->cols / FT_NVFP4_GGUF_BLOCK_VALUES) * FT_NVFP4_GGUF_BLOCK_BYTES;
    } else {
        w->ggml_type = FT_GGML_TYPE_BF16;
        w->byte_count = t->experts * t->rows * t->cols * 2u;
    }
    return FT_TT_RELEASE_OK;
}

/** Template copy: exact types only; then the twin check when there is one. */
static int plan_template(fs_file *f, const ft_gguf_tensor *g, ft_gguf_write_tensor *w,
                         ft_tt_release_gguf_report *report)
{
    char release[NAME_BYTES];
    uint64_t numel = g->dims[0] * g->dims[1] * g->dims[2] * g->dims[3];

    if (g->ggml_type != FT_GGML_TYPE_F32 && g->ggml_type != FT_GGML_TYPE_F16 && g->ggml_type != FT_GGML_TYPE_BF16) {
        fprintf(stderr, "ft_tt_release_gguf: %s is %s in the template and has no release mapping\n", g->name,
                ft_gguf_type_name(g->ggml_type));
        return FT_TT_RELEASE_EFORMAT;
    }
    w->ggml_type = g->ggml_type;
    w->data = g->data;
    w->byte_count = g->byte_count;
    report->from_template++;
    if (check_twin(g->name, release, sizeof release)) {
        fs_tensor_info *info = fs_get_info(f, release);
        const void *rel = fs_get_data(f, release);
        float *a = malloc((size_t)numel * sizeof(float)), *b = malloc((size_t)numel * sizeof(float));
        int same = info && rel && a && b && info_numel(info) == numel &&
                   (info->dtype == FS_DTYPE_BF16 || info->dtype == FS_DTYPE_F32) &&
                   ft_gguf_dequant_to_float(g->ggml_type, g->data, numel, a) == 0 &&
                   ft_gguf_dequant_to_float(info->dtype == FS_DTYPE_BF16 ? FT_GGML_TYPE_BF16 : FT_GGML_TYPE_F32, rel,
                                            numel, b) == 0 &&
                   memcmp(a, b, (size_t)numel * sizeof(float)) == 0;

        report->checked++;
        if (!same) {
            report->check_mismatches++;
            fprintf(stderr, "ft_tt_release_gguf: CHECK %s differs from release %s\n", g->name, release);
        }
        fs_free_info(info);
        free(a);
        free(b);
    }
    return FT_TT_RELEASE_OK;
}

/** 1 when layer L's stack is MXFP8 in the release (it has no T). */
static int mxfp8_layer(fs_file *f, uint32_t layer, int w2)
{
    ft_tt_release_experts t;

    return ft_tt_release_find_experts(f, layer, w2, &t) == 1 && !t.nvfp4;
}

/** A template `.scale` of an MXFP8 stack: copied when every value is 1 (a no-op T), else refused. */
static int plan_unit_scale(const ft_gguf_tensor *g, ft_gguf_write_tensor *w, ft_tt_release_gguf_report *report)
{
    const float *v = g->data;
    int ones = g->ggml_type == FT_GGML_TYPE_F32 && g->n_dims == 1;

    for (uint64_t i = 0; ones && i < g->dims[0]; i++)
        ones = v[i] == 1.0f;
    if (!ones) {
        fprintf(stderr, "ft_tt_release_gguf: %s: the release has no T for this MXFP8 stack, the template's is "
                        "not all 1\n", g->name);
        return FT_TT_RELEASE_EFORMAT;
    }
    w->ggml_type = g->ggml_type;
    w->data = g->data;
    w->byte_count = g->byte_count;
    report->from_template++;
    return FT_TT_RELEASE_OK;
}

static int plan_tensor(fs_file *f, const ft_gguf_tensor *g, source *src, ft_gguf_write_tensor *w,
                       ft_tt_release_gguf_report *report)
{
    char release[NAME_BYTES];
    uint32_t layer;
    int w2, is_scale, rc;

    memset(w, 0, sizeof(*w));
    w->name = g->name;
    w->n_dims = g->n_dims;
    memcpy(w->dims, g->dims, sizeof(w->dims));
    src->kind = SRC_TEMPLATE;
    if (expert_name(g->name, &layer, &w2, &is_scale) && is_scale && mxfp8_layer(f, layer, w2))
        return plan_unit_scale(g, w, report);
    if (expert_name(g->name, &layer, &w2, &is_scale))
        rc = plan_experts(f, g, layer, w2, is_scale, src, w);
    else if (bf16_twin(g->name, release, sizeof release) && fs_has_tensor(f, release))
        rc = plan_bf16(f, release, g, w);
    else
        return plan_template(f, g, w, report);
    report->from_release += rc == FT_TT_RELEASE_OK;
    return rc;
}

/** The T tables of NVFP4 layers the template does not list, appended at the end. */
static uint32_t append_t_tables(fs_file *f, uint32_t layers, const ft_gguf_map *map, source *src,
                                ft_gguf_write_tensor *w)
{
    uint32_t added = 0;

    for (uint32_t layer = 0; layer < layers; layer++)
        for (int w2 = 0; w2 < 2; w2++) {
            source *s = &src[added];

            if (ft_tt_release_find_experts(f, layer, w2, &s->experts) != 1 || !s->experts.nvfp4)
                continue;
            ft_tt_release_t_name(&s->experts, s->name, sizeof s->name);
            if (ft_gguf_map_find(map, s->name))
                continue;
            s->kind = SRC_T;
            memset(&w[added], 0, sizeof(w[added]));
            w[added].name = s->name;
            w[added].n_dims = 1;
            w[added].dims[0] = s->experts.experts;
            w[added].dims[1] = w[added].dims[2] = w[added].dims[3] = 1;
            w[added].ggml_type = FT_GGML_TYPE_F32;
            w[added].byte_count = s->experts.experts * 4u;
            w[added].fill = fill_t;
            w[added].user = s;
            added++;
        }
    return added;
}

static int write_from_map(const char *path, const ft_gguf_map *map, const ft_gguf_write_tensor *w, uint32_t count)
{
    const void *kv;
    uint64_t kv_bytes, kv_count;

    if (ft_gguf_map_metadata_raw(map, &kv, &kv_bytes, &kv_count) != FT_GGUF_OK)
        return FT_TT_RELEASE_EFORMAT;
    return ft_gguf_write_file(path, kv, kv_bytes, kv_count, w, count, ft_gguf_map_alignment(map)) == FT_GGUF_WRITE_OK
               ? FT_TT_RELEASE_OK
               : FT_TT_RELEASE_EIO;
}

int ft_tt_release_gguf(const char *safetensors_path, uint32_t layers, const char *template_gguf,
                       const char *gguf_out, ft_tt_release_gguf_report *report)
{
    ft_gguf_map *map = NULL;
    fs_file *f = NULL;
    ft_gguf_write_tensor *w = NULL;
    source *src = NULL;
    uint32_t count = 0, n;
    int rc = FT_TT_RELEASE_EINVAL;

    if (!safetensors_path || !template_gguf || !gguf_out || !report || layers == 0)
        return rc;
    memset(report, 0, sizeof(*report));
    rc = FT_TT_RELEASE_EIO;
    f = fs_open(safetensors_path);
    if (!f || ft_gguf_map_open(template_gguf, &map) != FT_GGUF_OK)
        goto done;
    n = ft_gguf_map_tensor_count(map);
    w = calloc((size_t)n + 2u * layers, sizeof(*w));
    src = calloc((size_t)n + 2u * layers, sizeof(*src));
    rc = FT_TT_RELEASE_ENOMEM;
    if (!w || !src)
        goto done;
    for (count = 0; count < n; count++) {
        rc = plan_tensor(f, ft_gguf_map_tensor(map, count), &src[count], &w[count], report);
        if (rc != FT_TT_RELEASE_OK)
            goto done;
    }
    report->appended = append_t_tables(f, layers, map, src + count, w + count);
    report->from_release += report->appended;
    count += report->appended;
    rc = write_from_map(gguf_out, map, w, count);
    if (rc == FT_TT_RELEASE_OK) {
        FILE *check = fopen(gguf_out, "rb");

        report->tensors = count;
        if (check && fseek(check, 0, SEEK_END) == 0)
            report->bytes = (uint64_t)ftell(check);
        if (check)
            fclose(check);
    }
done:
    free(w);
    free(src);
    ft_gguf_map_close(map);
    if (f)
        fs_close(f);
    return rc;
}

/** The artifact's directory (caller frees); NULL on a file that is not an FTTW. */
static ft_tt_artifact_entry *read_directory(const char *fttw_path, uint32_t *count)
{
    ft_tt_artifact_header h;
    ft_tt_artifact_entry *dir = NULL;
    int fd = open(fttw_path, O_RDONLY);

    if (fd >= 0 && pread(fd, &h, sizeof(h), 0) == (ssize_t)sizeof(h) && h.magic == FT_TT_ARTIFACT_MAGIC &&
        h.version >= FT_TT_ARTIFACT_VERSION_MIN && h.version <= FT_TT_ARTIFACT_VERSION_MAX) {
        size_t bytes = (size_t)h.tensor_count * sizeof(*dir);

        dir = malloc(bytes ? bytes : 1u);
        if (dir && pread(fd, dir, bytes, (off_t)h.directory_offset) != (ssize_t)bytes) {
            free(dir);
            dir = NULL;
        }
        *count = h.tensor_count;
    }
    if (fd >= 0)
        close(fd);
    return dir;
}

int ft_tt_release_meta_gguf(const char *gguf_path, const char *fttw_path, const char *meta_out, uint32_t *kept)
{
    ft_gguf_map *map = NULL;
    ft_gguf_write_tensor *w = NULL;
    ft_tt_artifact_entry *dir;
    uint32_t entries = 0, count = 0;
    int rc = FT_TT_RELEASE_EIO;

    if (!gguf_path || !fttw_path || !meta_out)
        return FT_TT_RELEASE_EINVAL;
    dir = read_directory(fttw_path, &entries);
    if (!dir || ft_gguf_map_open(gguf_path, &map) != FT_GGUF_OK)
        goto done;
    rc = FT_TT_RELEASE_ENOMEM;
    if (!(w = calloc((size_t)ft_gguf_map_tensor_count(map) + 1u, sizeof(*w))))
        goto done;
    for (uint32_t i = 0; i < ft_gguf_map_tensor_count(map); i++) {
        const ft_gguf_tensor *g = ft_gguf_map_tensor(map, i);
        int in_artifact = 0;

        for (uint32_t e = 0; e < entries && !in_artifact; e++)
            in_artifact = strncmp(dir[e].name, g->name, sizeof(dir[e].name)) == 0;
        if (in_artifact)
            continue;
        w[count].name = g->name;
        w[count].n_dims = g->n_dims;
        memcpy(w[count].dims, g->dims, sizeof(w[count].dims));
        w[count].ggml_type = g->ggml_type;
        w[count].data = g->data;
        w[count].byte_count = g->byte_count;
        count++;
    }
    rc = write_from_map(meta_out, map, w, count);
    if (kept)
        *kept = count;
done:
    free(w);
    free(dir);
    ft_gguf_map_close(map);
    return rc;
}
