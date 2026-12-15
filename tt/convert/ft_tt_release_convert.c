/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_release_convert.c
 * @brief Release safetensors -> FTTW v4 with the released values kept exactly (see the header):
 *   name table, streaming writer, per-class packers, and the definition-level verify.
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 3.2).
 * @issues None
 * @todo None
 */

#define _DEFAULT_SOURCE

#include "ft_tt_release_convert.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../../safetensors/safetensors.h"
#include "../ft_tt_tilize.h"
#include "ft_mxfp8.h"
#include "ft_nvfp4.h"
#include "ft_tt_weight_convert.h"

#define TILE 32u
#define BF16_TILE_BYTES 2048u
#define NAME_BYTES 192
/** A base name leaves room for the longest suffix (`_outer_scale_denominator`, `.scale`). */
#define BASE_NAME_BYTES 128
#define PREFIX "model.llm."

/** A 2-D BF16 matmul weight: release suffix after `model.llm.layers.L.`, GGUF suffix, role. */
typedef struct {
    const char *release;
    const char *gguf;
    ft_tt_tensor_role role;
} bf16_name;

static const bf16_name LAYER_BF16[] = {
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

#define LAYER_BF16_COUNT (sizeof(LAYER_BF16) / sizeof(LAYER_BF16[0]))

/** One routed-expert tensor of the release (w13 or w2 of one layer). */
typedef struct {
    const uint8_t *w, *scale;
    const float *amax;
    float denominator;
    uint64_t experts, rows, cols; /* rows = N (out), cols = K (in), logical */
    int nvfp4, w13;
    char gguf[BASE_NAME_BYTES];
} expert_tensor;

/* ---------- the streaming writer ---------- */

typedef struct {
    FILE *out;
    uint64_t cursor;
    ft_tt_artifact_entry *directory;
    uint32_t count, capacity;
} writer;

static int writer_pad(writer *w)
{
    static const unsigned char zeros[FT_TT_ARTIFACT_ALIGNMENT];
    uint64_t pad = (FT_TT_ARTIFACT_ALIGNMENT - w->cursor % FT_TT_ARTIFACT_ALIGNMENT) % FT_TT_ARTIFACT_ALIGNMENT;

    if (pad && fwrite(zeros, 1, (size_t)pad, w->out) != pad)
        return FT_TT_RELEASE_EIO;
    w->cursor += pad;
    return FT_TT_RELEASE_OK;
}

static int writer_bytes(writer *w, const void *bytes, size_t count)
{
    if (count && fwrite(bytes, 1, count, w->out) != count)
        return FT_TT_RELEASE_EIO;
    w->cursor += count;
    return FT_TT_RELEASE_OK;
}

/** Open an entry at the current (aligned) cursor; its byte_count is set by writer_end_entry. */
static ft_tt_artifact_entry *writer_begin_entry(writer *w, const char *name, uint32_t format, uint32_t role,
                                                uint32_t layout, uint32_t n_dims, const uint64_t dims[4],
                                                uint32_t tile_rows, uint32_t tile_cols)
{
    ft_tt_artifact_entry *e;

    if (w->count == w->capacity) {
        uint32_t capacity = w->capacity ? w->capacity * 2u : 64u;
        ft_tt_artifact_entry *grown = realloc(w->directory, capacity * sizeof(*grown));

        if (!grown)
            return NULL;
        w->directory = grown;
        w->capacity = capacity;
    }
    e = &w->directory[w->count++];
    memset(e, 0, sizeof(*e));
    snprintf(e->name, sizeof(e->name), "%s", name);
    e->format = format;
    e->role = role;
    e->layout = layout;
    e->n_dims = n_dims;
    memcpy(e->dims, dims, sizeof(e->dims));
    e->tile_rows = tile_rows;
    e->tile_cols = tile_cols;
    e->data_offset = w->cursor;
    return e;
}

static int writer_end_entry(writer *w, ft_tt_artifact_entry *e)
{
    e->byte_count = w->cursor - e->data_offset;
    return writer_pad(w);
}

static int writer_finish(writer *w, ft_tt_release_report *report)
{
    ft_tt_artifact_header header;

    memset(&header, 0, sizeof(header));
    header.magic = FT_TT_ARTIFACT_MAGIC;
    header.version = FT_TT_ARTIFACT_VERSION_RELEASE;
    header.tensor_count = w->count;
    header.data_offset = FT_TT_ARTIFACT_ALIGNMENT;
    header.directory_offset = w->cursor;
    header.total_bytes = w->cursor + (uint64_t)w->count * sizeof(ft_tt_artifact_entry);
    if (writer_bytes(w, w->directory, (size_t)w->count * sizeof(ft_tt_artifact_entry)) != FT_TT_RELEASE_OK ||
        fseek(w->out, 0, SEEK_SET) != 0 || fwrite(&header, sizeof(header), 1, w->out) != 1)
        return FT_TT_RELEASE_EIO;
    report->entries = w->count;
    report->bytes = header.total_bytes;
    return FT_TT_RELEASE_OK;
}

/** Drop the pages of a consumed mmap range (whole pages inside it only). */
static void release_pages(const void *data, uint64_t bytes)
{
    uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
    uintptr_t begin = ((uintptr_t)data + page - 1u) / page * page;
    uintptr_t end = ((uintptr_t)data + (uintptr_t)bytes) / page * page;

    if (end > begin)
        madvise((void *)begin, (size_t)(end - begin), MADV_DONTNEED);
}

/* ---------- reading the release ---------- */

/** Fill `t` for layer L, kind 0 (w13) / 1 (w2). Returns 1 found, 0 absent, or a negative status. */
static int find_expert_tensor(fs_file *f, uint32_t layer, int w2, expert_tensor *t)
{
    char wn[BASE_NAME_BYTES], sn[NAME_BYTES], an[NAME_BYTES], dn[NAME_BYTES];
    fs_tensor_info *info;

    snprintf(wn, sizeof wn, PREFIX "layers.%u.mlp.experts.%s_weight", layer, w2 ? "w2" : "w13");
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

/** Row map of a w13 de-interleave (gate = even source rows first), or identity. */
static uint32_t *make_row_map(const expert_tensor *t)
{
    uint32_t *map = malloc((size_t)t->rows * sizeof(uint32_t));

    if (!map)
        return NULL;
    for (uint64_t r = 0; r < t->rows; r++)
        map[r] = (uint32_t)(!t->w13 ? r : (r < t->rows / 2u ? 2u * r : 2u * (r - t->rows / 2u) + 1u));
    return map;
}

/** Per-expert source strides (bytes): codes / values, scales. */
static uint64_t expert_w_bytes(const expert_tensor *t)
{
    return t->rows * (t->nvfp4 ? t->cols / 2u : t->cols);
}

static uint64_t expert_scale_bytes(const expert_tensor *t)
{
    return t->rows * (t->cols / (t->nvfp4 ? FT_NVFP4_GROUP_VALUES : FT_MXFP8_GROUP_VALUES));
}

/** T = amax / denominator in fp32, as the release defines it. */
static float expert_t(const expert_tensor *t, uint64_t e)
{
    volatile float value = t->amax[e] / t->denominator;

    return value;
}

/* ---------- writing one tensor class ---------- */

static int write_expert_tensor(writer *w, const expert_tensor *t, ft_tt_release_report *report)
{
    uint64_t tiles = (t->rows / TILE) * (t->cols / TILE);
    uint64_t dims[4] = {t->cols, t->rows, t->experts, 1};
    uint32_t *map = make_row_map(t);
    size_t tile_bytes = t->nvfp4 ? FT_NVFP4_TILE_BYTES : FT_MXFP8_TILE_DATA_BYTES + FT_MXFP8_TILE_SCALE_BYTES;
    unsigned char *buffer = malloc((size_t)tiles * tile_bytes);
    ft_tt_artifact_entry *e;
    int rc = FT_TT_RELEASE_ENOMEM;

    if (!map || !buffer)
        goto done;
    e = writer_begin_entry(w, t->gguf, t->nvfp4 ? FT_TT_FORMAT_NVFP4_IN : FT_TT_FORMAT_MXFP8,
                           t->w13 ? FT_TT_ROLE_EXPERT_UP : FT_TT_ROLE_EXPERT_DOWN, FT_TT_LAYOUT_MATMUL_IN, 3, dims,
                           (uint32_t)(t->cols / TILE), (uint32_t)(t->rows / TILE));
    if (!e)
        goto done;
    for (uint64_t x = 0; x < t->experts; x++) {
        const uint8_t *wx = t->w + x * expert_w_bytes(t), *sx = t->scale + x * expert_scale_bytes(t);

        rc = t->nvfp4 ? ft_nvfp4_pack_in_tiles(wx, sx, t->rows, t->cols, map, buffer)
                      : ft_mxfp8_pack_in_tiles(wx, sx, t->rows, t->cols, map, buffer,
                                               buffer + tiles * FT_MXFP8_TILE_DATA_BYTES);
        if (rc != 0) {
            fprintf(stderr, "ft_tt_release: %s expert %llu: pack refused (%d)\n", t->gguf, (unsigned long long)x, rc);
            rc = FT_TT_RELEASE_EFORMAT;
            goto done;
        }
        if (t->nvfp4) {
            rc = writer_bytes(w, buffer, (size_t)tiles * tile_bytes);
        } else { /* per tile column: its Kt data tiles, then their scales (ft_mxfp8.h) */
            uint64_t kt_n = t->cols / TILE;

            for (uint64_t nt = 0; nt < t->rows / TILE && rc == FT_TT_RELEASE_OK; nt++) {
                rc = writer_bytes(w, buffer + nt * kt_n * FT_MXFP8_TILE_DATA_BYTES, (size_t)kt_n * FT_MXFP8_TILE_DATA_BYTES);
                if (rc == FT_TT_RELEASE_OK)
                    rc = writer_bytes(w, buffer + tiles * FT_MXFP8_TILE_DATA_BYTES + nt * kt_n * FT_MXFP8_TILE_SCALE_BYTES,
                                      (size_t)kt_n * FT_MXFP8_TILE_SCALE_BYTES);
            }
        }
        if (rc != FT_TT_RELEASE_OK)
            goto done;
        release_pages(wx, expert_w_bytes(t));
        release_pages(sx, expert_scale_bytes(t));
    }
    rc = writer_end_entry(w, e);
    if (t->nvfp4)
        report->nvfp4_tensors++;
    else
        report->mxfp8_tensors++;
done:
    free(map);
    free(buffer);
    return rc;
}

static int write_t_table(writer *w, const expert_tensor *t)
{
    char name[NAME_BYTES];
    uint64_t dims[4] = {t->experts, 1, 1, 1};
    ft_tt_artifact_entry *e;
    int rc;

    snprintf(name, sizeof name, "%.*s.scale", (int)(strlen(t->gguf) - strlen(".weight")), t->gguf);
    e = writer_begin_entry(w, name, FT_TT_FORMAT_FP32, FT_TT_ROLE_UNKNOWN, FT_TT_LAYOUT_SOURCE, 1, dims, 0, 0);
    if (!e)
        return FT_TT_RELEASE_ENOMEM;
    for (uint64_t x = 0; x < t->experts; x++) {
        float value = expert_t(t, x);

        rc = writer_bytes(w, &value, sizeof(value));
        if (rc != FT_TT_RELEASE_OK)
            return rc;
    }
    return writer_end_entry(w, e);
}

/** One BF16 tile (kt, nt) of W [n x k] in the matmul layout: [k][n] = W[32nt + n][32kt + k]. */
static void bf16_nmajor_tile(const uint16_t *src, uint64_t n_rows, uint64_t k_cols, uint64_t kt, uint64_t nt,
                             uint16_t *tile)
{
    memset(tile, 0, BF16_TILE_BYTES);
    for (uint32_t n = 0; n < TILE && nt * TILE + n < n_rows; n++)
        for (uint32_t k = 0; k < TILE; k++)
            tile[ft_tt_tile_face_index(k, n)] = src[(nt * TILE + n) * k_cols + kt * TILE + k];
}

static int write_bf16_tensor(writer *w, fs_file *f, const char *release, const char *gguf, ft_tt_tensor_role role,
                             ft_tt_release_report *report)
{
    fs_tensor_info *info = fs_get_info(f, release);
    const uint16_t *src = fs_get_data(f, release);
    uint16_t tile[BF16_TILE_BYTES / 2];
    uint64_t n_rows, k_cols, dims[4];
    ft_tt_artifact_entry *e;
    int rc = FT_TT_RELEASE_OK;

    if (!info || !src || info->dtype != FS_DTYPE_BF16 || info->ndim != 2 || info->shape[1] % TILE) {
        fprintf(stderr, "ft_tt_release: %s: not a 2-D BF16 tensor with whole K tiles\n", release);
        fs_free_info(info);
        return FT_TT_RELEASE_EFORMAT;
    }
    n_rows = (uint64_t)info->shape[0];
    k_cols = (uint64_t)info->shape[1];
    fs_free_info(info);
    dims[0] = k_cols, dims[1] = n_rows, dims[2] = 1, dims[3] = 1;
    e = writer_begin_entry(w, gguf, FT_TT_FORMAT_BF16, (uint32_t)role, FT_TT_LAYOUT_MATMUL_NMAJOR, 2, dims,
                           (uint32_t)(k_cols / TILE), (uint32_t)((n_rows + TILE - 1) / TILE));
    if (!e)
        return FT_TT_RELEASE_ENOMEM;
    for (uint64_t nt = 0; nt < e->tile_cols && rc == FT_TT_RELEASE_OK; nt++)
        for (uint64_t kt = 0; kt < e->tile_rows && rc == FT_TT_RELEASE_OK; kt++) {
            bf16_nmajor_tile(src, n_rows, k_cols, kt, nt, tile);
            rc = writer_bytes(w, tile, sizeof(tile));
        }
    release_pages(src, n_rows * k_cols * 2u);
    if (rc == FT_TT_RELEASE_OK)
        rc = writer_end_entry(w, e);
    report->bf16_tensors++;
    return rc;
}

/* ---------- the conversion ---------- */

static int convert_layer(writer *w, fs_file *f, uint32_t layer, ft_tt_release_report *report)
{
    char release[NAME_BYTES], gguf[NAME_BYTES];
    int rc;

    for (size_t i = 0; i < LAYER_BF16_COUNT; i++) {
        snprintf(release, sizeof release, PREFIX "layers.%u.%s", layer, LAYER_BF16[i].release);
        snprintf(gguf, sizeof gguf, "blk.%u.%s", layer, LAYER_BF16[i].gguf);
        if (!fs_has_tensor(f, release))
            continue; /* global-only / loop-only tensors */
        rc = write_bf16_tensor(w, f, release, gguf, LAYER_BF16[i].role, report);
        if (rc != FT_TT_RELEASE_OK)
            return rc;
    }
    for (int kind = 0; kind < 2; kind++) {
        expert_tensor t;
        int found = find_expert_tensor(f, layer, kind, &t);

        if (found <= 0) {
            fprintf(stderr, "ft_tt_release: layer %u %s experts %s\n", layer, kind ? "w2" : "w13",
                    found ? "malformed" : "missing");
            return FT_TT_RELEASE_EFORMAT;
        }
        rc = write_expert_tensor(w, &t, report);
        if (rc == FT_TT_RELEASE_OK && t.nvfp4)
            rc = write_t_table(w, &t);
        if (rc != FT_TT_RELEASE_OK)
            return rc;
    }
    return FT_TT_RELEASE_OK;
}

int ft_tt_release_convert(const char *safetensors_path, uint32_t layers, const char *fttw_path,
                          ft_tt_release_report *report)
{
    static const unsigned char zeros[FT_TT_ARTIFACT_ALIGNMENT];
    writer w = {0};
    fs_file *f = NULL;
    int rc = FT_TT_RELEASE_EINVAL;

    if (!safetensors_path || !fttw_path || !report || layers == 0)
        return rc;
    memset(report, 0, sizeof(*report));
    f = fs_open(safetensors_path);
    w.out = fopen(fttw_path, "wb");
    rc = FT_TT_RELEASE_EIO;
    if (!f || !w.out || writer_bytes(&w, zeros, sizeof(zeros)) != FT_TT_RELEASE_OK)
        goto done;
    for (uint32_t layer = 0; layer < layers; layer++) {
        rc = convert_layer(&w, f, layer, report);
        if (rc != FT_TT_RELEASE_OK)
            goto done;
    }
    rc = write_bf16_tensor(&w, f, PREFIX "unembed.weight", "output.weight", FT_TT_ROLE_LM_HEAD, report);
    if (rc == FT_TT_RELEASE_OK)
        rc = writer_finish(&w, report);
done:
    if (w.out && fclose(w.out) != 0 && rc == FT_TT_RELEASE_OK)
        rc = FT_TT_RELEASE_EIO;
    if (f)
        fs_close(f);
    free(w.directory);
    return rc;
}

/* ---------- the verify: every written value against its definition ---------- */

/** Definition tables, from the format specs (not from the codec). */
typedef struct {
    double e2m1[16], e4m3[256];
} definition_tables;

static void definition_build(definition_tables *d)
{
    for (uint32_t c = 0; c < 16u; c++) {
        uint32_t e = (c >> 1) & 3u, m = c & 1u;
        double v = e == 0 ? 0.5 * m : (1.0 + 0.5 * m) * ldexp(1.0, (int)e - 1);

        d->e2m1[c] = (c & 8u) ? -v : v;
    }
    for (uint32_t b = 0; b < 256u; b++) {
        uint32_t e = (b >> 3) & 15u, m = b & 7u;
        double v = e == 0 ? (m / 8.0) * ldexp(1.0, -6) : (1.0 + m / 8.0) * ldexp(1.0, (int)e - 7);

        d->e4m3[b] = ((b & 0x7fu) == 0x7fu) ? NAN : ((b & 0x80u) ? -v : v);
    }
}

static uint32_t float_bits(float value)
{
    uint32_t bits;

    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

/** The release value of expert x, logical row `row` (after the row map), column `col`, as fp32 bits. */
static uint32_t release_value_bits(const definition_tables *d, const expert_tensor *t, uint64_t x, uint64_t src_row,
                                   uint64_t col)
{
    const uint8_t *w = t->w + x * expert_w_bytes(t), *s = t->scale + x * expert_scale_bytes(t);
    double value;
    int negative;

    if (t->nvfp4) {
        uint8_t byte = w[src_row * (t->cols / 2u) + col / 2u];
        uint32_t code = (col & 1u) ? (uint32_t)byte >> 4 : byte & 15u;

        value = d->e2m1[code] * d->e4m3[s[src_row * (t->cols / 16u) + col / 16u]];
        negative = (code & 8u) != 0;
    } else {
        uint8_t byte = w[src_row * t->cols + col];

        value = ldexp(d->e4m3[byte], (int)s[src_row * (t->cols / 32u) + col / 32u] - 127);
        negative = (byte & 0x80u) != 0;
    }
    return float_bits(value == 0.0 && negative ? -0.0f : (float)value);
}

static void verify_experts(const definition_tables *d, const expert_tensor *t, const ft_tt_artifact_entry *e,
                           const unsigned char *base, ft_tt_release_report *report)
{
    uint64_t kt_n = t->cols / TILE, nt_n = t->rows / TILE, tiles = kt_n * nt_n;
    size_t tile_bytes = t->nvfp4 ? FT_NVFP4_TILE_BYTES : FT_MXFP8_TILE_DATA_BYTES + FT_MXFP8_TILE_SCALE_BYTES;
    int shape_ok = e->format == (uint32_t)(t->nvfp4 ? FT_TT_FORMAT_NVFP4_IN : FT_TT_FORMAT_MXFP8) &&
                   e->layout == FT_TT_LAYOUT_MATMUL_IN && e->tile_rows == kt_n && e->tile_cols == nt_n &&
                   e->dims[2] == t->experts && e->byte_count == t->experts * tiles * tile_bytes;

    if (!shape_ok) {
        fprintf(stderr, "ft_tt_release verify: %s: directory entry does not match the release\n", t->gguf);
        report->value_mismatches++;
        return;
    }
    for (uint64_t x = 0; x < t->experts; x++) {
        const unsigned char *expert = base + e->data_offset + x * tiles * tile_bytes;

        for (uint64_t nt = 0; nt < nt_n; nt++)
            for (uint64_t kt = 0; kt < kt_n; kt++)
                for (uint32_t r = 0; r < TILE; r++) {
                    uint64_t out_row = nt * TILE + r;
                    uint64_t src = !t->w13 ? out_row
                                           : (out_row < t->rows / 2u ? 2u * out_row : 2u * (out_row - t->rows / 2u) + 1u);
                    uint64_t tile = nt * kt_n + kt;

                    for (uint32_t c = 0; c < TILE; c++) {
                        const unsigned char *column = expert + nt * ft_mxfp8_column_bytes(kt_n);
                        float got = t->nvfp4
                                        ? ft_nvfp4_tile_value(expert + tile * FT_NVFP4_TILE_BYTES, r, c)
                                        : ft_mxfp8_value(column[kt * FT_MXFP8_TILE_DATA_BYTES + ft_tt_tile_face_index(r, c)],
                                                         column[kt_n * FT_MXFP8_TILE_DATA_BYTES +
                                                                kt * FT_MXFP8_TILE_SCALE_BYTES + r]);

                        report->value_mismatches += float_bits(got) != release_value_bits(d, t, x, src, kt * TILE + c);
                        report->values_checked++;
                    }
                }
        release_pages(t->w + x * expert_w_bytes(t), expert_w_bytes(t));
        release_pages(t->scale + x * expert_scale_bytes(t), expert_scale_bytes(t));
    }
}

static void verify_t_table(const expert_tensor *t, const ft_tt_artifact_entry *e, const unsigned char *base,
                           ft_tt_release_report *report)
{
    if (e->format != FT_TT_FORMAT_FP32 || e->dims[0] != t->experts || e->byte_count != t->experts * 4u) {
        report->t_mismatches++;
        return;
    }
    for (uint64_t x = 0; x < t->experts; x++) {
        float got;

        memcpy(&got, base + e->data_offset + x * 4u, sizeof(got));
        report->t_mismatches += float_bits(got) != float_bits(expert_t(t, x));
    }
}

static void verify_bf16(fs_file *f, const char *release, const ft_tt_artifact_entry *e, const unsigned char *base,
                        ft_tt_release_report *report)
{
    fs_tensor_info *info = fs_get_info(f, release);
    const uint16_t *src = fs_get_data(f, release);
    uint64_t n_rows, k_cols;

    if (!info || !src || info->ndim != 2 || e->format != FT_TT_FORMAT_BF16 || e->layout != FT_TT_LAYOUT_MATMUL_NMAJOR) {
        fs_free_info(info);
        report->value_mismatches++;
        return;
    }
    n_rows = (uint64_t)info->shape[0];
    k_cols = (uint64_t)info->shape[1];
    fs_free_info(info);
    if (e->tile_rows != k_cols / TILE || e->tile_cols != (n_rows + TILE - 1) / TILE ||
        e->byte_count != (uint64_t)e->tile_rows * e->tile_cols * BF16_TILE_BYTES) {
        report->value_mismatches++;
        return;
    }
    for (uint64_t nt = 0; nt < e->tile_cols; nt++)
        for (uint64_t kt = 0; kt < e->tile_rows; kt++) {
            const unsigned char *tile = base + e->data_offset + (nt * e->tile_rows + kt) * BF16_TILE_BYTES;

            for (uint32_t n = 0; n < TILE; n++)
                for (uint32_t k = 0; k < TILE; k++) {
                    uint16_t got, want = nt * TILE + n < n_rows ? src[(nt * TILE + n) * k_cols + kt * TILE + k] : 0;

                    memcpy(&got, tile + 2u * ft_tt_tile_face_index(k, n), sizeof(got));
                    report->value_mismatches += got != want;
                    report->values_checked++;
                }
        }
    release_pages(src, n_rows * k_cols * 2u);
}

/** Find a directory entry by name. */
static const ft_tt_artifact_entry *find_entry(const ft_tt_artifact_header *h, const unsigned char *base, const char *name)
{
    const ft_tt_artifact_entry *dir = (const ft_tt_artifact_entry *)(const void *)(base + h->directory_offset);

    for (uint32_t i = 0; i < h->tensor_count; i++)
        if (strncmp(dir[i].name, name, sizeof(dir[i].name)) == 0)
            return &dir[i];
    return NULL;
}

/** Verify one layer's entries; a missing entry counts as a mismatch. */
static int verify_layer(const definition_tables *d, fs_file *f, const ft_tt_artifact_header *h,
                        const unsigned char *base, uint32_t layer, ft_tt_release_report *report)
{
    char release[NAME_BYTES], gguf[NAME_BYTES];

    for (size_t i = 0; i < LAYER_BF16_COUNT; i++) {
        const ft_tt_artifact_entry *e;

        snprintf(release, sizeof release, PREFIX "layers.%u.%s", layer, LAYER_BF16[i].release);
        snprintf(gguf, sizeof gguf, "blk.%u.%s", layer, LAYER_BF16[i].gguf);
        if (!fs_has_tensor(f, release))
            continue;
        e = find_entry(h, base, gguf);
        if (!e) {
            report->value_mismatches++;
            continue;
        }
        verify_bf16(f, release, e, base, report);
        report->bf16_tensors++;
    }
    for (int kind = 0; kind < 2; kind++) {
        expert_tensor t;
        const ft_tt_artifact_entry *e;
        char scale_name[NAME_BYTES];

        if (find_expert_tensor(f, layer, kind, &t) <= 0)
            return FT_TT_RELEASE_EFORMAT;
        e = find_entry(h, base, t.gguf);
        if (!e) {
            report->value_mismatches++;
            continue;
        }
        verify_experts(d, &t, e, base, report);
        *(t.nvfp4 ? &report->nvfp4_tensors : &report->mxfp8_tensors) += 1;
        if (!t.nvfp4)
            continue;
        snprintf(scale_name, sizeof scale_name, "%.*s.scale", (int)(strlen(t.gguf) - strlen(".weight")), t.gguf);
        e = find_entry(h, base, scale_name);
        if (!e)
            report->t_mismatches++;
        else
            verify_t_table(&t, e, base, report);
    }
    return FT_TT_RELEASE_OK;
}

/** Map a file read-only. Returns the base or NULL; *bytes receives its size. */
static const unsigned char *map_file(const char *path, size_t *bytes)
{
    struct stat st;
    int fd = open(path, O_RDONLY);
    void *base;

    if (fd < 0)
        return NULL;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(ft_tt_artifact_header)) {
        close(fd);
        return NULL;
    }
    base = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED)
        return NULL;
    *bytes = (size_t)st.st_size;
    return base;
}

int ft_tt_release_verify(const char *safetensors_path, uint32_t layers, const char *fttw_path,
                         ft_tt_release_report *report)
{
    definition_tables d;
    ft_tt_artifact_header h;
    fs_file *f = NULL;
    const unsigned char *base = NULL;
    const ft_tt_artifact_entry *head;
    size_t bytes = 0;
    int rc = FT_TT_RELEASE_EINVAL;

    if (!safetensors_path || !fttw_path || !report || layers == 0)
        return rc;
    memset(report, 0, sizeof(*report));
    definition_build(&d);
    f = fs_open(safetensors_path);
    base = map_file(fttw_path, &bytes);
    rc = FT_TT_RELEASE_EIO;
    if (!f || !base)
        goto done;
    memcpy(&h, base, sizeof(h));
    rc = FT_TT_RELEASE_EFORMAT;
    if (h.magic != FT_TT_ARTIFACT_MAGIC || h.version != FT_TT_ARTIFACT_VERSION_RELEASE || h.total_bytes != bytes ||
        h.directory_offset + (uint64_t)h.tensor_count * sizeof(ft_tt_artifact_entry) != bytes)
        goto done;
    for (uint32_t i = 0; i < h.tensor_count; i++) {
        const ft_tt_artifact_entry *e =
            (const ft_tt_artifact_entry *)(const void *)(base + h.directory_offset) + i;

        if (e->data_offset + e->byte_count > h.directory_offset)
            goto done;
    }
    report->entries = h.tensor_count;
    report->bytes = h.total_bytes;
    rc = FT_TT_RELEASE_OK;
    for (uint32_t layer = 0; layer < layers && rc == FT_TT_RELEASE_OK; layer++)
        rc = verify_layer(&d, f, &h, base, layer, report);
    head = find_entry(&h, base, "output.weight");
    if (!head)
        report->value_mismatches++;
    else
        verify_bf16(f, PREFIX "unembed.weight", head, base, report);
done:
    if (base)
        munmap((void *)base, bytes);
    if (f)
        fs_close(f);
    return rc;
}
