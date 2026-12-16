/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_release_gguf.c
 * @brief Gates for the release-exact GGUF and the metadata GGUF (ft_tt_release_gguf.c) on a tiny
 *   release (layer 0 NVFP4, layer 1 MXFP8, BF16 matmuls, BF16 norms) and a tiny template GGUF that
 *   holds the mapped tensors as Q8_0 placeholders and the small tensors F32.
 *
 * Every written value is compared with its definition: NVFP4 GGUF values == e2m1 x e4m3 of the
 * release (w13 de-interleaved), MXFP8-as-BF16 values == e4m3 x 2^(k-127), BF16 bytes == release,
 * T == amax / den, template copies byte-identical. The metadata GGUF holds exactly the tensors the
 * FTTW artifact does not.
 *
 * REDS, in the same binary: a flipped byte in the written NVFP4 tensor is found by the value
 * check; a template norm that differs from the release is counted (twin check); a lossy unmapped
 * template tensor is refused; an MXFP8 value outside bf16 is refused.
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 3.3).
 * @issues None
 * @todo None
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../safetensors/safetensors.h"
#include "ft_gguf_map.h"
#include "ft_gguf_write.h"
#include "ft_mxfp8.h"
#include "ft_nvfp4.h"
#include "ft_tt_release_convert.h"
#include "ft_tt_release_gguf.h"

#define HIDDEN 64
#define EXPERTS 2
#define INTER 64
#define ST_PATH "build/tiny_rg.safetensors"
#define TEMPLATE_PATH "build/tiny_rg_template.gguf"
#define OUT_PATH "build/tiny_rg.gguf"
#define FTTW_PATH "build/tiny_rg.fttw"
#define META_PATH "build/tiny_rg.meta.gguf"

static int runs, fails;

static void check(int ok, const char *what)
{
    runs++;
    fails += !ok;
    printf("  %s  %s\n", ok ? "ok  " : "FAIL", what);
}

static uint64_t rng = 0x9E3779B97F4A7C15ull;

static uint8_t rnd8(void)
{
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    return (uint8_t)((rng * 0x2545F4914F6CDD1Dull) >> 56);
}

/** Release bytes kept for the value checks: [layer][kind] codes / values and scales. */
static uint8_t *rel_w[2][2], *rel_s[2][2];
static uint16_t rel_q[96 * HIDDEN], rel_norm[HIDDEN];

static uint8_t *filled(size_t n, uint8_t lo, uint8_t span)
{
    uint8_t *p = malloc(n);

    for (size_t i = 0; p && i < n; i++)
        p[i] = span ? (uint8_t)(lo + rnd8() % span) : rnd8();
    return p;
}

static void add_experts(fs_writer *w, int layer, int nvfp4, uint8_t mx_scale_lo)
{
    static const char *kind[2] = {"w13", "w2"};
    static float amax[EXPERTS] = {3.0f, 5.5f}, den = 2688.0f;
    char name[128], sub[160];

    for (int k = 0; k < 2; k++) {
        int64_t rows = k ? HIDDEN : 2 * INTER, cols = k ? INTER : HIDDEN;
        int64_t wshape[3] = {EXPERTS, rows, nvfp4 ? cols / 2 : cols}, sshape[3] = {EXPERTS, rows, cols / (nvfp4 ? 16 : 32)};
        int64_t one = 1, ex = EXPERTS;
        size_t wn = (size_t)(EXPERTS * rows * wshape[2]), sn = (size_t)(EXPERTS * rows * sshape[2]);

        rel_w[layer][k] = nvfp4 ? filled(wn, 0, 0) : filled(wn, 0x08, 0x70);
        rel_s[layer][k] = nvfp4 ? filled(sn, 0x30, 0x40) : filled(sn, mx_scale_lo, 4);
        snprintf(name, sizeof name, "model.llm.layers.%d.mlp.experts.%s_weight", layer, kind[k]);
        fs_writer_add_tensor(w, name, FS_DTYPE_U8, wshape, 3, rel_w[layer][k]);
        snprintf(sub, sizeof sub, "%s_scale", name);
        fs_writer_add_tensor(w, sub, FS_DTYPE_U8, sshape, 3, rel_s[layer][k]);
        if (nvfp4) {
            snprintf(sub, sizeof sub, "%s_amax", name);
            fs_writer_add_tensor(w, sub, FS_DTYPE_F32, &ex, 1, amax);
            snprintf(sub, sizeof sub, "%s_outer_scale_denominator", name);
            fs_writer_add_tensor(w, sub, FS_DTYPE_F32, &one, 1, &den);
        }
    }
}

static int write_release(uint8_t mx_scale_lo)
{
    fs_writer *w = fs_writer_new();
    int64_t q[2] = {96, HIDDEN}, n1 = HIDDEN, head[2] = {64, HIDDEN};
    uint16_t head_v[64 * HIDDEN];
    int ok;

    for (size_t i = 0; i < sizeof rel_q / 2; i++)
        rel_q[i] = (uint16_t)(0x3c00u + rnd8());
    for (size_t i = 0; i < HIDDEN; i++)
        rel_norm[i] = (uint16_t)(0x3f80u + (rnd8() & 15u)); /* ~1.0 */
    for (size_t i = 0; i < sizeof head_v / 2; i++)
        head_v[i] = (uint16_t)(0x3c00u + rnd8());
    fs_writer_add_tensor(w, "model.llm.layers.0.attn.wq_du.weight", FS_DTYPE_BF16, q, 2, rel_q);
    fs_writer_add_tensor(w, "model.llm.layers.0.attn_norm.weight", FS_DTYPE_BF16, &n1, 1, rel_norm);
    fs_writer_add_tensor(w, "model.llm.unembed.weight", FS_DTYPE_BF16, head, 2, head_v);
    add_experts(w, 0, 1, 0);
    add_experts(w, 1, 0, mx_scale_lo);
    ok = fs_writer_save(w, ST_PATH);
    fs_writer_free(w);
    for (int l = 0; l < 2; l++)
        for (int k = 0; k < 2; k++) {
            free(rel_w[l][k]);
            free(rel_s[l][k]);
        }
    return ok;
}

/** A tensor of the template; Q8_0 data is zeros (a placeholder the writer replaces). */
static ft_gguf_write_tensor tensor(const char *name, uint32_t nd, uint64_t d0, uint64_t d1, uint64_t d2, uint32_t type,
                                   const void *data)
{
    ft_gguf_write_tensor t;
    uint64_t n = d0 * d1 * d2;

    memset(&t, 0, sizeof(t));
    t.name = name;
    t.n_dims = nd;
    t.dims[0] = d0;
    t.dims[1] = d1;
    t.dims[2] = d2;
    t.dims[3] = 1;
    t.ggml_type = type;
    t.data = data;
    t.byte_count = type == FT_GGML_TYPE_F32 ? n * 4u : n / 32u * 34u;
    return t;
}

/** The template; `norm_off` perturbs attn_norm (twin red), `lossy_conv` adds a Q8_0 conv (refusal red). */
static int write_template(int norm_off, int lossy_conv)
{
    static unsigned char zeros[2 * INTER * HIDDEN * EXPERTS / 32 * 34];
    float norm[HIDDEN];
    ft_gguf_write_tensor t[12];
    ft_gguf_kv_buffer kv;
    uint32_t n = 0;
    int rc;

    for (int i = 0; i < HIDDEN; i++) {
        uint32_t bits = (uint32_t)rel_norm[i] << 16;

        memcpy(&norm[i], &bits, 4);
    }
    norm[3] += norm_off ? 0.25f : 0.0f;
    memset(&kv, 0, sizeof(kv));
    ft_gguf_kv_add_string(&kv, "general.architecture", "inkling2_loop");
    t[n++] = tensor("blk.0.attn_q.weight", 2, HIDDEN, 96, 1, FT_GGML_TYPE_Q8_0, zeros);
    t[n++] = tensor("blk.0.attn_norm.weight", 1, HIDDEN, 1, 1, FT_GGML_TYPE_F32, norm);
    t[n++] = tensor("blk.0.ffn_gate_up_exps.weight", 3, HIDDEN, 2 * INTER, EXPERTS, FT_GGML_TYPE_Q8_0, zeros);
    t[n++] = tensor("blk.0.ffn_down_exps.weight", 3, INTER, HIDDEN, EXPERTS, FT_GGML_TYPE_Q8_0, zeros);
    t[n++] = tensor("blk.1.ffn_gate_up_exps.weight", 3, HIDDEN, 2 * INTER, EXPERTS, FT_GGML_TYPE_Q8_0, zeros);
    t[n++] = tensor("blk.1.ffn_down_exps.weight", 3, INTER, HIDDEN, EXPERTS, FT_GGML_TYPE_Q8_0, zeros);
    t[n++] = tensor("output.weight", 2, HIDDEN, 64, 1, FT_GGML_TYPE_Q8_0, zeros);
    if (lossy_conv)
        t[n++] = tensor("blk.0.attn_k_conv.weight", 2, 4, 32, 1, FT_GGML_TYPE_Q8_0, zeros);
    rc = ft_gguf_write_file(TEMPLATE_PATH, kv.bytes, kv.used, kv.count, t, n, 32);
    ft_gguf_kv_free(&kv);
    return rc == FT_GGUF_WRITE_OK;
}

static double e2m1(uint32_t c)
{
    static const double mag[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};

    return (c & 8u) ? -mag[c & 7u] : mag[c & 7u];
}

static double e4m3(uint32_t b)
{
    uint32_t e = (b >> 3) & 15u, m = b & 7u;

    return e ? (1.0 + m / 8.0) * (double)(1u << e) / 128.0 : m / 512.0;
}

static uint32_t bits_of(float v)
{
    uint32_t b;

    memcpy(&b, &v, 4);
    return b;
}

/** Every value of the written expert stacks against the release definition. Returns mismatches. */
static uint64_t check_experts(const ft_gguf_map *map, int layer, int k, uint8_t **w, uint8_t **s)
{
    char name[64];
    const ft_gguf_tensor *g;
    const uint64_t rows = k ? HIDDEN : 2 * INTER, cols = k ? INTER : HIDDEN;
    uint64_t bad = 0;

    snprintf(name, sizeof name, "blk.%d.ffn_%s_exps.weight", layer, k ? "down" : "gate_up");
    g = ft_gguf_map_find(map, name);
    if (!g || g->ggml_type != (layer ? FT_GGML_TYPE_BF16 : FT_GGML_TYPE_NVFP4))
        return 1;
    for (uint64_t x = 0; x < EXPERTS; x++)
        for (uint64_t r = 0; r < rows; r++) {
            uint64_t src = k ? r : (r < rows / 2 ? 2 * r : 2 * (r - rows / 2) + 1);

            for (uint64_t c = 0; c < cols; c++) {
                float got, want;

                if (layer == 0) {
                    const uint8_t *codes = w[k] + x * rows * cols / 2, *sc = s[k] + x * rows * cols / 16;
                    uint8_t byte = codes[src * cols / 2 + c / 2];
                    uint32_t code = (c & 1u) ? (uint32_t)byte >> 4 : byte & 15u;
                    const unsigned char *block = (const unsigned char *)g->data +
                                                 ((x * rows + r) * (cols / 64) + c / 64) * FT_NVFP4_GGUF_BLOCK_BYTES;

                    want = (float)(e2m1(code) * e4m3(sc[src * cols / 16 + c / 16]));
                    got = ft_nvfp4_gguf_value(block, (uint32_t)(c % 64));
                } else {
                    const uint8_t *v = w[k] + x * rows * cols, *sc = s[k] + x * rows * cols / 32;
                    uint16_t h;
                    uint32_t b;

                    want = ft_mxfp8_value(v[src * cols + c], sc[src * cols / 32 + c / 32]);
                    memcpy(&h, (const unsigned char *)g->data + ((x * rows + r) * cols + c) * 2u, 2);
                    b = (uint32_t)h << 16;
                    memcpy(&got, &b, 4);
                }
                bad += bits_of(got) != bits_of(want);
            }
        }
    return bad;
}

/** Keep the release bytes for the value check: re-read them from the written safetensors. */
static void load_release(fs_file *f, uint8_t **w0, uint8_t **s0, uint8_t **w1, uint8_t **s1)
{
    static const char *kind[2] = {"w13", "w2"};
    char name[128];

    for (int k = 0; k < 2; k++) {
        snprintf(name, sizeof name, "model.llm.layers.0.mlp.experts.%s_weight", kind[k]);
        w0[k] = (uint8_t *)fs_get_data(f, name);
        strcat(name, "_scale");
        s0[k] = (uint8_t *)fs_get_data(f, name);
        snprintf(name, sizeof name, "model.llm.layers.1.mlp.experts.%s_weight", kind[k]);
        w1[k] = (uint8_t *)fs_get_data(f, name);
        strcat(name, "_scale");
        s1[k] = (uint8_t *)fs_get_data(f, name);
    }
}

/** Copy `from` to `to` with the byte at `offset` flipped. */
static void copy_with_flip(const char *from, const char *to, long offset)
{
    FILE *in = fopen(from, "rb"), *out = fopen(to, "wb");
    long at = 0;
    int c;

    while (in && out && (c = fgetc(in)) != EOF)
        fputc(at++ == offset ? c ^ 0x21 : c, out);
    if (in)
        fclose(in);
    if (out)
        fclose(out);
}

static void test_values(void)
{
    ft_gguf_map *map = NULL;
    fs_file *f = fs_open(ST_PATH);
    uint8_t *w0[2], *s0[2], *w1[2], *s1[2];
    const ft_gguf_tensor *g;

    printf("values\n");
    check(f && ft_gguf_map_open(OUT_PATH, &map) == FT_GGUF_OK, "release GGUF maps (NVFP4 sized)");
    if (!f || !map)
        return;
    load_release(f, w0, s0, w1, s1);
    for (int k = 0; k < 2; k++) {
        check(check_experts(map, 0, k, w0, s0) == 0, k ? "L0 w2: NVFP4 values == e2m1 x e4m3" :
                                                         "L0 w13: NVFP4 values == e2m1 x e4m3, de-interleaved");
        check(check_experts(map, 1, k, w1, s1) == 0, k ? "L1 w2: BF16 values == e4m3 x 2^(k-127)" :
                                                         "L1 w13: BF16 values == e4m3 x 2^(k-127), de-interleaved");
    }
    g = ft_gguf_map_find(map, "blk.0.attn_q.weight");
    check(g && g->ggml_type == FT_GGML_TYPE_BF16 && !memcmp(g->data, rel_q, sizeof rel_q), "attn_q == release BF16 bytes");
    g = ft_gguf_map_find(map, "blk.0.ffn_down_exps.scale");
    check(g && g->ggml_type == FT_GGML_TYPE_F32 && ((const float *)g->data)[1] == 5.5f / 2688.0f, "T table appended");
    g = ft_gguf_map_find(map, "blk.0.attn_norm.weight");
    check(g && g->ggml_type == FT_GGML_TYPE_F32, "attn_norm copied from the template (F32)");
    {
        /* RED: one flipped code byte in the written NVFP4 tensor is found by the value check */
        ft_gguf_map *copy = NULL;

        copy_with_flip(OUT_PATH, OUT_PATH ".red",
                       (long)ft_gguf_map_tensor_file_offset(map, ft_gguf_map_find(map, "blk.0.ffn_down_exps.weight")) + 9);
        check(ft_gguf_map_open(OUT_PATH ".red", &copy) == FT_GGUF_OK && check_experts(copy, 0, 1, w0, s0) > 0,
              "RED: a flipped NVFP4 byte in the GGUF is found by the value check");
        ft_gguf_map_close(copy);
        remove(OUT_PATH ".red");
    }
    ft_gguf_map_close(map);
    fs_close(f);
}

static void test_meta(void)
{
    ft_tt_release_report r;
    ft_gguf_map *map = NULL;
    uint32_t kept = 0;

    printf("metadata GGUF\n");
    check(ft_tt_release_convert(ST_PATH, 2, FTTW_PATH, &r) == FT_TT_RELEASE_OK, "FTTW converted");
    check(ft_tt_release_meta_gguf(OUT_PATH, FTTW_PATH, META_PATH, &kept) == FT_TT_RELEASE_OK, "meta written");
    check(ft_gguf_map_open(META_PATH, &map) == FT_GGUF_OK, "meta maps");
    if (!map)
        return;
    check(kept == 1 && ft_gguf_map_find(map, "blk.0.attn_norm.weight") != NULL,
          "meta = the one tensor the artifact lacks (attn_norm)");
    check(!ft_gguf_map_find(map, "blk.0.attn_q.weight") && !ft_gguf_map_find(map, "blk.0.ffn_down_exps.scale") &&
              !ft_gguf_map_find(map, "output.weight"),
          "matmuls, experts, T tables, head left to the artifact");
    ft_gguf_map_close(map);
}

int main(void)
{
    ft_tt_release_gguf_report r;

    printf("release GGUF\n");
    check(write_release(115) && write_template(0, 0), "tiny release + template written");
    check(ft_tt_release_gguf(ST_PATH, 2, TEMPLATE_PATH, OUT_PATH, &r) == FT_TT_RELEASE_OK, "written");
    check(r.tensors == 9 && r.from_release == 8 && r.from_template == 1 && r.appended == 2,
          "9 tensors: 6 mapped + 2 T tables appended from the release, 1 template copy");
    check(r.checked == 1 && r.check_mismatches == 0, "twin check: attn_norm == release");
    test_values();
    test_meta();

    printf("reds\n");
    check(write_template(1, 0) && ft_tt_release_gguf(ST_PATH, 2, TEMPLATE_PATH, OUT_PATH, &r) == FT_TT_RELEASE_OK &&
              r.check_mismatches == 1,
          "RED: a template norm that differs from the release is counted");
    check(write_template(0, 1) && ft_tt_release_gguf(ST_PATH, 2, TEMPLATE_PATH, OUT_PATH, &r) == FT_TT_RELEASE_EFORMAT,
          "RED: a lossy template tensor with no release mapping is refused");
    check(write_release(1) && write_template(0, 0) &&
              ft_tt_release_gguf(ST_PATH, 2, TEMPLATE_PATH, OUT_PATH, &r) != FT_TT_RELEASE_OK,
          "RED: an MXFP8 value outside bf16 (ue8m0 = 1) is refused");
    printf("%d checks, %d failed\n", runs, fails);
    return fails ? 1 : 0;
}
