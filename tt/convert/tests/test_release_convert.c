/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_release_convert.c
 * @brief Gates for the release converter (ft_tt_release_convert.c) on a tiny release-shaped
 *   safetensors written here: one NVFP4 layer, one MXFP8 layer, BF16 matmul weights (one whose
 *   N is not whole tiles). Convert, verify (0 mismatches over every value), spot-check the w13
 *   de-interleave and the T table by hand, and the directory shapes.
 *
 * REDS, in the same binary: one flipped byte in an NVFP4 tile, in an MXFP8 scale, in a T and in
 * a BF16 tile must each be found by the verify.
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 3.2).
 * @issues None
 * @todo None
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../safetensors/safetensors.h"
#include "ft_nvfp4.h"
#include "ft_tt_release_convert.h"
#include "ft_tt_weight_convert.h"

#define HIDDEN 64
#define EXPERTS 2
#define INTER 32
#define ST_PATH "build/tiny_release.safetensors"
#define FTTW_PATH "build/tiny_release.fttw"

static int runs, fails;

static void check(int ok, const char *what)
{
    runs++;
    fails += !ok;
    printf("  %s  %s\n", ok ? "ok  " : "FAIL", what);
}

static uint64_t rng = 0x243F6A8885A308D3ull;

static uint8_t rnd8(void)
{
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    return (uint8_t)((rng * 0x2545F4914F6CDD1Dull) >> 56);
}

static void *filled(size_t n, uint8_t lo, uint8_t span)
{
    uint8_t *p = malloc(n);

    for (size_t i = 0; p && i < n; i++)
        p[i] = span ? (uint8_t)(lo + rnd8() % span) : rnd8();
    return p;
}

static uint8_t nv13_codes[EXPERTS * 2 * INTER * HIDDEN / 2], nv13_scales[EXPERTS * 2 * INTER * HIDDEN / 16];

static void add_bf16(fs_writer *w, const char *name, int64_t rows, int64_t cols)
{
    int64_t shape[2] = {rows, cols};
    uint16_t *v = malloc((size_t)(rows * cols) * 2u);

    for (int64_t i = 0; i < rows * cols; i++)
        v[i] = (uint16_t)(0x3c00u + rnd8());
    fs_writer_add_tensor(w, name, FS_DTYPE_BF16, shape, 2, v);
    free(v);
}

static void add_experts(fs_writer *w, int layer, int nvfp4)
{
    static const char *kind[2] = {"w13", "w2"};
    char name[128], sub[160];
    float amax[EXPERTS] = {3.0f, 5.5f}, den = 2688.0f;

    for (int k = 0; k < 2; k++) {
        int64_t rows = k ? HIDDEN : 2 * INTER, cols = k ? INTER : HIDDEN;
        int64_t wshape[3] = {EXPERTS, rows, nvfp4 ? cols / 2 : cols};
        int64_t sshape[3] = {EXPERTS, rows, cols / (nvfp4 ? 16 : 32)};
        int64_t one = 1, ex = EXPERTS;
        size_t wn = (size_t)(EXPERTS * rows * wshape[2]), sn = (size_t)(EXPERTS * rows * sshape[2]);
        uint8_t *wd = nvfp4 ? filled(wn, 0, 0) : filled(wn, 0x08, 0x70);
        uint8_t *sd = nvfp4 ? filled(sn, 0x30, 0x40) : filled(sn, 115, 4);

        if (nvfp4 && k == 0) {
            memcpy(nv13_codes, wd, sizeof nv13_codes);
            memcpy(nv13_scales, sd, sizeof nv13_scales);
        }
        snprintf(name, sizeof name, "model.llm.layers.%d.mlp.experts.%s_weight", layer, kind[k]);
        fs_writer_add_tensor(w, name, FS_DTYPE_U8, wshape, 3, wd);
        snprintf(sub, sizeof sub, "%s_scale", name);
        fs_writer_add_tensor(w, sub, FS_DTYPE_U8, sshape, 3, sd);
        if (nvfp4) {
            snprintf(sub, sizeof sub, "%s_amax", name);
            fs_writer_add_tensor(w, sub, FS_DTYPE_F32, &ex, 1, amax);
            snprintf(sub, sizeof sub, "%s_outer_scale_denominator", name);
            fs_writer_add_tensor(w, sub, FS_DTYPE_F32, &one, 1, &den);
        }
        free(wd);
        free(sd);
    }
}

static int write_tiny_release(void)
{
    fs_writer *w = fs_writer_new();
    int ok;

    add_bf16(w, "model.llm.layers.0.attn.wq_du.weight", 96, HIDDEN);
    add_bf16(w, "model.llm.layers.0.attn.attn_sink_proj.weight", 24, HIDDEN); /* N = 24: padded */
    add_bf16(w, "model.llm.layers.0.mlp.gate.weight", 128, HIDDEN);
    add_bf16(w, "model.llm.layers.1.attn.wq_du.weight", 96, HIDDEN);
    add_bf16(w, "model.llm.layers.1.controllers.attn.down_weight", 64, 2 * HIDDEN);
    add_bf16(w, "model.llm.unembed.weight", 160, HIDDEN);
    add_experts(w, 0, 1);
    add_experts(w, 1, 0);
    ok = fs_writer_save(w, ST_PATH);
    fs_writer_free(w);
    return ok;
}

/** Read the artifact into memory. */
static unsigned char *read_file(size_t *bytes)
{
    FILE *f = fopen(FTTW_PATH, "rb");
    unsigned char *p;
    long n;

    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    p = malloc((size_t)n);
    if (p && fread(p, 1, (size_t)n, f) != (size_t)n) {
        free(p);
        p = NULL;
    }
    fclose(f);
    *bytes = (size_t)n;
    return p;
}

static const ft_tt_artifact_entry *entry_named(const unsigned char *file, const char *name)
{
    const ft_tt_artifact_header *h = (const void *)file;
    const ft_tt_artifact_entry *dir = (const void *)(file + h->directory_offset);

    for (uint32_t i = 0; i < h->tensor_count; i++)
        if (!strcmp(dir[i].name, name))
            return &dir[i];
    return NULL;
}

/** Flip one byte of the artifact at `offset`, verify, restore. Returns the report. */
static ft_tt_release_report verify_with_flip(unsigned char *file, size_t bytes, uint64_t offset)
{
    ft_tt_release_report r;
    FILE *f;

    file[offset] ^= 0x11;
    f = fopen(FTTW_PATH, "wb");
    fwrite(file, 1, bytes, f);
    fclose(f);
    ft_tt_release_verify(ST_PATH, 2, FTTW_PATH, &r);
    file[offset] ^= 0x11;
    f = fopen(FTTW_PATH, "wb");
    fwrite(file, 1, bytes, f);
    fclose(f);
    return r;
}

static void test_hand_checks(const unsigned char *file)
{
    const ft_tt_artifact_entry *e = entry_named(file, "blk.0.ffn_gate_up_exps.weight");
    const ft_tt_artifact_entry *t = entry_named(file, "blk.0.ffn_gate_up_exps.scale");
    const ft_tt_artifact_entry *sink = entry_named(file, "blk.0.attn_sink_proj.weight");
    float t1;

    printf("hand checks\n");
    check(e && e->format == FT_TT_FORMAT_NVFP4_IN && e->layout == FT_TT_LAYOUT_MATMUL_IN && e->n_dims == 3 &&
              e->dims[0] == HIDDEN && e->dims[1] == 2 * INTER && e->dims[2] == EXPERTS && e->tile_rows == 2 &&
              e->tile_cols == 2,
          "w13 entry: NVFP4_IN, IN layout, dims {K, N, E}, grid Kt x Nt");
    if (e) {
        /* expert 1, output row 32 = the first UP row = source row 1; column 0 is in tile (0, 1) */
        const unsigned char *tile = file + e->data_offset + (1u * 4u + 1u * 2u + 0u) * FT_NVFP4_TILE_BYTES;
        size_t base = (size_t)1 * (2 * INTER) * (HIDDEN / 2);
        uint8_t want_code = nv13_codes[base + 1u * (HIDDEN / 2)] & 15u;
        uint8_t want_scale = nv13_scales[(size_t)1 * (2 * INTER) * (HIDDEN / 16) + 1u * (HIDDEN / 16)];

        check((tile[FT_NVFP4_TILE_SCALE_BYTES] & 15u) == want_code && tile[0] == want_scale,
              "expert 1 row 32 col 0 holds source row 1 (de-interleave), code and scale bytes unchanged");
    }
    check(t && t->format == FT_TT_FORMAT_FP32 && t->dims[0] == EXPERTS, "T table entry");
    if (t) {
        memcpy(&t1, file + t->data_offset + 4u, 4u);
        check(t1 == 5.5f / 2688.0f, "T[1] = amax / den in fp32");
    }
    check(sink && sink->tile_cols == 1 && sink->tile_rows == 2, "N = 24 padded to one tile column");
    check(entry_named(file, "blk.1.ffn_gate_up_exps.scale") == NULL, "MXFP8 has no T table");
    check(entry_named(file, "blk.1.loop_q_ctrl_down.weight") != NULL, "controller renamed to its GGUF name");
}

int main(void)
{
    ft_tt_release_report r;
    unsigned char *file;
    size_t bytes = 0;

    printf("convert + verify\n");
    check(write_tiny_release(), "tiny release written");
    check(ft_tt_release_convert(ST_PATH, 2, FTTW_PATH, &r) == FT_TT_RELEASE_OK, "convert");
    check(r.nvfp4_tensors == 2 && r.mxfp8_tensors == 2 && r.bf16_tensors == 6, "2 NVFP4, 2 MXFP8, 6 BF16 tensors");
    check(ft_tt_release_verify(ST_PATH, 2, FTTW_PATH, &r) == FT_TT_RELEASE_OK, "verify ran");
    check(r.value_mismatches == 0 && r.t_mismatches == 0, "0 value mismatches, 0 T mismatches");
    check(r.values_checked > 0, "values checked");
    printf("    values checked %llu\n", (unsigned long long)r.values_checked);
    file = read_file(&bytes);
    check(file != NULL, "artifact read back");
    if (!file)
        return 1;
    test_hand_checks(file);

    printf("reds\n");
    {
        const ft_tt_artifact_entry *nv = entry_named(file, "blk.0.ffn_down_exps.weight");
        const ft_tt_artifact_entry *mx = entry_named(file, "blk.1.ffn_gate_up_exps.weight");
        const ft_tt_artifact_entry *tt = entry_named(file, "blk.0.ffn_down_exps.scale");
        const ft_tt_artifact_entry *bf = entry_named(file, "output.weight");

        r = verify_with_flip(file, bytes, nv->data_offset + 600u);
        check(r.value_mismatches > 0, "RED: a flipped NVFP4 tile byte is found");
        r = verify_with_flip(file, bytes, mx->data_offset + 2u * 1024u + 3u); /* column 0's scales */
        check(r.value_mismatches > 0, "RED: a flipped MXFP8 scale byte is found");
        r = verify_with_flip(file, bytes, tt->data_offset + 2u);
        check(r.t_mismatches > 0, "RED: a flipped T byte is found");
        r = verify_with_flip(file, bytes, bf->data_offset + 2048u + 9u);
        check(r.value_mismatches > 0, "RED: a flipped BF16 tile byte is found");
        check(ft_tt_release_verify(ST_PATH, 2, FTTW_PATH, &r) == FT_TT_RELEASE_OK && r.value_mismatches == 0,
              "restored artifact verifies clean");
    }
    free(file);
    printf("%d checks, %d failed\n", runs, fails);
    return fails ? 1 : 0;
}
