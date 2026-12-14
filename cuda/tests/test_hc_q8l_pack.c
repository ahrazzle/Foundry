/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_hc_q8l_pack.c — fc_hc_q8l_pack (host only, no device): the lanes layout read back the
 * way hyper_conn.cu reads it (fc_hc_q8l_group's loads per lane and round, and
 * fc_hc_chunk_load's single-chunk form) must give every chunk the 4 codes and the fp16 scale
 * that chunk has in the GGUF Q8_0 row. Rows of 4, 2 and 1 rounds per group, stride padding kept.
 *
 * Build + run: make test-hc-q8l-pack (any machine).
 */

#include "lib/test.h"
#include "cuda/fc_cuda.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static size_t rounds(size_t cols) { return cols % 512 == 0 ? 4 : cols % 256 == 0 ? 2 : 1; }

static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint16_t rd16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }

/* Every chunk of every row through both device read forms; returns mismatches. */
static int check(size_t rows, size_t cols, size_t stride) {
    uint8_t *q = malloc(rows * stride), *l = malloc(rows * stride);
    uint32_t s = 0x2545F491u;
    for (size_t i = 0; i < rows * stride; i++) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        q[i] = (uint8_t)s;
    }
    int bad = fc_hc_q8l_pack(q, l, rows, cols, stride) != 0;
    const size_t R = rounds(cols), nc = cols / 4;
    for (size_t r = 0; r < rows && !bad; r++) {
        const uint8_t *qr = q + r * stride, *lr = l + r * stride;
        bad += memcmp(qr + cols / 32 * 34, lr + cols / 32 * 34, stride - cols / 32 * 34) != 0;
        for (size_t c = 0; c < nc; c++) {
            const size_t blk = c / 8, at = c % 8;
            const uint32_t want_codes = rd32(qr + blk * 34 + 2 + 4 * at);
            const uint16_t want_d = rd16(qr + blk * 34);
            /* fc_hc_q8l_group + fc_hc_q8l_chunk: lane c % 32 of group c / (32R), round u */
            const size_t g = c / (32 * R), j = c % (32 * R), lane = j % 32, u = j / 32;
            const uint8_t *gp = lr + g * 136 * R;
            const uint32_t got_codes = rd32(gp + 4 * R * lane + 4 * u);
            const uint16_t got_d = rd16(gp + 128 * R + 2 * R * (lane >> 3) + 2 * u);
            /* fc_hc_chunk_load<Q8L> */
            const uint32_t one_codes = rd32(gp + 4 * (lane * R + u));
            const uint16_t one_d = rd16(gp + 128 * R + 2 * ((lane >> 3) * R + u));
            bad += got_codes != want_codes || got_d != want_d || one_codes != want_codes ||
                   one_d != want_d;
        }
    }
    printf("    rows %zu cols %-5zu stride %-5zu rounds %zu: %s\n", rows, cols, stride, R,
           bad ? "MISMATCH" : "every chunk as GGUF Q8_0");
    free(q);
    free(l);
    return bad;
}

static void test_layouts(void) {
    ASSERT_INT_EQ(check(260, 8192, 8704), 0);   /* Qwen4 [D;J]: 4 rounds */
    ASSERT_INT_EQ(check(64, 256, 272), 0);      /* Qwen4 U: 2 rounds */
    ASSERT_INT_EQ(check(8, 384, 432), 0);       /* 1 round */
    ASSERT_INT_EQ(check(3, 1536, 1648), 0);     /* 1536 = 3 x 512, stride padded */
}

static void test_refusals(void) {
    uint8_t a[544] = { 0 }, b[544];
    ASSERT_INT_EQ(fc_hc_q8l_pack(a, b, 1, 96, 272), -1);
    ASSERT_INT_EQ(fc_hc_q8l_pack(a, b, 1, 256, 271), -1);
    ASSERT_INT_EQ(fc_hc_q8l_pack(a, a, 1, 256, 272), -1);
    ASSERT_INT_EQ(fc_hc_q8l_pack(NULL, b, 1, 256, 272), -1);
}

int main(void) {
    RUN_TEST(layouts);
    RUN_TEST(refusals);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
