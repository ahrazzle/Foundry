/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   bench_hc_nx.cu
 * @brief  The small-batch [D;J] launch (fc_hc_down_nx4_*) on one K80 die at n = 1..4 tokens:
 *         its bits against the decode launch (fc_hc_down_*, the reference) and its GPU time
 *         against the 8-token fc_hc_down_nx_* and the fused decode launch.
 *
 * Qwen4 shape and random weights as bench_hc_parts.cu. Per n and weight type (Q8_0, lanes):
 *   ref    fc_hc_down_* (grid (row blocks, n)): lo / inj / Xn / X_out, the reference bits
 *   norm   fc_hc_norm, then nx  fc_hc_down_nx_*  and nx4  fc_hc_down_nx4_*: lo / inj compared
 *          byte for byte with ref (BITS ok / DIFF), each launch timed REPS back to back.
 * The nx4 variant is chosen at compile time (FC_HC_NX4_TILE / _STAGE / _PRE / _DB, see
 * hyper_conn.cu); its shared size is (DB ? 2 : 1) * tile * stage floats.
 *
 * Build (bank, CUDA 11.4):
 *   nvcc -O3 -arch=sm_37 -ccbin gcc-11 -isystem cuda_kernels/nvcc_shim [-DFC_HC_NX4_...] \
 *        -o bench_hc_nx cuda_kernels/tests/bench_hc_nx.cu
 * Run: bench_hc_nx   (exit 1 when any nx / nx4 output differs from ref)
 *
 * @status None
 * @issues None
 * @todo   None
 */

#include "../hyper_conn.cu"

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define E 2048
#define HC 4
#define LR 256
#define HCD (HC * E)
#define ROWS (LR + HC)
#define THREADS 256
#define WARPS (THREADS / 32)
#define NMAX 4
#define REPS 200

#define CK(x)                                                                              \
    do {                                                                                   \
        cudaError_t err_ = (x);                                                            \
        if (err_ != cudaSuccess) {                                                         \
            fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(err_));   \
            exit(1);                                                                       \
        }                                                                                  \
    } while (0)

static uint32_t g_seed = 12345u;
static uint32_t rnd32(void) {
    g_seed = g_seed * 1664525u + 1013904223u;
    return g_seed;
}
static float frand(void) { return (float)(rnd32() >> 8) / 8388608.0f - 1.0f; }

/* Random Q8_0 rows: codes uniform, scales fp16 0x1400..0x14ff (about 0.001; varied, so a
 * build that mixes up blocks' scales fails the bit compare). */
static void q8_rows(unsigned char *q, size_t rows, size_t cols) {
    const size_t stride = cols / 32 * 34;
    for (size_t r = 0; r < rows; r++)
        for (size_t b = 0; b < cols / 32; b++) {
            unsigned char *blk = q + r * stride + b * 34;
            blk[0] = (unsigned char)(rnd32() >> 24);
            blk[1] = 0x14;
            for (int k = 0; k < 32; k++)
                blk[2 + k] = (unsigned char)(rnd32() >> 24);
        }
}

/* fc_hc_q8l_pack (cuda/fc_cuda.c), for rows without stride padding. */
static void q8l_pack(const unsigned char *in, unsigned char *out, size_t rows, size_t cols) {
    const size_t R = cols % 512 == 0 ? 4 : cols % 256 == 0 ? 2 : 1, gb = 136 * R;
    const size_t stride = cols / 32 * 34, ng = cols / (128 * R);
    for (size_t r = 0; r < rows; r++)
        for (size_t g = 0; g < ng; g++) {
            const unsigned char *gi = in + r * stride + g * gb;
            unsigned char *go = out + r * stride + g * gb;
            for (size_t j = 0; j < 32 * R; j++) {
                const size_t lane = j % 32, u = j / 32, blk = j / 8, at = j % 8;
                memcpy(go + 4 * (lane * R + u), gi + blk * 34 + 2 + 4 * at, 4);
                if (at == 0)
                    memcpy(go + 128 * R + 2 * ((lane / 8) * R + u), gi + blk * 34, 2);
            }
        }
}

template <typename T> static T *dev_copy(const T *h, size_t n) {
    T *d;
    CK(cudaMalloc(&d, n * sizeof(T)));
    CK(cudaMemcpy(d, h, n * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

static float *dev_floats(size_t n, float scale, float offset) {
    float *h = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++)
        h[i] = offset + scale * frand();
    float *d = dev_copy(h, n);
    free(h);
    return d;
}

static cudaEvent_t g_a, g_b;

#define TIME(US, BODY)                                                                     \
    do {                                                                                   \
        for (int i_ = 0; i_ < 5; i_++) { BODY; }                                           \
        CK(cudaEventRecord(g_a));                                                          \
        for (int i_ = 0; i_ < REPS; i_++) { BODY; }                                        \
        CK(cudaEventRecord(g_b));                                                          \
        CK(cudaEventSynchronize(g_b));                                                     \
        float ms_;                                                                         \
        CK(cudaEventElapsedTime(&ms_, g_a, g_b));                                          \
        CK(cudaGetLastError());                                                            \
        (US) = ms_ * 1000.0 / REPS;                                                        \
    } while (0)

/* Byte-compare n tokens of lo and inj between two device buffers. */
static int same(const float *lo_a, const float *inj_a, const float *lo_b, const float *inj_b, int n) {
    static float ha[NMAX * LR], hb[NMAX * LR];
    CK(cudaMemcpy(ha, lo_a, (size_t)n * LR * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb, lo_b, (size_t)n * LR * 4, cudaMemcpyDeviceToHost));
    int ok = memcmp(ha, hb, (size_t)n * LR * 4) == 0;
    CK(cudaMemcpy(ha, inj_a, (size_t)n * HC * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb, inj_b, (size_t)n * HC * 4, cudaMemcpyDeviceToHost));
    return ok && memcmp(ha, hb, (size_t)n * HC * 4) == 0;
}

int main(void) {
    CK(cudaSetDevice(0));
    CK(cudaEventCreate(&g_a));
    CK(cudaEventCreate(&g_b));
    const size_t ds = HCD / 32 * 34;
    unsigned char *hq = (unsigned char *)malloc(ROWS * ds), *hl = (unsigned char *)malloc(ROWS * ds);
    q8_rows(hq, ROWS, HCD);
    q8l_pack(hq, hl, ROWS, HCD);
    unsigned char *q_dj = dev_copy(hq, ROWS * ds), *l_dj = dev_copy(hl, ROWS * ds);
    float *X = dev_floats((size_t)NMAX * HCD, 1.0f, 0.0f), *y = dev_floats((size_t)NMAX * E, 1.0f, 0.0f);
    float *injp = dev_floats((size_t)NMAX * HC, 1.0f, 0.0f), *gamma = dev_floats(HCD, 0.1f, 1.0f);
    float *xn, *Xo, *lo_r, *inj_r, *lo_t, *inj_t;
    CK(cudaMalloc(&xn, (size_t)NMAX * HCD * 4));
    CK(cudaMalloc(&Xo, (size_t)NMAX * HCD * 4));
    CK(cudaMalloc(&lo_r, (size_t)NMAX * LR * 4));
    CK(cudaMalloc(&lo_t, (size_t)NMAX * LR * 4));
    CK(cudaMalloc(&inj_r, (size_t)NMAX * HC * 4));
    CK(cudaMalloc(&inj_t, (size_t)NMAX * HC * 4));
    const int row_blocks = (ROWS + WARPS - 1) / WARPS, dsi = (int)ds;
    const size_t norm_sh = (HCD + FC_HC_MAX_STREAMS * WARPS + FC_HC_MAX_STREAMS) * 4;
    const size_t nx_sh = (size_t)FC_HC_DOWN_TILE * FC_HC_STAGE * 4;
    const size_t nx4_sh = (size_t)(FC_HC_NX4_DB ? 2 : 1) * FC_HC_NX4_TILE * FC_HC_NX4_STAGE * 4;
    const float eps = 1e-6f;
    int bad = 0;
    if (nx4_sh > 48 * 1024) {
        printf("bench_hc_nx: nx4 shared %zu B > 48 KB\n", nx4_sh);
        return 2;
    }
    printf("bench_hc_nx: us per launch (REPS %d); nx4 tile %d stage %d pre %d db %d (shared %zu B)\n",
           REPS, FC_HC_NX4_TILE, FC_HC_NX4_STAGE, FC_HC_NX4_PRE, FC_HC_NX4_DB, nx4_sh);
    for (int n = 1; n <= NMAX; n++) {
        for (int L = 0; L < 2; L++) {
            const unsigned char *wd = L ? l_dj : q_dj, *wj = wd + (size_t)LR * ds;
            const unsigned tiles4 = (unsigned)((n + FC_HC_NX4_TILE - 1) / FC_HC_NX4_TILE);
            double t_ref, t_norm, t_nx, t_nx4;
#define REF_LAUNCH(K) K<<<dim3(row_blocks, n), THREADS, norm_sh>>>(X, y, injp, Xo, gamma, wd, wj, dsi, \
                                                                   lo_r, inj_r, xn, E, HC, LR, eps, 1)
#define NX_LAUNCH(K) K<<<dim3(row_blocks, 1), THREADS, nx_sh>>>(xn, wd, wj, dsi, lo_t, inj_t, E, HC, LR, n)
#define NX4_LAUNCH(K) K<<<dim3(row_blocks, tiles4), THREADS, nx4_sh>>>(xn, wd, wj, dsi, lo_t, inj_t, E, HC, \
                                                                       LR, n)
            if (L) TIME(t_ref, (REF_LAUNCH(fc_hc_down_q8l)));
            else   TIME(t_ref, (REF_LAUNCH(fc_hc_down_q80)));
            TIME(t_norm, (fc_hc_norm<<<dim3(n, 1), THREADS, norm_sh>>>(X, y, injp, Xo, gamma, xn, E, HC, eps)));
            CK(cudaMemset(lo_t, 0, (size_t)NMAX * LR * 4));
            if (L) TIME(t_nx, (NX_LAUNCH(fc_hc_down_nx_q8l)));
            else   TIME(t_nx, (NX_LAUNCH(fc_hc_down_nx_q80)));
            CK(cudaDeviceSynchronize());
            const int ok_nx = same(lo_r, inj_r, lo_t, inj_t, n);
            CK(cudaMemset(lo_t, 0, (size_t)NMAX * LR * 4));
            CK(cudaMemset(inj_t, 0, (size_t)NMAX * HC * 4));
            if (L) TIME(t_nx4, (NX4_LAUNCH(fc_hc_down_nx4_q8l)));
            else   TIME(t_nx4, (NX4_LAUNCH(fc_hc_down_nx4_q80)));
            CK(cudaDeviceSynchronize());
            const int ok_nx4 = same(lo_r, inj_r, lo_t, inj_t, n);
            bad |= !ok_nx || !ok_nx4;
            printf("n=%d %-5s ref %6.1f  norm %6.1f  nx %6.1f (%s)  nx4 %6.1f (%s)  norm+nx4 %6.1f\n", n,
                   L ? "lanes" : "q80", t_ref, t_norm, t_nx, ok_nx ? "BITS ok" : "DIFF", t_nx4,
                   ok_nx4 ? "BITS ok" : "DIFF", t_norm + t_nx4);
        }
    }
    printf("bench_hc_nx: %s\n", bad ? "FAIL (bits differ)" : "all bits equal to ref");
    return bad;
}
