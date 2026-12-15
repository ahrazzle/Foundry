/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file nvfp4_decode_matmul_reader.c
 * @brief Reader of the decode-in-matmul bench (nvfp4_decode_matmul_compute.c): the activation's Kt bf16
 *   tiles into cb_act once (resident), then the weight tiles N-major (tile nt * Kt + kt): with `decode`,
 *   NVFP4_IN tiles split into a codes tile and a scale tile exactly as nvfp4_decode_reader.c does; without,
 *   bf16 tiles straight into cb_w. `depth` tiles per barrier (it divides Kt). Wall clock into status
 *   word 0 once the activation is in.
 *
 * Compile-time args: 0 cb_act  1 cb_codes  2 cb_scales  3 cb_w
 * Runtime args: 0 Kt  1 Nt  2 x  3 y  4 activation base  5 weight base  6 decode  7 status L1 address  8 depth
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 0.3).
 * @issues None
 * @todo None
 */

#include <stdint.h>

#include "ft_tensix_dataflow.h"

#define BF16_TILE_BYTES 2048u
#define NVFP4_TILE_BYTES 576u
#define NVFP4_SCALE_BYTES 64u
#define NVFP4_CODE_BYTES 512u
#define EXPONENT_127_WORD 0x7F7F7F7Fu
#define DATUM_ONE_WORD 0x44444444u /* two BFP4_B datums, sign 0, magnitude 4 = 1.0 */

static void preset_slots(uint32_t cb_index, uint32_t offset, uint32_t bytes, uint32_t word)
{
    const ft_tensix_cb_interface *cb = ft_tensix_cb(cb_index);
    const uint32_t base = cb->fifo_limit - cb->fifo_size;

    for (uint32_t slot = 0; slot < cb->fifo_num_pages; slot++) {
        volatile uint32_t *p = (volatile uint32_t *)(unsigned long)(base + slot * cb->fifo_page_size + offset);

        for (uint32_t w = 0; w < bytes / 4u; w++)
            p[w] = word;
    }
}

void kernel_main(void)
{
    const uint32_t cb_act = ft_tensix_compile_time_arg(0);
    const uint32_t cb_codes = ft_tensix_compile_time_arg(1);
    const uint32_t cb_scales = ft_tensix_compile_time_arg(2);
    const uint32_t cb_w = ft_tensix_compile_time_arg(3);
    const uint32_t kt_tiles = ft_tensix_runtime_arg(0);
    const uint32_t nt_tiles = ft_tensix_runtime_arg(1);
    const uint32_t x = ft_tensix_runtime_arg(2);
    const uint32_t y = ft_tensix_runtime_arg(3);
    const uint32_t act_base = ft_tensix_runtime_arg(4);
    const uint32_t w_base = ft_tensix_runtime_arg(5);
    const uint32_t decode = ft_tensix_runtime_arg(6);
    volatile uint32_t *status = (volatile uint32_t *)(unsigned long)ft_tensix_runtime_arg(7);
    const uint32_t depth = ft_tensix_runtime_arg(8);

    if (decode) {
        preset_slots(cb_codes, 0u, NVFP4_SCALE_BYTES, EXPONENT_127_WORD);
        preset_slots(cb_scales, NVFP4_SCALE_BYTES, NVFP4_CODE_BYTES, DATUM_ONE_WORD);
    }
    ft_tensix_cb_reserve_back(cb_act, kt_tiles);
    ft_tensix_noc_read(ft_tensix_noc_address(x, y, act_base), ft_tensix_cb_write_pointer(cb_act),
                       kt_tiles * BF16_TILE_BYTES);
    ft_tensix_noc_read_barrier();
    ft_tensix_cb_push_back(cb_act, kt_tiles);
    status[0] = ft_bh_wall_clock_low();
    for (uint32_t t = 0; t < nt_tiles * kt_tiles; t += depth) {
        if (decode) {
            uint32_t codes, scales;

            ft_tensix_cb_reserve_back(cb_codes, depth);
            ft_tensix_cb_reserve_back(cb_scales, depth);
            codes = ft_tensix_cb_write_pointer(cb_codes);
            scales = ft_tensix_cb_write_pointer(cb_scales);
            for (uint32_t i = 0; i < depth; i++) {
                uint64_t tile = ft_tensix_noc_address(x, y, w_base + (t + i) * NVFP4_TILE_BYTES);

                ft_tensix_noc_read(tile + NVFP4_SCALE_BYTES, codes + i * NVFP4_TILE_BYTES + NVFP4_SCALE_BYTES,
                                   NVFP4_CODE_BYTES);
                ft_tensix_noc_read(tile, scales + i * NVFP4_TILE_BYTES, NVFP4_SCALE_BYTES);
            }
            ft_tensix_noc_read_barrier();
            ft_tensix_cb_push_back(cb_codes, depth);
            ft_tensix_cb_push_back(cb_scales, depth);
        } else {
            ft_tensix_cb_reserve_back(cb_w, depth);
            ft_tensix_noc_read(ft_tensix_noc_address(x, y, w_base + t * BF16_TILE_BYTES), ft_tensix_cb_write_pointer(cb_w),
                               depth * BF16_TILE_BYTES);
            ft_tensix_noc_read_barrier();
            ft_tensix_cb_push_back(cb_w, depth);
        }
    }
}
