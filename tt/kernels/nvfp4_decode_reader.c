/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file nvfp4_decode_reader.c
 * @brief Reader of the NVFP4 decode route R1 (Inkling p150 spec §5.1, plan 0.3): one NVFP4_IN tile
 *   (576 B: 64 e4m3 scale bytes S, then 512 B of e2m1 codes) becomes TWO BFP4_B tiles with no copy:
 *   - cb_codes: exponents preset to 127 once per CB slot, the 512 code bytes read into the datums, so
 *     the unpacker reads each datum as +-code/4 (the forced-exponent unpack, built in the reader);
 *   - cb_scales: datums preset to magnitude 4 (1.0) once per CB slot, the 64 S bytes read into the
 *     exponents, so the unpacker reads 2^(S-127) on every datum of a face row (route S-a).
 *   Two NoC reads a tile, `depth` tiles per barrier. `l1_fed` = 1 reads only until every slot of both
 *   CBs holds a tile, then pushes the slots as they are (tile t is input tile t % slots): the L1-fed
 *   price of the decode without the DRAM stream. Wall clock at entry into status word 0.
 *
 * Compile-time args: 0 cb_codes  1 cb_scales
 * Runtime args: 0 tiles  1 x  2 y  3 base  4 depth  5 status L1 address  6 l1_fed
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 0.3).
 * @issues None
 * @todo None
 */

#include <stdint.h>

#include "ft_tensix_dataflow.h"

#define NVFP4_TILE_BYTES 576u
#define NVFP4_SCALE_BYTES 64u
#define NVFP4_CODE_BYTES 512u
#define EXPONENT_127_WORD 0x7F7F7F7Fu
#define DATUM_ONE_WORD 0x44444444u /* two BFP4_B datums, sign 0, magnitude 4 = 1.0 */

/** Fill the constant half of every slot of CB `cb_index` with `word`, at byte `offset` for `bytes`. */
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
    const uint32_t cb_codes = ft_tensix_compile_time_arg(0);
    const uint32_t cb_scales = ft_tensix_compile_time_arg(1);
    const uint32_t tiles = ft_tensix_runtime_arg(0);
    const uint32_t x = ft_tensix_runtime_arg(1);
    const uint32_t y = ft_tensix_runtime_arg(2);
    const uint32_t base = ft_tensix_runtime_arg(3);
    const uint32_t depth = ft_tensix_runtime_arg(4);
    volatile uint32_t *status = (volatile uint32_t *)(unsigned long)ft_tensix_runtime_arg(5);
    const uint32_t l1_fed = ft_tensix_runtime_arg(6);
    const uint32_t slots = ft_tensix_cb(cb_codes)->fifo_num_pages;

    preset_slots(cb_codes, 0u, NVFP4_SCALE_BYTES, EXPONENT_127_WORD);
    preset_slots(cb_scales, NVFP4_SCALE_BYTES, NVFP4_CODE_BYTES, DATUM_ONE_WORD);
    status[0] = ft_bh_wall_clock_low();
    for (uint32_t t = 0; t < tiles; t += depth) {
        ft_tensix_cb_reserve_back(cb_codes, depth);
        ft_tensix_cb_reserve_back(cb_scales, depth);
        if (!l1_fed || t < slots) {
            uint32_t codes = ft_tensix_cb_write_pointer(cb_codes);
            uint32_t scales = ft_tensix_cb_write_pointer(cb_scales);

            for (uint32_t i = 0; i < depth; i++) {
                uint64_t tile = ft_tensix_noc_address(x, y, base + (t + i) * NVFP4_TILE_BYTES);

                ft_tensix_noc_read(tile + NVFP4_SCALE_BYTES, codes + i * NVFP4_TILE_BYTES + NVFP4_SCALE_BYTES,
                                   NVFP4_CODE_BYTES);
                ft_tensix_noc_read(tile, scales + i * NVFP4_TILE_BYTES, NVFP4_SCALE_BYTES);
            }
            ft_tensix_noc_read_barrier();
        }
        ft_tensix_cb_push_back(cb_codes, depth);
        ft_tensix_cb_push_back(cb_scales, depth);
    }
}
