/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file nvfp4_decode_writer.c
 * @brief Writer of the NVFP4 decode bench (nvfp4_decode_compute.c): `tiles` decoded tiles to one DRAM bank,
 *   or, with `drop` = 1, popped unwritten (the decoded tile's real consumer is the matmul in the same
 *   core's L1, so the drop run is the decode's own price). Wall clock at the end into status word 1.
 *
 * Compile-time args: 0 cb_out  1 tile bytes
 * Runtime args: 0 tiles  1 x  2 y  3 base  4 status L1 address  5 drop
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 0.3).
 * @issues None
 * @todo None
 */

#include <stdint.h>

#include "ft_tensix_dataflow.h"

void kernel_main(void)
{
    const uint32_t cb_out = ft_tensix_compile_time_arg(0);
    const uint32_t tile_bytes = ft_tensix_compile_time_arg(1);
    const uint32_t tiles = ft_tensix_runtime_arg(0);
    const uint32_t x = ft_tensix_runtime_arg(1);
    const uint32_t y = ft_tensix_runtime_arg(2);
    const uint32_t base = ft_tensix_runtime_arg(3);
    volatile uint32_t *status = (volatile uint32_t *)(unsigned long)ft_tensix_runtime_arg(4);
    const uint32_t drop = ft_tensix_runtime_arg(5);

    for (uint32_t t = 0; t < tiles; t++) {
        ft_tensix_cb_wait_front(cb_out, 1);
        if (!drop) {
            ft_tensix_noc_write(ft_tensix_cb_read_pointer(cb_out), ft_tensix_noc_address(x, y, base + t * tile_bytes),
                                tile_bytes);
            ft_tensix_noc_write_barrier();
        }
        ft_tensix_cb_pop_front(cb_out, 1);
    }
    status[1] = ft_bh_wall_clock_low();
}
