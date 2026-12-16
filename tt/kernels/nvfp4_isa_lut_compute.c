/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file nvfp4_isa_lut_compute.c
 * @brief NVFP4 ISA probe (Inkling p150 plan 0.2): the e2m1 SFPLUTFP32 step (ft_tensix_sfpu_e2m1_lut.h)
 *   on its own. Per tile: unpack the BFP4_B tile (codes under exponent 127) to SrcA, copy to an fp32 Dst,
 *   map every word through the LUT, pack Float32. Compile-time args: 0 cb_in (BFP4_B)  1 cb_out (Float32).
 *   Runtime args: 0 tiles. KERNEL_DEFINES=-DFT_E2M1_LUT_RED builds the red.
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 0.2).
 * @issues None
 * @todo None
 */

#include <stdint.h>

#include "ft_tensix_cb_formats.h"
#include "ft_tensix_compute.h"
#include "ft_tensix_compute_cb.h"
#include "ft_tensix_compute_sfpu.h"
#include "ft_tensix_sfpu_e2m1_lut.h"
#include "ft_tensix_kernel_args.h"
#ifdef FT_TRISC_MATH
#include "ft_tensix_compute_math.h"
#endif
#ifdef FT_TRISC_UNPACK
#include "ft_tensix_compute_unpack.h"
#endif
#ifdef FT_TRISC_PACK
#include "ft_tensix_compute_pack.h"
#endif

void kernel_main(void)
{
    const uint32_t cb_in = ft_tensix_compile_time_arg(0);
    const uint32_t cb_out = ft_tensix_compile_time_arg(1);
    const uint32_t tiles = ft_tensix_runtime_arg(0);

    FT_TENSIX_UNPACK(ft_tensix_unpack_hw_configure_ab(
        ft_cb_unpack_src_format[cb_in], ft_cb_unpack_src_format[cb_in], ft_cb_unpack_dst_format[cb_in],
        ft_cb_unpack_dst_format[cb_in], ft_cb_unpack_tile_face_rows[cb_in], ft_cb_unpack_tile_face_rows[cb_in],
        ft_cb_unpack_tile_num_faces[cb_in], ft_cb_unpack_tile_num_faces[cb_in], ft_tensix_cb(cb_in)->fifo_page_size,
        ft_tensix_cb(cb_in)->fifo_page_size));
    FT_TENSIX_MATH(ft_tensix_math_pack_sync_init());
    FT_TENSIX_MATH(ft_tensix_math_hw_configure(ft_cb_unpack_dst_format[cb_in], ft_cb_unpack_dst_format[cb_in],
                                               FT_CB_DST_ACCUM_FP32));
    FT_TENSIX_PACK(ft_tensix_pack_hw_configure(ft_cb_pack_src_format[cb_out], ft_cb_pack_dst_format[cb_out],
                                               ft_tensix_cb(cb_out)->fifo_page_size,
                                               ft_cb_pack_tile_num_faces[cb_out], ft_cb_pack_partial_face[cb_out],
                                               0, FT_CB_DST_ACCUM_FP32));
    FT_TENSIX_PACK(ft_tensix_pack_init(ft_cb_pack_src_format[cb_out], ft_cb_pack_tile_face_rows[cb_out],
                                       ft_cb_pack_tile_num_faces[cb_out], 1));
    FT_TENSIX_PACK(ft_tensix_pack_dest_init());
    FT_TENSIX_UNPACK(ft_tensix_unpack_a_init(ft_cb_unpack_tile_face_rows[cb_in],
                                             (uint32_t)ft_cb_unpack_num_face_rows[cb_in] *
                                                 ft_cb_unpack_num_face_cols[cb_in]));

    for (uint32_t t = 0; t < tiles; t++) {
        FT_TENSIX_MATH(ft_tensix_math_datacopy_init((uint32_t)ft_cb_unpack_num_face_rows[cb_in] *
                                                    ft_cb_unpack_num_face_cols[cb_in]));
        FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_wait_front(cb_in, 1));
        FT_TENSIX_UNPACK(ft_tensix_unpack_a(cb_in, 0));
        FT_TENSIX_MATH(ft_tensix_math_datacopy(0));
        FT_TENSIX_MATH(ft_tensix_math_e2m1_lut_tile_init());
        FT_TENSIX_MATH(ft_tensix_math_e2m1_lut_tile(0));
        FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_in, 1));
        FT_TENSIX_MATH(ft_tensix_math_dest_section_done());
        FT_TENSIX_PACK(ft_tensix_compute_cb_reserve_back(cb_out, 1));
        FT_TENSIX_PACK(ft_tensix_packer_wait_for_math_done());
        FT_TENSIX_PACK(ft_tensix_pack_tile(0, cb_out));
        FT_TENSIX_PACK(ft_tensix_pack_dest_section_done(FT_CB_DST_ACCUM_FP32));
        FT_TENSIX_PACK(ft_tensix_compute_cb_push_back(cb_out, 1));
    }
}
