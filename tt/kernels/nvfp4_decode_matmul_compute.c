/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file nvfp4_decode_matmul_compute.c
 * @brief NVFP4 decode route R1 inside the expert matmul's shape (Inkling p150 spec §5.1, §5.5; plan 0.2 / 0.3)
 *   on one core, Mt = 1: for each output tile nt, decode its Kt NVFP4_IN weight tiles (IN orientation:
 *   rows = output, columns = K) into bf16 tiles in cb_w (ft_tensix_sfpu_nvfp4_decode.h, as
 *   nvfp4_decode_compute.c), then out[nt] = act x W^T over them, the weight unpacked to SrcA with the
 *   in-face transpose (`transpose` = 1), accumulated in an fp32 Dst at the CB table's fidelity, packed bf16.
 *   `decode` = 0 takes bf16 weight tiles from the reader instead: the same matmul over host-expanded IN tiles
 *   (transpose 1, the E2 reference) or over host-transposed tiles (transpose 0, the plan-0.2 check).
 *
 * Compile-time args: 0 cb_act  1 cb_codes  2 cb_scales  3 cb_w (Float16_b, Kt pages)  4 cb_out (Float16_b)
 * Runtime args: 0 Kt  1 Nt  2 decode  3 transpose
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 0.3).
 * @issues None
 * @todo None
 */

#include <stdint.h>

#include "ft_tensix_cb_formats.h"
#include "ft_tensix_compute.h"
#include "ft_tensix_compute_cb.h"
#include "ft_tensix_compute_matmul.h"
#include "ft_tensix_compute_sfpu.h"
#include "ft_tensix_sfpu_nvfp4_decode.h"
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

#define DST_REGISTER 0u

#ifdef FT_TRISC_MATH
#define MATMUL_HIGH_FIDELITY (FT_CB_MATH_FIDELITY != 0)
#define MATMUL_INNER_LOOPS (MATMUL_HIGH_FIDELITY ? (uint32_t)FT_CB_MATH_FIDELITY : 1u)
#define MATMUL_FIDELITY_INCREMENT (MATMUL_HIGH_FIDELITY ? 1u : 0u)
#endif

/** Decode one NVFP4_IN tile (codes + scales) into one bf16 page of cb_w. */
static void decode_tile(uint32_t cb_codes, uint32_t cb_scales, uint32_t cb_w)
{
    FT_TENSIX_MATH(ft_tensix_math_datacopy_init((uint32_t)ft_cb_unpack_num_face_rows[cb_codes] *
                                                ft_cb_unpack_num_face_cols[cb_codes]));
    FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_wait_front(cb_codes, 1));
    FT_TENSIX_UNPACK(ft_tensix_unpack_a(cb_codes, 0));
    FT_TENSIX_MATH(ft_tensix_math_datacopy(0));
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_wait_front(cb_scales, 1));
    FT_TENSIX_UNPACK(ft_tensix_unpack_a(cb_scales, 0));
    FT_TENSIX_MATH(ft_tensix_math_datacopy(1));
    FT_TENSIX_MATH(ft_tensix_math_nvfp4_decode_tile_init());
    FT_TENSIX_MATH(ft_tensix_math_nvfp4_decode_tile());
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_codes, 1));
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_scales, 1));
    FT_TENSIX_MATH(ft_tensix_math_dest_section_done());
    FT_TENSIX_PACK(ft_tensix_compute_cb_reserve_back(cb_w, 1));
    FT_TENSIX_PACK(ft_tensix_packer_wait_for_math_done());
    FT_TENSIX_PACK(ft_tensix_pack_tile(0, cb_w));
    FT_TENSIX_PACK(ft_tensix_pack_dest_section_done(FT_CB_DST_ACCUM_FP32));
    FT_TENSIX_PACK(ft_tensix_compute_cb_push_back(cb_w, 1));
}

void kernel_main(void)
{
    const uint32_t cb_act = ft_tensix_compile_time_arg(0);
    const uint32_t cb_codes = ft_tensix_compile_time_arg(1);
    const uint32_t cb_scales = ft_tensix_compile_time_arg(2);
    const uint32_t cb_w = ft_tensix_compile_time_arg(3);
    const uint32_t cb_out = ft_tensix_compile_time_arg(4);
    const uint32_t kt_tiles = ft_tensix_runtime_arg(0);
    const uint32_t nt_tiles = ft_tensix_runtime_arg(1);
    const uint32_t decode = ft_tensix_runtime_arg(2);
    const uint32_t transpose = ft_tensix_runtime_arg(3);

    /* Matmul source order: the weight (cb_w) is SrcA, the activation SrcB. */
    FT_TENSIX_UNPACK(ft_tensix_unpack_hw_configure_ab(
        ft_cb_unpack_src_format[cb_w], ft_cb_unpack_src_format[cb_act], ft_cb_unpack_dst_format[cb_w],
        ft_cb_unpack_dst_format[cb_act], ft_cb_unpack_tile_face_rows[cb_w], ft_cb_unpack_tile_face_rows[cb_act],
        ft_cb_unpack_tile_num_faces[cb_w], ft_cb_unpack_tile_num_faces[cb_act], ft_tensix_cb(cb_w)->fifo_page_size,
        ft_tensix_cb(cb_act)->fifo_page_size));
    FT_TENSIX_MATH(ft_tensix_math_pack_sync_init());
    FT_TENSIX_MATH(ft_tensix_math_hw_configure(ft_cb_unpack_dst_format[cb_w], ft_cb_unpack_dst_format[cb_act],
                                               FT_CB_DST_ACCUM_FP32));
    FT_TENSIX_PACK(ft_tensix_pack_hw_configure(ft_cb_pack_src_format[cb_out], ft_cb_pack_dst_format[cb_out],
                                               ft_tensix_cb(cb_out)->fifo_page_size,
                                               ft_cb_pack_tile_num_faces[cb_out], ft_cb_pack_partial_face[cb_out],
                                               0, FT_CB_DST_ACCUM_FP32));
    FT_TENSIX_PACK(ft_tensix_pack_init(ft_cb_pack_src_format[cb_out], ft_cb_pack_tile_face_rows[cb_out],
                                       ft_cb_pack_tile_num_faces[cb_out], 1));
    FT_TENSIX_PACK(ft_tensix_pack_dest_init());
    FT_TENSIX_UNPACK(ft_tensix_compute_cb_wait_front(cb_act, (int32_t)kt_tiles));

    for (uint32_t nt = 0; nt < nt_tiles; nt++) {
        if (decode) {
            FT_TENSIX_UNPACK(ft_tensix_unpack_reconfigure_srca_format(ft_cb_unpack_src_format[cb_codes],
                                                                      ft_cb_unpack_dst_format[cb_codes],
                                                                      ft_tensix_cb(cb_codes)->fifo_page_size));
            FT_TENSIX_UNPACK(ft_tensix_unpack_a_init(ft_cb_unpack_tile_face_rows[cb_codes],
                                                     (uint32_t)ft_cb_unpack_num_face_rows[cb_codes] *
                                                         ft_cb_unpack_num_face_cols[cb_codes]));
            for (uint32_t kt = 0; kt < kt_tiles; kt++)
                decode_tile(cb_codes, cb_scales, cb_w);
            FT_TENSIX_UNPACK(ft_tensix_unpack_reconfigure_srca_format(ft_cb_unpack_src_format[cb_w],
                                                                      ft_cb_unpack_dst_format[cb_w],
                                                                      ft_tensix_cb(cb_w)->fifo_page_size));
        }
        FT_TENSIX_MATH(ft_tensix_math_matmul_init(transpose, MATMUL_FIDELITY_INCREMENT, MATMUL_INNER_LOOPS,
                                                  MATMUL_HIGH_FIDELITY));
        FT_TENSIX_UNPACK(ft_tensix_unpack_ab_matmul_init(
            transpose,
            (uint32_t)ft_cb_unpack_tile_num_faces[cb_w] * ft_cb_unpack_tile_face_rows[cb_w] * FT_TENSIX_FACE_C_DIM - 1u,
            (uint32_t)ft_cb_unpack_tile_num_faces[cb_act] * ft_cb_unpack_tile_face_rows[cb_act] * FT_TENSIX_FACE_C_DIM -
                1u,
            1u));
        FT_TENSIX_MATH(ft_tensix_math_wait_for_dest_available());
        for (uint32_t kt = 0; kt < kt_tiles; kt++) {
            FT_TENSIX_UNPACK(ft_tensix_compute_cb_wait_front(cb_w, 1));
            FT_TENSIX_UNPACK(ft_tensix_unpack_ab_matmul(cb_act, cb_w, kt, 0, 1));
            FT_TENSIX_MATH(ft_tensix_math_matmul(DST_REGISTER));
            FT_TENSIX_UNPACK(ft_tensix_compute_cb_pop_front(cb_w, 1));
        }
        FT_TENSIX_MATH(ft_tensix_math_dest_section_done());
        FT_TENSIX_PACK(ft_tensix_compute_cb_reserve_back(cb_out, 1));
        FT_TENSIX_PACK(ft_tensix_packer_wait_for_math_done());
        FT_TENSIX_PACK(ft_tensix_pack_tile(DST_REGISTER, cb_out));
        FT_TENSIX_PACK(ft_tensix_pack_dest_section_done(FT_CB_DST_ACCUM_FP32));
        FT_TENSIX_PACK(ft_tensix_compute_cb_push_back(cb_out, 1));
    }
}
