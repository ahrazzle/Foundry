/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_nvfp4_decode_card.c
 * @brief Inkling-2-Mini on p150, plan 0.3 (G1), on the card: NVFP4 decode route R1 on one core
 *   (kernels/nvfp4_decode_{reader,compute,writer}.c), 4,096 NVFP4_IN tiles -> bf16 tiles.
 *   - GATE DRAM-fed: every bf16 tile IDENTICAL to the definition (ft_tt_nvfp4_decode.h, == ft_nvfp4_expand_tiles
 *     by the model test) in the bf16 packer's form (-0 as +0). RED in the same run: the output against the
 *     S + 1 expectation DIFFERS. GATE Float32: packed Float32, the definition bit for bit, -0 included.
 *   - GATE L1-fed: tile t IDENTICAL to the definition of input tile t % slots.
 *   - RED BUILDS: the LUT red (7x - 8) and the scale red (rebias 121) DIFFER from the definition and
 *     EQUAL their predicted values.
 *   - FACTS: what the route makes of S = 0 and the e4m3 subnormal scales (S = 1..7), not in the release.
 *   - MATMUL (Mt 1, Kt 72, Nt 16): GATE E2, the decode path's output bytes == the same matmul over
 *     host-expanded tiles; GATE 0.2, the SrcA-transpose matmul == the plain one over host-transposed tiles;
 *     reds (transpose off, the LUT red build); prices a weight tile and the decode's share d.
 *   - PRICE: us a tile on the device wall clock (reader entry -> writer end), DRAM-fed at depth 1 / 4 / 8,
 *     L1-fed, output dropped (the decoded tile's consumer is the same core's matmul) and written; the
 *     route-2 floor (one unpack + copy + pack, no decode) beside it. Every arm best and worst of
 *     NVDEC_REPEATS launches, and the whole block twice (rerun spread).
 *
 * Environment: FT_TT_TENSIX_INDEX (default 75), FT_TT_FIRMWARE_DIR (one program directory),
 * FT_TT_PROGRAM_DIR (holds nvdec, nvdec_lutred, nvdec_scalered, nvdec_floor, nvdec_f32, nvmm, nvmm_lutred),
 * NVDEC_REPEATS (default 5).
 * Built by Makefile.nvfp4dec; programs and the core probes by run_nvfp4_decode_bench.sh.
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 0.3).
 * @issues None
 * @todo None
 */

#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../ft_tt_op_dispatch.h"
#include "../ft_tt_op_l1_layout.h"
#include "ft_tt_hardware_session.h"
#include "ft_tt_nvfp4_decode.h"
#include "ft_tt_program_directory.h"
#include "ft_tt_test_report.h"

#define TILES 4096u
#define FACT_TILES 4u
#define GATE_DEPTH 4u
#define TIMEOUT_MS 20000u
#define DRAM_IN_BANK 2u
#define DRAM_OUT_BANK 4u
#define DRAM_BASE 0x00200000u
#define TICKS_PER_US 1350.0 /* AICLK default; the wall clock measured 1,346.7 ticks/us (qwen36 §12 P1) */
#define BFP8_TILE 1088u

typedef struct bench_context {
    ft_tt_hardware_session session;
    ft_tt_firmware_set firmware;
    uint16_t x, y;
    ft_tt_noc_coord dram[8];
    uint32_t repeats;
} bench_context;

typedef struct arm {
    uint32_t depth, l1_fed, drop, out_bytes; /* out_bytes 0 = bf16 (2048) */
} arm;

static int noc_io(const bench_context *c, ft_tt_noc_coord at, uint32_t address, void *buf, size_t bytes, int write)
{
    for (size_t off = 0; off < bytes; off += 0x10000u) {
        size_t chunk = bytes - off < 0x10000u ? bytes - off : 0x10000u;
        int rc = write ? c->session.noc.write(c->session.noc.user, (uint16_t)at.x, (uint16_t)at.y, address + off,
                                              (const unsigned char *)buf + off, chunk)
                       : c->session.noc.read(c->session.noc.user, (uint16_t)at.x, (uint16_t)at.y, address + off,
                                             (unsigned char *)buf + off, chunk);

        if (rc != FT_TT_OK)
            return rc;
    }
    return FT_TT_OK;
}

static int load_program(const char *name, ft_tt_program_directory *out)
{
    char path[512];
    const char *root = getenv("FT_TT_PROGRAM_DIR");

    snprintf(path, sizeof(path), "%s/%s", root && *root ? root : ".", name);
    return ft_tt_program_directory_load(path, 0x1Fu, out);
}

static const ft_tt_noc_coord *core(const bench_context *c, ft_tt_noc_coord *at)
{
    at->x = c->x;
    at->y = c->y;
    return at;
}

/** One R1 launch: `tiles` NVFP4_IN tiles from DRAM bank 2, bf16 tiles to bank 4 unless dropped. */
static int decode_launch(bench_context *c, const ft_tt_kernel_program *program, uint32_t tiles, arm a,
                         uint32_t *ticks)
{
    unsigned char cb_buffer[FT_TT_NUM_CIRCULAR_BUFFERS * FT_TT_WORDS_PER_LOCAL_CB_CONFIG * 4];
    ft_tt_launch_cb_entry placed[4];
    ft_tt_op_cb_request requests[4] = {{1, FT_TT_NVFP4_DECODE_IN_BYTES, (uint16_t)(2u * a.depth)},
                                       {2, FT_TT_NVFP4_DECODE_IN_BYTES, (uint16_t)(2u * a.depth)},
                                       {16, a.out_bytes ? a.out_bytes : FT_TT_NVFP4_DECODE_OUT_BYTES, 4u},
                                       {24, 64u, 1u}};
    uint32_t reader[7], writer[6], compute[1] = {tiles}, status[2] = {0, 0};
    ft_tt_launch_config config;
    ft_tt_op_args args[5];
    ft_tt_noc_coord at;
    int rc = ft_tt_op_program_load(&c->session.noc, c->x, c->y, program, NULL, &config);

    if (rc == FT_TT_OK)
        rc = ft_tt_op_cb_place(requests, 4u, placed, cb_buffer, sizeof(cb_buffer), &config.local_cb_mask);
    if (rc != FT_TT_OK)
        return rc;
    config.local_cb_config_address = FT_TT_OP_CB_CONFIG_ADDRESS;
    config.brisc_noc_id = 0u;
    reader[0] = tiles;
    reader[1] = c->dram[DRAM_IN_BANK].x;
    reader[2] = c->dram[DRAM_IN_BANK].y;
    reader[3] = DRAM_BASE;
    reader[4] = a.depth;
    reader[5] = placed[3].address;
    reader[6] = a.l1_fed;
    writer[0] = tiles;
    writer[1] = c->dram[DRAM_OUT_BANK].x;
    writer[2] = c->dram[DRAM_OUT_BANK].y;
    writer[3] = DRAM_BASE;
    writer[4] = placed[3].address;
    writer[5] = a.drop;
    args[0] = (ft_tt_op_args){FT_TT_PROC_DM0, reader, 7u};
    args[1] = (ft_tt_op_args){FT_TT_PROC_DM1, writer, 6u};
    args[2] = (ft_tt_op_args){FT_TT_PROC_MATH0, compute, 1u};
    args[3] = (ft_tt_op_args){FT_TT_PROC_MATH1, compute, 1u};
    args[4] = (ft_tt_op_args){FT_TT_PROC_MATH2, compute, 1u};
    rc = ft_tt_op_launch(&c->session.noc, c->x, c->y, &config, cb_buffer, sizeof(cb_buffer), args, 5u, TIMEOUT_MS,
                         NULL);
    if (rc == FT_TT_OK)
        rc = noc_io(c, *core(c, &at), placed[3].address, status, sizeof(status), 0);
    *ticks = status[1] - status[0];
    return rc;
}

/** The route-2 floor (kernels/bfp6_sfpu_floor_*.c): one BFP4_B unpack + copy + pack BFP8_B, no decode. */
static int floor_launch(bench_context *c, const ft_tt_kernel_program *program, uint32_t tiles, uint32_t depth,
                        uint32_t *ticks)
{
    unsigned char cb_buffer[FT_TT_NUM_CIRCULAR_BUFFERS * FT_TT_WORDS_PER_LOCAL_CB_CONFIG * 4];
    ft_tt_launch_cb_entry placed[3];
    ft_tt_op_cb_request requests[3] = {{1, FT_TT_NVFP4_DECODE_IN_BYTES, (uint16_t)(2u * depth)}, {16, BFP8_TILE, 4u},
                                       {24, 64u, 1u}};
    uint32_t reader[6], writer[5], compute[1] = {tiles}, status[2] = {0, 0};
    ft_tt_launch_config config;
    ft_tt_op_args args[5];
    ft_tt_noc_coord at;
    int rc = ft_tt_op_program_load(&c->session.noc, c->x, c->y, program, NULL, &config);

    if (rc == FT_TT_OK)
        rc = ft_tt_op_cb_place(requests, 3u, placed, cb_buffer, sizeof(cb_buffer), &config.local_cb_mask);
    if (rc != FT_TT_OK)
        return rc;
    config.local_cb_config_address = FT_TT_OP_CB_CONFIG_ADDRESS;
    config.brisc_noc_id = 0u;
    reader[0] = tiles;
    reader[1] = c->dram[DRAM_IN_BANK].x;
    reader[2] = c->dram[DRAM_IN_BANK].y;
    reader[3] = DRAM_BASE;
    reader[4] = depth;
    reader[5] = placed[2].address;
    writer[0] = tiles;
    writer[1] = c->dram[DRAM_OUT_BANK].x;
    writer[2] = c->dram[DRAM_OUT_BANK].y;
    writer[3] = DRAM_BASE;
    writer[4] = placed[2].address;
    args[0] = (ft_tt_op_args){FT_TT_PROC_DM0, reader, 6u};
    args[1] = (ft_tt_op_args){FT_TT_PROC_DM1, writer, 5u};
    args[2] = (ft_tt_op_args){FT_TT_PROC_MATH0, compute, 1u};
    args[3] = (ft_tt_op_args){FT_TT_PROC_MATH1, compute, 1u};
    args[4] = (ft_tt_op_args){FT_TT_PROC_MATH2, compute, 1u};
    rc = ft_tt_op_launch(&c->session.noc, c->x, c->y, &config, cb_buffer, sizeof(cb_buffer), args, 5u, TIMEOUT_MS,
                         NULL);
    if (rc == FT_TT_OK)
        rc = noc_io(c, *core(c, &at), placed[2].address, status, sizeof(status), 0);
    *ticks = status[1] - status[0];
    return rc;
}

/** Decode `count` tiles already in DRAM with `program`, read the bf16 tiles back into `out`. */
static int decode_run(bench_context *c, const char *program_name, uint32_t count, arm a, uint16_t *out)
{
    ft_tt_program_directory program;
    uint32_t ticks;
    int rc = load_program(program_name, &program);

    if (rc != FT_TT_OK)
        return rc;
    memset(out, 0xA5, (size_t)count * FT_TT_NVFP4_DECODE_OUT_BYTES);
    rc = noc_io(c, c->dram[DRAM_OUT_BANK], DRAM_BASE, out, (size_t)count * FT_TT_NVFP4_DECODE_OUT_BYTES, 1);
    if (rc == FT_TT_OK)
        rc = decode_launch(c, &program.program, count, a, &ticks);
    if (rc == FT_TT_OK)
        rc = noc_io(c, c->dram[DRAM_OUT_BANK], DRAM_BASE, out, (size_t)count * FT_TT_NVFP4_DECODE_OUT_BYTES, 0);
    ft_tt_program_directory_release(&program);
    return rc;
}

/** FACTS when a gate fails: mismatches by e2m1 code, with the first (card, definition) bf16 pair. */
static void facts_by_code(const unsigned char *in, const uint16_t *got, const uint16_t *want, uint32_t count)
{
    uint32_t bad[16] = {0}, first_got[16] = {0}, first_want[16] = {0}, first_s[16] = {0};

    for (uint32_t i = 0; i < count * FT_TT_NVFP4_DECODE_TILE_VALUES; i++) {
        const unsigned char *tile = in + (size_t)(i / FT_TT_NVFP4_DECODE_TILE_VALUES) * FT_TT_NVFP4_DECODE_IN_BYTES;
        uint32_t k = i % FT_TT_NVFP4_DECODE_TILE_VALUES, code = (tile[64u + k / 2u] >> (k % 2u ? 4 : 0)) & 15u;

        if (got[i] != want[i] && bad[code]++ == 0u) {
            first_got[code] = got[i];
            first_want[code] = want[i];
            first_s[code] = tile[k / 16u];
        }
    }
    for (uint32_t code = 0; code < 16u; code++)
        if (bad[code])
            ft_tt_test_step("FACT code 0x%x: %u values differ; first S 0x%02x card 0x%04x, definition 0x%04x", code,
                            bad[code], first_s[code], first_got[code], first_want[code]);
}

static void stage_gates(bench_context *c, const unsigned char *in, uint16_t *got, uint16_t *want, uint16_t *red)
{
    const arm dram = {GATE_DEPTH, 0u, 0u, 0u}, l1 = {GATE_DEPTH, 1u, 0u, 0u};
    const uint32_t slots = 2u * GATE_DEPTH;
    size_t bad, red_bad;
    int rc;

    ft_tt_nvfp4_decode_expect(in, TILES, FT_TT_NVFP4_DECODE_RED_NONE, want);
    ft_tt_nvfp4_decode_bf16_packed(want, TILES);
    rc = decode_run(c, "nvdec", TILES, dram, got);
    bad = ft_tt_nvfp4_decode_mismatches(got, want, TILES);
    ft_tt_nvfp4_decode_expect(in, TILES, FT_TT_NVFP4_DECODE_RED_S_PLUS_1, red);
    ft_tt_nvfp4_decode_bf16_packed(red, TILES);
    red_bad = ft_tt_nvfp4_decode_mismatches(got, red, TILES);
    ft_tt_test_check_fmt("GATE DRAM-fed: bf16 tiles IDENTICAL to the definition (-0 as +0)", rc == FT_TT_OK && bad == 0u,
                         "%zu of %u values differ (%s)", bad, TILES * FT_TT_NVFP4_DECODE_TILE_VALUES,
                         ft_tt_error_string(rc));
    ft_tt_test_check_fmt("RED: the same output against the S + 1 expectation DIFFERS", rc == FT_TT_OK && red_bad > 0u,
                         "%zu differ", red_bad);
    if (rc == FT_TT_OK && bad)
        facts_by_code(in, got, want, TILES);

    rc = decode_run(c, "nvdec", TILES, l1, got);
    for (uint32_t t = 0; t < TILES; t++)
        memcpy(red + (size_t)t * FT_TT_NVFP4_DECODE_TILE_VALUES,
               want + (size_t)(t % slots) * FT_TT_NVFP4_DECODE_TILE_VALUES, FT_TT_NVFP4_DECODE_OUT_BYTES);
    bad = ft_tt_nvfp4_decode_mismatches(got, red, TILES);
    ft_tt_test_check_fmt("GATE L1-fed: tile t IDENTICAL to the definition (-0 as +0) of input tile t % slots",
                         rc == FT_TT_OK && bad == 0u, "%zu differ, %u slots (%s)", bad, slots, ft_tt_error_string(rc));

    rc = decode_run(c, "nvdec_lutred", TILES, dram, got);
    bad = ft_tt_nvfp4_decode_mismatches(got, want, TILES);
    ft_tt_nvfp4_decode_expect(in, TILES, FT_TT_NVFP4_DECODE_RED_LUT, red);
    ft_tt_nvfp4_decode_bf16_packed(red, TILES);
    red_bad = ft_tt_nvfp4_decode_mismatches(got, red, TILES);
    ft_tt_test_check_fmt("RED BUILD lut (7x - 8): DIFFERS from the definition", rc == FT_TT_OK && bad > 0u,
                         "%zu differ (%s)", bad, ft_tt_error_string(rc));
    ft_tt_test_check_fmt("RED BUILD lut: ... and equals its predicted values", rc == FT_TT_OK && red_bad == 0u,
                         "%zu differ", red_bad);

    rc = decode_run(c, "nvdec_scalered", TILES, dram, got);
    bad = ft_tt_nvfp4_decode_mismatches(got, want, TILES);
    ft_tt_nvfp4_decode_expect(in, TILES, FT_TT_NVFP4_DECODE_RED_SCALE, red);
    ft_tt_nvfp4_decode_bf16_packed(red, TILES);
    red_bad = ft_tt_nvfp4_decode_mismatches(got, red, TILES);
    ft_tt_test_check_fmt("RED BUILD scale (rebias 121): DIFFERS from the definition", rc == FT_TT_OK && bad > 0u,
                         "%zu differ (%s)", bad, ft_tt_error_string(rc));
    ft_tt_test_check_fmt("RED BUILD scale: ... and equals its predicted values (x 2)", rc == FT_TT_OK && red_bad == 0u,
                         "%zu differ", red_bad);
}

/** FACTS: S = 0..7 (face row b has S = b % 8). Reported per S, not gated. */
static void stage_subnormal(bench_context *c, uint16_t *got, uint16_t *want)
{
    unsigned char in[FACT_TILES * FT_TT_NVFP4_DECODE_IN_BYTES];
    const arm dram = {GATE_DEPTH, 0u, 0u, 0u};
    uint32_t wrong[8] = {0}, zero[8] = {0}, total[8] = {0};
    int rc = ft_tt_nvfp4_decode_input(FT_TT_NVFP4_DECODE_SUBNORMAL, FACT_TILES, in) == 0 ? FT_TT_OK : FT_TT_EINVAL;

    if (rc == FT_TT_OK)
        rc = noc_io(c, c->dram[DRAM_IN_BANK], DRAM_BASE, in, sizeof(in), 1);
    if (rc == FT_TT_OK)
        rc = decode_run(c, "nvdec", FACT_TILES, dram, got);
    ft_tt_test_check_fmt("subnormal-scale tiles decode (facts follow)", rc == FT_TT_OK, "%s", ft_tt_error_string(rc));
    if (rc != FT_TT_OK)
        return;
    ft_tt_nvfp4_decode_expect(in, FACT_TILES, FT_TT_NVFP4_DECODE_RED_NONE, want);
    for (uint32_t i = 0; i < FACT_TILES * FT_TT_NVFP4_DECODE_TILE_VALUES; i++) {
        uint32_t s = in[(i / FT_TT_NVFP4_DECODE_TILE_VALUES) * FT_TT_NVFP4_DECODE_IN_BYTES +
                        (i % FT_TT_NVFP4_DECODE_TILE_VALUES) / 16u];

        total[s & 7u]++;
        wrong[s & 7u] += got[i] != want[i];
        zero[s & 7u] += (got[i] & 0x7FFFu) == 0u;
    }
    for (uint32_t s = 0; s < 8u; s++)
        ft_tt_test_step("FACT scale S = 0x%02x: %u of %u values differ from e2m1 x e4m3, %u read as +-0", s, wrong[s],
                        total[s], zero[s]);
}


/* ================================================================ Float32 out (the exact SFPU result) */

#define F32_TILES 64u
#define F32_TILE 4096u

/** GATE: the decode of the first F32_TILES tiles packed Float32 (program `name`) is the definition bit for
 *  bit, the e2m1 -0 included: the SFPU's exact result, before the bf16 packer writes -0 as +0. */
static void stage_f32_fact(bench_context *c, const unsigned char *in, const char *name, uint16_t *want)
{
    ft_tt_program_directory program;
    const arm a = {GATE_DEPTH, 0u, 0u, F32_TILE};
    uint32_t *card = malloc((size_t)F32_TILES * F32_TILE), ticks = 0, bad = 0, minus_zero = 0, plus_zero = 0, other = 0;
    int rc = load_program(name, &program);

    if (rc != FT_TT_OK || !card) {
        ft_tt_test_check_fmt("fp32 diagnostic program loads", 0, "%s: %s", name, ft_tt_error_string(rc));
        free(card);
        return;
    }
    memset(card, 0xA5, (size_t)F32_TILES * F32_TILE);
    rc = noc_io(c, c->dram[DRAM_OUT_BANK], DRAM_BASE, card, (size_t)F32_TILES * F32_TILE, 1);
    if (rc == FT_TT_OK)
        rc = decode_launch(c, &program.program, F32_TILES, a, &ticks);
    if (rc == FT_TT_OK)
        rc = noc_io(c, c->dram[DRAM_OUT_BANK], DRAM_BASE, card, (size_t)F32_TILES * F32_TILE, 0);
    ft_tt_nvfp4_decode_expect(in, F32_TILES, FT_TT_NVFP4_DECODE_RED_NONE, want);
    for (uint32_t i = 0; i < F32_TILES * FT_TT_NVFP4_DECODE_TILE_VALUES && rc == FT_TT_OK; i++) {
        const unsigned char *tile = in + (size_t)(i / FT_TT_NVFP4_DECODE_TILE_VALUES) * FT_TT_NVFP4_DECODE_IN_BYTES;
        uint32_t k = i % FT_TT_NVFP4_DECODE_TILE_VALUES, code = (tile[64u + k / 2u] >> (k % 2u ? 4 : 0)) & 15u;

        bad += (card[i] >> 16) != want[i] || (card[i] & 0xFFFFu) != 0u;
        if (code == 8u) {
            minus_zero += card[i] == 0x80000000u;
            plus_zero += card[i] == 0u;
            other += card[i] != 0x80000000u && card[i] != 0u;
        }
    }
    ft_tt_test_check_fmt("GATE Float32-packed decode IDENTICAL to the definition, -0 included",
                         rc == FT_TT_OK && bad == 0u && plus_zero == 0u && other == 0u && minus_zero > 0u,
                         "%s: %u of %u differ; code 0x8 -> -0 %u, +0 %u, other %u (%s)", name, bad,
                         F32_TILES * FT_TT_NVFP4_DECODE_TILE_VALUES, minus_zero, plus_zero, other, ft_tt_error_string(rc));
    ft_tt_program_directory_release(&program);
    free(card);
}

/* ================================================================ decode inside the expert matmul */

#define MM_KT 72u /* w13: K = 2304 */
#define MM_NT 16u
#define MM_W_TILES (MM_KT * MM_NT)
#define MM_DEPTH 8u
#define DRAM_ACT_BANK 1u

typedef enum mm_mode { MM_DECODE = 0, MM_BF16_IN = 1, MM_BF16_HOST_T = 2, MM_BF16_IN_NO_T = 3 } mm_mode;

static int mm_launch(bench_context *c, const ft_tt_kernel_program *program, mm_mode mode, uint32_t *ticks)
{
    unsigned char cb_buffer[FT_TT_NUM_CIRCULAR_BUFFERS * FT_TT_WORDS_PER_LOCAL_CB_CONFIG * 4];
    ft_tt_launch_cb_entry placed[6];
    ft_tt_op_cb_request requests[6] = {{0, FT_TT_NVFP4_DECODE_OUT_BYTES, MM_KT},
                                       {1, FT_TT_NVFP4_DECODE_IN_BYTES, 2u * MM_DEPTH},
                                       {2, FT_TT_NVFP4_DECODE_IN_BYTES, 2u * MM_DEPTH},
                                       {3, FT_TT_NVFP4_DECODE_OUT_BYTES, MM_KT},
                                       {16, FT_TT_NVFP4_DECODE_OUT_BYTES, 2u},
                                       {24, 64u, 1u}};
    const uint32_t decode = mode == MM_DECODE, transpose = mode == MM_DECODE || mode == MM_BF16_IN;
    uint32_t reader[9], writer[6], compute[4] = {MM_KT, MM_NT, decode, transpose}, status[2] = {0, 0};
    ft_tt_launch_config config;
    ft_tt_op_args args[5];
    ft_tt_noc_coord at;
    int rc = ft_tt_op_program_load(&c->session.noc, c->x, c->y, program, NULL, &config);

    if (rc == FT_TT_OK)
        rc = ft_tt_op_cb_place(requests, 6u, placed, cb_buffer, sizeof(cb_buffer), &config.local_cb_mask);
    if (rc != FT_TT_OK)
        return rc;
    config.local_cb_config_address = FT_TT_OP_CB_CONFIG_ADDRESS;
    config.brisc_noc_id = 0u;
    reader[0] = MM_KT;
    reader[1] = MM_NT;
    reader[2] = c->dram[DRAM_IN_BANK].x;
    reader[3] = c->dram[DRAM_IN_BANK].y;
    reader[4] = DRAM_BASE + 0x01000000u; /* the activation, after the weights, in the same bank */
    reader[5] = DRAM_BASE;
    reader[6] = decode;
    reader[7] = placed[5].address;
    reader[8] = MM_DEPTH;
    writer[0] = MM_NT;
    writer[1] = c->dram[DRAM_OUT_BANK].x;
    writer[2] = c->dram[DRAM_OUT_BANK].y;
    writer[3] = DRAM_BASE;
    writer[4] = placed[5].address;
    writer[5] = 0u;
    args[0] = (ft_tt_op_args){FT_TT_PROC_DM0, reader, 9u};
    args[1] = (ft_tt_op_args){FT_TT_PROC_DM1, writer, 6u};
    args[2] = (ft_tt_op_args){FT_TT_PROC_MATH0, compute, 4u};
    args[3] = (ft_tt_op_args){FT_TT_PROC_MATH1, compute, 4u};
    args[4] = (ft_tt_op_args){FT_TT_PROC_MATH2, compute, 4u};
    rc = ft_tt_op_launch(&c->session.noc, c->x, c->y, &config, cb_buffer, sizeof(cb_buffer), args, 5u, TIMEOUT_MS,
                         NULL);
    if (rc == FT_TT_OK)
        rc = noc_io(c, *core(c, &at), placed[5].address, status, sizeof(status), 0);
    *ticks = status[1] - status[0];
    return rc;
}

static uint16_t bf16_bits(float f)
{
    uint32_t b;

    memcpy(&b, &f, sizeof(b));
    return (uint16_t)(b >> 16);
}

static float bf16_value(uint16_t h)
{
    uint32_t b = (uint32_t)h << 16;
    float f;

    memcpy(&f, &b, sizeof(f));
    return f;
}

/** Put `weights` (bytes) and the activation in DRAM, run `mode` `repeats` times, read the Nt output tiles. */
static int mm_run(bench_context *c, const char *name, mm_mode mode, const void *weights, size_t weight_bytes,
                  const uint16_t *act, uint16_t *out, uint32_t *best)
{
    ft_tt_program_directory program;
    uint32_t ticks = 0;
    int rc = load_program(name, &program);

    *best = 0xFFFFFFFFu;
    if (rc != FT_TT_OK)
        return rc;
    rc = noc_io(c, c->dram[DRAM_IN_BANK], DRAM_BASE, (void *)(uintptr_t)weights, weight_bytes, 1);
    if (rc == FT_TT_OK)
        rc = noc_io(c, c->dram[DRAM_IN_BANK], DRAM_BASE + 0x01000000u, (void *)(uintptr_t)act,
                    (size_t)MM_KT * FT_TT_NVFP4_DECODE_OUT_BYTES, 1);
    memset(out, 0xA5, (size_t)MM_NT * FT_TT_NVFP4_DECODE_OUT_BYTES);
    if (rc == FT_TT_OK)
        rc = noc_io(c, c->dram[DRAM_OUT_BANK], DRAM_BASE, out, (size_t)MM_NT * FT_TT_NVFP4_DECODE_OUT_BYTES, 1);
    for (uint32_t r = 0; r < c->repeats && rc == FT_TT_OK; r++) {
        rc = mm_launch(c, &program.program, mode, &ticks);
        *best = ticks < *best ? ticks : *best;
    }
    if (rc == FT_TT_OK)
        rc = noc_io(c, c->dram[DRAM_OUT_BANK], DRAM_BASE, out, (size_t)MM_NT * FT_TT_NVFP4_DECODE_OUT_BYTES, 0);
    ft_tt_program_directory_release(&program);
    return rc;
}

static size_t mm_differ(const uint16_t *a, const uint16_t *b)
{
    size_t bad = 0;

    for (size_t i = 0; i < (size_t)MM_NT * FT_TT_NVFP4_DECODE_TILE_VALUES; i++)
        bad += a[i] != b[i];
    return bad;
}

/**
 * Mt = 1, Kt 72 (w13's K), Nt 16. GATE E2: the decode path's output bytes == the same matmul over the
 * host-expanded IN tiles (transpose on). GATE 0.2: that == the matmul over host-transposed tiles (transpose
 * off). REDs: IN tiles with the transpose off DIFFER; the LUT red build DIFFERS. A sanity PCC against an fp64
 * host reference (not a byte gate). PRICE: us a weight tile for each.
 */
static void stage_matmul(bench_context *c)
{
    unsigned char *w = malloc((size_t)MM_W_TILES * FT_TT_NVFP4_DECODE_IN_BYTES);
    uint16_t *w_in = malloc((size_t)MM_W_TILES * FT_TT_NVFP4_DECODE_OUT_BYTES);
    uint16_t *w_t = malloc((size_t)MM_W_TILES * FT_TT_NVFP4_DECODE_OUT_BYTES);
    uint16_t *act = malloc((size_t)MM_KT * FT_TT_NVFP4_DECODE_OUT_BYTES);
    uint16_t *out[5];
    uint32_t ticks[5];
    static const char *what[5] = {"decode + transposed matmul (R1 in the matmul)", "bf16 IN tiles, transposed matmul",
                                  "bf16 host-transposed tiles, plain matmul", "RED bf16 IN tiles, transpose OFF",
                                  "RED BUILD lut, decode + matmul"};
    double sxy = 0, sxx = 0, syy = 0, sx = 0, sy = 0, n = 0;
    uint64_t state = 0x243F6A8885A308D3ull;
    int rc = FT_TT_OK;

    for (int i = 0; i < 5; i++)
        out[i] = malloc((size_t)MM_NT * FT_TT_NVFP4_DECODE_OUT_BYTES);
    if (!w || !w_in || !w_t || !act || !out[0] || !out[1] || !out[2] || !out[3] || !out[4] ||
        ft_tt_nvfp4_decode_matrix(FT_TT_NVFP4_DECODE_GATE, MM_NT, MM_KT, w) != 0) {
        ft_tt_test_check("matmul stage host buffers", 0, "");
        goto done;
    }
    ft_tt_nvfp4_decode_expect(w, MM_W_TILES, FT_TT_NVFP4_DECODE_RED_NONE, w_in);
    ft_tt_nvfp4_decode_transpose_tiles(w_in, MM_W_TILES, w_t);
    for (size_t i = 0; i < (size_t)MM_KT * FT_TT_NVFP4_DECODE_TILE_VALUES; i++) {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        act[i] = bf16_bits((float)((double)(state * 0x2545F4914F6CDD1Dull >> 11) / (double)(1ull << 53) * 2.0 - 1.0) /
                           64.0f);
    }
    rc = mm_run(c, "nvmm", MM_DECODE, w, (size_t)MM_W_TILES * FT_TT_NVFP4_DECODE_IN_BYTES, act, out[0], &ticks[0]);
    if (rc == FT_TT_OK)
        rc = mm_run(c, "nvmm", MM_BF16_IN, w_in, (size_t)MM_W_TILES * FT_TT_NVFP4_DECODE_OUT_BYTES, act, out[1],
                    &ticks[1]);
    if (rc == FT_TT_OK)
        rc = mm_run(c, "nvmm", MM_BF16_HOST_T, w_t, (size_t)MM_W_TILES * FT_TT_NVFP4_DECODE_OUT_BYTES, act, out[2],
                    &ticks[2]);
    if (rc == FT_TT_OK)
        rc = mm_run(c, "nvmm", MM_BF16_IN_NO_T, w_in, (size_t)MM_W_TILES * FT_TT_NVFP4_DECODE_OUT_BYTES, act, out[3],
                    &ticks[3]);
    if (rc == FT_TT_OK)
        rc = mm_run(c, "nvmm_lutred", MM_DECODE, w, (size_t)MM_W_TILES * FT_TT_NVFP4_DECODE_IN_BYTES, act, out[4],
                    &ticks[4]);
    ft_tt_test_check_fmt("matmul runs", rc == FT_TT_OK, "%s", ft_tt_error_string(rc));
    if (rc != FT_TT_OK)
        goto done;
    ft_tt_test_check_fmt("GATE E2: decode-path matmul bytes == the matmul over host-expanded tiles",
                         mm_differ(out[0], out[1]) == 0u, "%zu of %u differ", mm_differ(out[0], out[1]),
                         MM_NT * FT_TT_NVFP4_DECODE_TILE_VALUES);
    ft_tt_test_check_fmt("GATE 0.2: SrcA-transpose matmul bytes == the matmul over host-transposed tiles",
                         mm_differ(out[1], out[2]) == 0u, "%zu differ", mm_differ(out[1], out[2]));
    ft_tt_test_check_fmt("RED: IN tiles with the transpose OFF DIFFER", mm_differ(out[3], out[2]) > 0u, "%zu differ",
                         mm_differ(out[3], out[2]));
    ft_tt_test_check_fmt("RED BUILD lut: decode + matmul DIFFERS", mm_differ(out[4], out[1]) > 0u, "%zu differ",
                         mm_differ(out[4], out[1]));
    /* fp64 reference, row 0..31: out[r][n] = sum_k act[r][k] * W[n][k] */
    for (uint32_t nt = 0; nt < MM_NT; nt++)
        for (uint32_t r = 0; r < 32u; r++)
            for (uint32_t col = 0; col < 32u; col++) {
                double ref = 0;

                for (uint32_t kt = 0; kt < MM_KT; kt++)
                    for (uint32_t k = 0; k < 32u; k++)
                        ref += (double)bf16_value(act[(size_t)kt * 1024u + ft_tt_nvfp4_decode_face_index(r, k)]) *
                               (double)bf16_value(
                                   w_in[((size_t)nt * MM_KT + kt) * 1024u + ft_tt_nvfp4_decode_face_index(col, k)]);
                {
                    double got = bf16_value(out[0][(size_t)nt * 1024u + ft_tt_nvfp4_decode_face_index(r, col)]);

                    sx += ref;
                    sy += got;
                    sxx += ref * ref;
                    syy += got * got;
                    sxy += ref * got;
                    n += 1;
                }
            }
    {
        double pcc = (n * sxy - sx * sy) / sqrt((n * sxx - sx * sx) * (n * syy - sy * sy));

        ft_tt_test_check_fmt("sanity: decode-path output vs an fp64 host matmul, PCC > 0.9999", pcc > 0.9999, "PCC %.7f",
                             pcc);
    }
    for (int i = 0; i < 5; i++)
        ft_tt_test_step("PRICE %-44s %.4f us a weight tile (Kt %u, Nt %u, one core)", what[i],
                        (double)ticks[i] / TICKS_PER_US / MM_W_TILES, MM_KT, MM_NT);
    ft_tt_test_step("FACT decode cost inside the matmul d = %.4f us a tile (decode path - bf16 IN path)",
                    ((double)ticks[0] - (double)ticks[1]) / TICKS_PER_US / MM_W_TILES);
done:
    free(w);
    free(w_in);
    free(w_t);
    free(act);
    for (int i = 0; i < 5; i++)
        free(out[i]);
}

typedef struct price {
    uint32_t best, worst;
} price;

static price price_arm(bench_context *c, const ft_tt_kernel_program *program, arm a, int floor)
{
    price p = {0xFFFFFFFFu, 0u};

    for (uint32_t r = 0; r < c->repeats; r++) {
        uint32_t ticks = 0;
        int rc = floor ? floor_launch(c, program, TILES, a.depth, &ticks) : decode_launch(c, program, TILES, a, &ticks);

        if (rc != FT_TT_OK) {
            ft_tt_test_check_fmt("price launch", 0, "%s", ft_tt_error_string(rc));
            return p;
        }
        p.best = ticks < p.best ? ticks : p.best;
        p.worst = ticks > p.worst ? ticks : p.worst;
    }
    return p;
}

static double us_a_tile(uint32_t ticks)
{
    return (double)ticks / TICKS_PER_US / TILES;
}

static void stage_prices(bench_context *c, const unsigned char *in)
{
    static const struct {
        const char *name;
        arm a;
        int floor;
    } arms[] = {
        {"R1 DRAM-fed depth 1, dropped", {1u, 0u, 1u, 0u}, 0}, {"R1 DRAM-fed depth 4, dropped", {4u, 0u, 1u, 0u}, 0},
        {"R1 DRAM-fed depth 8, dropped", {8u, 0u, 1u, 0u}, 0}, {"R1 L1-fed, dropped", {4u, 1u, 1u, 0u}, 0},
        {"R1 DRAM-fed depth 4, written", {4u, 0u, 0u, 0u}, 0}, {"floor: unpack+copy+pack, depth 4, written", {4u, 0u, 0u, 0u}, 1},
    };
    enum { ARMS = sizeof(arms) / sizeof(arms[0]) };
    ft_tt_program_directory decode, floor;
    price round[2][ARMS];
    int rc = load_program("nvdec", &decode);

    if (rc == FT_TT_OK)
        rc = load_program("nvdec_floor", &floor);
    ft_tt_test_check_fmt("price programs load", rc == FT_TT_OK, "%s", ft_tt_error_string(rc));
    if (rc != FT_TT_OK)
        return;
    rc = noc_io(c, c->dram[DRAM_IN_BANK], DRAM_BASE, (void *)(uintptr_t)in, (size_t)TILES * FT_TT_NVFP4_DECODE_IN_BYTES, 1);
    for (uint32_t r = 0; r < 2u && rc == FT_TT_OK; r++)
        for (uint32_t i = 0; i < ARMS; i++)
            round[r][i] = price_arm(c, arms[i].floor ? &floor.program : &decode.program, arms[i].a, arms[i].floor);
    for (uint32_t i = 0; i < ARMS && rc == FT_TT_OK; i++) {
        double a = us_a_tile(round[0][i].best), b = us_a_tile(round[1][i].best);
        double spread = (a > b ? a - b : b - a) / (a < b ? a : b) * 100.0;

        ft_tt_test_step("PRICE %-44s %.4f us/tile best (worst %.4f); rerun %.4f, %.2f %% apart", arms[i].name, a,
                        us_a_tile(round[0][i].worst), b, spread);
        if (!arms[i].floor && arms[i].a.depth == 4u && !arms[i].a.l1_fed && arms[i].a.drop)
            ft_tt_test_check_fmt("PRICE reproduces within 1 % on a rerun (R1 DRAM-fed depth 4, dropped)", spread <= 1.0,
                                 "%.2f %%", spread);
    }
    ft_tt_program_directory_release(&decode);
    ft_tt_program_directory_release(&floor);
}

int main(void)
{
    bench_context c;
    uint32_t index = 75u;
    const char *repeats = getenv("NVDEC_REPEATS");
    unsigned char *in = malloc((size_t)TILES * FT_TT_NVFP4_DECODE_IN_BYTES);
    uint16_t *got = malloc((size_t)TILES * FT_TT_NVFP4_DECODE_OUT_BYTES);
    uint16_t *want = malloc((size_t)TILES * FT_TT_NVFP4_DECODE_OUT_BYTES);
    uint16_t *red = malloc((size_t)TILES * FT_TT_NVFP4_DECODE_OUT_BYTES);
    int rc;

    memset(&c, 0, sizeof(c));
    c.repeats = repeats && *repeats ? (uint32_t)strtoul(repeats, NULL, 10) : 5u;
    if (!in || !got || !want || !red || ft_tt_nvfp4_decode_input(FT_TT_NVFP4_DECODE_GATE, TILES, in) != 0) {
        ft_tt_test_check("host inputs", 0, "");
        return ft_tt_test_finish();
    }
    rc = ft_tt_hardware_session_open(&c.session);
    ft_tt_test_check_fmt("card opens", rc == FT_TT_OK, "%s", ft_tt_error_string(rc));
    if (rc != FT_TT_OK)
        return ft_tt_test_finish();
    (void)ft_tt_tensix_index_from_environment(&index);
    rc = ft_tt_hardware_session_tensix(&c.session, index, &c.x, &c.y);
    if (rc == FT_TT_OK)
        rc = ft_tt_hardware_session_claim_cores(&c.session, &index, 1u, "inkling p150 nvfp4 decode bench", NULL, NULL);
    for (uint32_t bank = 0; bank < 8u && rc == FT_TT_OK; bank++)
        rc = ft_tt_coord_dram_bank(&c.session.grid, bank, FT_TT_COORD_TRANSLATED, &c.dram[bank]);
    if (rc == FT_TT_OK)
        rc = ft_tt_firmware_set_load(ft_tt_firmware_directory(), &c.firmware);
    if (rc == FT_TT_OK)
        rc = ft_tt_core_boot_firmware(&c.session.noc, c.x, c.y, &c.firmware, NULL);
    ft_tt_test_check_fmt("Tensix claimed, firmware up", rc == FT_TT_OK, "index %u at (%u,%u): %s", index, c.x, c.y,
                         ft_tt_error_string(rc));
    if (rc == FT_TT_OK)
        rc = noc_io(&c, c.dram[DRAM_IN_BANK], DRAM_BASE, in, (size_t)TILES * FT_TT_NVFP4_DECODE_IN_BYTES, 1);
    if (rc == FT_TT_OK) {
        stage_gates(&c, in, got, want, red);
        stage_subnormal(&c, got, want);
        rc = noc_io(&c, c.dram[DRAM_IN_BANK], DRAM_BASE, in, (size_t)TILES * FT_TT_NVFP4_DECODE_IN_BYTES, 1);
        stage_f32_fact(&c, in, "nvdec_f32", want);
        stage_prices(&c, in);
        stage_matmul(&c);
    }
    ft_tt_hardware_session_close(&c.session);
    free(in);
    free(got);
    free(want);
    free(red);
    return ft_tt_test_finish();
}
