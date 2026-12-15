/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_nvfp4_isa_card.c
 * @brief Inkling-2-Mini on p150, plan 0.2 (G0), on the card: what the unpacker makes of every datum the
 *   NVFP4 / MXFP8 decode routes start from. One core runs a plain unpack -> Dst (fp32) -> pack Float32
 *   copy (kernels/bfp6_sfpu_floor_compute.c) over the probe's tile sets (ft_tt_nvfp4_isa.h):
 *   - codes:  all 16 e2m1 codes at every nibble position of a BFP4_B tile under E = 127
 *   - scales: the constant-1.0 BFP4_B tile with exponent S, all 256 S (route S-a's scale tile)
 *   - nvfp4:  real NVFP4_IN tiles unpacked unchanged (route S-b's "normal" unpack)
 *   - lut:    the codes through the e2m1 SFPLUTFP32 step (ft_tensix_sfpu_e2m1_lut.h), and its red build
 *   - fp8:    all 256 Fp8_e4m3 bytes (MXFP8's datums, subnormals included)
 *   GATE: every gated element's bits == the definition. RED, in the same run: the card's output scored
 *   against a deliberately wrong expectation (nibble order / exponent + 1 / subnormal flush) DIFFERS.
 *   FACTS: the card's value of each code, the S and fp8 bytes it gets wrong, -0, NaN and the extremes.
 *
 * Environment: FT_TT_TENSIX_INDEX (default 75), FT_TT_FIRMWARE_DIR (one program directory),
 * FT_TT_PROGRAM_DIR (holds nvisa_bfp4, nvisa_lut, nvisa_lutred, nvisa_fp8). Built by Makefile.nvfp4isa; programs and the core
 * probes by run_nvfp4_isa_probe.sh.
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 0.2).
 * @issues Not yet covered: the forced shared exponent (its Blackhole config address is not in the public ISA
 *         pages), ELWMUL fp8 x Bfp and the SrcA-transpose matmul (plan 0.2, spec §14).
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
#include "ft_tt_nvfp4_isa.h"
#include "ft_tt_program_directory.h"
#include "ft_tt_test_report.h"

#define FLOAT32_TILE 4096u
#define TIMEOUT_MS 20000u
#define DRAM_IN_BANK 2u
#define DRAM_OUT_BANK 4u
#define DRAM_BASE 0x00200000u

typedef struct probe_context {
    ft_tt_hardware_session session;
    ft_tt_firmware_set firmware;
    uint16_t x, y;
    ft_tt_noc_coord dram[8];
} probe_context;

static int noc_io(const probe_context *c, ft_tt_noc_coord at, uint32_t address, void *buf, size_t bytes, int write)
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

/** One copy run: `tiles` input tiles of `tile_bytes` from DRAM bank 2 to Float32 tiles in bank 4. */
static int copy_launch(probe_context *c, const ft_tt_kernel_program *program, uint32_t tiles, uint32_t tile_bytes)
{
    unsigned char cb_buffer[FT_TT_NUM_CIRCULAR_BUFFERS * FT_TT_WORDS_PER_LOCAL_CB_CONFIG * 4];
    ft_tt_launch_cb_entry placed[3];
    ft_tt_op_cb_request requests[3] = {{1, tile_bytes, 2u}, {16, FLOAT32_TILE, 2u}, {24, 64u, 1u}};
    uint32_t reader[6], writer[5], compute[1] = {tiles};
    ft_tt_launch_config config;
    ft_tt_op_args args[5];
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
    reader[4] = 1u;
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
    return ft_tt_op_launch(&c->session.noc, c->x, c->y, &config, cb_buffer, sizeof(cb_buffer), args, 5u, TIMEOUT_MS,
                           NULL);
}

static float as_float(uint32_t bits)
{
    float f;

    memcpy(&f, &bits, sizeof(f));
    return f;
}

/** FACTS: each code's card value (and whether every position agrees), -0 kept or not. */
static void facts_codes(const unsigned char *in, const uint32_t *card)
{
    for (uint32_t code = 0; code < 16u; code++) {
        uint32_t first = 0, seen = 0, agree = 1;

        for (uint32_t t = 0; t < FT_TT_NVFP4_ISA_BFP4_TILES; t++)
            for (uint32_t k = 0; k < FT_TT_NVFP4_ISA_TILE_VALUES; k++)
                if ((k + t) % 16u == code) {
                    uint32_t v = card[t * FT_TT_NVFP4_ISA_TILE_VALUES + k];

                    agree &= !seen || v == first;
                    first = seen ? first : v;
                    seen = 1;
                }
        ft_tt_test_step("FACT code 0x%x -> %-10g (0x%08x) %s", code, (double)as_float(first), first,
                        agree ? "at every nibble position" : "DIFFERS BY POSITION");
    }
    (void)in;
}

/** FACTS: the S whose scale value is not 2^(S-127), and the extremes. */
static void facts_scales(const unsigned char *in, const uint32_t *card)
{
    uint32_t wrong = 0;

    for (uint32_t s = 0; s < 256u; s++) {
        const uint32_t index = (s / 64u) * FT_TT_NVFP4_ISA_TILE_VALUES + (s % 64u) * 16u; /* face row s % 64 */
        int gated;
        const uint32_t want = ft_tt_nvfp4_isa_expect(FT_TT_NVFP4_ISA_SCALES, in, index, FT_TT_NVFP4_ISA_RED_NONE, &gated);

        if (card[index] != want && (wrong++ < 8u || !gated))
            ft_tt_test_step("FACT scale S = %u -> %g (0x%08x), definition 0x%08x%s", s, (double)as_float(card[index]),
                            card[index], want, gated ? "" : " (reported only)");
    }
    ft_tt_test_step("FACT scale S: %u of 256 bytes not 2^(S-127)", wrong);
}

/** FACTS: the fp8 bytes the card reads differently, NaN and -0. */
static void facts_fp8(const unsigned char *in, const uint32_t *card)
{
    uint32_t wrong = 0;

    for (uint32_t b = 0; b < 256u; b++) {
        int gated;
        const uint32_t want = ft_tt_nvfp4_isa_expect(FT_TT_NVFP4_ISA_FP8, in, b, FT_TT_NVFP4_ISA_RED_NONE, &gated);

        if ((card[b] != want && wrong++ < 12u) || !gated || b == 0x80u || b == 0x01u || b == 0x08u)
            ft_tt_test_step("FACT fp8 0x%02x -> %g (0x%08x), definition 0x%08x%s", b, (double)as_float(card[b]), card[b],
                            want, gated ? "" : " (NaN input, reported only)");
    }
    ft_tt_test_step("FACT fp8: %u of 254 non-NaN bytes differ from the e4m3 value", wrong);
}

/**
 * One set through one program. `red_program`: the program is a red build (a code mutation), so its
 * output must DIFFER from the definition and EQUAL the red expectation instead.
 */
static void stage(probe_context *c, ft_tt_nvfp4_isa_set set, const char *program_name, ft_tt_nvfp4_isa_red red,
                  const char *what, int red_program)
{
    const uint32_t tiles = ft_tt_nvfp4_isa_tiles(set);
    const size_t in_bytes = ft_tt_nvfp4_isa_input_bytes(set);
    unsigned char *in = malloc(in_bytes);
    uint32_t *card = malloc((size_t)tiles * FLOAT32_TILE);
    ft_tt_program_directory program;
    uint32_t bad = 0, red_bad = 0;
    int rc = load_program(program_name, &program);

    ft_tt_test_check_fmt("program loads", rc == FT_TT_OK, "%s: %s", program_name, ft_tt_error_string(rc));
    if (rc != FT_TT_OK || !in || !card || ft_tt_nvfp4_isa_input(set, in) != 0)
        goto done;
    memset(card, 0xA5, (size_t)tiles * FLOAT32_TILE);
    rc = noc_io(c, c->dram[DRAM_IN_BANK], DRAM_BASE, in, in_bytes, 1);
    if (rc == FT_TT_OK)
        rc = noc_io(c, c->dram[DRAM_OUT_BANK], DRAM_BASE, card, (size_t)tiles * FLOAT32_TILE, 1);
    if (rc == FT_TT_OK)
        rc = copy_launch(c, &program.program, tiles, (uint32_t)(in_bytes / tiles));
    if (rc == FT_TT_OK)
        rc = noc_io(c, c->dram[DRAM_OUT_BANK], DRAM_BASE, card, (size_t)tiles * FLOAT32_TILE, 0);
    if (rc == FT_TT_OK) {
        bad = ft_tt_nvfp4_isa_mismatches(set, in, card, FT_TT_NVFP4_ISA_RED_NONE);
        red_bad = ft_tt_nvfp4_isa_mismatches(set, in, card, red);
    }
    if (red_program) {
        ft_tt_test_check_fmt("RED BUILD: card values DIFFER from the definition", rc == FT_TT_OK && bad > 0u,
                             "%s: %u differ (%s)", what, bad, ft_tt_error_string(rc));
        ft_tt_test_check_fmt("RED BUILD: ... and equal the mutation's values", rc == FT_TT_OK && red_bad == 0u,
                             "%s: %u differ", what, red_bad);
        goto release;
    }
    ft_tt_test_check_fmt("GATE: card values == the definition", rc == FT_TT_OK && bad == 0u, "%s: %u of %u differ (%s)",
                         what, bad, tiles * FT_TT_NVFP4_ISA_TILE_VALUES, ft_tt_error_string(rc));
    ft_tt_test_check_fmt("RED: the same output against a wrong expectation DIFFERS", rc == FT_TT_OK && red_bad > 0u,
                         "%s: %u differ", what, red_bad);
    if (rc == FT_TT_OK) {
        if (set == FT_TT_NVFP4_ISA_CODES)
            facts_codes(in, card);
        if (set == FT_TT_NVFP4_ISA_SCALES)
            facts_scales(in, card);
        if (set == FT_TT_NVFP4_ISA_FP8)
            facts_fp8(in, card);
        if (set == FT_TT_NVFP4_ISA_LUT)
            facts_codes(in, card);
    }
release:
    ft_tt_program_directory_release(&program);
done:
    free(in);
    free(card);
}

int main(void)
{
    probe_context c;
    uint32_t index = 75u;
    int rc;

    memset(&c, 0, sizeof(c));
    rc = ft_tt_hardware_session_open(&c.session);
    ft_tt_test_check_fmt("card opens", rc == FT_TT_OK, "%s", ft_tt_error_string(rc));
    if (rc != FT_TT_OK)
        return ft_tt_test_finish();
    (void)ft_tt_tensix_index_from_environment(&index);
    rc = ft_tt_hardware_session_tensix(&c.session, index, &c.x, &c.y);
    if (rc == FT_TT_OK)
        rc = ft_tt_hardware_session_claim_cores(&c.session, &index, 1u, "inkling p150 nvfp4 isa probe", NULL, NULL);
    for (uint32_t bank = 0; bank < 8u && rc == FT_TT_OK; bank++)
        rc = ft_tt_coord_dram_bank(&c.session.grid, bank, FT_TT_COORD_TRANSLATED, &c.dram[bank]);
    if (rc == FT_TT_OK)
        rc = ft_tt_firmware_set_load(ft_tt_firmware_directory(), &c.firmware);
    if (rc == FT_TT_OK)
        rc = ft_tt_core_boot_firmware(&c.session.noc, c.x, c.y, &c.firmware, NULL);
    ft_tt_test_check_fmt("Tensix claimed, firmware up", rc == FT_TT_OK, "index %u at (%u,%u): %s", index, c.x, c.y,
                         ft_tt_error_string(rc));
    if (rc == FT_TT_OK) {
        stage(&c, FT_TT_NVFP4_ISA_CODES, "nvisa_bfp4", FT_TT_NVFP4_ISA_RED_NIBBLE_ORDER, "codes (BFP4_B, E = 127)", 0);
        stage(&c, FT_TT_NVFP4_ISA_SCALES, "nvisa_bfp4", FT_TT_NVFP4_ISA_RED_EXPONENT_PLUS_1, "scales (2^(S-127))", 0);
        stage(&c, FT_TT_NVFP4_ISA_NVFP4, "nvisa_bfp4", FT_TT_NVFP4_ISA_RED_EXPONENT_PLUS_1, "NVFP4_IN as BFP4_B", 0);
        stage(&c, FT_TT_NVFP4_ISA_LUT, "nvisa_lut", FT_TT_NVFP4_ISA_RED_LUT_SLOPE, "e2m1 SFPLUTFP32", 0);
        stage(&c, FT_TT_NVFP4_ISA_LUT, "nvisa_lutred", FT_TT_NVFP4_ISA_RED_LUT_SLOPE, "e2m1 SFPLUTFP32 (7x - 8)", 1);
        stage(&c, FT_TT_NVFP4_ISA_FP8, "nvisa_fp8", FT_TT_NVFP4_ISA_RED_SUBNORMAL_FLUSH, "Fp8_e4m3 (256 bytes)", 0);
    }
    ft_tt_hardware_session_close(&c.session);
    return ft_tt_test_finish();
}
