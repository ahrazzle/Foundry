/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_convert_release.c
 * @brief CLI: a low-bit release (safetensors) to an FTTW v4 artifact holding the released
 *   values exactly (convert/ft_tt_release_convert.h), then a value-for-value verify.
 *
 *   ft_tt_convert_release MODEL.safetensors OUT.fttw [--layers N] [--verify-only]
 *
 * Prints the report and the peak RSS. Exit 0 only when the verify found 0 mismatches.
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 3.2).
 * @issues None
 * @todo None
 */

#define _DEFAULT_SOURCE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#include "ft_tt_release_convert.h"

static double seconds_now(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static long peak_rss_kib(void)
{
    struct rusage usage;

    getrusage(RUSAGE_SELF, &usage);
#ifdef __APPLE__
    return usage.ru_maxrss / 1024;
#else
    return usage.ru_maxrss;
#endif
}

static void print_report(const char *what, const ft_tt_release_report *r, double seconds)
{
    printf("%s: entries %u nvfp4 %u mxfp8 %u bf16 %u bytes %llu values_checked %llu value_mismatches %llu "
           "t_mismatches %llu seconds %.1f peak_rss_kib %ld\n",
           what, r->entries, r->nvfp4_tensors, r->mxfp8_tensors, r->bf16_tensors, (unsigned long long)r->bytes,
           (unsigned long long)r->values_checked, (unsigned long long)r->value_mismatches,
           (unsigned long long)r->t_mismatches, seconds, peak_rss_kib());
    fflush(stdout);
}

int main(int argc, char **argv)
{
    ft_tt_release_report report;
    unsigned long layers = 24;
    int verify_only = 0, rc;
    double t0;

    if (argc < 3) {
        fprintf(stderr, "usage: ft_tt_convert_release MODEL.safetensors OUT.fttw [--layers N] [--verify-only]\n");
        return 2;
    }
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--layers") && i + 1 < argc)
            layers = strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--verify-only"))
            verify_only = 1;
        else {
            fprintf(stderr, "ft_tt_convert_release: unknown argument %s\n", argv[i]);
            return 2;
        }
    }
    if (!verify_only) {
        t0 = seconds_now();
        rc = ft_tt_release_convert(argv[1], (uint32_t)layers, argv[2], &report);
        if (rc != FT_TT_RELEASE_OK) {
            fprintf(stderr, "ft_tt_convert_release: convert failed (%d)\n", rc);
            return 1;
        }
        print_report("convert", &report, seconds_now() - t0);
    }
    t0 = seconds_now();
    rc = ft_tt_release_verify(argv[1], (uint32_t)layers, argv[2], &report);
    if (rc != FT_TT_RELEASE_OK) {
        fprintf(stderr, "ft_tt_convert_release: verify could not compare (%d)\n", rc);
        return 1;
    }
    print_report("verify", &report, seconds_now() - t0);
    return report.value_mismatches || report.t_mismatches ? 1 : 0;
}
