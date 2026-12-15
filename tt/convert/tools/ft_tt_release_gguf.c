/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file ft_tt_release_gguf.c
 * @brief CLI: the release-exact GGUF of a low-bit release, and the metadata GGUF beside its FTTW
 *   artifact (convert/ft_tt_release_gguf.h).
 *
 *   ft_tt_release_gguf MODEL.safetensors TEMPLATE.gguf OUT.gguf [--layers N]
 *   ft_tt_release_gguf --meta IN.gguf ARTIFACT.fttw OUT.meta.gguf
 *
 * Exit 0 written (and every twin check equal), 3 written but a twin check differs, 1 failed.
 *
 * @status New 2026-12-15 (Inkling-2-Mini on p150, plan 3.3).
 * @issues None
 * @todo None
 */

#define _DEFAULT_SOURCE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>

#include "ft_tt_release_convert.h"
#include "ft_tt_release_gguf.h"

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

static int usage(void)
{
    fprintf(stderr, "usage: ft_tt_release_gguf MODEL.safetensors TEMPLATE.gguf OUT.gguf [--layers N]\n"
                    "       ft_tt_release_gguf --meta IN.gguf ARTIFACT.fttw OUT.meta.gguf\n");
    return 2;
}

int main(int argc, char **argv)
{
    ft_tt_release_gguf_report r;
    unsigned long layers = 24;
    int rc;

    if (argc == 5 && !strcmp(argv[1], "--meta")) {
        uint32_t kept = 0;

        rc = ft_tt_release_meta_gguf(argv[2], argv[3], argv[4], &kept);
        printf("meta: rc %d tensors %u peak_rss_kib %ld\n", rc, kept, peak_rss_kib());
        return rc == FT_TT_RELEASE_OK ? 0 : 1;
    }
    if (argc != 4 && !(argc == 6 && !strcmp(argv[4], "--layers")))
        return usage();
    if (argc == 6)
        layers = strtoul(argv[5], NULL, 10);
    rc = ft_tt_release_gguf(argv[1], (uint32_t)layers, argv[2], argv[3], &r);
    printf("release_gguf: rc %d tensors %u from_release %u from_template %u appended %u bytes %llu checked %u "
           "check_mismatches %u peak_rss_kib %ld\n",
           rc, r.tensors, r.from_release, r.from_template, r.appended, (unsigned long long)r.bytes, r.checked,
           r.check_mismatches, peak_rss_kib());
    if (rc != FT_TT_RELEASE_OK)
        return 1;
    return r.check_mismatches ? 3 : 0;
}
