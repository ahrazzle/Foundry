#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_nvfp4_decode_bench.sh — Inkling-2-Mini on p150, plan 0.3 (G1) on the card host: build the NVFP4 decode
#   route R1 programs (the real one, its two red builds, the route-2 floor, its Float32-out build, the
#   decode-in-matmul program and its red), the host model (reds) and the
#   card binary, probe the cores, run, probe again, and check every core is idle. The caller holds the card
#   (a scheduler --tt job, or a card lock); this script takes none.
#
#   OUT=<dir> FD=<foundry checkout> PROG=<dir> [CORE_INDEX=75] [PROBE_CORES=all] bash run_nvfp4_decode_bench.sh
#
# Result: $OUT/result.txt (ALLDONE last), $OUT/bench.txt the full card log.
# status: new 2026-12-15.  issues: none known.  todo: none.
set -u
FD=${FD:?foundry checkout}
OUT=${OUT:?output directory}
PROG=${PROG:?program directory}
CORE_INDEX=${CORE_INDEX:-75}
PROBE_CORES=${PROBE_CORES:-all}
K=$FD/tt/kernels
T=$FD/tt/tools/build/ft_tt_core
rm -rf "$OUT"; mkdir -p "$OUT" "$PROG"
RES=$OUT/result.txt; : > "$RES"
say () { echo "$@" >> "$RES"; }
stop () { say "$@"; say ALLDONE; exit 1; }
say "=== NVFP4 decode route R1 bench (plan 0.3)  $(date -Is)"

build () { # name reader compute writer cbtable reader-ct compute-ct writer-ct [defines]
  rm -rf "$PROG/$1"
  RELOCATE_KERNEL_TEXT=1 READER_CTARGS=$6 COMPUTE_CTARGS=$7 WRITER_CTARGS=$8 KERNEL_DEFINES="${9:-}" \
    CB_TABLE=$K/cb_tables/$5.cbtable \
    bash "$FD/tt/build_tensix_program.sh" "$K/$2" "$K/$3" "$K/$4" "$PROG/$1" > "$OUT/build_$1.log" 2>&1
  local rc=$?
  say "program $1 rc=$rc $(ls "$PROG/$1"/*.elf 2>/dev/null | wc -l) elf"
  [ $rc = 0 ] || { tail -12 "$OUT/build_$1.log" | sed 's/^/   /' >> "$RES"; stop "PROGRAM BUILD FAILED"; }
}
dec () { build "$1" nvfp4_decode_reader.c nvfp4_decode_compute.c nvfp4_decode_writer.c nvfp4_decode 1,2 1,2,16 16,2048 "${2:-}"; }
dec nvdec
dec nvdec_lutred -DFT_E2M1_LUT_RED
dec nvdec_scalered -DFT_NVFP4_DECODE_RED_SCALE
build nvdec_f32 nvfp4_decode_reader.c nvfp4_decode_compute.c nvfp4_decode_writer.c nvfp4_decode_f32 1,2 1,2,16 16,4096
mm () { build "$1" nvfp4_decode_matmul_reader.c nvfp4_decode_matmul_compute.c nvfp4_decode_writer.c nvfp4_decode_matmul \
  0,1,2,3 0,1,2,3,16 16,2048 "${2:-}"; }
mm nvmm
mm nvmm_lutred -DFT_E2M1_LUT_RED
build nvdec_floor bfp6_sfpu_floor_reader.c bfp6_sfpu_floor_compute.c bfp_split_matmul_writer.c bfp6_sfpu_floor \
  1,576 1,16 16,1088
for r in nvdec_lutred nvdec_scalered; do
  cmp -s "$PROG/nvdec/trisc1.elf" "$PROG/$r/trisc1.elf" && stop "RED BUILD $r IDENTICAL TO THE REAL ONE"
done
# ft_tt_core's health probe runs its own vector_add triad (the builder's default program).
rm -rf "$PROG/vector_add"
bash "$FD/tt/build_tensix_program.sh" "$K/vector_add_reader.c" "$K/vector_add_compute.c" "$K/vector_add_writer.c" \
  "$PROG/vector_add" > "$OUT/build_vector_add.log" 2>&1 || stop "VECTOR_ADD BUILD FAILED"
for f in fw_brisc.elf fw_ncrisc.elf fw_trisc0.elf fw_trisc1.elf fw_trisc2.elf; do
  cmp -s "$PROG/nvdec/$f" "$PROG/nvdec_floor/$f" || say "FIRMWARE DIFFERS: $f"
done

cd "$FD/tt/tests" && rm -rf build-nvfp4dec && make -f Makefile.nvfp4dec model > "$OUT/model_build.log" 2>&1 &&
  make -f Makefile.nvfp4dec PHASE1B=1 card >> "$OUT/model_build.log" 2>&1 || stop "BENCH BUILD FAILED"
./build-nvfp4dec/test_nvfp4_decode_model > "$OUT/model.txt" 2>&1
say "host model rc=$? $(tail -1 "$OUT/model.txt")"
make -C "$FD/tt/tools" PHASE1B=1 -j2 > "$OUT/tools.log" 2>&1 || stop "TOOLS DID NOT BUILD"

VA="--program $PROG/vector_add --i-know-this-must-be-a-vector-add-triad"
# shellcheck disable=SC2086
FT_TT_DRIVER=udrv "$T" probe "$PROBE_CORES" --write --driver udrv $VA > "$OUT/cores_before.txt" 2>&1
say "cores before: $(grep -a '^probe:' "$OUT/cores_before.txt" | tail -1)"
FT_TT_DRIVER=udrv FT_TT_FIRMWARE_DIR=$PROG/nvdec FT_TT_PROGRAM_DIR=$PROG FT_TT_TENSIX_INDEX=$CORE_INDEX \
  timeout 900 ./build-nvfp4dec/test_nvfp4_decode_card > "$OUT/bench.txt" 2>&1
say "bench rc=$?"
grep -a "ok \|FAIL\|FACT\|PRICE" "$OUT/bench.txt" | cut -c1-240 | sed 's/^/   /' >> "$RES"
# shellcheck disable=SC2086
FT_TT_DRIVER=udrv "$T" probe "$PROBE_CORES" --write --driver udrv $VA > "$OUT/cores_after.txt" 2>&1
say "cores after: $(grep -a '^probe:' "$OUT/cores_after.txt" | tail -1)"
FT_TT_DRIVER=udrv "$T" status all --driver udrv > "$OUT/status_after.txt" 2>&1
say "status all: $(tail -3 "$OUT/status_after.txt" | tr '\n' ' ')"
say "finished $(date -Is)"
say ALLDONE
