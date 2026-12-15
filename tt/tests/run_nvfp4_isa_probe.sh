#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_nvfp4_isa_probe.sh — Inkling-2-Mini on p150, plan 0.2 (G0) on the card host: build the probe's two
#   program directories (BFP4_B and Fp8_e4m3 in, Float32 out), the host model (reds) and the card binary,
#   probe the cores, run, probe again, and check every core is idle. The caller holds the card (a
#   scheduler --tt job, or a card lock); this script takes none.
#
#   OUT=<dir> FD=<foundry checkout> PROG=<dir> [CORE_INDEX=75] [PROBE_CORES=71-87,90-139] bash run_nvfp4_isa_probe.sh
#
# Result: $OUT/result.txt (ALLDONE last), $OUT/probe.txt the full card log.
# status: new 2026-12-15.  issues: none known.  todo: none.
set -u
FD=${FD:?foundry checkout}
OUT=${OUT:?output directory}
PROG=${PROG:?program directory}
CORE_INDEX=${CORE_INDEX:-75}
PROBE_CORES=${PROBE_CORES:-71-87,90-139}
K=$FD/tt/kernels
T=$FD/tt/tools/build/ft_tt_core
rm -rf "$OUT"; mkdir -p "$OUT" "$PROG"
RES=$OUT/result.txt; : > "$RES"
say () { echo "$@" >> "$RES"; }
stop () { say "$@"; say ALLDONE; exit 1; }
say "=== NVFP4 ISA probe (plan 0.2)  $(date -Is)"

build () { # name input-tile-bytes cbtable compute-kernel [defines]
  rm -rf "$PROG/nvisa_$1"
  RELOCATE_KERNEL_TEXT=1 READER_CTARGS=1,$2 COMPUTE_CTARGS=1,16 WRITER_CTARGS=16,4096 KERNEL_DEFINES="${5:-}" \
    CB_TABLE=$K/cb_tables/nvfp4_isa_$3.cbtable \
    bash "$FD/tt/build_tensix_program.sh" "$K/bfp6_sfpu_floor_reader.c" "$K/$4" \
    "$K/bfp_split_matmul_writer.c" "$PROG/nvisa_$1" > "$OUT/build_$1.log" 2>&1
  local rc=$?
  say "program nvisa_$1 rc=$rc $(ls "$PROG/nvisa_$1"/*.elf 2>/dev/null | wc -l) elf"
  [ $rc = 0 ] || { tail -8 "$OUT/build_$1.log" | sed 's/^/   /' >> "$RES"; stop "PROGRAM BUILD FAILED"; }
}
build bfp4 576 bfp4 bfp6_sfpu_floor_compute.c
build fp8 1024 fp8 bfp6_sfpu_floor_compute.c
build lut 576 bfp4 nvfp4_isa_lut_compute.c
build lutred 576 bfp4 nvfp4_isa_lut_compute.c -DFT_E2M1_LUT_RED
cmp -s "$PROG/nvisa_lut/trisc1.elf" "$PROG/nvisa_lutred/trisc1.elf" && stop "RED BUILD IDENTICAL TO THE REAL ONE"
# ft_tt_core's health probe runs its own vector_add triad (the builder's default program).
rm -rf "$PROG/vector_add"
bash "$FD/tt/build_tensix_program.sh" "$K/vector_add_reader.c" "$K/vector_add_compute.c" "$K/vector_add_writer.c" \
  "$PROG/vector_add" > "$OUT/build_vector_add.log" 2>&1 || stop "VECTOR_ADD BUILD FAILED"
for f in fw_brisc.elf fw_ncrisc.elf fw_trisc0.elf fw_trisc1.elf fw_trisc2.elf; do
  cmp -s "$PROG/nvisa_bfp4/$f" "$PROG/nvisa_fp8/$f" || say "FIRMWARE DIFFERS: $f"
done

cd "$FD/tt/tests" && rm -rf build-nvfp4isa && make -f Makefile.nvfp4isa model > "$OUT/model_build.log" 2>&1 &&
  make -f Makefile.nvfp4isa PHASE1B=1 card >> "$OUT/model_build.log" 2>&1 || stop "PROBE BUILD FAILED"
./build-nvfp4isa/test_nvfp4_isa_model > "$OUT/model.txt" 2>&1
say "host model rc=$? $(tail -1 "$OUT/model.txt")"
make -C "$FD/tt/tools" PHASE1B=1 -j2 > "$OUT/tools.log" 2>&1 || stop "TOOLS DID NOT BUILD"

VA="--program $PROG/vector_add --i-know-this-must-be-a-vector-add-triad"
# shellcheck disable=SC2086
FT_TT_DRIVER=udrv "$T" probe "$PROBE_CORES" --write --driver udrv $VA > "$OUT/cores_before.txt" 2>&1
say "cores before: $(grep -a '^probe:' "$OUT/cores_before.txt" | tail -1)"
FT_TT_DRIVER=udrv FT_TT_FIRMWARE_DIR=$PROG/nvisa_bfp4 FT_TT_PROGRAM_DIR=$PROG FT_TT_TENSIX_INDEX=$CORE_INDEX \
  timeout 900 ./build-nvfp4isa/test_nvfp4_isa_card > "$OUT/probe.txt" 2>&1
say "probe rc=$?"
grep -a "ok \|FAIL\|FACT" "$OUT/probe.txt" | cut -c1-240 | sed 's/^/   /' >> "$RES"
# shellcheck disable=SC2086
FT_TT_DRIVER=udrv "$T" probe "$PROBE_CORES" --write --driver udrv $VA > "$OUT/cores_after.txt" 2>&1
say "cores after: $(grep -a '^probe:' "$OUT/cores_after.txt" | tail -1)"
FT_TT_DRIVER=udrv "$T" status all --driver udrv > "$OUT/status_after.txt" 2>&1
say "status all: $(tail -3 "$OUT/status_after.txt" | tr '\n' ' ')"
say "finished $(date -Is)"
say ALLDONE
