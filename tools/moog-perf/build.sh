#!/usr/bin/env bash
# Prototype: build a faster MOOGSILENT from a moog17scat checkout, same numbers.
#
#   tools/moog-perf/build.sh /path/to/moog17scat      (pinned commit 53d3f64)
#
# 1. -O2 -ffp-contract=off (the stock Makefile has no -O flag, i.e. -O0;
#    fp-contract off keeps arm64 from fusing multiply-adds, so results stay
#    bit-identical to the -O0 build).
# 2. moog17scat-fast.patch: no `rm`/`clear` shell-outs in silent mode, and
#    Barklem damping data read from a binary copy (Barklem*.dat.bin, written
#    once by barkbin with the same list-directed parse) instead of ~29000
#    formatted reads on every MOOG start.
# Checked: MOOG summary files byte-identical to the stock build on 90 models
# (dwarf, giant, F star line lists). CPU per abfind call 230 -> 79 ms (129
# Fe lines), 178 -> 59 ms (giant, 130 lines), 64 -> 16 ms (10 lines).
set -euo pipefail
src=$(cd "$1" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
cd "$src"
git apply "$here/moog17scat-fast.patch"
sed -i.bak 's#^FC = gfortran #FC = gfortran -O2 -ffp-contract=off #' Makefile
make
gfortran -O2 -ffp-contract=off -fno-range-check -w -fallow-argument-mismatch \
    -o barkbin Barkbin.f Blankstring.o
./barkbin
