#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

INK_NCARD="${INK_NCARD:-2}"
WITH_GUI="0"
for arg in "$@"; do
    case "$arg" in
        --with-gui) WITH_GUI="1" ;;
        --ncard=*) INK_NCARD="${arg#*=}" ;;
    esac
done

echo "=== Building sfnx-inkling2-pascal (Pure Pascal sm_61 ONLY, INK_NCARD=${INK_NCARD}) ==="
make -j"$(nproc)" INK_NCARD="${INK_NCARD}" build test
make INK_NCARD="${INK_NCARD}" sass-check isa-check

if [ "${WITH_GUI}" = "1" ]; then
    echo "=== Building Inkling 2 Pascal Studio (Native Linux GTK3 GUI) ==="
    make -C gui all isa-check test
fi

echo "=== Build & Pure-Pascal sm_61 / Ivy Bridge ISA Audit PASSED ==="
