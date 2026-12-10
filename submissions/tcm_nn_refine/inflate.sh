#!/usr/bin/env bash
# tcm_nn_refine inflate -- compile the integer TCM coder (with the refine stage), decode the token
# stream with the online-trained CNN (row by row, through the bridge.h C API), render the frames
# with #157's renderer and warp, driven by the archive's carrier.
#
#   bash inflate.sh <archive.zip | archive_dir | payload_file> <out_dir> [video_names]
#
# Produces <out_dir>/0.raw (1200 x 874 x 1164 x 3 headerless uint8 RGB).
# env: CC (default cc), PYTHON (default: python3 or python, whichever has numpy + torch),
#      TCM_BUILD_DIR, FZ_DEVICE (cuda | cpu; default: cuda when available),
#      FZ_BATCH (leave at 8, the batch size the frames were tuned and measured with).
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "usage: $0 <archive.zip|archive_dir|payload> <out_dir> [video_names]" >&2
  exit 2
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARCHIVE="$1"
OUT="$2"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

CCBIN="${CC:-cc}"
if ! command -v "$CCBIN" >/dev/null 2>&1; then echo "a C compiler is required (set CC)" >&2; exit 69; fi
BUILD="${TCM_BUILD_DIR:-$(mktemp -d)}"
mkdir -p "$BUILD"

# The coder is integer-only, so every build gives the same streams; -march only selects the
# hand-written AVX2 dot product on x86-64 (same choice as PR #158).  Other CPUs: compiler default.
CFLAGS=(-O3)
case "$(uname -m)" in
  x86_64|amd64)
    MARCH=x86-64
    if grep -qw sse4_2 /proc/cpuinfo 2>/dev/null; then MARCH=x86-64-v2; fi
    if grep -qw avx2 /proc/cpuinfo 2>/dev/null && grep -qw fma /proc/cpuinfo && grep -qw bmi2 /proc/cpuinfo; then MARCH=x86-64-v3; fi
    CFLAGS+=(-march="$MARCH") ;;
esac
CFLAGS+=(-funroll-loops -std=c11 -ffp-contract=off)
echo "[inflate] $CCBIN ${CFLAGS[*]} -> $BUILD/tcm_row.so" >&2
"$CCBIN" "${CFLAGS[@]}" -fPIC -shared -o "$BUILD/tcm_row.so" "$HERE/tcm_row/tcm_row.c"

export TCM_LIB="$BUILD/tcm_row.so"
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for cand in python3 python; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import numpy, torch' 2>/dev/null; then PY="$cand"; break; fi
  done
fi
if [ -z "$PY" ]; then echo "[inflate] no python with numpy + torch found; set PYTHON" >&2; exit 69; fi

time "$PY" "$HERE/inflate_rf.py" "$ARCHIVE" "$OUT"
echo "[inflate] done: $OUT/0.raw $(wc -c < "$OUT/0.raw" | tr -d ' ') B" >&2
