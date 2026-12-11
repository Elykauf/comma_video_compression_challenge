#!/usr/bin/env bash
# Compression (optional). Rebuilds archive.zip from an existing archive of the same family. Lossless
# with respect to the source: its token maps, renderer weights and carrier are kept, so the frames
# stay the source's frames.
#   1. decode the 600 token maps from the source archive (#157's maps, sha256 bb4e302afd794a98...);
#   2. encode them with TCM + the online-trained CNN + the refine stage;
#   3. repack: the carrier section is copied, the renderer section is copied or, if it still uses
#      #157's weight coding, re-coded with the smaller one (recode_renderer.py, same weights).
# Two sections of this directory's archive.zip do not come from this script: the renderer weights
# (fine-tuned) and the carrier (re-tuned knobs, per-pair patches). See "the renderer fine-tune" and
# "the carrier" in README.md, and tune/.
# The source can be
#   - PR #158's archive.zip (tcm_online_nn, 113,426 B) or an archive made by this directory:
#     step 1 runs the online-CNN decoder;
#   - the F1 fusion archive that #158's compress.sh starts from (plain TCM stream): step 1 is a
#     plain TCM decode.
# The online-CNN trajectory needs a CUDA GPU; without one it runs on the CPU (cpu_codec.py, same
# streams, but hours per pass: the decode alone takes about 7 hours on an Apple M4 Pro).
# FZ_DEVICE=cuda|cpu overrides the choice.
# Needs a C compiler and Python with numpy + torch.  All temporaries go to a temp dir.
#   bash compress.sh <source_archive.zip> [out_archive.zip]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${1:?usage: compress.sh <source_archive.zip> [out_archive.zip]}"
SRC="$(cd "$(dirname "$SRC")" && pwd)/$(basename "$SRC")"
OUT="${2:-$HERE/archive_new.zip}"
mkdir -p "$(dirname "$OUT")"
OUT="$(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
FRAMES="${FRAMES:-600}"                      # fewer maps: a quick (unscorable) end-to-end test
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for cand in python3 python; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import numpy, torch' 2>/dev/null; then PY="$cand"; break; fi
  done
fi
if [ -z "$PY" ]; then echo "[compress] no python with numpy + torch found; set PYTHON" >&2; exit 69; fi
DEV="${FZ_DEVICE:-$("$PY" -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")')}"

CCBIN="${CC:-cc}"
CFLAGS=(-O3)
case "$(uname -m)" in
  x86_64|amd64)
    MARCH=x86-64
    if grep -qw sse4_2 /proc/cpuinfo 2>/dev/null; then MARCH=x86-64-v2; fi
    if grep -qw avx2 /proc/cpuinfo 2>/dev/null && grep -qw fma /proc/cpuinfo && grep -qw bmi2 /proc/cpuinfo; then MARCH=x86-64-v3; fi
    CFLAGS+=(-march="$MARCH") ;;
esac
CFLAGS+=(-funroll-loops -std=c11 -ffp-contract=off)
"$CCBIN" "${CFLAGS[@]}" -fPIC -shared -o "$WORK/tcm_row.so" "$HERE/tcm_row/tcm_row.c"
"$CCBIN" "${CFLAGS[@]}" -o "$WORK/tcm_row_cli" "$HERE/tcm_row/tcm_row.c" -lm
export TCM_LIB="$WORK/tcm_row.so" PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
unset TCM_NN TCM_NNUNIF TCM_NNDEEP TCM_RF

# 1. token maps from the source archive
KIND="$("$PY" - "$SRC" "$WORK/src.tcm" <<'EOF'
import sys
import rf_format as F
parts = F.unpack(F.read_archive(sys.argv[1]))
open(sys.argv[2], 'wb').write(parts['token_stream'])
print(f"[compress] source token stream {len(parts['token_stream']):,} B, {F.kind(parts['flags'])}", file=sys.stderr)
print('rf' if parts['flags'] & F.FLAG_RF else 'nn' if parts['flags'] & F.FLAG_NN else 'plain')
EOF
)"
if [ "$KIND" = plain ]; then
  TCM_BITS=0 "$WORK/tcm_row_cli" d "$WORK/src.tcm" "$WORK/tokens.u8"
else
  RF=1; if [ "$KIND" = nn ]; then RF=0; fi      # PR #158 streams: refine stage off
  if [ "$DEV" = cuda ]; then
    TCM_RF=$RF "$PY" "$HERE/e21_codec.py" decode "$WORK/src.tcm" --out "$WORK/tokens.u8" --frames "$FRAMES"
  else
    TCM_RF=$RF "$PY" "$HERE/cpu_codec.py" dec --stream "$WORK/src.tcm" --out "$WORK/tokens.u8" --frames "$FRAMES"
  fi
fi
SHA="$("$PY" -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest()[:16])' "$WORK/tokens.u8")"
echo "[compress] token maps sha256 $SHA (#157, all 600 maps: bb4e302afd794a98)" >&2

# 2. TCM + online CNN + refine stage
if [ "$DEV" = cuda ]; then
  "$PY" "$HERE/e21_codec.py" encode --frames "$FRAMES" --tokens "$WORK/tokens.u8" \
    --params "$HERE/encoder_params.txt" --out "$WORK/enc.tcm"
else
  "$PY" "$HERE/cpu_codec.py" enc --frames "$FRAMES" --tokens "$WORK/tokens.u8" --out "$WORK/enc.tcm"
fi

# 3. repack
"$PY" "$HERE/rf_format.py" build "$SRC" "$WORK/enc.tcm" "$OUT"
"$PY" "$HERE/recode_renderer.py" "$OUT" "$OUT"
echo "[compress] wrote $OUT" >&2
