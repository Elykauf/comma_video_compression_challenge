#!/usr/bin/env python3
"""
tcm_nn_refine inflate: archive -> token maps (TCM + online integer CNN + refine stage) -> render
(#157's renderer and warp, driven by the archive's carrier) -> <out_dir>/0.raw.

cuda: PR #158's decode loop and overlapped render worker, unchanged
      (e21_codec.decode_stream + inflate_e21.RenderWorker).
cpu : sequential port of the same trajectory (cpu_codec.decode_stream) + the serial render loop.
      Same token maps, but about 42 s per map on an Apple M4 Pro (about 7 hours for the 600
      maps), so it is for checking an archive without a GPU, not for the 30-minute official run.

The container flags say whether the token stream uses the refine stage (this directory's archives)
or not (PR #158's archive); both decode here.

usage: inflate_rf.py <archive.zip | archive_dir | payload_file> <out_dir>
env:   TCM_LIB (compiled tcm_row), FZ_DEVICE (cuda | cpu; default: cuda when available),
       FZ_BATCH (8; other values do not reproduce the measured frames), E21_LOG, E21_RENDER_OVERLAP (1)
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import driver_cp3 as D      # noqa: E402  (render_motion / configure / read_payload / constants)
import e21_codec as C       # noqa: E402
import inflate_e21 as L     # noqa: E402  (RenderWorker)
import rf_format            # noqa: E402

KNOBS, PATCH = len(D.dz_motion.KNOBS), D.dz_motion.NP


def check_carrier(blob):
    """The carrier must decode to one row per frame pair: the 9 knobs, or the 9 knobs and the 72
    patch values when the carrier has patches.  Section sizes are not checked: every tuned renderer
    and carrier has its own (#157's sections, as shipped in #158, are 12,141 and 4,248 B)."""
    shape = D.dz_motion.decode_blob(blob).shape
    if shape not in ((D.N, KNOBS), (D.N, KNOBS + PATCH)):
        raise SystemExit(f'carrier decodes to {shape}: not {D.N} rows of {KNOBS} or {KNOBS + PATCH} values')


def main(argv):
    if len(argv) < 3:
        raise SystemExit(__doc__)
    out_dir = Path(argv[2]).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    parts = rf_format.unpack(D.read_payload(argv[1]))
    check_carrier(parts['carrier'])
    if not parts['flags'] & rf_format.FLAG_NN:
        raise SystemExit('plain-TCM token stream (F1 fusion archive): not an online-CNN archive')
    # the refine stage is part of the stream format; tcm_row reads the switch when a stream is opened
    os.environ['TCM_RF'] = '1' if parts['flags'] & rf_format.FLAG_RF else '0'
    import torch
    device = D.configure(os.environ.get('FZ_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu'))
    batch = int(os.environ.get('FZ_BATCH', '8'))
    out_raw = out_dir / '0.raw'
    if out_raw.exists():
        out_raw.unlink()
    print(f"[rf] device {device}, token stream {len(parts['token_stream']):,} B, {rf_format.kind(parts['flags'])}",
          flush=True)
    overlap = device == 'cuda' and os.environ.get('E21_RENDER_OVERLAP', '1') == '1'
    rw = L.RenderWorker(parts, out_raw, device, batch) if overlap else None

    t0 = time.time()
    if device == 'cpu':
        import cpu_codec
        maps = cpu_codec.decode_stream(parts['token_stream'], log_path=os.environ.get('E21_LOG'))
    else:
        maps = C.decode_stream(parts['token_stream'], device, log_path=os.environ.get('E21_LOG'),
                               progress=rw.feed if rw else None)
    t1 = time.time()
    sha = hashlib.sha256(maps.tobytes()).hexdigest()
    print(f"[rf] decoded {maps.shape[0]} maps in {t1 - t0:.1f} s, token sha256 {sha[:16]} "
          f"{'OK' if sha == D.EXPECT_TOKEN else 'MISMATCH'}", flush=True)

    t2 = time.time()
    if rw:
        rw.finish()
        how = f'overlapped (worker busy {rw.busy:.1f} s)'
    else:
        semantic = D.dz_render.decode(parts['renderer'])
        knobs = torch.from_numpy(D.dz_motion.decode_blob(parts['carrier']))
        D.render_motion(D._Shim(), semantic, knobs, torch.from_numpy(maps), out_raw, device, direct=True, batch=batch)
        how = 'serial'
    if device == 'cuda':
        torch.cuda.synchronize()
    t3 = time.time()
    print(f"[rf] render {how}, tail after decode {t3 - t2:.1f} s -> {out_raw} {out_raw.stat().st_size:,} B", flush=True)
    print(f"[rf] TIMING decode {t1 - t0:.1f} s | render tail {t3 - t2:.1f} s | total {time.time() - t_all:.1f} s",
          flush=True)
    return 0 if sha == D.EXPECT_TOKEN else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
