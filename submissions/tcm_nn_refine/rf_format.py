"""
Archive container of tcm_nn_refine: PR #158's FZ1 container (e21_format.py) with one more flag.

archive.zip holds one stored member "p":

    p = b"FZ1" | u8 flags | u8 rsv | u16 len(renderer) | u16 len(carrier) | renderer | carrier | token_stream

    flags  bit0 = 1   FZ1 container
           bit1 = 2   token stream coded with TCM + the online-trained CNN (PR #158)
           bit2 = 4   ... and with the refine stage of this directory's tcm_row.c (needs bit1)

renderer / carrier are the two sections of #157's archive, either byte-identical (as in #158) or in
this directory's smaller codings of them (dz_render.py, dz_motion.py: each section says itself
which coding it uses); token_stream is the TCM stream (its own 96 B header included) and runs to
the end of the payload.  Everything the decoder needs besides code is inside the archive, as in #158.

A payload with bit2 clear is a PR #158 archive.  This directory decodes it as well: the refine
stage is switched off for it (TCM_RF=0, see inflate_rf.py).

    python rf_format.py build   <source archive.zip> <token stream> <out archive.zip>
    python rf_format.py replace <source archive.zip> renderer|carrier <section file> <out archive.zip>
    python rf_format.py info    <archive.zip>
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import e21_format           # noqa: E402

MAGIC, HDR = e21_format.MAGIC, e21_format.HDR
FLAG_FZ1, FLAG_NN, FLAG_RF = 1, 2, 4
read_archive = e21_format.read_archive


def write_archive(path: str, payload: bytes) -> None:
    """one stored member, as e21_format.write_archive, but with a fixed timestamp: equal payloads give equal files."""
    member = zipfile.ZipInfo(e21_format.MEMBER, date_time=(1980, 1, 1, 0, 0, 0))
    member.external_attr = 0o600 << 16
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        z.writestr(member, payload)


def unpack(payload: bytes) -> dict:
    """payload -> dict(flags, rsv, renderer, carrier, token_stream)."""
    magic, flags, rsv, nr, nc = HDR.unpack_from(payload)
    if magic != MAGIC or not flags & FLAG_FZ1:
        raise ValueError("not an FZ1 payload")
    if flags & ~(FLAG_FZ1 | FLAG_NN | FLAG_RF) or (flags & FLAG_RF and not flags & FLAG_NN):
        raise ValueError(f"unknown flags {flags:#x}")
    o = HDR.size
    renderer = payload[o:o + nr]
    carrier = payload[o + nr:o + nr + nc]
    if len(renderer) != nr or len(carrier) != nc:
        raise ValueError("truncated payload")
    return dict(flags=flags, rsv=rsv, renderer=renderer, carrier=carrier, token_stream=payload[o + nr + nc:])


def pack(renderer: bytes, carrier: bytes, token_stream: bytes, flags: int = FLAG_FZ1 | FLAG_NN | FLAG_RF) -> bytes:
    if len(renderer) > 0xFFFF or len(carrier) > 0xFFFF:
        raise ValueError("section too large for u16")
    return HDR.pack(MAGIC, flags, 0, len(renderer), len(carrier)) + renderer + carrier + token_stream


def kind(flags: int) -> str:
    return "TCM + online CNN + refine" if flags & FLAG_RF else "TCM + online CNN (PR #158)" if flags & FLAG_NN else "plain TCM"


def build(src_archive: str, token_stream_path: str, out_archive: str) -> None:
    """renderer + carrier sections of an existing archive, and a new refine-stage token stream -> archive."""
    parts = unpack(read_archive(src_archive))
    tok = Path(token_stream_path).read_bytes()
    write_archive(out_archive, pack(parts["renderer"], parts["carrier"], tok))
    print(f"wrote {out_archive}: {Path(out_archive).stat().st_size:,} B "
          f"(renderer {len(parts['renderer']):,} + carrier {len(parts['carrier']):,} + token {len(tok):,})")


def replace(src_archive: str, section: str, section_path: str, out_archive: str) -> None:
    """an archive with one section replaced by the bytes of a file (a re-tuned carrier, for example)."""
    if section not in ("renderer", "carrier"):
        raise SystemExit("section must be renderer or carrier")
    parts = unpack(read_archive(src_archive))
    parts[section] = Path(section_path).read_bytes()
    write_archive(out_archive, pack(parts["renderer"], parts["carrier"], parts["token_stream"], parts["flags"]))
    info(out_archive)


def info(archive: str) -> None:
    payload = read_archive(archive)
    parts = unpack(payload)
    print(f"{archive}: {Path(archive).stat().st_size:,} B, payload {len(payload):,} B = {HDR.size} header + "
          f"renderer {len(parts['renderer']):,} + carrier {len(parts['carrier']):,} + "
          f"token {len(parts['token_stream']):,} ({kind(parts['flags'])})")


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "build":
        build(*sys.argv[2:])
        raise SystemExit(0)
    if len(sys.argv) == 6 and sys.argv[1] == "replace":
        replace(*sys.argv[2:])
        raise SystemExit(0)
    if len(sys.argv) == 3 and sys.argv[1] == "info":
        info(sys.argv[2])
        raise SystemExit(0)
    print(__doc__)
    raise SystemExit(2)
