#!/usr/bin/env python3
"""
Re-code the renderer section of an archive with the second weight coder of dz_render.py.

Lossless: the quantised integer weights and their float16 steps stay what they are, so the renderer
network and every rendered frame are unchanged; only the section gets smaller (#157's renderer:
12,141 B -> 11,971 B).  The result is decoded again and compared before anything is written.  An
archive whose renderer section already uses the second coder is copied.

    python recode_renderer.py <archive.zip> <out archive.zip>
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dz_render            # noqa: E402
import rf_format            # noqa: E402
from dz_bitcoder import Decoder, PROB_BITS  # noqa: E402


class Encoder:
    """Range encoder for dz_bitcoder.Decoder (carry propagation as in LZMA's encoder)."""

    def __init__(self):
        self.low, self.range, self.out, self.cache, self.cache_size = 0, 0xFFFFFFFF, bytearray(), 0, 1

    def _shift_low(self):
        if self.low < 0xFF000000 or self.low >= 1 << 32:
            carry = self.low >> 32
            temp = self.cache
            while True:
                self.out.append(temp + carry & 0xFF)
                temp = 0xFF
                self.cache_size -= 1
                if self.cache_size == 0:
                    break
            self.cache = self.low >> 24 & 0xFF
        self.cache_size += 1
        self.low = (self.low & 0x00FFFFFF) << 8

    def bit(self, model, bit):
        bit = 1 if bit else 0
        bound = (self.range >> PROB_BITS) * model.p0()
        if bit:
            self.low += bound
            self.range -= bound
        else:
            self.range = bound
        model.update(bit)
        while self.range < 1 << 24:
            self.range = self.range << 8 & 0xFFFFFFFF
            self._shift_low()
        return bit

    def finish(self) -> bytes:
        for m in range(32, -1, -1):          # the value of the final interval with most trailing zero bits
            x = self.low + (1 << m) - 1 >> m << m
            if x < self.low + self.range:
                self.low = x
                break
        for _ in range(5):
            self._shift_low()
        return bytes(self.out[1:]).rstrip(b'\0')    # the decoder reads zeros past the end


def recode(blob: bytes) -> bytes:
    """renderer section with the adaptive-binary weight coder (#157) -> same weights, Gaussian coder."""
    width, hk, fdim, nd = struct.unpack_from('<BBBB', blob)
    if nd & dz_render.GAUSS:
        return blob
    shapes = dz_render.shapes_of(dz_render.Renderer(width, tuple(blob[4:4 + nd]), fdim, head_kernel=hk))
    o = 4 + nd + 2 * len(shapes)
    q = dz_render._pass(Decoder(blob[o:]), shapes, None)
    enc = Encoder()
    dz_render._gauss_pass(enc, shapes, q)
    out = struct.pack('<BBBB', width, hk, fdim, nd | dz_render.GAUSS) + blob[4:o] + enc.finish()
    back = dz_render._gauss_pass(Decoder(out[o:]), shapes, None)
    if not all(np.array_equal(q[name], back[name]) for name, _ in shapes):
        raise RuntimeError('renderer weights do not survive the round trip')
    return out


def main(argv) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    parts = rf_format.unpack(rf_format.read_archive(argv[1]))
    renderer = recode(parts['renderer'])
    rf_format.write_archive(argv[2], rf_format.pack(renderer, parts['carrier'], parts['token_stream'], parts['flags']))
    print(f"renderer {len(parts['renderer']):,} B -> {len(renderer):,} B; wrote {argv[2]}: "
          f"{Path(argv[2]).stat().st_size:,} B")
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
