"""Minimal RGBA-to-PNG encoder using only `struct` and `zlib` from stdlib.

We avoid PIL because Blender's bundled Python ships without it and we don't
want to bundle a wheel solely for thumbnail PNG writing.
"""

from __future__ import annotations

import hashlib
import struct
import zlib
from typing import Sequence


_PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def encode_rgba_png(pixels: Sequence[int], width: int, height: int) -> bytes:
    """`pixels` is a flat sequence of length width*height*4 with values in 0..255.

    Blender returns its image previews top-to-bottom origin already, so we
    write rows in their natural order without flipping.
    """
    if width <= 0 or height <= 0:
        raise ValueError("non-positive image dimensions")

    expected = width * height * 4
    if len(pixels) != expected:
        raise ValueError(f"pixel buffer length {len(pixels)} != {expected}")

    raw = bytearray()
    stride = width * 4
    for y in range(height):
        raw.append(0)  # PNG filter byte: None
        start = y * stride
        raw.extend(bytes(pixels[start : start + stride]))

    ihdr = struct.pack(
        ">IIBBBBB",
        width,
        height,
        8,  # bit depth
        6,  # color type: truecolor + alpha
        0,
        0,
        0,
    )
    idat = zlib.compress(bytes(raw), 6)
    return _PNG_SIG + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def content_hash(pixels: Sequence[int]) -> str:
    h = hashlib.sha256()
    h.update(bytes(pixels))
    return h.hexdigest()[:16]
