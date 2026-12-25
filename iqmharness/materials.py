# SPDX-License-Identifier: GPL-2.0-or-later
"""Texture lookup, image headers and uncompressed TGA output."""
from pathlib import Path
import struct


def write_tga(path, width, height, rgba):
    """Write tightly packed RGBA bytes as a top-down 32-bit TGA."""
    if len(rgba) != width*height*4:
        raise ValueError("TGA pixel count mismatch")
    pixels = bytearray(rgba)
    pixels[0::4], pixels[2::4] = rgba[2::4], rgba[0::4]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, width, height, 32, 0x28)+pixels)


def image_info(path):
    path = Path(path)
    with path.open("rb") as stream:
        head = stream.read(32)
    if head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
        width, height = struct.unpack_from(">II", head, 16)
    elif path.suffix.lower() == ".tga" and len(head) >= 18 and head[2] in (2, 10) and head[16] in (24, 32):
        width, height = struct.unpack_from("<HH", head, 12)
        if head[2] == 2 and path.stat().st_size < 18+head[0]+width*height*(head[16]//8):
            raise ValueError(f"truncated TGA: {path}")
    else:
        raise ValueError(f"unsupported image; use a true-color TGA or PNG: {path}")
    return dict(width=width, height=height)


def resolve(root, material):
    """Find a material's image without following links out of the asset root."""
    for extension in (".tga", ".png"):
        candidate = Path(root)/(material+extension)
        if candidate.is_file():
            if not candidate.resolve().is_relative_to(Path(root).resolve()):
                raise ValueError("texture symlink escapes the asset root")
            return candidate
    raise ValueError(f"missing texture: {material}.tga or .png")
