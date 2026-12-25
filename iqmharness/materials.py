# SPDX-License-Identifier: GPL-2.0-or-later
"""Texture lookup, image headers and uncompressed TGA/PNG I/O."""
from pathlib import Path
import struct
import zlib


def write_tga(path, width, height, rgba):
    """Write tightly packed RGBA bytes as a top-down 32-bit TGA."""
    if len(rgba) != width*height*4:
        raise ValueError("TGA pixel count mismatch")
    pixels = bytearray(rgba)
    pixels[0::4], pixels[2::4] = rgba[2::4], rgba[0::4]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, width, height, 32, 0x28)+pixels)


def _paeth(a, b, c):
    p = a+b-c
    pa, pb, pc = abs(p-a), abs(p-b), abs(p-c)
    return a if pa <= pb and pa <= pc else (b if pb <= pc else c)


def read_rgba(path):
    """Decode an uncompressed 24/32-bit TGA or 8-bit RGB/RGBA PNG to top-down RGBA."""
    path = Path(path)
    data = path.read_bytes()
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        pos, idat, width, height, depth, ctype, interlace = 8, bytearray(), 0, 0, 0, 0, 0
        while pos+8 <= len(data):
            length, kind = struct.unpack_from(">I4s", data, pos)
            body = data[pos+8:pos+8+length]
            pos += 12+length
            if kind == b"IHDR":
                width, height, depth, ctype, _, _, interlace = struct.unpack(">IIBBBBB", body)
            elif kind == b"IDAT":
                idat.extend(body)
            elif kind == b"IEND":
                break
        if depth != 8 or ctype not in (2, 6) or interlace != 0:
            raise ValueError(f"unsupported PNG format (need 8-bit non-interlaced RGB/RGBA): {path}")
        bpp = 3 if ctype == 2 else 4
        stride = width*bpp
        raw = zlib.decompress(bytes(idat))
        prev, out = bytearray(stride), bytearray(width*height*4)
        for y in range(height):
            filt = raw[y*(stride+1)]
            row = bytearray(raw[y*(stride+1)+1:(y+1)*(stride+1)])
            if filt == 1:
                for i in range(bpp, stride):
                    row[i] = (row[i]+row[i-bpp]) & 255
            elif filt == 2:
                for i in range(stride):
                    row[i] = (row[i]+prev[i]) & 255
            elif filt == 3:
                for i in range(stride):
                    left = row[i-bpp] if i >= bpp else 0
                    row[i] = (row[i]+((left+prev[i]) >> 1)) & 255
            elif filt == 4:
                for i in range(stride):
                    left = row[i-bpp] if i >= bpp else 0
                    up_left = prev[i-bpp] if i >= bpp else 0
                    row[i] = (row[i]+_paeth(left, prev[i], up_left)) & 255
            elif filt != 0:
                raise ValueError(f"unsupported PNG filter {filt}: {path}")
            prev = row
            dst = y*width*4
            if bpp == 4:
                out[dst:dst+width*4] = row
            else:
                out[dst:dst+width*4:4] = row[0::3]
                out[dst+1:dst+width*4:4] = row[1::3]
                out[dst+2:dst+width*4:4] = row[2::3]
                out[dst+3:dst+width*4:4] = b"\xff"*width
        return width, height, bytes(out)
    if path.suffix.lower() == ".tga" and len(data) >= 18 and data[2] == 2 and data[16] in (24, 32):
        width, height = struct.unpack_from("<HH", data, 12)
        bpp, start, top = data[16]//8, 18+data[0], bool(data[17] & 32)
        if len(data) < start+width*height*bpp:
            raise ValueError(f"truncated TGA: {path}")
        out = bytearray(width*height*4)
        for y in range(height):
            sy = y if top else height-1-y
            src = data[start+sy*width*bpp:start+(sy+1)*width*bpp]
            dst = y*width*4
            out[dst:dst+width*4:4] = src[2::bpp]
            out[dst+1:dst+width*4:4] = src[1::bpp]
            out[dst+2:dst+width*4:4] = src[0::bpp]
            out[dst+3:dst+width*4:4] = src[3::bpp] if bpp == 4 else b"\xff"*width
        return width, height, bytes(out)
    raise ValueError(f"unsupported image for pixel inspection: {path}")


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
