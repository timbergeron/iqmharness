# SPDX-License-Identifier: GPL-2.0-or-later
"""Deterministic IQM v2 writer and strict reader, matched to QSS-M's loader.

QSS-M selects an animation with the entity's ``frame``. This writer therefore
stores every authored pose as its own one-frame animation, so frame numbers in
QuakeC mean exactly what they mean for an MDL or MD3 with the same poses.
"""
from array import array
from dataclasses import dataclass, field
import math
from pathlib import Path, PurePosixPath
import struct
import sys

from .math3 import REST, concat, determinant, invert, quaternion, rotation, unit

MAGIC = b"INTERQUAKEMODEL\0"
HEADER = struct.Struct("<16s27I")
MESH = struct.Struct("<6I")
ARRAY = struct.Struct("<5I")
JOINT = struct.Struct("<Ii10f")
POSE = struct.Struct("<iI20f")
ANIM = struct.Struct("<3IfI")
BOUNDS = struct.Struct("<8f")
EXTENSION = struct.Struct("<4I")
POSITION, TEXCOORD, NORMAL, BLENDINDEXES, BLENDWEIGHTS, COLOR = 0, 1, 2, 4, 5, 6
UBYTE, FLOAT = 1, 7
FIELDS = ("version filesize flags num_text ofs_text num_meshes ofs_meshes num_vertexarrays "
          "num_vertexes ofs_vertexarrays num_triangles ofs_triangles ofs_adjacency num_joints "
          "ofs_joints num_poses ofs_poses num_anims ofs_anims num_frames num_framechannels "
          "ofs_frames ofs_bounds num_comment ofs_comment num_extensions ofs_extensions").split()
# Limits read from Mod_LoadIQMModel, R_SetupAliasFrame and the skeletal shader.
LIMITS = dict(vertices=65535, joints=256, gpu_joints=64, frames=1024, influences=4, skins=32)


class FormatError(ValueError):
    pass


@dataclass
class Joint:
    name: str
    parent: int = -1
    bind: tuple = REST          # Absolute rigid transform of the bind pose.


@dataclass
class Mesh:
    name: str
    skins: list                 # One extensionless texture path per entity skin.
    positions: list = field(default_factory=list)
    normals: list = field(default_factory=list)
    uv: list = field(default_factory=list)
    weights: list = field(default_factory=list)     # {joint index: weight}
    triangles: list = field(default_factory=list)   # Clockwise from outside.
    colors: list = field(default_factory=list)      # Optional RGBA, 0..1; multiplies the lighting.


@dataclass
class Frame:
    name: str
    pose: list                  # Absolute (rotation, translation[, scale]) per joint.


@dataclass
class Model:
    joints: list
    meshes: list
    frames: list
    fps: float = 24
    bounds: list = field(default_factory=list)
    bytes: int = 0

    @property
    def triangles(self):
        return sum(len(m.triangles) for m in self.meshes)

    @property
    def vertices(self):
        return sum(len(m.positions) for m in self.meshes)


def material_path(value):
    path = PurePosixPath(value)
    if ("/" not in value or path.is_absolute() or "\\" in value or not value.isascii()
            or any(part in ("", ".", "..") for part in value.split("/")) or len(value) >= 64):
        raise FormatError(f"material must be a safe game-relative path: {value!r}")
    if path.suffix:
        raise FormatError(f"material paths omit the image extension: {value!r}")
    return value


def quantize_weights(weights):
    """Four byte weights that sum to exactly 255, as the shader expects."""
    entries = sorted(weights.items(), key=lambda item: (-item[1], item[0]))
    if not entries or len(entries) > LIMITS["influences"]:
        raise FormatError(f"a vertex needs 1..{LIMITS['influences']} joint influences, got {len(entries)}")
    if any(not math.isfinite(w) or w < 0 for _, w in entries):
        raise FormatError("joint weights must be finite and non-negative")
    total = sum(w for _, w in entries)
    if total <= 0:
        raise FormatError("joint weights must have a positive total")
    exact = [w*255/total for _, w in entries]
    values = [math.floor(x) for x in exact]
    order = sorted(range(len(exact)), key=lambda i: (values[i]-exact[i], i))
    for i in order[:255-sum(values)]:
        values[i] += 1
    padding = LIMITS["influences"]-len(entries)
    return bytes([j for j, _ in entries]+[0]*padding), bytes(values+[0]*padding)


def _floats(values):
    data = array("f", values)
    if not all(map(math.isfinite, data)):
        raise FormatError("vertex data contains a non-finite number")
    if sys.byteorder != "little":
        data.byteswap()
    return data.tobytes()


def _validate(model):
    if not model.meshes:
        raise FormatError("QSS-M does not load animation-only IQM files")
    if not model.joints or len(model.joints) > LIMITS["joints"]:
        raise FormatError(f"joint count must be 1..{LIMITS['joints']}, got {len(model.joints)}")
    if not 0 < len(model.frames) <= LIMITS["frames"]:
        raise FormatError(f"pose count must be 1..{LIMITS['frames']}, got {len(model.frames)}")
    if not 0 < model.vertices <= LIMITS["vertices"]:
        raise FormatError(f"QSS-M allows {LIMITS['vertices']} vertices per IQM, got {model.vertices}")
    if len({j.name for j in model.joints}) != len(model.joints):
        raise FormatError("joint names must be unique")
    for index, joint in enumerate(model.joints):
        if not -1 <= joint.parent < index:
            raise FormatError(f"{joint.name}: parents must precede their children")
        if not .999 < determinant(joint.bind[0]) < 1.001:
            raise FormatError(f"{joint.name}: bind transform must be a proper rotation")
    skins = len(model.meshes[0].skins)
    for mesh in model.meshes:
        count = len(mesh.positions)
        if not 1 <= len(mesh.skins) <= LIMITS["skins"] or len(mesh.skins) != skins:
            raise FormatError(f"{mesh.name}: every mesh needs the same 1..{LIMITS['skins']} skins")
        for path in mesh.skins:
            material_path(path)
        if not count or not mesh.triangles:
            raise FormatError(f"{mesh.name}: empty mesh")
        if any(len(x) != count for x in (mesh.normals, mesh.uv, mesh.weights)):
            raise FormatError(f"{mesh.name}: vertex attributes have different lengths")
        if mesh.colors and (len(mesh.colors) != count or any(not 0 <= c <= 1 for v in mesh.colors for c in v)):
            raise FormatError(f"{mesh.name}: colors must be 0..1 RGBA for every vertex")
        if any(len(t) != 3 or not all(0 <= i < count for i in t) for t in mesh.triangles):
            raise FormatError(f"{mesh.name}: triangle index outside the mesh")
        if any(not 0 <= j < len(model.joints) for w in mesh.weights for j in w):
            raise FormatError(f"{mesh.name}: weight refers to a missing joint")
    for frame in model.frames:
        if len(frame.pose) != len(model.joints):
            raise FormatError(f"{frame.name}: pose must cover every joint")


def _channels(model):
    """Parent-relative pose channels: translation, quaternion, uniform scale."""
    parents = [j.parent for j in model.joints]
    rows = []
    for frame in model.frames:
        inverse, row = [], []
        for joint, pose in enumerate(frame.pose):
            rigid, scale = (pose[0], pose[1]), pose[2] if len(pose) > 2 else 1
            parent = parents[joint]
            if parent >= 0 and len(frame.pose[parent]) > 2 and frame.pose[parent][2] != 1:
                raise FormatError("only leaf joints may be scaled")
            local = rigid if parent < 0 else concat(inverse[parent], rigid)
            inverse.append(invert(rigid))
            row.append((*local[1], *quaternion(local[0]), scale, scale, scale))
        rows.append(row)
    return rows


def encode(model):
    """Return deterministic IQM bytes. The input is validated first."""
    _validate(model)
    text, offsets = bytearray(b"\0"), {"": 0}

    def intern(value):
        if not value.isascii() or "\0" in value:
            raise FormatError(f"names must be ASCII: {value!r}")
        if value not in offsets:
            offsets[value] = len(text)
            text.extend(value.encode()+b"\0")
        return offsets[value]

    positions, normals, coords = array("f"), array("f"), array("f")
    indexes, weights, triangles, meshes = bytearray(), bytearray(), array("I"), bytearray()
    colors, colored = bytearray(), any(m.colors for m in model.meshes)
    first_vertex = first_triangle = 0
    for mesh in model.meshes:
        for p, n, uv, w in zip(mesh.positions, mesh.normals, mesh.uv, mesh.weights):
            positions.extend(p)
            normals.extend(unit(n))
            coords.extend(uv)
            index, weight = quantize_weights(w)
            indexes += index
            weights += weight
        if colored:
            for color in mesh.colors or [(1, 1, 1, 1)]*len(mesh.positions):
                colors += bytes(round(c*255) for c in color)
        for triangle in mesh.triangles:
            triangles.extend(first_vertex+i for i in triangle)
        meshes += MESH.pack(intern(mesh.name), intern(mesh.skins[0]), first_vertex,
                            len(mesh.positions), first_triangle, len(mesh.triangles))
        first_vertex += len(mesh.positions)
        first_triangle += len(mesh.triangles)
    if sys.byteorder != "little":
        triangles.byteswap()

    joints = bytearray()
    for joint in model.joints:
        local = joint.bind
        if joint.parent >= 0:
            local = concat(invert(model.joints[joint.parent].bind), local)
        joints += JOINT.pack(intern(joint.name), joint.parent, *local[1], *quaternion(local[0]), 1, 1, 1)

    rows = _channels(model)
    poses, layout = bytearray(), []
    for index, joint in enumerate(model.joints):
        low = [min(row[index][c] for row in rows) for c in range(10)]
        high = [max(row[index][c] for row in rows) for c in range(10)]
        scale = [(b-a)/65535 if b-a > 1e-7 else 0 for a, b in zip(low, high)]
        poses += POSE.pack(joint.parent, sum(1 << c for c in range(10) if scale[c]), *low, *scale)
        layout.extend((index, c, low[c], scale[c]) for c in range(10) if scale[c])
    data = array("H", (max(0, min(65535, round((row[j][c]-low)/scale)))
                       for row in rows for j, c, low, scale in layout))
    if sys.byteorder != "little":
        data.byteswap()

    anims = b"".join(ANIM.pack(intern(f.name), i, 1, model.fps, 0) for i, f in enumerate(model.frames))
    bounds = b"".join(BOUNDS.pack(*b["min"], *b["max"], b["xyradius"], b["radius"]) for b in model.bounds)
    if model.bounds and len(model.bounds) != len(model.frames):
        raise FormatError("bounds must cover every pose")

    # QSS-M resolves entity skins through FTE's extension.
    skins = len(model.meshes[0].skins)
    skinframes = b"".join(struct.pack("<2I", intern(path), 0) for m in model.meshes for path in m.skins)
    total = skins*len(model.meshes)
    skin_data = (struct.pack("<2I", total, total)+struct.pack("<I", skins)*len(model.meshes)+skinframes
                 + b"".join(struct.pack("<2If", i, 1, .1) for i in range(total)))
    extension_name = intern("FTE_SKINS")

    body, at = bytearray(), {}

    def block(name, payload):
        body.extend(b"\0"*(-len(body) % 4))
        at[name] = HEADER.size+len(body) if payload else 0
        body.extend(payload)

    block("text", bytes(text))
    block("meshes", bytes(meshes))
    vertex_blocks = ((POSITION, FLOAT, 3, _floats(positions)), (TEXCOORD, FLOAT, 2, _floats(coords)),
                     (NORMAL, FLOAT, 3, _floats(normals)), (BLENDINDEXES, UBYTE, 4, bytes(indexes)),
                     (BLENDWEIGHTS, UBYTE, 4, bytes(weights)))
    if colored:
        vertex_blocks += ((COLOR, UBYTE, 4, bytes(colors)),)
    arrays = bytearray()
    for kind, kind_format, size, payload in vertex_blocks:
        block("vertex", payload)
        arrays += ARRAY.pack(kind, 0, kind_format, size, at["vertex"])
    block("arrays", bytes(arrays))
    block("triangles", triangles.tobytes())
    block("joints", bytes(joints))
    block("poses", bytes(poses))
    block("anims", anims)
    block("frames", data.tobytes() or b"\0\0")
    block("bounds", bounds)
    block("skins", skin_data)
    block("extension", EXTENSION.pack(extension_name, len(skin_data), at["skins"], 0))
    values = dict.fromkeys(FIELDS, 0)
    values.update(version=2, filesize=HEADER.size+len(body), num_text=len(text), ofs_text=at["text"],
                  num_meshes=len(model.meshes), ofs_meshes=at["meshes"], num_vertexarrays=len(vertex_blocks),
                  num_vertexes=model.vertices, ofs_vertexarrays=at["arrays"], num_triangles=model.triangles,
                  ofs_triangles=at["triangles"], num_joints=len(model.joints), ofs_joints=at["joints"],
                  num_poses=len(model.joints), ofs_poses=at["poses"], num_anims=len(model.frames),
                  ofs_anims=at["anims"], num_frames=len(model.frames), num_framechannels=len(layout),
                  ofs_frames=at["frames"], ofs_bounds=at["bounds"], num_extensions=1,
                  ofs_extensions=at["extension"])
    return HEADER.pack(MAGIC, *(values[name] for name in FIELDS))+bytes(body)


def loads(data):
    """Parse IQM bytes written by this harness, rejecting unsafe structure."""
    if len(data) < HEADER.size:
        raise FormatError("truncated IQM header")
    magic, *values = HEADER.unpack_from(data)
    head = dict(zip(FIELDS, values))
    if magic != MAGIC or head["version"] != 2:
        raise FormatError("not an IQM version 2 file")
    if head["filesize"] != len(data):
        raise FormatError("IQM file size does not match its header")

    def region(offset, count, size, label):
        if count and (offset < HEADER.size or offset % 4 and size != 1 or offset+count*size > len(data)):
            raise FormatError(f"{label}: data range outside the file")
        return data[offset:offset+count*size]

    text = region(head["ofs_text"], head["num_text"], 1, "text")

    def string(offset):
        end = text.find(b"\0", offset)
        if offset >= len(text) or end < 0:
            raise FormatError("text offset outside the string table")
        return text[offset:end].decode("ascii")

    if head["num_joints"] != head["num_poses"]:
        raise FormatError("QSS-M ignores skeletons whose joint and pose counts differ")
    vertices = head["num_vertexes"]
    found = {}
    for kind, _, kind_format, size, offset in ARRAY.iter_unpack(
            region(head["ofs_vertexarrays"], head["num_vertexarrays"], ARRAY.size, "vertex arrays")):
        if (kind, kind_format, size) not in ((POSITION, FLOAT, 3), (TEXCOORD, FLOAT, 2), (NORMAL, FLOAT, 3),
                                             (BLENDINDEXES, UBYTE, 4), (BLENDWEIGHTS, UBYTE, 4), (COLOR, UBYTE, 4)) or kind in found:
            raise FormatError(f"unsupported or repeated vertex array {kind}")
        stride = size*(4 if kind_format == FLOAT else 1)
        raw = region(offset, vertices, stride, "vertices")
        found[kind] = list(struct.iter_unpack(f"<{size}{'f' if kind_format == FLOAT else 'B'}", raw))
    colors = [tuple(c/255 for c in v) for v in found.pop(COLOR, [])]
    if len(found) != 5:
        raise FormatError("a skinned model needs positions, UVs, normals, blend indexes and weights")
    if not all(map(math.isfinite, (c for k in (POSITION, TEXCOORD, NORMAL) for v in found[k] for c in v))):
        raise FormatError("vertex data contains a non-finite number")
    joints = []
    for name, parent, *channel in JOINT.iter_unpack(region(head["ofs_joints"], head["num_joints"], JOINT.size, "joints")):
        if not -1 <= parent < len(joints):
            raise FormatError("invalid joint parent")
        local = rotation(channel[3:7]), tuple(channel[:3])
        joints.append(Joint(string(name), parent, local if parent < 0 else concat(joints[parent].bind, local)))
    for index, weight in zip(found[BLENDINDEXES], found[BLENDWEIGHTS]):
        if sum(weight) != 255 or any(w and j >= len(joints) for j, w in zip(index, weight)):
            raise FormatError("vertex weights are not normalized onto real joints")
    triangles = list(struct.iter_unpack("<3I", region(head["ofs_triangles"], head["num_triangles"], 12, "triangles")))

    names = [string(material) for _, material, *_ in
             MESH.iter_unpack(region(head["ofs_meshes"], head["num_meshes"], MESH.size, "meshes"))]
    skins = [[name] for name in names]
    if head["num_extensions"]:
        name, size, offset, _ = EXTENSION.unpack(region(head["ofs_extensions"], 1, EXTENSION.size, "extension"))
        if string(name) == "FTE_SKINS":
            raw = region(offset, size, 1, "skins")
            entries, count = struct.unpack_from("<2I", raw)
            meshes = head["num_meshes"]
            if size != 8+4*meshes+8*entries+12*count:
                raise FormatError("skin extension size mismatch")
            counts = struct.unpack_from(f"<{meshes}I", raw, 8)
            paths = [string(a) for a, _ in struct.iter_unpack("<2I", raw[8+4*meshes:8+4*meshes+8*entries])]
            ranges = list(struct.iter_unpack("<2If", raw[8+4*meshes+8*entries:]))
            if sum(counts) != count or any(n < 1 or a+n > entries for a, n, _ in ranges):
                raise FormatError("skin extension range mismatch")
            cursor = iter(ranges)
            skins = [[paths[next(cursor)[0]] for _ in range(n)] for n in counts]
    meshes = []
    for (name, _, first, count, tri, tris), paths in zip(
            MESH.iter_unpack(region(head["ofs_meshes"], head["num_meshes"], MESH.size, "meshes")), skins):
        if first+count > vertices or tri+tris > len(triangles):
            raise FormatError("mesh range outside the model")
        local = [tuple(i-first for i in t) for t in triangles[tri:tri+tris]]
        if any(not 0 <= i < count for t in local for i in t):
            raise FormatError("triangle index outside its mesh")
        weights = [{j: w/255 for j, w in zip(a, b) if w} for a, b in
                   zip(found[BLENDINDEXES][first:first+count], found[BLENDWEIGHTS][first:first+count])]
        meshes.append(Mesh(string(name), paths, found[POSITION][first:first+count],
                           found[NORMAL][first:first+count], found[TEXCOORD][first:first+count], weights, local,
                           colors[first:first+count]))

    channels = list(POSE.iter_unpack(region(head["ofs_poses"], head["num_poses"], POSE.size, "poses")))
    if sum((mask & 1023).bit_count() for _, mask, *_ in channels) != head["num_framechannels"]:
        raise FormatError("pose masks do not match the frame channel count")
    if any(entry[0] != joint.parent for entry, joint in zip(channels, joints)):
        raise FormatError("pose and joint parents differ")
    stream = iter(struct.unpack(f"<{head['num_frames']*head['num_framechannels']}H",
        region(head["ofs_frames"], head["num_frames"]*head["num_framechannels"], 2, "frames")))
    poses = []
    for _ in range(head["num_frames"]):
        pose = []
        for parent, mask, *channel in channels:
            v = [channel[c]+(next(stream)*channel[10+c] if mask & 1 << c else 0) for c in range(10)]
            local = rotation(v[3:7]), tuple(v[:3])
            absolute = local if parent < 0 else concat(pose[parent], local)
            pose.append((*absolute, v[7]))
        poses.append(pose)
    frames, fps = [], 24
    for name, first, count, fps, _ in ANIM.iter_unpack(region(head["ofs_anims"], head["num_anims"], ANIM.size, "animations")):
        if count != 1 or first != len(frames) or first >= len(poses):
            raise FormatError("expected one animation per pose, in order")
        frames.append(Frame(string(name), poses[first]))
    bounds = []
    if head["ofs_bounds"]:
        for *box, xyradius, radius in BOUNDS.iter_unpack(region(head["ofs_bounds"], head["num_frames"], BOUNDS.size, "bounds")):
            bounds.append(dict(min=box[:3], max=box[3:], xyradius=xyradius, radius=radius))
    return Model(joints, meshes, frames, fps, bounds, len(data))


def load(path):
    return loads(Path(path).read_bytes())
