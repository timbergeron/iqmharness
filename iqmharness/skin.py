# SPDX-License-Identifier: GPL-2.0-or-later
"""Skinning helpers for the linear blend that QSS-M's vertex shader performs."""
import math

from .format import LIMITS, Joint, Mesh
from .math3 import REST, add, apply, concat, invert, mul, rotate, slerp, sub, unit


def reduce_weights(weights, limit=LIMITS["influences"]):
    """Keep the strongest influences and renormalize them."""
    kept = sorted(weights.items(), key=lambda item: (-item[1], item[0]))[:limit]
    kept = [(joint, w) for joint, w in kept if w > 1/510] or kept[:1]
    total = sum(w for _, w in kept)
    return {joint: w/total for joint, w in kept}


def halfway(first, second, pivot, amount=.5):
    """A helper joint between two skinning transforms that share a pivot.

    Linear skinning averages matrices, so a joint loses volume as it bends or
    twists. Routing the blend through the halfway rotation halves the angle each
    average has to cross and keeps elbows, knees and wrists round.

    Arguments and result are *skinning* transforms: bind space to posed space.
    """
    turned = slerp(first[0], second[0], amount)
    target = add(mul(apply(first, pivot), 1-amount), mul(apply(second, pivot), amount))
    return turned, sub(target, rotate(turned, pivot))


def route_weights(weights, first, second, helper):
    """Move a two-joint blend onto first -> helper -> second."""
    a, b = weights.get(first, 0), weights.get(second, 0)
    if a <= 0 or b <= 0:
        return dict(weights)
    result = {j: w for j, w in weights.items() if j not in (first, second)}
    total, t = a+b, b/(a+b)
    parts = ((first, 1-2*t), (helper, 2*t)) if t < .5 else ((helper, 2-2*t), (second, 2*t-1))
    for joint, share in parts:
        if share > 0:
            result[joint] = result.get(joint, 0)+share*total
    return result


def matrices(model, frame):
    """Skinning transforms (bind space to posed space, plus leaf scale)."""
    result = []
    for joint, pose in zip(model.joints, model.frames[frame].pose):
        scale = pose[2] if len(pose) > 2 else 1
        rigid = pose[0], pose[1]
        if scale != 1:
            rigid = tuple(mul(row, scale) for row in rigid[0]), rigid[1]
        result.append(concat(rigid, invert(joint.bind)))
    return result


def deform(mesh, transforms):
    """Pose one mesh exactly as the shader does; returns positions and normals."""
    flat = [(*r[0], t[0], *r[1], t[1], *r[2], t[2]) for r, t in transforms]
    positions, normals = [], []
    for (x, y, z), (nx, ny, nz), weights in zip(mesh.positions, mesh.normals, mesh.weights):
        if len(weights) == 1:
            m = flat[next(iter(weights))]
        else:
            m = [0.0]*12
            for joint, w in weights.items():
                for i, value in enumerate(flat[joint]):
                    m[i] += value*w
        positions.append((m[0]*x+m[1]*y+m[2]*z+m[3], m[4]*x+m[5]*y+m[6]*z+m[7], m[8]*x+m[9]*y+m[10]*z+m[11]))
        normals.append(unit((m[0]*nx+m[1]*ny+m[2]*nz, m[4]*nx+m[5]*ny+m[6]*nz, m[8]*nx+m[9]*ny+m[10]*nz)))
    return positions, normals


def pose_bounds(model):
    """Conservative bounds of every pose, without skinning every vertex.

    A linearly blended vertex always lies inside the convex hull of its joints'
    individual results. Transforming each joint's bind box is therefore safe.
    """
    boxes = {}
    for mesh in model.meshes:
        for p, weights in zip(mesh.positions, mesh.weights):
            for joint in weights:
                low, high = boxes.setdefault(joint, (list(p), list(p)))
                for a in range(3):
                    low[a], high[a] = min(low[a], p[a]), max(high[a], p[a])
    corners = {j: [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
               for j, (lo, hi) in boxes.items()}
    result = []
    for frame in range(len(model.frames)):
        transforms = matrices(model, frame)
        points = [apply(transforms[j], c) for j, points in corners.items() for c in points]
        result.append(dict(min=[min(p[a] for p in points) for a in range(3)],
                           max=[max(p[a] for p in points) for a in range(3)],
                           xyradius=max(math.hypot(p[0], p[1]) for p in points),
                           radius=max(math.hypot(*p) for p in points)))
    return result


CULL_JOINT = "cull_bounds"


def add_cull_bounds(model, margin=1):
    """Give QSS-M a bind mesh whose bounds enclose the whole animation library.

    The engine culls skeletal models with their *bind pose* bounds, so a raised
    arm or a dive would vanish at the screen edge. Eight extra vertices mark the
    animated extent. Their joint scales to zero in every pose, which leaves no
    pixels, while the loader still measures them.
    """
    model.bounds = pose_bounds(model)
    radius = max(b["xyradius"] for b in model.bounds)+margin
    low = min(b["min"][2] for b in model.bounds)-margin
    high = max(b["max"][2] for b in model.bounds)+margin
    joint = len(model.joints)
    model.joints.append(Joint(CULL_JOINT, -1, REST))
    for frame in model.frames:
        frame.pose.append((*REST, 0))
    points = [(x*radius, y*radius, z) for z in (low, high) for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1))]
    mesh = model.meshes[0]
    first = len(mesh.positions)
    mesh.positions += points
    mesh.normals += [(0, 0, 1)]*8
    mesh.uv += [mesh.uv[0]]*8
    mesh.weights += [{joint: 1}]*8
    if mesh.colors:
        mesh.colors += [(1, 1, 1, 1)]*8
    mesh.triangles += [(first+a, first+b, first+c) for a, b, c in ((0, 1, 2), (4, 5, 6), (3, 7, 0))]
    return model


def merge(name, skins, parts):
    """Join meshes that share materials, for fewer draw calls."""
    result, colored = Mesh(name, list(skins)), any(part.colors for part in parts)
    for part in parts:
        offset = len(result.positions)
        result.positions += part.positions
        result.normals += part.normals
        result.uv += part.uv
        result.weights += part.weights
        if colored:
            result.colors += part.colors or [(1, 1, 1, 1)]*len(part.positions)
        result.triangles += [tuple(i+offset for i in t) for t in part.triangles]
    return result
