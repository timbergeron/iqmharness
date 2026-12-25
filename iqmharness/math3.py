# SPDX-License-Identifier: GPL-2.0-or-later
"""Vectors, quaternions (x, y, z, w) and rigid 3x4 transforms.

A rotation is three rows. A transform is ``(rotation, translation)`` and maps a
column vector: ``p' = rotation * p + translation``.
"""
import math

IDENTITY = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
REST = (IDENTITY, (0.0, 0.0, 0.0))


def add(a, b):
    return (a[0]+b[0], a[1]+b[1], a[2]+b[2])


def sub(a, b):
    return (a[0]-b[0], a[1]-b[1], a[2]-b[2])


def mul(a, s):
    return (a[0]*s, a[1]*s, a[2]*s)


def dot(a, b):
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def unit(a, fallback=(0.0, 0.0, 1.0)):
    length = math.sqrt(dot(a, a))
    return mul(a, 1/length) if length > 1e-12 else fallback


def rotate(rotation, p):
    return (dot(rotation[0], p), dot(rotation[1], p), dot(rotation[2], p))


def apply(transform, p):
    return add(rotate(transform[0], p), transform[1])


def transpose(m):
    return tuple(zip(*m))


def rotation_product(a, b):
    columns = transpose(b)
    return tuple(tuple(dot(row, column) for column in columns) for row in a)


def concat(a, b):
    """The transform that applies ``b`` first, then ``a``."""
    return rotation_product(a[0], b[0]), apply(a, b[1])


def invert(transform):
    """Invert a rigid transform."""
    back = transpose(transform[0])
    return back, mul(rotate(back, transform[1]), -1)


def quaternion(m):
    """Convert a proper rotation to (x, y, z, w), with w >= 0."""
    trace = m[0][0]+m[1][1]+m[2][2]
    if trace > 0:
        s = math.sqrt(trace+1)*2
        q = ((m[2][1]-m[1][2])/s, (m[0][2]-m[2][0])/s, (m[1][0]-m[0][1])/s, s/4)
    else:
        i = max(range(3), key=lambda n: m[n][n])
        j, k = (i+1) % 3, (i+2) % 3
        s = math.sqrt(max(0.0, 1+m[i][i]-m[j][j]-m[k][k]))*2
        values = [0.0]*4
        values[i] = s/4
        values[j] = (m[j][i]+m[i][j])/s
        values[k] = (m[k][i]+m[i][k])/s
        values[3] = (m[k][j]-m[j][k])/s
        q = tuple(values)
    length = math.sqrt(sum(c*c for c in q))*(1 if q[3] >= 0 else -1)
    return tuple(c/length for c in q)


def rotation(q):
    """Convert a quaternion to a rotation; the input is normalized first."""
    length = math.sqrt(sum(c*c for c in q))
    x, y, z, w = (c/length for c in q)
    return ((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)),
            (2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)),
            (2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)))


def slerp(a, b, t):
    """Interpolate two rotations along the shorter arc."""
    qa, qb = quaternion(a), quaternion(b)
    cosine = sum(x*y for x, y in zip(qa, qb))
    if cosine < 0:
        qb, cosine = tuple(-c for c in qb), -cosine
    if cosine > .9995:
        return rotation(tuple(x+(y-x)*t for x, y in zip(qa, qb)))
    angle = math.acos(min(1.0, cosine))
    wa, wb = math.sin((1-t)*angle)/math.sin(angle), math.sin(t*angle)/math.sin(angle)
    return rotation(tuple(x*wa+y*wb for x, y in zip(qa, qb)))


def determinant(m):
    return dot(m[0], cross(m[1], m[2]))


def rotation_angle(m):
    """Total rotation angle of a proper rotation matrix, in degrees [0, 180]."""
    _, _, _, w = quaternion(m)
    return 2.0*math.degrees(math.acos(min(1.0, max(-1.0, abs(w)))))


def swing_twist(m, axis):
    """Decompose a rotation into (swing_degrees, twist_degrees) about ``axis``.

    Twist is the signed rotation around ``axis`` in [-180, 180]; swing is the
    remaining non-negative bend angle in [0, 180].
    """
    ax = unit(axis)
    qx, qy, qz, qw = quaternion(m)
    proj = qx*ax[0]+qy*ax[1]+qz*ax[2]
    tx, ty, tz, tw = ax[0]*proj, ax[1]*proj, ax[2]*proj, qw
    tlen = math.sqrt(tx*tx+ty*ty+tz*tz+tw*tw)
    if tlen < 1e-12:
        return rotation_angle(m), 0.0
    tx, ty, tz, tw = tx/tlen, ty/tlen, tz/tlen, tw/tlen
    twist_deg = 2.0*math.degrees(math.atan2(tx*ax[0]+ty*ax[1]+tz*ax[2], tw))
    twist_deg = (twist_deg+180.0) % 360.0-180.0
    # q_swing = q * conj(q_twist); its scalar part is dot(q, q_twist).
    sw = min(1.0, max(-1.0, abs(qx*tx+qy*ty+qz*tz+qw*tw)))
    return 2.0*math.degrees(math.acos(sw)), twist_deg
