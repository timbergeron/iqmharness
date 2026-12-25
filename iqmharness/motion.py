# SPDX-License-Identifier: GPL-2.0-or-later
"""Opt-in measurements of exported landmarks and joins between named clips."""
import math

from .math3 import apply, dot, rotation_angle, rotation_product, sub, transpose
from .skin import CULL_JOINT


def _vector(v):
    if len(v) != 3 or not all(math.isfinite(x) for x in v):
        raise ValueError("expected three finite coordinates")
    return v


def _direction(v):
    length = math.hypot(*_vector(v))
    if length < 1e-9:
        raise ValueError("zero-length direction")
    return tuple(x/length for x in v)


def _measure(points, axis):
    if len(points) == 3:
        a, pivot, b = points
        cosine = dot(_direction(sub(a, pivot)), _direction(sub(b, pivot)))
        return math.degrees(math.acos(max(-1, min(1, cosine))))
    delta = points[0] if len(points) == 1 else sub(points[1], points[0])
    return dot(delta, axis) if axis else math.hypot(*delta)


def _limit(rule, key):
    value = rule[key]
    if not math.isfinite(value):
        raise ValueError(f"non-finite {key}")
    return value


def check_poses(model, contract, issue):
    """Run every requested frame, independent of mesh sampling density."""
    checks = contract.get("pose_checks", [])
    joins = contract.get("transitions", [])
    if not isinstance(checks, (list, tuple)) or not isinstance(joins, (list, tuple)):
        raise ValueError("pose_checks and transitions must be lists")
    if not checks and not joins:
        return {}
    clips = {}
    for clip in contract["clips"]:
        name, start, count = clip["name"], clip["start"], clip["count"]
        if not name or name in clips:
            raise ValueError(f"Missing or duplicate clip name {name!r}")
        if not (isinstance(start, int) and isinstance(count, int) and
                start >= 0 and count > 0 and start+count <= len(model.frames)):
            raise ValueError(f"Invalid range for clip {name!r}")
        clips[name] = range(start, start+count)
    measurements = 0
    for rule in checks:
        name, clip = rule["name"], rule["clip"]
        frames = clips[clip]
        first, last = rule.get("first", 0), rule.get("last", len(frames)-1)
        if not (isinstance(first, int) and isinstance(last, int) and 0 <= first <= last < len(frames)):
            raise ValueError(f"{name}: invalid frame range in {clip}")
        low = _limit(rule, "min") if "min" in rule else -math.inf
        high = _limit(rule, "max") if "max" in rule else math.inf
        if low > high or not ("min" in rule or "max" in rule):
            raise ValueError(f"{name}: expected min and/or max in ascending order")
        axis = _direction(rule["axis"]) if "axis" in rule else None
        if not isinstance(rule["points"], (list, tuple)):
            raise ValueError(f"{name}: expected a list of landmarks")
        points = [_landmark(model, spec) for spec in rule["points"]]
        if len(points) not in ((1, 2) if axis else (2, 3)):
            raise ValueError(f"{name}: invalid landmark count or axis")
        for f in frames[first:last+1]:
            measurements += 1
            where = dict(rule=name, clip=clip, frame=f, frame_name=_frame_name(model, f))
            try:
                value = _measure([point(f) for point in points], axis)
            except ValueError as error:
                issue("error", "motion.pose", f"{name} in {clip} frame {f}: {error}", **where)
                continue
            if not low <= value <= high:
                issue("error", "motion.pose",
                      f"{name} in {clip} frame {f}: {value:.4f} outside [{low}, {high}]",
                      value=round(value, 6), **where)
    for rule in joins:
        source, target = rule["from"], rule["to"]
        a, b = clips[source][-1], clips[target][0]
        distance, degrees = _limit(rule, "max_dist"), _limit(rule, "max_deg")
        if min(distance, degrees) < 0:
            raise ValueError("transition limits must be nonnegative")
        # One displaced parent may move dozens of children. Identify
        # the worst positional and angular mismatches at each join.
        worst = {}
        for kind, value, detail in _changes(model, a, b):
            if kind not in worst or value > worst[kind][0]:
                worst[kind] = value, detail
        for kind, (value, detail) in worst.items():
            limit = distance if kind == "distance" else degrees
            if value > limit:
                issue("error", "motion.transition",
                      f"{source} -> {target}: {detail} {kind} {value:.4f} exceeds {limit}",
                      source=source, clip=target, previous_frame=a, frame=b, frame_name=_frame_name(model, b),
                      landmark=detail, **{kind: round(value, 6)})
    return dict(motion_checks=dict(rules=len(checks), measurements=measurements, transitions=len(joins)))


def _frame_name(model, number):
    return model.frames[number].name


def _landmark(model, spec):
    if isinstance(spec, str):
        spec = {"joint": spec}
    index = [j.name for j in model.joints].index(spec["joint"])
    offset = _vector(spec.get("offset", (0, 0, 0)))
    return lambda f: apply(model.frames[f].pose[index], offset)


def _changes(model, a, b):
    # Compare absolute transforms, including unweighted child joints that
    # locate attachments. Ignore the invisible bounds helper.
    for joint, before, after in zip(model.joints, model.frames[a].pose, model.frames[b].pose):
        if joint.name == CULL_JOINT:
            continue
        yield "distance", math.dist(before[1], after[1]), joint.name
        yield "degrees", rotation_angle(rotation_product(transpose(before[0]), after[0])), joint.name
