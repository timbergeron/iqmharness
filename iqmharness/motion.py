# SPDX-License-Identifier: GPL-2.0-or-later
"""Opt-in measurements of exported landmarks and joins between named clips."""
import math

from .math3 import apply, concat, dot, invert, mul, rotation_angle, rotation_product, sub, transpose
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


def _index(rule, key, frames, default):
    i = rule.get(key, default)
    if type(i) is not int or not 0 <= i < len(frames):
        raise ValueError(f"Invalid {key} {i!r} for {len(frames)} frames")
    return i


def check_plants(model, plants, clips, loops, issue):
    """Measure drift from touchdown after adding entity travel at each sample."""
    samples = 0
    for rule in plants:
        name, clip = rule["name"], rule["clip"]
        frames = clips[clip]
        first = _index(rule, "first", frames, 0)
        last = _index(rule, "last", frames, len(frames)-1)
        if first == last or (first > last and clip not in loops):
            raise ValueError(f"{name}: invalid plant range in {clip}")
        step = _vector(rule["step"])
        limit = _limit(rule, "max_drift")
        if limit < 0:
            raise ValueError(f"{name}: max_drift must be nonnegative")
        point = _landmark(model, rule["point"])
        anchor = point(frames[first])
        # Keep accumulating travel when the pose index wraps to zero.
        count = (last-first) % len(frames) + 1
        samples += count
        for i in range(1, count):
            f = frames[(first+i) % len(frames)]
            world = tuple(x+i*d for x, d in zip(point(f), step))
            drift = math.dist(anchor, world)
            if drift > limit:
                issue("error", "motion.plant",
                      f"{name} in {clip} frame {f}: drift {drift:.4f} exceeds {limit}",
                      rule=name, clip=clip, anchor_frame=frames[first], frame=f,
                      frame_name=_frame_name(model, f), drift=round(drift, 6))
    return samples


def _halfway(model, a, b, spec):
    """Place a landmark midway through the engine's blend from pose a to pose b.

    QSS-M averages each parent-relative matrix element by element, without
    normalizing it, and then concatenates the results down the skeleton.
    """
    spec = {"joint": spec} if isinstance(spec, str) else spec
    joint = [j.name for j in model.joints].index(spec["joint"])
    point = spec.get("offset", (0, 0, 0))
    while joint >= 0:
        parent = model.joints[joint].parent
        moved = []
        for frame in (a, b):
            pose = model.frames[frame].pose
            local = pose[joint][:2]
            if parent >= 0:
                local = concat(invert(pose[parent][:2]), local)
            moved.append(apply(local, point))
        # Averaging two matrices and applying the result averages the points.
        point = mul(tuple(x+y for x, y in zip(*moved)), .5)
        joint = parent
    return point


def check_blends(model, rules, clips, loops, issue):
    """Measure how much a limb shortens while the engine blends between two poses."""
    samples = 0
    for rule in rules:
        name, clip = rule["name"], rule["clip"]
        frames = clips[clip]
        first = _index(rule, "first", frames, 0)
        last = _index(rule, "last", frames, len(frames)-1)
        advance, limit = rule.get("advance", 1), _limit(rule, "max_shrink")
        if type(advance) is not int or advance < 1:
            raise ValueError(f"{name}: advance must be a positive number of poses")
        if not 0 <= limit <= 1:
            raise ValueError(f"{name}: max_shrink is a fraction from 0 to 1")
        # A whole looping clip also blends from its last poses into its first.
        wraps = clip in loops and "first" not in rule and "last" not in rule
        starts = range(len(frames)) if wraps else range(first, last-advance+1)
        if not starts or advance >= len(frames):
            raise ValueError(f"{name}: no two poses in {clip} are {advance} apart")
        if not isinstance(rule["points"], (list, tuple)) or len(rule["points"]) != 2:
            raise ValueError(f"{name}: expected two landmarks")
        points = [_landmark(model, spec) for spec in rule["points"]]
        samples += len(starts)
        worst = None
        for i in starts:
            a, b = frames[i], frames[(i+advance) % len(frames)]
            shorter = min(math.dist(*(point(f) for point in points)) for f in (a, b))
            if shorter < 1e-9:
                raise ValueError(f"{name}: the landmarks coincide in {clip}")
            shrink = 1-math.dist(*(_halfway(model, a, b, spec) for spec in rule["points"]))/shorter
            if worst is None or shrink > worst[0]:
                worst = shrink, a, b
        shrink, a, b = worst
        if shrink > limit:
            issue("error", "motion.blend",
                  f"{name} in {clip}: blending frame {a} to {b} shortens it by {shrink:.1%}, over {limit:.1%}",
                  rule=name, clip=clip, previous_frame=a, frame=b,
                  frame_name=_frame_name(model, b), shrink=round(shrink, 6))
    return samples


def check_poses(model, contract, issue):
    """Run every requested frame, independent of mesh sampling density."""
    checks = contract.get("pose_checks", [])
    joins = contract.get("transitions", [])
    plants = contract.get("plant_checks", [])
    blends = contract.get("blend_checks", [])
    if not all(isinstance(group, (list, tuple)) for group in (checks, joins, plants, blends)):
        raise ValueError("pose_checks, transitions, plant_checks and blend_checks must be lists")
    if not checks and not joins and not plants and not blends:
        return {}
    clips, loops = {}, set()
    for clip in contract["clips"]:
        name, start, count = clip["name"], clip["start"], clip["count"]
        if not name or name in clips:
            raise ValueError(f"Missing or duplicate clip name {name!r}")
        if not (isinstance(start, int) and isinstance(count, int) and
                start >= 0 and count > 0 and start+count <= len(model.frames)):
            raise ValueError(f"Invalid range for clip {name!r}")
        clips[name] = range(start, start+count)
        if clip.get("loop") is True:
            loops.add(name)
    measurements = 0
    for rule in checks:
        name, clip = rule["name"], rule["clip"]
        frames = clips[clip]
        first = _index(rule, "first", frames, 0)
        last = _index(rule, "last", frames, len(frames)-1)
        if first > last:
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
        before, after = clips[source], clips[target]
        a = before[_index(rule, "from_frame", before, len(before)-1)]
        b = after[_index(rule, "to_frame", after, 0)]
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
    counts = dict(rules=len(checks), measurements=measurements, transitions=len(joins))
    if plants:
        counts.update(plants=len(plants), plant_samples=check_plants(model, plants, clips, loops, issue))
    if blends:
        counts.update(blends=len(blends), blend_samples=check_blends(model, blends, clips, loops, issue))
    return dict(motion_checks=counts)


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
