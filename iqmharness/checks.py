# SPDX-License-Identifier: GPL-2.0-or-later
"""Opt-in anatomical, layering, overlap, motion and texture quality checks."""
from collections import Counter, defaultdict
from fnmatch import fnmatch
import math

from .materials import read_rgba
from .math3 import cross, dot, rotation_angle, rotation_product, sub, swing_twist, transpose, unit
from .skin import deform, matrices


def _frame_name(model, number):
    return model.frames[number].name if 0 <= number < len(model.frames) else str(number)


def _match_joints(names, pattern):
    patterns = (pattern,) if isinstance(pattern, str) else tuple(pattern)
    return {i for i, name in enumerate(names) if any(fnmatch(name, p) for p in patterns)}


def _dominant_joint(weights):
    return max(weights, key=weights.get)


def check_joint_limits(model, frames, limits, issue):
    """Check parent-child relative swing/twist angles against contract bounds."""
    names = [j.name for j in model.joints]
    rules = []
    for pattern, rule in limits.items():
        for index in sorted(_match_joints(names, pattern)):
            parent = model.joints[index].parent
            if parent < 0:
                continue
            axis = rule.get("axis")
            if axis is None:
                delta = sub(model.joints[index].bind[1], model.joints[parent].bind[1])
                axis = delta if dot(delta, delta) > 1e-8 else (1.0, 0.0, 0.0)
            rules.append((index, parent, rule, unit(axis)))
    if not rules:
        return
    bind_t = [transpose(j.bind[0]) for j in model.joints]
    for number in frames:
        pose = model.frames[number].pose
        fname = _frame_name(model, number)
        for index, parent, rule, axis in rules:
            dp = rotation_product(pose[parent][0], bind_t[parent])
            dc = rotation_product(pose[index][0], bind_t[index])
            rel = rotation_product(transpose(dp), dc)
            if "max_angle" in rule:
                angle = rotation_angle(rel)
                if angle > rule["max_angle"]:
                    issue("error", "skeleton.bend",
                          f"Joint turns {angle:.1f} deg (limit {rule['max_angle']} deg)",
                          joint=names[index], frame=number, frame_name=fname, degrees=round(angle, 2))
            if "max_bend" in rule or "max_twist" in rule:
                bend, twist = swing_twist(rel, axis)
                if "max_bend" in rule and bend > rule["max_bend"]:
                    issue("error", "skeleton.bend",
                          f"Joint bends {bend:.1f} deg (limit {rule['max_bend']} deg)",
                          joint=names[index], frame=number, frame_name=fname, degrees=round(bend, 2))
                if "max_twist" in rule and abs(twist) > rule["max_twist"]:
                    issue("error", "skeleton.twist",
                          f"Joint twists {abs(twist):.1f} deg (limit {rule['max_twist']} deg)",
                          joint=names[index], frame=number, frame_name=fname, degrees=round(abs(twist), 2))


def check_weight_jumps(model, cull, contract, issue):
    """Flag single-edge skinning discontinuities on the bind mesh."""
    limit = contract.get("max_weight_jump")
    if limit is None:
        return
    max_ratio = contract.get("weight_jump_ratio", 0.0)
    names = [j.name for j in model.joints]
    for mesh in model.meshes:
        seen, bad, worst, worst_joints = set(), 0, 0.0, ()
        for tri in mesh.triangles:
            if any(cull in mesh.weights[i] for i in tri):
                continue
            for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                edge = (a, b) if a < b else (b, a)
                if edge in seen:
                    continue
                seen.add(edge)
                wa, wb = mesh.weights[a], mesh.weights[b]
                diff = sum(abs(wa.get(j, 0.0)-wb.get(j, 0.0)) for j in (wa.keys() | wb.keys()))
                if diff > limit:
                    bad += 1
                    if diff > worst:
                        worst = diff
                        worst_joints = (names[_dominant_joint(wa)], names[_dominant_joint(wb)])
        if seen and bad > max_ratio*len(seen):
            issue("error", "skin.jump",
                  f"{bad} of {len(seen)} edges jump weights by more than {limit:.2f} "
                  f"(max {worst:.2f} between {worst_joints[0]} and {worst_joints[1]})",
                  mesh=mesh.name, count=bad, max_jump=round(worst, 4), joints=list(worst_joints))


def _outer_interior_triangles(mesh, triangles, margin):
    """Return outer triangles clear of open mesh boundaries by ``margin``."""
    counts = Counter()
    for a, b, c in triangles:
        for u, v in ((a, b), (b, c), (c, a)):
            counts[(u, v) if u < v else (v, u)] += 1
    rim = {v for (u, v), n in counts.items() if n == 1 for v in (u, v)}
    if not rim or margin <= 0:
        return triangles
    cell = max(margin, 1e-3)
    grid = defaultdict(list)
    for v in rim:
        p = mesh.positions[v]
        grid[tuple(math.floor(x/cell) for x in p)].append(p)
    m2 = margin*margin
    kept = []
    for a, b, c in triangles:
        if a in rim or b in rim or c in rim:
            continue
        pa, pb, pc = mesh.positions[a], mesh.positions[b], mesh.positions[c]
        mid = ((pa[0]+pb[0]+pc[0])/3, (pa[1]+pb[1]+pc[1])/3, (pa[2]+pb[2]+pc[2])/3)
        key = tuple(math.floor(x/cell) for x in mid)
        near = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for rp in grid.get((key[0]+dx, key[1]+dy, key[2]+dz), ()):
                        d = sub(mid, rp)
                        if dot(d, d) <= m2:
                            near = True
                            break
                    if near:
                        break
                if near:
                    break
            if near:
                break
        if not near:
            kept.append((a, b, c))
    return kept


def _closest_on_tri(p, a, b, c, na, nb, nc):
    """Closest point on triangle (a, b, c) and its interpolated outward normal.

    Using clamped barycentrics + smooth vertex normals catches penetration even
    when a vertex pokes outside a convex edge or corner of the outer layer.
    """
    ab, ac, ap = sub(b, a), sub(c, a), sub(p, a)
    d1, d2 = dot(ab, ap), dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        u, v = 0.0, 0.0
    else:
        bp = sub(p, b)
        d3, d4 = dot(ab, bp), dot(ac, bp)
        if d3 >= 0.0 and d4 <= d3:
            u, v = 1.0, 0.0
        else:
            vc = d1*d4-d3*d2
            if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
                u, v = d1/(d1-d3), 0.0
            else:
                cp = sub(p, c)
                d5, d6 = dot(ab, cp), dot(ac, cp)
                if d6 >= 0.0 and d5 <= d6:
                    u, v = 0.0, 1.0
                else:
                    vb = d5*d2-d1*d6
                    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
                        u, v = 0.0, d2/(d2-d6)
                    else:
                        va = d3*d6-d5*d4
                        if va <= 0.0 and (d4-d3) >= 0.0 and (d5-d6) >= 0.0:
                            w = (d4-d3)/((d4-d3)+(d5-d6))
                            u, v = 1.0-w, w
                        else:
                            denom = 1.0/(va+vb+vc)
                            u, v = vb*denom, vc*denom
    w0 = 1.0-u-v
    q = (a[0]*w0+b[0]*u+c[0]*v, a[1]*w0+b[1]*u+c[1]*v, a[2]*w0+b[2]*u+c[2]*v)
    n = unit((na[0]*w0+nb[0]*u+nc[0]*v, na[1]*w0+nb[1]*u+nc[1]*v, na[2]*w0+nb[2]*u+nc[2]*v))
    delta = sub(p, q)
    return dot(delta, delta), dot(delta, n)


def _layer_grid(outer_pts, outer_nrm, outer_tris, max_depth):
    cell = max(max_depth, 1.0)
    grid, lo, hi = defaultdict(list), [math.inf]*3, [-math.inf]*3
    for a, b, c in outer_tris:
        pa, pb, pc = outer_pts[a], outer_pts[b], outer_pts[c]
        tlo = [min(pa[k], pb[k], pc[k])-max_depth for k in range(3)]
        thi = [max(pa[k], pb[k], pc[k])+max_depth for k in range(3)]
        for k in range(3):
            if tlo[k] < lo[k]:
                lo[k] = tlo[k]
            if thi[k] > hi[k]:
                hi[k] = thi[k]
        c0 = [math.floor(tlo[k]/cell) for k in range(3)]
        c1 = [math.floor(thi[k]/cell) for k in range(3)]
        tri_data = (pa, pb, pc, outer_nrm[a], outer_nrm[b], outer_nrm[c])
        for gx in range(c0[0], c1[0]+1):
            for gy in range(c0[1], c1[1]+1):
                for gz in range(c0[2], c1[2]+1):
                    grid[(gx, gy, gz)].append(tri_data)
    return cell, grid, lo, hi


def _nearest_signed(p, cell, grid, lo, hi, max_d2):
    if any(p[k] < lo[k] or p[k] > hi[k] for k in range(3)):
        return None
    candidates = grid.get((math.floor(p[0]/cell), math.floor(p[1]/cell), math.floor(p[2]/cell)))
    if not candidates:
        return None
    best_d2, best_signed = max_d2, None
    for pa, pb, pc, na, nb, nc in candidates:
        d2, signed = _closest_on_tri(p, pa, pb, pc, na, nb, nc)
        if d2 < best_d2:
            best_d2, best_signed = d2, signed
    return best_signed


def prepare_layers(model, visible, cull, layers):
    by_name = {m.name: idx for idx, m in enumerate(model.meshes)}
    prepared = []
    for entry in layers:
        if isinstance(entry, (list, tuple)):
            entry = dict(inner=entry[0], outer=entry[1])
        inner_i = by_name.get(entry["inner"])
        outer_i = by_name.get(entry["outer"])
        if inner_i is None or outer_i is None:
            continue
        margin = entry.get("margin", 0.5)
        max_depth = entry.get("max_depth", 1.5)
        outer_tris = _outer_interior_triangles(model.meshes[outer_i], visible[outer_i], margin)
        inner_mesh = model.meshes[inner_i]
        # For animated models, track only vertices covered by the outer layer in
        # bind pose so external limbs swinging past cloth do not false-positive.
        covered_only = entry.get("bind_covered_only", len(model.frames) > 1)
        if covered_only and outer_tris:
            outer_mesh = model.meshes[outer_i]
            cell, grid, lo, hi = _layer_grid(outer_mesh.positions, outer_mesh.normals, outer_tris, max_depth)
            tracked = [idx for idx, (p, w) in enumerate(zip(inner_mesh.positions, inner_mesh.weights))
                       if cull not in w and (d := _nearest_signed(p, cell, grid, lo, hi, max_depth*max_depth)) is not None
                       and d <= 0.0]
        else:
            tracked = [idx for idx, w in enumerate(inner_mesh.weights) if cull not in w]
        prepared.append((entry, inner_i, outer_i, outer_tris, tracked))
    return prepared


def check_layers(model, deformed, deformed_normals, prepared, number, issue):
    """Check whether inner-layer vertices poke outside an outer cloth layer."""
    names = [j.name for j in model.joints]
    fname = _frame_name(model, number)
    for entry, inner_i, outer_i, outer_tris, tracked in prepared:
        if not outer_tris or not tracked:
            continue
        inner_mesh = model.meshes[inner_i]
        inner_pts = deformed[inner_i]
        outer_pts, outer_nrm = deformed[outer_i], deformed_normals[outer_i]
        max_depth = entry.get("max_depth", 1.5)
        min_depth = entry.get("min_depth", 0.02)
        max_ratio = entry.get("max_penetrating", 0.0)
        max_d2 = max_depth*max_depth
        cell, grid, lo, hi = _layer_grid(outer_pts, outer_nrm, outer_tris, max_depth)
        poked, joints = 0, Counter()
        for idx in tracked:
            best_signed = _nearest_signed(inner_pts[idx], cell, grid, lo, hi, max_d2)
            if best_signed is not None and min_depth < best_signed < max_depth:
                poked += 1
                joints[names[_dominant_joint(inner_mesh.weights[idx])]] += 1
        if poked > max_ratio*len(tracked):
            top = dict(joints.most_common(4))
            issue("error", "geometry.penetration",
                  f"{poked} of {len(tracked)} covered vertices in {entry['inner']} poke through {entry['outer']} "
                  f"(top joints: {', '.join(f'{k}={v}' for k, v in top.items())})",
                  mesh=f"{entry['inner']}->{entry['outer']}", frame=number, frame_name=fname,
                  count=poked, joints=top)


def _seg_intersects_tri(p0, p1, a, b, c):
    """Return True if open segment (p0, p1) intersects triangle (a, b, c)."""
    direction = sub(p1, p0)
    e1, e2 = sub(b, a), sub(c, a)
    h = cross(direction, e2)
    det = dot(e1, h)
    if abs(det) < 1e-10:
        return False
    inv = 1.0/det
    s = sub(p0, a)
    u = dot(s, h)*inv
    if u < 1e-5 or u > 1.0-1e-5:
        return False
    q = cross(s, e1)
    v = dot(direction, q)*inv
    if v < 1e-5 or u+v > 1.0-1e-5:
        return False
    t = dot(e2, q)*inv
    return 1e-5 < t < 1.0-1e-5


def _tris_intersect(ta, tb):
    a0, a1, a2 = ta
    b0, b1, b2 = tb
    for k in range(3):
        if max(a0[k], a1[k], a2[k]) < min(b0[k], b1[k], b2[k]) or min(a0[k], a1[k], a2[k]) > max(b0[k], b1[k], b2[k]):
            return False
    for p, q in ((a0, a1), (a1, a2), (a2, a0)):
        if _seg_intersects_tri(p, q, b0, b1, b2):
            return True
    for p, q in ((b0, b1), (b1, b2), (b2, b0)):
        if _seg_intersects_tri(p, q, a0, a1, a2):
            return True
    return False


def prepare_disjoint_groups(model, visible, groups):
    names = [j.name for j in model.joints]
    prepared = []
    for entry in groups:
        if isinstance(entry, (list, tuple)):
            entry = dict(a=entry[0], b=entry[1])
        set_a = _match_joints(names, entry["a"])
        set_b = _match_joints(names, entry["b"])
        tris_a, tris_b = [], []
        for m_idx, (mesh, tris) in enumerate(zip(model.meshes, visible)):
            dom = [_dominant_joint(w) for w in mesh.weights]
            for tri in tris:
                if all(dom[v] in set_a for v in tri):
                    tris_a.append((m_idx, tri))
                elif all(dom[v] in set_b for v in tri):
                    tris_b.append((m_idx, tri))
        if tris_a and tris_b:
            prepared.append((entry, tris_a, tris_b))
    return prepared


def check_disjoint_groups(model, deformed, prepared, number, issue):
    """Detect triangle interpenetration between two joint subtrees."""
    fname = _frame_name(model, number)
    for entry, tris_a, tris_b in prepared:
        # Broad-phase AABB of group B.
        b_items = []
        lo, hi = [math.inf]*3, [-math.inf]*3
        spans = []
        for m_idx, (i, j, k) in tris_b:
            pts = deformed[m_idx]
            tb = (pts[i], pts[j], pts[k])
            tlo = [min(tb[0][d], tb[1][d], tb[2][d]) for d in range(3)]
            thi = [max(tb[0][d], tb[1][d], tb[2][d]) for d in range(3)]
            for d in range(3):
                if tlo[d] < lo[d]:
                    lo[d] = tlo[d]
                if thi[d] > hi[d]:
                    hi[d] = thi[d]
            spans.append(max(thi[d]-tlo[d] for d in range(3)))
            b_items.append((m_idx, (i, j, k), tb, tlo, thi))
        cell = max(sum(spans)/max(1, len(spans))*2.0, 0.5)
        grid = defaultdict(list)
        for idx, (_, _, _, tlo, thi) in enumerate(b_items):
            c0 = [math.floor(tlo[d]/cell) for d in range(3)]
            c1 = [math.floor(thi[d]/cell) for d in range(3)]
            for gx in range(c0[0], c1[0]+1):
                for gy in range(c0[1], c1[1]+1):
                    for gz in range(c0[2], c1[2]+1):
                        grid[(gx, gy, gz)].append(idx)
        overlaps, limit = 0, entry.get("max_overlaps", 0)
        for m_idx, (i, j, k) in tris_a:
            pts = deformed[m_idx]
            ta = (pts[i], pts[j], pts[k])
            tlo = [min(ta[0][d], ta[1][d], ta[2][d]) for d in range(3)]
            thi = [max(ta[0][d], ta[1][d], ta[2][d]) for d in range(3)]
            if any(thi[d] < lo[d] or tlo[d] > hi[d] for d in range(3)):
                continue
            seen = set()
            c0 = [math.floor(tlo[d]/cell) for d in range(3)]
            c1 = [math.floor(thi[d]/cell) for d in range(3)]
            for gx in range(c0[0], c1[0]+1):
                for gy in range(c0[1], c1[1]+1):
                    for gz in range(c0[2], c1[2]+1):
                        for b_idx in grid.get((gx, gy, gz), ()):
                            if b_idx in seen:
                                continue
                            seen.add(b_idx)
                            bm, btri, tb, _, _ = b_items[b_idx]
                            if bm == m_idx and (set((i, j, k)) & set(btri)):
                                continue
                            if _tris_intersect(ta, tb):
                                overlaps += 1
                                break
                        if overlaps > limit:
                            break
                    if overlaps > limit:
                        break
                if overlaps > limit:
                    break
            if overlaps > limit:
                break
        if overlaps > limit:
            issue("error", "geometry.overlap",
                  f"Groups {entry['a']} and {entry['b']} intersect ({overlaps} overlapping triangles)",
                  groups=[entry["a"], entry["b"]], frame=number, frame_name=fname, count=overlaps)


def check_motion(model, cull, contract, issue):
    """Check frame-to-frame joint continuity and loop-wrap smoothness."""
    clips = contract.get("clips")
    max_deg = contract.get("max_step_deg")
    max_dist = contract.get("max_step_dist")
    if not clips and max_deg is None and max_dist is None:
        return
    if not clips:
        clips = [dict(name="all", start=0, count=len(model.frames), loop=False)]
    names = [j.name for j in model.joints]

    def step_delta(a, b):
        pa, pb = model.frames[a].pose, model.frames[b].pose
        worst_deg, worst_dist, deg_j, dist_j = 0.0, 0.0, 0, 0
        for j in range(len(model.joints)):
            if j == cull:
                continue
            deg = rotation_angle(rotation_product(transpose(pa[j][0]), pb[j][0]))
            if deg > worst_deg:
                worst_deg, deg_j = deg, j
            dist = math.dist(pa[j][1], pb[j][1])
            if dist > worst_dist:
                worst_dist, dist_j = dist, j
        return worst_deg, deg_j, worst_dist, dist_j

    for clip in clips:
        start, count = clip["start"], clip["count"]
        if count < 2 or start < 0 or start+count > len(model.frames):
            continue
        cname = clip.get("name", f"clip@{start}")
        c_deg = clip.get("max_step_deg", max_deg)
        c_dist = clip.get("max_step_dist", max_dist)
        if c_deg is None and c_dist is None and not clip.get("loop"):
            continue
        usual_deg, usual_dist = 0.0, 0.0
        for f in range(start, start+count-1):
            deg, deg_j, dist, dist_j = step_delta(f, f+1)
            usual_deg, usual_dist = max(usual_deg, deg), max(usual_dist, dist)
            if c_deg is not None and deg > c_deg:
                issue("error", "motion.jump",
                      f"Clip '{cname}' rotates {deg:.1f} deg in one frame (limit {c_deg} deg)",
                      clip=cname, joint=names[deg_j], frame=f+1, frame_name=_frame_name(model, f+1),
                      degrees=round(deg, 2))
            if c_dist is not None and dist > c_dist:
                issue("error", "motion.jump",
                      f"Clip '{cname}' translates {dist:.2f} units in one frame (limit {c_dist})",
                      clip=cname, joint=names[dist_j], frame=f+1, frame_name=_frame_name(model, f+1),
                      distance=round(dist, 3))
        if clip.get("loop"):
            factor = clip.get("loop_factor", 1.5)
            deg_tol = clip.get("loop_deg_tol", 2.0)
            dist_tol = clip.get("loop_dist_tol", 0.05)
            deg, deg_j, dist, dist_j = step_delta(start+count-1, start)
            if deg > max(usual_deg*factor, deg_tol):
                issue("error", "motion.loop",
                      f"Looping clip '{cname}' jumps {deg:.1f} deg at wrap (usual max {usual_deg:.1f} deg)",
                      clip=cname, joint=names[deg_j], frame=start+count-1,
                      frame_name=_frame_name(model, start+count-1), degrees=round(deg, 2))
            if dist > max(usual_dist*factor, dist_tol):
                issue("error", "motion.loop",
                      f"Looping clip '{cname}' translates {dist:.2f} at wrap (usual max {usual_dist:.2f})",
                      clip=cname, joint=names[dist_j], frame=start+count-1,
                      frame_name=_frame_name(model, start+count-1), distance=round(dist, 3))


def check_sizes(model, cull, contract, issue):
    """Measure drawn extents in chosen poses. The bind pose often stands taller than the game's idle."""
    names, results, posed = [f.name for f in model.frames], [], {}
    for rule in contract["size_checks"]:
        name, frame = rule["name"], rule["frame"]
        if isinstance(frame, str) and frame != "bind":
            frame = names.index(frame)
        if frame != "bind" and (type(frame) is not int or not 0 <= frame < len(names)):
            raise ValueError(f"{name}: invalid frame {frame!r}")
        low, high = rule.get("min", -math.inf), rule.get("max", math.inf)
        if not low <= high or not any(math.isfinite(rule.get(k, math.inf)) for k in ("min", "max")):
            raise ValueError(f"{name}: expected min and/or max in ascending order")
        length = math.hypot(*rule["axis"])
        if len(rule["axis"]) != 3 or not math.isfinite(length) or length < 1e-9:
            raise ValueError(f"{name}: axis must be three finite numbers, not all zero")
        if frame not in posed:
            transforms = None if frame == "bind" else matrices(model, frame)
            posed[frame] = [m.positions if transforms is None else deform(m, transforms)[0] for m in model.meshes]
        along = [dot(p, rule["axis"])/length for mesh, points in zip(model.meshes, posed[frame])
                 if any(fnmatch(mesh.name, g) for g in rule.get("meshes", ["*"]))
                 for p, w in zip(points, mesh.weights) if cull not in w]
        if not along:
            raise ValueError(f"{name}: no drawn vertices match")
        size = max(along)-min(along)
        label = frame if frame == "bind" else names[frame]
        results.append(dict(name=name, frame_name=label, size=round(size, 4)))
        if not low <= size <= high:
            issue("error", "scale.pose", f"{name} in {label}: {size:.4f} outside [{low}, {high}]",
                  rule=name, frame_name=label, value=round(size, 6))
    return results


def check_readable_uv(model, cull, contract, issue):
    """Lettering must not be mirrored: ``readable_uv`` lists UV boxes holding it."""
    for box in contract.get("readable_uv", ()):
        u0, v0, u1, v1 = box
        found = mirrored = 0
        for mesh in model.meshes:
            for triangle in mesh.triangles:
                if any(cull in mesh.weights[i] for i in triangle):
                    continue
                (ua, va), (ub, vb), (uc, vc) = (mesh.uv[i] for i in triangle)
                if not all(u0 <= u <= u1 and v0 <= v <= v1 for u, v in ((ua, va), (ub, vb), (uc, vc))):
                    continue
                # Faces wind clockwise from outside and V runs down the image,
                # so a face that reads correctly is clockwise there as well.
                area = (ub-ua)*(vc-va)-(uc-ua)*(vb-va)
                found += 1
                mirrored += area < -1e-12
        if not found:
            issue("warning", "texture.readable", f"No face uses the readable UV box {list(box)}", box=list(box))
        elif mirrored:
            issue("error", "texture.mirrored", f"{mirrored} of {found} faces show the UV box {list(box)} mirrored",
                  box=list(box), count=mirrored, total=found)


def check_textures(model, resolved_paths, cull, contract, issue):
    """Check diffuse albedo headroom and UV island gutter padding."""
    max_luma = contract.get("max_p95_luma")
    max_channel = contract.get("max_p95_channel")
    gutter_cfg = contract.get("uv_gutter")
    if max_luma is None and max_channel is None and not gutter_cfg:
        return
    if gutter_cfg is True:
        gutter_cfg = {}
    uvs_by_skin = defaultdict(list)
    for mesh in model.meshes:
        pts = [uv for uv, w in zip(mesh.uv, mesh.weights) if cull not in w]
        for skin in mesh.skins:
            uvs_by_skin[skin].extend(pts)
    for material, path in resolved_paths.items():
        try:
            width, height, rgba = read_rgba(path)
        except (OSError, ValueError):
            continue
        uvs = uvs_by_skin.get(material, ())
        if max_luma is not None or max_channel is not None:
            lumas, peaks = [], []
            if uvs:
                step = max(1, len(uvs)//4000)
                for u, v in uvs[::step]:
                    x = min(width-1, max(0, int((u % 1.0)*width)))
                    y = min(height-1, max(0, int((v % 1.0)*height)))
                    off = (y*width+x)*4
                    lumas.append(0.2126*rgba[off]+0.7152*rgba[off+1]+0.0722*rgba[off+2])
                    peaks.append(max(rgba[off:off+3]))
            else:
                step = max(1, (width*height)//4000)
                for p in range(0, width*height, step):
                    off = p*4
                    lumas.append(0.2126*rgba[off]+0.7152*rgba[off+1]+0.0722*rgba[off+2])
                    peaks.append(max(rgba[off:off+3]))
            if peaks and max_channel is not None:
                peaks.sort()
                p95 = peaks[min(len(peaks)-1, int(len(peaks)*0.95))]
                if p95 > max_channel:
                    issue("warning", "texture.channel_headroom",
                          f"95th-percentile brightest channel {p95} exceeds {max_channel} "
                          "(risk of saturated colour clipping in direct light)", material=material, p95_channel=p95)
            if lumas and max_luma is not None:
                lumas.sort()
                p95 = lumas[min(len(lumas)-1, int(len(lumas)*0.95))]
                if p95 > max_luma:
                    issue("warning", "texture.headroom",
                          f"95th-percentile diffuse luminance {p95:.1f} exceeds {max_luma} (risk of bright clipping)",
                          material=material, p95_luma=round(p95, 1))
        if gutter_cfg is not None and uvs:
            radius = gutter_cfg.get("radius", 2)
            max_diff = gutter_cfg.get("max_diff", 65)
            max_bleed = gutter_cfg.get("max_bleed", 0.02)
            unique = {(min(width-1, max(0, int((u % 1.0)*width))),
                       min(height-1, max(0, int((v % 1.0)*height)))) for u, v in uvs}
            bleed = 0
            for x, y in unique:
                off = (y*width+x)*4
                r0, g0, b0 = rgba[off], rgba[off+1], rgba[off+2]
                sharp = False
                for dx, dy in ((-radius, 0), (radius, 0), (0, -radius), (0, radius)):
                    nx, ny = x+dx, y+dy
                    if 0 <= nx < width and 0 <= ny < height:
                        noff = (ny*width+nx)*4
                        if max(abs(rgba[noff]-r0), abs(rgba[noff+1]-g0), abs(rgba[noff+2]-b0)) > max_diff:
                            sharp = True
                            break
                if sharp:
                    bleed += 1
            if unique and bleed > max_bleed*len(unique):
                issue("warning", "texture.gutter",
                      f"{bleed} of {len(unique)} UV texels sit within {radius}px of a sharp color jump (> {max_diff})",
                      material=material, count=bleed, total=len(unique))
