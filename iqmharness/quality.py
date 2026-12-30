# SPDX-License-Identifier: GPL-2.0-or-later
"""Check the exported bytes the way QSS-M will use them."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from .checks import (check_disjoint_groups, check_joint_limits, check_layers, check_motion, check_readable_uv,
                     check_sizes, check_textures, check_weight_jumps, prepare_disjoint_groups, prepare_layers)
from .format import LIMITS, encode, loads
from .materials import image_info, resolve
from .math3 import cross, dot, sub
from .motion import check_poses
from .skin import CULL_JOINT, deform, matrices

DEFAULTS = dict(triangle_budget=60000, max_folded=.01)


def choose_poses(count, wanted):
    """``None`` checks every pose; a number spreads that many over the library."""
    if wanted is None or wanted >= count:
        return list(range(count))
    return sorted({round(i*(count-1)/max(1, wanted-1)) for i in range(wanted)})


def check(model, asset_root=None, contract=None, poses=24):
    contract = {**DEFAULTS, **(contract or {})}
    issues, textures, resolved_paths = [], {}, {}

    def issue(severity, code, message, **where):
        issues.append(dict(severity=severity, code=code, message=message, **where))

    if len(model.joints) > LIMITS["gpu_joints"]:
        issue("error", "skeleton.gpu", f"{len(model.joints)} joints exceed the {LIMITS['gpu_joints']} that "
              "QSS-M skins on the GPU; the fallback path is much slower")
    names = [j.name for j in model.joints]
    cull = names.index(CULL_JOINT) if CULL_JOINT in names else -1
    if cull < 0 and len(model.frames) > 1:
        issue("warning", "bounds.bind", "The engine culls with bind-pose bounds; call add_cull_bounds")
    used = {j for m in model.meshes for w in m.weights for j in w}
    for joint in set(range(len(names)))-used-{j.parent for j in model.joints}:
        if not names[joint].startswith("tag_"):
            issue("warning", "skeleton.unused", "Joint moves nothing and has no children", joint=names[joint])
    for mesh in model.meshes:
        for material in mesh.skins:
            if asset_root is None or material in textures:
                continue
            try:
                path = resolve(asset_root, material)
                info = image_info(path)
                textures[material] = dict(info, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                resolved_paths[material] = path
                if any(n & (n-1) for n in (info["width"], info["height"])):
                    issue("warning", "texture.npot", "Texture is not a power of two", material=material)
            except (OSError, ValueError) as error:
                issue("error", "texture.invalid", str(error), mesh=mesh.name)
    if asset_root is None:
        issue("warning", "texture.unchecked", "Textures were not inspected; supply an asset root")
    else:
        check_textures(model, resolved_paths, cull, contract, issue)

    check_readable_uv(model, cull, contract, issue)
    check_weight_jumps(model, cull, contract, issue)
    motion = check_poses(model, contract, issue)
    check_motion(model, cull, contract, issue)
    sizes = dict(sizes=check_sizes(model, cull, contract, issue)) if "size_checks" in contract else {}

    checked = choose_poses(len(model.frames), poses)
    if "joint_limits" in contract:
        check_joint_limits(model, checked, contract["joint_limits"], issue)

    visible = [[t for t in m.triangles if not all(cull in m.weights[i] for i in t)] for m in model.meshes]
    prepared_layers = prepare_layers(model, visible, cull, contract["layers"]) if "layers" in contract else ()
    prepared_groups = (prepare_disjoint_groups(model, visible, contract["disjoint_groups"])
                       if "disjoint_groups" in contract else ())
    for number in checked:
        transforms = matrices(model, number)
        fname = model.frames[number].name
        folded, deformed_positions, deformed_normals = {}, [], []
        for mesh, triangles in zip(model.meshes, visible):
            positions, normals = deform(mesh, transforms)
            deformed_positions.append(positions)
            deformed_normals.append(normals)
            if model.bounds:
                box = model.bounds[number]
                drawn = [p for p, w in zip(positions, mesh.weights) if cull not in w]
                low = [min(p[a] for p in drawn) for a in range(3)]
                high = [max(p[a] for p in drawn) for a in range(3)]
                # Eight-bit weights move a vertex slightly from its source.
                if any(low[a] < box["min"][a]-.05 or high[a] > box["max"][a]+.05 for a in range(3)):
                    issue("error", "bounds.pose", "A vertex leaves its stored pose bounds",
                          mesh=mesh.name, frame=number, frame_name=fname)
            collapsed = wrong = 0
            collapsed_joints, wrong_joints = Counter(), Counter()
            for a, b, c in triangles:
                p = positions[a]
                face = cross(sub(positions[b], p), sub(positions[c], p))
                area = dot(face, face)
                if area < 1e-14:
                    collapsed += 1
                    for v in (a, b, c):
                        collapsed_joints[names[max(mesh.weights[v], key=mesh.weights[v].get)]] += 1
                    continue
                normal = tuple(x+y+z for x, y, z in zip(normals[a], normals[b], normals[c]))
                if dot(face, normal) > .05*math.sqrt(area*dot(normal, normal)):
                    wrong += 1
                    for v in (a, b, c):
                        wrong_joints[names[max(mesh.weights[v], key=mesh.weights[v].get)]] += 1
            for code, bad, counts in (("geometry.collapsed", collapsed, collapsed_joints),
                                      ("geometry.folded", wrong, wrong_joints)):
                if bad > contract["max_folded"]*len(triangles):
                    folded[code] = (mesh.name, bad, len(triangles), dict(counts.most_common(4)))
        for code, (name, bad, total, top) in folded.items():
            detail = f" (top joints: {', '.join(f'{k}={v}' for k, v in top.items())})" if top else ""
            issue("error", code, f"{bad} of {total} faces are inverted or collapsed{detail}",
                  mesh=name, frame=number, frame_name=fname, joints=top)
        if prepared_layers:
            check_layers(model, deformed_positions, deformed_normals, prepared_layers, number, issue)
        if prepared_groups:
            check_disjoint_groups(model, deformed_positions, prepared_groups, number, issue)

    points = [p for m in model.meshes for p, w in zip(m.positions, m.weights) if cull not in w]
    dimensions = [max(p[a] for p in points)-min(p[a] for p in points) for a in range(3)]
    if "dimensions" in contract and any(abs(a-b) > contract.get("dimension_tolerance", .05)
                                        for a, b in zip(dimensions, contract["dimensions"])):
        issue("error", "scale.dimensions", f"Bind dimensions {dimensions} differ from the contract")
    for key, value in (("frames", len(model.frames)), ("skins", len(model.meshes[0].skins))):
        if key in contract and contract[key] != value:
            issue("error", f"contract.{key}", f"Expected {contract[key]} {key}, found {value}")
    if model.triangles > contract["triangle_budget"]:
        issue("warning", "budget.triangles", f"{model.triangles} triangles exceed the review budget")
    return dict(schema="iqmharness.report.v1", passed=not any(i["severity"] == "error" for i in issues),
                bytes=model.bytes, vertices=model.vertices, triangles=model.triangles, frames=len(model.frames),
                joints=len(model.joints), poses_checked=len(checked), dimensions=[round(d, 4) for d in dimensions],
                meshes=[dict(name=m.name, vertices=len(m.positions), triangles=len(m.triangles), skins=m.skins)
                        for m in model.meshes], textures=textures, issues=issues, **motion, **sizes)


def inspect(path, asset_root=None, contract=None, poses=24):
    data = Path(path).read_bytes()
    report = check(loads(data), asset_root, contract, poses)
    return dict(report, model=Path(path).name, sha256=hashlib.sha256(data).hexdigest())


def export(model, path, asset_root=None, contract=None, poses=24, strict=True):
    """Encode, re-read and check a model. A rejected file never replaces a good one."""
    path = Path(path)
    data = encode(model)
    report = check(loads(data), asset_root, contract, poses)
    report.update(model=path.name, sha256=hashlib.sha256(data).hexdigest())
    if not report["passed"] or strict and report["issues"]:
        raise ValueError(f"{path.name} rejected:\n"+"\n".join(
            f"  {i['severity']}: {i['code']}: {i['message']} "
            f"{i.get('mesh', i.get('joint', i.get('material', '')))} {i.get('frame_name', i.get('frame', ''))}".rstrip()
            for i in report["issues"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)
    return report


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2)+"\n")
