# SPDX-License-Identifier: GPL-2.0-or-later
import argparse
import json
from pathlib import Path
import sys

from . import demo
from .format import load
from .quality import inspect, save_json


def main(argv=None):
    parser = argparse.ArgumentParser(prog="iqmharness", description="Inspect skeletal IQM assets for QSS-M")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("demo", help="Export and validate a two-pose flag with a generated skin")
    p.add_argument("--output", type=Path, help="Keep the example in a new game directory")
    p = commands.add_parser("check", help="Validate structure, skinning, bounds and textures")
    p.add_argument("model", type=Path)
    p.add_argument("--asset-root", type=Path, help="Game root containing the textures")
    p.add_argument("--contract", type=Path, help="JSON with expected frames, skins, dimensions and budgets")
    p.add_argument("--json", type=Path, help="Write the full report")
    p.add_argument("--strict", action="store_true", help="Fail on warnings too")
    p.add_argument("--poses", type=int, default=24, help="Poses to skin and check, spread over the library")
    p.add_argument("--all-poses", action="store_true", help="Skin and check every pose")
    p = commands.add_parser("info", help="Print the skeleton, meshes and poses")
    p.add_argument("model", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            demo.run(args.output)
            return 0
        if args.command == "info":
            model = load(args.model)
            print(f"{args.model.name}: {model.bytes} bytes, {len(model.joints)} joints, {len(model.frames)} poses")
            for mesh in model.meshes:
                print(f"  mesh {mesh.name}: {len(mesh.positions)} vertices, {len(mesh.triangles)} triangles, "
                      f"skins {', '.join(mesh.skins)}")
            for joint in model.joints:
                print(f"  joint {joint.name} < {model.joints[joint.parent].name if joint.parent >= 0 else '-'}")
            return 0
        contract = json.loads(args.contract.read_text()) if args.contract else None
        report = inspect(args.model, args.asset_root, contract, None if args.all_poses else args.poses)
        if args.json:
            save_json(args.json, report)
        passed = report["passed"] and not (args.strict and report["issues"])
        print(f"{'PASS' if passed else 'FAIL'} {args.model}: {report['joints']} joints, {report['frames']} poses "
              f"({report['poses_checked']} checked), {report['triangles']} triangles, {report['bytes']} bytes")
        for i in report["issues"]:
            where = " ".join(str(v) for v in (i.get("mesh", i.get("joint", i.get("material", ""))),
                                              i.get("frame_name", i.get("frame", ""))) if v != "")
            print(f"  {i['severity']}: {i['code']}: {i['message']}" + (f" [{where}]" if where else ""))
        return 0 if passed else 1
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"iqmharness: {error}", file=sys.stderr)
        return 1
