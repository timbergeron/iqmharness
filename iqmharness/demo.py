# SPDX-License-Identifier: GPL-2.0-or-later
"""A complete first export with a locally generated skin and two poses."""
from pathlib import Path
from tempfile import TemporaryDirectory

from .format import Frame, Joint, Mesh, Model
from .materials import write_tga
from .math3 import IDENTITY, REST
from .quality import export
from .skin import add_cull_bounds


def flag():
    # The left edge stays pinned. Only the right edge rises in the second pose.
    mesh = Mesh("flag", ["progs/flag"],
                positions=[(0, 0, 0), (0, 0, 8), (12, 0, 8), (12, 0, 0)],
                normals=[(0, -1, 0)]*4,
                uv=[(0, 1), (0, 0), (1, 0), (1, 1)],
                weights=[{0: 1}, {0: 1}, {1: 1}, {1: 1}],
                triangles=[(0, 1, 2), (0, 2, 3)])
    joints = [Joint("pole"), Joint("edge", 0)]
    frames = [Frame("flat", [REST, REST]), Frame("raised", [REST, (IDENTITY, (0, 0, 3))])]
    return add_cull_bounds(Model(joints, [mesh], frames))


def generate(root):
    blue, gold = bytes((38, 92, 162, 255)), bytes((230, 176, 52, 255))
    write_tga(root/"progs/flag.tga", 8, 8, blue*32 + gold*32)
    return export(flag(), root/"progs/flag.iqm", asset_root=root, poses=None, strict=True)


def run(output=None):
    if output is None:
        with TemporaryDirectory(prefix="iqmharness-") as temp:
            report = generate(Path(temp))
    else:
        try:
            output.mkdir(parents=True)
        except FileExistsError:
            raise ValueError(f"{output} already exists. Choose a new directory for --output.") from None
        report = generate(output)
    print(f"PASS flag.iqm: {report['poses_checked']} poses checked, {len(report['textures'])} texture checked")
    if output is None:
        print("To keep the example, run python3 -m iqmharness demo --output build/first-game")
    else:
        print(f"Model: {output/'progs/flag.iqm'}\nSkin:  {output/'progs/flag.tga'}")
