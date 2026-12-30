# iqmharness

Write and check skeletal **IQM** models for the QSS-M Quake engine. Pure
Python 3.10+, no dependencies. It is the skeletal companion to
[`md3harness`](https://github.com/timbergeron/md3harness), which covers sampled
vertex animation.

A skeletal model stores its mesh once and animates joints. The
[beach volleyball athlete](https://github.com/timbergeron/quake-beach-volleyball/blob/56d727dcaefbf232fdb886f6efa8a50bd82a318b/docs/model-detail.md)
fits 992 poses and four kit choices in a 2.5 MB IQM per handedness. The earlier
389-pose MD3 used 66 MB per kit. Both figures exclude textures.

## What it does

- **Exports deterministically.** The same model always gives the same bytes.
- **Keeps frame numbers.** Every pose becomes its own one-frame animation, so
  `self.frame = 120` in QuakeC selects pose 120, as it does for MDL and MD3.
- **Supports several skins per model** through `FTE_SKINS`, selected by
  `self.skin`. Team kits can share one mesh.
- **Fixes culling.** QSS-M culls with bind-pose bounds; `add_cull_bounds` makes
  them enclose the whole animation library.
- **Keeps joints round.** `halfway` and `route_weights` add helper joints that
  hide the volume loss of linear skinning.
- **Checks the exported bytes.** It re-reads the file, skins it the way the
  shader does and looks for inverted faces, escaped bounds, missing textures
  and skeletons too large for the GPU path. A rejected export never replaces a
  good file.

## Try your first export

From the checkout root, run this with Python 3.10 or newer. You can skip
installation and use the generated example without game files.

```sh
python3 -m iqmharness demo
```

The [example](iqmharness/demo.py) writes a two-color skin and an IQM flag
in a temporary directory. It reads back the encoded model and checks both
poses and the texture. Expect `PASS flag.iqm` on success.

To inspect the files yourself, choose a new directory. The demo refuses
to overwrite an existing one. The asset root is the directory containing
`progs/`.

```sh
python3 -m iqmharness demo --output build/first-game
python3 -m iqmharness info build/first-game/progs/flag.iqm
python3 -m iqmharness check build/first-game/progs/flag.iqm --asset-root build/first-game --strict --all-poses
```

## Install

```sh
python3 -m pip install -e .
```

A project may also keep this checkout beside its own and add it to `sys.path`.
A Git worktree of that project usually sits elsewhere, so the relative lookup
fails there. Set `PYTHONPATH` to this checkout or use the install above.

## Use

```python
from iqmharness.format import Frame, Joint, Mesh, Model
from iqmharness.math3 import REST
from iqmharness.quality import export
from iqmharness.skin import add_cull_bounds

joints = [Joint("root"), Joint("arm", 0, bind_transform)]
mesh = Mesh("body", ["progs/player", "progs/player_away"],
            positions, normals, uv, weights, triangles)   # weights: {joint: w}
frames = [Frame("idle000", [REST, arm_transform])]        # absolute transforms
model = add_cull_bounds(Model(joints, [mesh], frames))
export(model, "game/progs/player.iqm", asset_root="game")
```

A transform is `(rotation, translation)`, where the rotation is three **rows**.
Faces wind clockwise seen from outside. Material paths omit the extension.

```sh
python3 -m iqmharness check game/progs/player.iqm --asset-root game --strict --all-poses
python3 -m iqmharness info game/progs/player.iqm
```

`check` also accepts `--contract FILE`, a JSON object with any of:

- `frames`, `skins`, `dimensions`, `dimension_tolerance`, `triangle_budget`, `max_folded`
- [`size_checks`](docs/dimensions.md): the drawn size of a chosen pose. `dimensions` covers only the bind mesh
- `joint_limits`: `{glob: {max_angle, max_bend, max_twist, axis}}` for parent–child swing/twist limits
- `max_weight_jump` (and `weight_jump_ratio`): catches abrupt single-edge skinning discontinuities
- `layers`: `[{inner, outer, margin, max_depth, max_penetrating}]` to catch cloth/skin poke-through
- `disjoint_groups`: `[(glob_a, glob_b)]` to detect self-intersection between limb or hand subtrees
- [`pose_checks`, `plant_checks` and `transitions`](docs/motion.md) for landmark measurements, foot drift and clip joins at any sample
- [`blend_checks`](docs/motion.md#limbs-that-shrink-between-poses): how much a limb shortens while the engine blends between two poses
- `clips` / `max_step_deg` / `max_step_dist`: checks frame-to-frame continuity and looping wrap seams
- `max_p95_luma`, `max_p95_channel`, `uv_gutter`: checks diffuse albedo headroom and UV-island edge bleed in TGA/PNG skins
- `readable_uv`: `[[u0, v0, u1, v1]]` boxes holding lettering, which no face may show mirrored

[Skins and lettering](docs/skins.md) explains how to choose these values.

Read [the QSS-M limits](docs/qssm-limits.md) before planning a skeleton.

## Test

```sh
python3 -m unittest discover -s tests
```

## Scope

The reader accepts files laid out as this tool writes them: skinned, with one
animation per pose. It is not a general IQM importer.

GPL-2.0-or-later. See [LICENSE](LICENSE).
