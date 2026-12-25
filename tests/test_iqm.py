# SPDX-License-Identifier: GPL-2.0-or-later
import contextlib
import io
import math
from pathlib import Path
import struct
import tempfile
import unittest

from iqmharness.cli import main
from iqmharness.format import FIELDS, HEADER, FormatError, Frame, Joint, Mesh, Model, encode, loads, quantize_weights
from iqmharness.materials import write_tga
from iqmharness.math3 import IDENTITY, REST, apply, concat, dot, invert, quaternion, rotation, slerp, sub
from iqmharness.quality import check, export
from iqmharness.skin import CULL_JOINT, add_cull_bounds, deform, halfway, matrices, reduce_weights, route_weights


def turn(degrees, axis=1):
    half = math.radians(degrees)/2
    q = [0, 0, 0, math.cos(half)]
    q[axis] = math.sin(half)
    return rotation(q)


def limb(poses=5, bend=90, skins=("progs/limb", "progs/limb_away"), helper=False):
    """A bending tube: two joints, optionally with a halfway helper."""
    pivot, sides, rings = (0, 0, 10), 12, 21
    joints = [Joint("upper"), Joint("lower", 0, (IDENTITY, pivot))]+([Joint("elbow", 0, (IDENTITY, pivot))] if helper else [])
    mesh = Mesh("limb", list(skins))
    for ring in range(rings):
        z = ring*20/(rings-1)
        t = min(1, max(0, (z-7)/6))
        weights = {j: w for j, w in ((0, 1-t), (1, t)) if w}
        if helper:
            weights = route_weights(weights, 0, 1, 2)
        for side in range(sides):
            a = math.tau*side/sides
            mesh.positions.append((2*math.cos(a), 2*math.sin(a), z))
            mesh.normals.append((math.cos(a), math.sin(a), 0))
            mesh.uv.append((side/sides, ring/(rings-1)))
            mesh.weights.append(weights)
    for ring in range(rings-1):
        for side in range(sides):
            a, b = ring*sides+side, ring*sides+(side+1) % sides
            mesh.triangles += [(a, a+sides, b), (b, a+sides, b+sides)]
    frames = []
    for i in range(poses):
        r = turn(bend*i/max(1, poses-1))
        lower = (r, sub(pivot, apply((r, (0, 0, 0)), pivot)))
        pose = [REST, concat(lower, joints[1].bind)]
        if helper:
            pose.append(concat(halfway(REST, lower, pivot), joints[2].bind))
        frames.append(Frame(f"bend{i:03d}", pose))
    return Model(joints, [mesh], frames)


def header(data):
    return dict(zip(FIELDS, HEADER.unpack_from(data)[1:]))


def patched(data, name, value):
    result = bytearray(data)
    struct.pack_into("<I", result, 16+4*FIELDS.index(name), value)
    return bytes(result)


class Rotations(unittest.TestCase):
    def test_quaternions_round_trip_every_branch(self):
        for axis in range(3):
            for degrees in (-179, -90, 0, 30, 120, 180):
                m = turn(degrees, axis)
                for a, b in zip(m, rotation(quaternion(m))):
                    for x, y in zip(a, b):
                        self.assertAlmostEqual(x, y, places=9)

    def test_slerp_takes_the_short_way(self):
        middle = slerp(turn(170, 2), turn(-170, 2), .5)
        self.assertAlmostEqual(middle[0][0], -1, places=6)


class Format(unittest.TestCase):
    def test_round_trip_is_deterministic_and_accurate(self):
        source = add_cull_bounds(limb())
        data = encode(source)
        self.assertEqual(data, encode(add_cull_bounds(limb())))
        model = loads(data)
        self.assertEqual([j.name for j in model.joints], ["upper", "lower", CULL_JOINT])
        self.assertEqual([f.name for f in model.frames], [f"bend{i:03d}" for i in range(5)])
        self.assertEqual(model.meshes[0].skins, ["progs/limb", "progs/limb_away"])
        self.assertEqual(model.meshes[0].triangles, source.meshes[0].triangles)
        for frame in range(5):
            a, b = (deform(m.meshes[0], matrices(m, frame))[0] for m in (source, model))
            self.assertLess(max(math.dist(p, q) for p, q in zip(a, b)), .02)

    def test_one_animation_per_pose_keeps_entity_frame_numbers(self):
        data = encode(limb(7))
        head = header(data)
        self.assertEqual((head["num_anims"], head["num_frames"]), (7, 7))
        for i in range(7):
            _, first, count, _, _ = struct.unpack_from("<3IfI", data, head["ofs_anims"]+20*i)
            self.assertEqual((first, count), (i, 1))

    def test_vertex_colors_are_optional_and_preserved(self):
        self.assertEqual(loads(encode(limb())).meshes[0].colors, [])
        model = limb()
        model.meshes[0].colors = [(.5, .5, .5, 1)]*len(model.meshes[0].positions)
        self.assertAlmostEqual(loads(encode(model)).meshes[0].colors[3][0], .5, delta=1/255)
        model.meshes[0].colors.pop()
        with self.assertRaises(FormatError):
            encode(model)

    def test_weights_sum_exactly(self):
        for weights in ({0: 1}, {0: 1, 1: 1, 2: 1}, {0: .7, 5: .1, 6: .1, 9: .1}, {3: .001, 4: .999}):
            _, values = quantize_weights(weights)
            self.assertEqual(sum(values), 255)
        for bad in ({}, {0: -1}, {0: 0}, {i: .2 for i in range(5)}, {0: math.nan}):
            with self.assertRaises(FormatError):
                quantize_weights(bad)

    def test_rejects_models_the_engine_would_refuse_or_misread(self):
        def broken(change):
            model = limb()
            change(model)
            with self.assertRaises(FormatError):
                encode(model)
        broken(lambda m: m.meshes.clear())
        broken(lambda m: m.frames.clear())
        broken(lambda m: setattr(m.joints[0], "parent", 1))
        broken(lambda m: setattr(m.joints[1], "name", "upper"))
        broken(lambda m: m.meshes[0].uv.pop())
        broken(lambda m: m.meshes[0].triangles.append((0, 1, 99999)))
        broken(lambda m: m.meshes[0].positions.__setitem__(0, (math.nan, 0, 0)))
        broken(lambda m: m.meshes[0].skins.__setitem__(0, "progs/limb.tga"))
        broken(lambda m: m.meshes[0].skins.__setitem__(0, "../limb"))
        broken(lambda m: m.frames[0].pose.pop())
        broken(lambda m: setattr(m, "frames", m.frames*300))
        broken(lambda m: setattr(m.joints[1], "bind", (((-1, 0, 0), (0, 1, 0), (0, 0, 1)), (0, 0, 0))))

    def test_reader_rejects_corrupt_files(self):
        data = encode(limb())
        for bad in (b"", data[:60], data[:-1], b"X"+data[1:], patched(data, "version", 1),
                    patched(data, "num_poses", 1), patched(data, "num_triangles", 1 << 30),
                    patched(data, "ofs_text", len(data)), patched(data, "num_framechannels", 1)):
            with self.assertRaises(FormatError):
                loads(bad)
        triangles = bytearray(data)
        struct.pack_into("<I", triangles, header(data)["ofs_triangles"], 60000)
        with self.assertRaises(FormatError):
            loads(bytes(triangles))


class Skinning(unittest.TestCase):
    def test_reduction_keeps_the_strongest(self):
        result = reduce_weights({0: .4, 1: .3, 2: .15, 3: .1, 4: .05})
        self.assertEqual(sorted(result), [0, 1, 2, 3])
        self.assertAlmostEqual(sum(result.values()), 1)

    def test_routing_preserves_the_total_and_other_joints(self):
        for t in (.1, .5, .9):
            result = route_weights({0: .8*(1-t), 1: .8*t, 7: .2}, 0, 1, 2)
            self.assertAlmostEqual(sum(result.values()), 1)
            self.assertEqual(result[7], .2)
        self.assertEqual(route_weights({0: 1}, 0, 1, 2), {0: 1})

    def test_helper_joint_keeps_a_twisted_limb_round(self):
        def waist(helper):
            model = limb(2, 0, helper=helper)
            r = turn(150, 2)
            pose = [REST, concat((r, (0, 0, 0)), model.joints[1].bind)]
            if helper:
                pose.append(concat(halfway(REST, (r, (0, 0, 0)), (0, 0, 10)), model.joints[2].bind))
            model.frames[1].pose = pose
            return min(math.hypot(p[0], p[1]) for p in deform(model.meshes[0], matrices(model, 1))[0])
        self.assertLess(waist(False), .7)
        self.assertGreater(waist(True), 1.5)

    def test_cull_bounds_cover_every_pose_but_draw_nothing(self):
        model = loads(encode(add_cull_bounds(limb())))
        mesh, joint = model.meshes[0], len(model.joints)-1
        low, high = ([f(p[a] for p in mesh.positions) for a in range(3)] for f in (min, max))
        for frame in range(len(model.frames)):
            positions, _ = deform(mesh, matrices(model, frame))
            for p, w in zip(positions, mesh.weights):
                if joint in w:
                    self.assertLess(math.dist(p, (0, 0, 0)), 1e-6)
                self.assertTrue(all(low[a] <= p[a] <= high[a] for a in range(3)))


class Quality(unittest.TestCase):
    def root(self, directory):
        for name in ("limb", "limb_away"):
            write_tga(Path(directory)/f"progs/{name}.tga", 4, 4, b"\x80"*64)
        return Path(directory)

    def test_clean_model_exports_and_passes_the_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.root(directory)
            path = root/"progs/limb.iqm"
            report = export(add_cull_bounds(limb(helper=True)), path, root, dict(frames=5, skins=2))
            self.assertEqual((report["issues"], report["poses_checked"]), ([], 5))
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(["check", str(path), "--asset-root", str(root), "--strict", "--all-poses"]), 0)
                self.assertEqual(main(["info", str(path)]), 0)
            self.assertIn("PASS", output.getvalue())

    def test_rejected_export_leaves_the_previous_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"progs/limb.iqm"
            path.parent.mkdir()
            path.write_bytes(b"previous")
            with self.assertRaises(ValueError):
                export(add_cull_bounds(limb()), path, directory)
            self.assertEqual(path.read_bytes(), b"previous")

    def test_bounds_ignore_the_collapsed_cull_vertices(self):
        # A view model far from its origin must not look out of bounds.
        model = limb()
        for frame in model.frames:
            frame.pose = [concat((IDENTITY, (40, 0, 0)), pose) for pose in frame.pose]
        report = check(loads(encode(add_cull_bounds(model))), poses=None)
        self.assertNotIn("bounds.pose", {i["code"] for i in report["issues"]})

    def test_reports_inside_out_faces_joint_budget_and_missing_bounds(self):
        model = limb()
        model.meshes[0].triangles = [(a, c, b) for a, b, c in model.meshes[0].triangles]
        codes = {i["code"] for i in check(model)["issues"]}
        self.assertIn("geometry.folded", codes)
        self.assertIn("bounds.bind", codes)
        model = limb()
        for i in range(70):
            model.joints.append(Joint(f"extra{i}", 0))
            for frame in model.frames:
                frame.pose.append(REST)
        self.assertIn("skeleton.gpu", {i["code"] for i in check(model)["issues"]})

    def test_clockwise_faces_point_out(self):
        mesh = limb().meshes[0]
        a, b, c = (mesh.positions[i] for i in mesh.triangles[0])
        from iqmharness.math3 import cross
        self.assertLess(dot(cross(sub(b, a), sub(c, a)), mesh.normals[mesh.triangles[0][0]]), 0)


if __name__ == "__main__":
    unittest.main()
