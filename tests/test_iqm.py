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
from iqmharness.materials import read_rgba, write_tga
from iqmharness.math3 import (IDENTITY, REST, apply, concat, dot, invert, quaternion, rotation, rotation_angle,
                              slerp, sub, swing_twist)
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

    def test_one_decal_per_frame_shares_a_model(self):
        marks, mesh = 4, Mesh("marks", ["progs/marks"])
        for i in range(marks):
            first = len(mesh.positions)
            mesh.positions += [(-2-i, 2, 0), (2+i, 2, 0), (2+i, -2, 0), (-2-i, -2, 0)]
            mesh.normals += [(0, 0, 1)]*4
            mesh.uv += [(i/marks, 0), ((i+1)/marks, 0), ((i+1)/marks, 1), (i/marks, 1)]
            mesh.weights += [{i: 1}]*4
            mesh.triangles += [(first, first+1, first+2), (first, first+2, first+3)]
        frames = [Frame(f"mark{i}", [(*REST, 1 if i == j else .001) for j in range(marks)]) for i in range(marks)]
        model = loads(encode(add_cull_bounds(Model([Joint(f"mark{i}") for i in range(marks)], [mesh], frames))))
        self.assertEqual({i["code"] for i in check(model, poses=None)["issues"]}, {"texture.unchecked"})
        for shown in range(marks):
            points = deform(model.meshes[0], matrices(model, shown))[0]
            for i in range(marks):
                width = points[4*i+1][0]-points[4*i][0]
                self.assertAlmostEqual(width, 4+2*i if i == shown else 0, delta=.02)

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

    def test_folded_diagnostics_include_frame_name_and_dominant_joints(self):
        model = limb(poses=3)
        model.meshes[0].triangles = [(a, c, b) for a, b, c in model.meshes[0].triangles]
        folded = [i for i in check(model, poses=None)["issues"] if i["code"] == "geometry.folded"]
        self.assertTrue(folded)
        self.assertEqual(folded[0]["frame_name"], "bend000")
        self.assertTrue(set(folded[0]["joints"]) & {"upper", "lower"})

    def test_joint_limits_decompose_swing_and_twist(self):
        bend, twist = swing_twist(turn(40, 1), (0, 0, 1))
        self.assertAlmostEqual(bend, 40.0, places=4)
        self.assertAlmostEqual(twist, 0.0, places=4)
        bend, twist = swing_twist(turn(-55, 2), (0, 0, 1))
        self.assertAlmostEqual(bend, 0.0, places=4)
        self.assertAlmostEqual(twist, -55.0, places=4)
        self.assertAlmostEqual(rotation_angle(turn(72, 0)), 72.0, places=4)

        model = add_cull_bounds(limb(poses=5, bend=90, helper=True))
        # Passes under a 95 deg bend limit, fails under a 45 deg limit.
        ok = check(model, contract=dict(joint_limits={"lower": dict(max_bend=95, max_twist=15)}), poses=None)
        self.assertNotIn("skeleton.bend", {i["code"] for i in ok["issues"]})
        bad = check(model, contract=dict(joint_limits={"lower": dict(max_bend=45, max_twist=15)}), poses=None)
        bends = [i for i in bad["issues"] if i["code"] == "skeleton.bend"]
        self.assertTrue(bends)
        self.assertEqual(bends[0]["joint"], "lower")
        self.assertGreater(bends[-1]["degrees"], 85)

        # Twist violation about the bone axis (Z).
        twisted = limb(poses=2, bend=0, helper=True)
        r = turn(80, 2)
        twisted.frames[1].pose[1] = concat((r, (0, 0, 0)), twisted.joints[1].bind)
        twisted.frames[1].pose[2] = concat(halfway(REST, (r, (0, 0, 0)), (0, 0, 10)), twisted.joints[2].bind)
        rep = check(add_cull_bounds(twisted),
                    contract=dict(joint_limits={"lower": dict(max_bend=20, max_twist=45)}), poses=None)
        self.assertIn("skeleton.twist", {i["code"] for i in rep["issues"]})
        self.assertNotIn("skeleton.bend", {i["code"] for i in rep["issues"]})

    def test_weight_jump_catches_unblended_seam(self):
        smooth = add_cull_bounds(limb(poses=2, bend=0, helper=True))
        self.assertNotIn("skin.jump", {i["code"] for i in check(smooth, contract=dict(max_weight_jump=1.2))["issues"]})
        # Force an abrupt 1.0 -> 0.0 seam across one ring.
        hard = limb(poses=2, bend=0)
        for idx, p in enumerate(hard.meshes[0].positions):
            hard.meshes[0].weights[idx] = {0: 1.0} if p[2] < 10 else {1: 1.0}
        issues = [i for i in check(add_cull_bounds(hard), contract=dict(max_weight_jump=1.2))["issues"]
                  if i["code"] == "skin.jump"]
        self.assertEqual(len(issues), 1)
        self.assertAlmostEqual(issues[0]["max_jump"], 2.0, places=2)

    def test_layer_penetration_detects_inner_poking_through_outer(self):
        def tube_mesh(name, radius, bulge=0.0):
            m = Mesh(name, ["progs/limb"])
            sides, rings = 12, 11
            for ring in range(rings):
                z = ring*2.0
                r = radius + (bulge if 3 <= ring <= 7 else 0.0)
                for side in range(sides):
                    a = math.tau*side/sides
                    m.positions.append((r*math.cos(a), r*math.sin(a), z))
                    m.normals.append((math.cos(a), math.sin(a), 0))
                    m.uv.append((side/sides, ring/(rings-1)))
                    m.weights.append({0: 1.0})
            for ring in range(rings-1):
                for side in range(sides):
                    a, b = ring*sides+side, ring*sides+(side+1) % sides
                    m.triangles += [(a, a+sides, b), (b, a+sides, b+sides)]
            return m
        clean = Model([Joint("root")], [tube_mesh("body", 2.0), tube_mesh("kit", 2.4)], [Frame("f0", [REST])])
        rep_ok = check(clean, contract=dict(layers=[dict(inner="body", outer="kit", margin=1.5)]), poses=None)
        self.assertNotIn("geometry.penetration", {i["code"] for i in rep_ok["issues"]})
        poked = Model([Joint("root")], [tube_mesh("body", 2.0, bulge=0.7), tube_mesh("kit", 2.4)], [Frame("f0", [REST])])
        rep_bad = check(poked, contract=dict(layers=[dict(inner="body", outer="kit", margin=1.5)]), poses=None)
        self.assertIn("geometry.penetration", {i["code"] for i in rep_bad["issues"]})

    def test_disjoint_groups_detects_hand_overlap(self):
        def quad_mesh(offset_x):
            m = Mesh("hands", ["progs/limb"])
            # Two squares in XY plane at z=0, weighted to hand.L (0) and hand.R (1).
            for j, ox in ((0, -offset_x), (1, offset_x)):
                base = len(m.positions)
                for x, y, z in ((ox-1, -1, 0), (ox+1, -1, 0), (ox+1, 1, 0), (ox-1, 1, 0)):
                    m.positions.append((x, y, z))
                    m.normals.append((0, 0, 1))
                    m.uv.append((0.5, 0.5))
                    m.weights.append({j: 1.0})
                m.triangles += [(base, base+2, base+1), (base, base+3, base+2)]
            # Tilt second quad in Z so edges pierce each other when overlapping.
            m.positions[4] = (offset_x-1, -1, -0.5)
            m.positions[5] = (offset_x+1, -1, 0.5)
            m.positions[6] = (offset_x+1, 1, 0.5)
            m.positions[7] = (offset_x-1, 1, -0.5)
            return m
        joints = [Joint("hand.L"), Joint("hand.R")]
        separated = Model(joints, [quad_mesh(2.0)], [Frame("f0", [REST, REST])])
        crossing = Model(joints, [quad_mesh(0.2)], [Frame("f0", [REST, REST])])
        contract = dict(disjoint_groups=[("hand.L", "hand.R")])
        self.assertNotIn("geometry.overlap", {i["code"] for i in check(separated, contract=contract)["issues"]})
        self.assertIn("geometry.overlap", {i["code"] for i in check(crossing, contract=contract)["issues"]})

    def test_motion_jump_and_loop_seam_checks(self):
        smooth = add_cull_bounds(limb(poses=8, bend=70, helper=True))
        # Make it a smooth loop: 0 -> 35 -> 0.
        for i in range(8):
            angle = 35.0*math.sin(math.tau*i/8)
            r = turn(angle)
            pivot = (0, 0, 10)
            lower = (r, sub(pivot, apply((r, (0, 0, 0)), pivot)))
            smooth.frames[i].pose[:3] = [REST, concat(lower, smooth.joints[1].bind),
                                         concat(halfway(REST, lower, pivot), smooth.joints[2].bind)]
        clips = [dict(name="wave", start=0, count=8, loop=True, max_step_deg=35)]
        self.assertEqual([i for i in check(smooth, contract=dict(clips=clips), poses=1)["issues"]
                          if i["code"].startswith("motion.")], [])
        # Break the loop end so last -> first jumps sharply.
        broken = add_cull_bounds(limb(poses=8, bend=90, helper=True))
        codes = {i["code"] for i in check(broken, contract=dict(clips=clips), poses=1)["issues"]}
        self.assertIn("motion.loop", codes)
        # Single-frame spike exceeds max_step_deg.
        clips_tight = [dict(name="wave", start=0, count=8, loop=False, max_step_deg=5)]
        codes_jump = {i["code"] for i in check(broken, contract=dict(clips=clips_tight), poses=1)["issues"]}
        self.assertIn("motion.jump", codes_jump)

    def test_texture_headroom_gutter_and_png_decoding(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Overbright texture (> 225 luma) triggers texture.headroom.
            write_tga(root/"progs/limb.tga", 8, 8, bytes((250, 250, 250, 255))*64)
            write_tga(root/"progs/limb_away.tga", 8, 8, bytes((150, 150, 150, 255))*64)
            w, h, rgba = read_rgba(root/"progs/limb.tga")
            self.assertEqual((w, h, rgba[:4]), (8, 8, b"\xfa\xfa\xfa\xff"))
            model = add_cull_bounds(limb(poses=2, bend=0, helper=True))
            rep = check(model, root, contract=dict(max_p95_luma=225), poses=1)
            headroom = [i for i in rep["issues"] if i["code"] == "texture.headroom"]
            self.assertEqual([i["material"] for i in headroom], ["progs/limb"])
            # Sharp black/white split inside texture triggers texture.gutter.
            split = bytearray()
            for y in range(16):
                for x in range(16):
                    c = 220 if (x+y) % 2 == 0 else 20
                    split += bytes((c, c, c, 255))
            write_tga(root/"progs/limb.tga", 16, 16, bytes(split))
            write_tga(root/"progs/limb_away.tga", 16, 16, bytes((150, 150, 150, 255))*256)
            rep_g = check(model, root, contract=dict(uv_gutter=dict(radius=1, max_diff=60, max_bleed=0.05)), poses=1)
            gutter = [i for i in rep_g["issues"] if i["code"] == "texture.gutter"]
            self.assertEqual([i["material"] for i in gutter], ["progs/limb"])

    def test_size_checks_measure_the_chosen_pose_and_not_just_the_bind_mesh(self):
        # A 20-unit tube bent 90 degrees in its last pose, like an athlete who never stands upright.
        model = loads(encode(add_cull_bounds(limb(poses=5, bend=90))))
        rule = dict(name="height", axis=[0, 0, 2])
        report = check(model, contract=dict(dimensions=[4, 4, 20], size_checks=[
            dict(rule, frame="bind", min=19.9, max=20.1), dict(rule, frame="bend004", min=19.9, max=20.1),
            dict(rule, frame=4, max=15, meshes=["lim*"])]), poses=1)
        issue, = [i for i in report["issues"] if i["code"].startswith("scale")]
        self.assertEqual((issue["code"], issue["frame_name"]), ("scale.pose", "bend004"))
        self.assertLess(issue["value"], 15)
        self.assertEqual([s["frame_name"] for s in report["sizes"]], ["bind", "bend004", "bend004"])
        for change in (dict(frame=5), dict(frame="missing"), dict(axis=[0, 0, 0]), dict(max=1), dict(min=float("nan")),
                       dict(meshes=["other"])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check(model, contract=dict(size_checks=[{**rule, "frame": "bind", "min": 19, **change}]))

    def test_channel_headroom_catches_saturated_colour_that_luma_misses(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_tga(root/"progs/limb.tga", 8, 8, bytes((214, 23, 47, 255))*64)
            write_tga(root/"progs/limb_away.tga", 8, 8, bytes((152, 14, 32, 255))*64)
            model = add_cull_bounds(limb(poses=2, bend=0, helper=True))
            found = lambda **contract: [(i["code"], i["material"]) for i in
                                        check(model, root, contract=contract, poses=1)["issues"]]
            self.assertEqual(found(max_p95_luma=170), [])
            self.assertEqual(found(max_p95_channel=170), [("texture.channel_headroom", "progs/limb")])

    def test_readable_uv_rejects_mirrored_lettering(self):
        # Clockwise seen from +X, where +Y is on the viewer's right.
        corners = [(0, -1, 1), (0, 1, 1), (0, 1, -1), (0, -1, -1)]
        def sign(us):
            uv = [(us[0], 0), (us[1], 0), (us[1], .5), (us[0], .5)]
            mesh = Mesh("sign", ["progs/sign"], corners, [(1, 0, 0)]*4, uv, [{0: 1}]*4, [(0, 1, 2), (0, 2, 3)])
            return Model([Joint("root")], [mesh], [Frame("rest", [REST])])
        codes = lambda model, box: {i["code"] for i in check(model, contract=dict(readable_uv=[box]))["issues"]}
        self.assertNotIn("geometry.folded", codes(sign((0, .5)), [0, 0, .5, .5]))
        self.assertNotIn("texture.mirrored", codes(sign((0, .5)), [0, 0, .5, .5]))
        self.assertIn("texture.mirrored", codes(sign((.5, 0)), [0, 0, .5, .5]))
        self.assertIn("texture.readable", codes(sign((0, .5)), [.6, .6, 1, 1]))


if __name__ == "__main__":
    unittest.main()
