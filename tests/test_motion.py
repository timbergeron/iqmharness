# SPDX-License-Identifier: GPL-2.0-or-later
"""Contact landmarks must survive interpolation, encoding and clip changes."""
import math
from pathlib import Path
import tempfile
import unittest

from iqmharness.format import encode, loads
from iqmharness.math3 import IDENTITY, apply, concat, invert
from iqmharness.motion import _halfway
from iqmharness.quality import check, export
from iqmharness.skin import add_cull_bounds
from test_iqm import limb, turn


class Motion(unittest.TestCase):
    def setUp(self):
        self.model = add_cull_bounds(limb(5, bend=0))
        self.clips = [dict(name="reach", start=0, count=3), dict(name="hold", start=4, count=1)]
        self.join = {"from": "reach", "to": "hold", "max_deg": .1, "max_dist": .02}
        self.tip = dict(joint="lower", offset=[0, 0, 10])

    def test_mid_swing_buckle_with_matching_endpoints_and_sparse_skin_checks(self):
        self.model.frames[1].pose[1] = (turn(90), (0, 0, 10))
        contract = dict(clips=self.clips, pose_checks=[
            dict(name="extension", clip="reach", points=["upper", "lower", self.tip], min=145),
            dict(name="reach", clip="reach", points=["upper", self.tip], min=18),
            dict(name="facing", clip="reach", points=["lower", self.tip], axis=[0, 0, 2], min=9),
            dict(name="height", clip="reach", first=1, last=1, points=["lower"], axis=[0, 0, 1], max=11)])
        report = check(loads(encode(self.model)), contract=contract, poses=1)
        self.assertEqual(report["motion_checks"]["measurements"], 10)
        issues = [i for i in report["issues"] if i["code"] == "motion.pose"]
        self.assertEqual([i["rule"] for i in issues], ["extension", "reach", "facing"])
        self.assertTrue(all(i["frame_name"] == "bend001" for i in issues))
        self.assertAlmostEqual(issues[0]["value"], 90, delta=.01)

    def test_nonadjacent_join_rejects_twist_even_if_joint_positions_match(self):
        contract = dict(clips=self.clips, transitions=[self.join])
        self.model.frames[3].pose[1] = (turn(60), (5, 0, 10))
        self.assertTrue(check(self.model, contract=contract, poses=0)["passed"])
        self.model.frames[4].pose[1] = (turn(15, 2), (0, 0, 10))
        report = check(loads(encode(self.model)), contract=contract, poses=0)
        seam, = [i for i in report["issues"] if i["code"] == "motion.transition"]
        self.assertEqual((seam["previous_frame"], seam["frame"], seam["landmark"]), (2, 4, "lower"))
        self.assertAlmostEqual(seam["degrees"], 15, delta=.01)
        self.model.frames[4].pose[1] = (IDENTITY, (0, 0, 11))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"limb.iqm"
            path.write_bytes(b"previous")
            with self.assertRaisesRegex(ValueError, "motion.transition.*distance"):
                export(self.model, path, contract=contract, poses=0, strict=False)
            self.assertEqual(path.read_bytes(), b"previous")

    def test_invalid_rules_do_not_silently_pass(self):
        rule = dict(name="gap", clip="reach", points=["upper", "lower"], min=2)
        for change in (dict(first=-1), dict(last=3), dict(axis=[0, 0, 0]),
                       dict(points=["upper", "missing"]), dict(max=1), dict(min=float("nan"))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check(self.model, contract=dict(clips=self.clips, pose_checks=[dict(rule, **change)]))
        with self.assertRaises(ValueError):
            check(self.model, contract=dict(clips=self.clips*2, transitions=[self.join]))

    def test_plant_tracks_travel_across_wrap_and_catches_interior_slip(self):
        clip = dict(name="shuffle", start=1, count=4, loop=True)
        plant = dict(name="push", clip="shuffle", point=self.tip,
                     first=2, last=1, step=[0, 1, 0], max_drift=.02)
        contract = dict(clips=[clip], plant_checks=[plant])
        for i, f in enumerate((3, 4, 1, 2)):
            self.model.frames[f].pose[1] = (IDENTITY, (0, -i, 10))
        report = check(loads(encode(self.model)), contract=contract, poses=0)
        self.assertTrue(report["passed"], report["issues"])
        self.assertEqual(report["motion_checks"]["plant_samples"], 4)
        self.model.frames[1].pose[1] = (turn(90), (0, -2, 10))
        report = check(loads(encode(self.model)), contract=contract, poses=0)
        slip, = [i for i in report["issues"] if i["code"] == "motion.plant"]
        self.assertEqual((slip["rule"], slip["anchor_frame"], slip["frame"]), ("push", 3, 1))
        self.assertGreater(slip["drift"], .9)

    def test_interior_transition_uses_clip_relative_indices(self):
        self.model.frames[1].pose[1] = (IDENTITY, (1, 0, 10))
        self.model.frames[4].pose[1] = self.model.frames[1].pose[1]
        join = dict(self.join, from_frame=1, to_frame=1)
        contract = dict(clips=[self.clips[0], dict(name="hold", start=3, count=2)], transitions=[join])
        self.assertTrue(check(loads(encode(self.model)), contract=contract, poses=0)["passed"])
        join["to_frame"] = 0
        report = check(loads(encode(self.model)), contract=contract, poses=0)
        seam, = [i for i in report["issues"] if i["code"] == "motion.transition"]
        self.assertEqual((seam["previous_frame"], seam["frame"]), (1, 3))
        for change in (dict(from_frame=-1), dict(to_frame=2), dict(from_frame=.5)):
            contract["transitions"] = [dict(join, **change)]
            with self.subTest(change=change), self.assertRaises(ValueError):
                check(loads(encode(self.model)), contract=contract, poses=0)

    def test_invalid_plants(self):
        plant = dict(name="support", clip="reach", point=self.tip, step=[1, 0, 0], max_drift=.05)
        for change in (dict(first=2, last=0), dict(first=1, last=1), dict(first=-1), dict(last=3),
                       dict(step=[0, 1]), dict(step=[0, 0, float("nan")]), dict(max_drift=-1)):
            contract = dict(clips=self.clips, plant_checks=[dict(plant, **change)])
            with self.subTest(change=change), self.assertRaises(ValueError):
                check(loads(encode(self.model)), contract=contract, poses=0)

    def test_blend_shrinks_a_limb_turned_too_far_in_one_update(self):
        # Averaging two matrices 90 degrees apart leaves cos(45) of the length.
        swing = dict(name="swing", start=0, count=5)
        rule = dict(name="forearm", clip="swing", points=["lower", self.tip], max_shrink=.02)
        model = loads(encode(add_cull_bounds(limb(5, bend=90))))
        report = check(model, contract=dict(clips=[swing], blend_checks=[rule]), poses=0)
        self.assertTrue(report["passed"], report["issues"])
        self.assertEqual(report["motion_checks"]["blend_samples"], 4)
        report = check(model, contract=dict(clips=[swing], blend_checks=[dict(rule, advance=4)]), poses=0)
        found, = [i for i in report["issues"] if i["code"] == "motion.blend"]
        self.assertAlmostEqual(found["shrink"], 1-math.cos(math.radians(45)), delta=.001)
        self.assertEqual((found["previous_frame"], found["frame"]), (0, 4))
        # The loop also returns from its last pose to its first.
        looped = dict(clips=[dict(swing, loop=True)], blend_checks=[rule])
        found, = [i for i in check(model, contract=looped, poses=0)["issues"] if i["code"] == "motion.blend"]
        self.assertEqual((found["previous_frame"], found["frame"]), (4, 0))

    def test_blend_matches_the_engine_down_a_chain(self):
        # Average whole relative 3x4 matrices, then concatenate, as R_SetupAliasFrame does.
        model = self.model
        for frame, a, b in ((0, 10, 20), (1, 80, -50)):
            root = (turn(a), (1, 2, 3))
            model.frames[frame].pose[:2] = [root, concat(root, (turn(b, 2), (0, 0, 10)))]
        def blended(joint):
            local = []
            for f in (0, 1):
                pose, parent = model.frames[f].pose, model.joints[joint].parent
                local.append(pose[joint][:2] if parent < 0 else concat(invert(pose[parent][:2]), pose[joint][:2]))
            (ra, ta), (rb, tb) = local
            return (tuple(tuple((x+y)/2 for x, y in zip(p, q)) for p, q in zip(ra, rb)),
                    tuple((x+y)/2 for x, y in zip(ta, tb)))
        expected = apply(concat(blended(0), blended(1)), (0, 0, 10))
        for x, y in zip(_halfway(model, 0, 1, self.tip), expected):
            self.assertAlmostEqual(x, y, places=9)

    def test_invalid_blends(self):
        rule = dict(name="limb", clip="reach", points=["upper", self.tip], max_shrink=.1)
        for change in (dict(advance=0), dict(advance=3), dict(advance=1.5), dict(max_shrink=2),
                       dict(max_shrink=float("nan")), dict(points=["upper"]), dict(points=["upper", "upper"]),
                       dict(first=1, last=1), dict(last=3)):
            contract = dict(clips=self.clips, blend_checks=[dict(rule, **change)])
            with self.subTest(change=change), self.assertRaises(ValueError):
                check(self.model, contract=contract, poses=0)
