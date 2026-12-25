# SPDX-License-Identifier: GPL-2.0-or-later
"""Contact landmarks must survive interpolation, encoding and clip changes."""
from pathlib import Path
import tempfile
import unittest

from iqmharness.format import encode, loads
from iqmharness.math3 import IDENTITY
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
