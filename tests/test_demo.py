# SPDX-License-Identifier: GPL-2.0-or-later
from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

from iqmharness.cli import main
from iqmharness.format import load
from iqmharness.skin import deform, matrices


class DemoTests(unittest.TestCase):
    def test_demo_checks_both_poses_and_real_texture(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)/"sample game"
            path = root/"progs/flag.iqm"
            self.assertEqual(main(["demo", "--output", str(root)]), 0)
            model = load(path)
            poses = [deform(model.meshes[0], matrices(model, i))[0] for i in range(2)]
            self.assertEqual(poses[0][0], poses[1][0])
            self.assertNotEqual(poses[0][2], poses[1][2])
            args = ["check", str(path), "--asset-root", str(root), "--strict", "--all-poses"]
            self.assertEqual(main(args), 0)
            (root/"progs/flag.tga").unlink()
            self.assertEqual(main(args), 1)

    def test_existing_directory_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stderr(io.StringIO()) as error:
            path = Path(temp)/"progs/flag.tga"
            path.parent.mkdir()
            path.write_bytes(b"original")
            self.assertEqual(main(["demo", "--output", temp]), 1)
            self.assertIn("new directory", error.getvalue())
            self.assertEqual(path.read_bytes(), b"original")
            self.assertFalse(path.with_suffix(".iqm").exists())

    def test_demo_without_output(self):
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["demo"]), 0)
        self.assertIn("PASS", output.getvalue())
        self.assertIn("2 poses", output.getvalue())
