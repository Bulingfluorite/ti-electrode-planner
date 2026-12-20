# -*- coding: utf-8 -*-
import os
import sys
import tempfile
import unittest

TOOL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(TOOL_ROOT, 'src'))

from ti_planner.cli import main  # noqa: E402


class TestCliSmoke(unittest.TestCase):
    def test_init_and_patterns(self):
        ws = os.path.join(tempfile.mkdtemp(), "ws")
        self.assertEqual(main(["init", ws]), 0)
        self.assertTrue(os.path.exists(os.path.join(ws, "config.json")))
        for d in ("dense", "leadfield", "ga", "saturation", "reports", "logs"):
            self.assertTrue(os.path.isdir(os.path.join(ws, d)))
        self.assertEqual(main(["patterns"]), 0)

    def test_version(self):
        with self.assertRaises(SystemExit) as cm:
            main(["--version"])
        self.assertEqual(cm.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
