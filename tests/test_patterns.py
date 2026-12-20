# -*- coding: utf-8 -*-
"""v4 zone occupancy pattern tests (replaces the v3 binary mask test file)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

from ti_planner.planning.patterns import (  # noqa: E402
    check_zone_pattern_feasible, describe_patterns, parse_pattern,
    parse_zone_patterns, zone_pattern_code,
)


class TestPatternsV4(unittest.TestCase):
    def test_any_unconstrained(self):
        p = parse_pattern("any")
        self.assertFalse(p.constrained)
        self.assertIsNone(p.allowed_patterns)
        self.assertEqual(p.name, "any")

    def test_prior_v4_zone_patterns(self):
        spec = parse_zone_patterns("1111,2101", 4, zone_names=("zone0", "zone1", "zone2", "zone3"))
        self.assertEqual(spec.allowed_codes, ("1111", "2101"))
        self.assertEqual(zone_pattern_code([2, 1, 0, 1]), "2101")
        self.assertEqual(len(check_zone_pattern_feasible(spec, [20, 20, 20, 20])), 2)
        with self.assertRaises(ValueError):
            check_zone_pattern_feasible(spec, [1, 1, 0, 20])
        p = parse_pattern("prior_v4", allowed_zone_patterns="31,40", zone_names=("main", "secondary"))
        self.assertEqual(p.allowed_patterns, ((3, 1), (4, 0)))
        with self.assertRaises(ValueError):
            parse_zone_patterns("11111", 4)
        with self.assertRaises(ValueError):
            parse_zone_patterns("1100", 4)

    def test_legacy_binary_mask_rejected(self):
        with self.assertRaises(ValueError) as cm:
            parse_pattern("three_in_one_out")
        self.assertIn("prior_v4", str(cm.exception))
        with self.assertRaises(ValueError):
            parse_pattern("prior_v2", allowed_masks="1110")
        with self.assertRaises(ValueError):
            parse_pattern("custom", k_in="3")

    def test_description(self):
        txt = describe_patterns()
        for name in ("any", "prior_v4", "31", "1111"):
            self.assertIn(name, txt)


if __name__ == "__main__":
    unittest.main()
