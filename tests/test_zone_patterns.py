# -*- coding: utf-8 -*-
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

from ti_planner.planning.patterns import (  # noqa: E402
    ZonePatternSpec, check_zone_pattern_feasible, describe_patterns,
    feasible_zone_patterns, normalize_zone_patterns, parse_pattern,
    parse_zone_pattern_from_json, parse_zone_patterns, zone_pattern_code,
)


class TestZonePatterns(unittest.TestCase):
    def test_deep_four_digit_parse(self):
        p = parse_zone_patterns("1111,2101", 4, zone_names=("zone0", "zone1", "zone2", "zone3"))
        self.assertIsInstance(p, ZonePatternSpec)
        self.assertTrue(p.constrained)
        self.assertEqual(p.name, "prior_v4")
        self.assertEqual(p.n_zones, 4)
        self.assertEqual(p.allowed_patterns, ((1, 1, 1, 1), (2, 1, 0, 1)))
        self.assertEqual(p.allowed_codes, ("1111", "2101"))
        self.assertEqual(zone_pattern_code([2, 1, 0, 1]), "2101")
        # duplicate codes are removed preserving order; list input accepted
        p2 = parse_zone_patterns(["1111", [1, 1, 1, 1], "2101"], 4)
        self.assertEqual(p2.allowed_patterns, ((1, 1, 1, 1), (2, 1, 0, 1)))

    def test_shallow_two_digit_parse(self):
        p = parse_zone_patterns("31,22,40", 2, zone_names=("main", "secondary"))
        self.assertEqual(p.zone_names, ("main", "secondary"))
        self.assertEqual(p.allowed_patterns, ((3, 1), (2, 2), (4, 0)))
        self.assertEqual(zone_pattern_code((4, 0)), "40")

    def test_invalid_length_sum_and_chars(self):
        with self.assertRaises(ValueError):
            normalize_zone_patterns("31", 4)  # shallow code for deep n_zones
        with self.assertRaises(ValueError):
            normalize_zone_patterns("1111", 2)  # deep code for shallow n_zones
        with self.assertRaises(ValueError):
            normalize_zone_patterns("1110", 4)  # sum != 4
        with self.assertRaises(ValueError):
            normalize_zone_patterns("30", 2)  # sum != 4
        with self.assertRaises(ValueError):
            normalize_zone_patterns("11a1", 4)
        with self.assertRaises(ValueError):
            normalize_zone_patterns("-101", 4)
        with self.assertRaises(ValueError):
            normalize_zone_patterns("", 4)
        with self.assertRaises(ValueError):
            normalize_zone_patterns([-1, 2, 2, 1], 4)
        with self.assertRaises(ValueError):
            zone_pattern_code([1, 1, 1])
        with self.assertRaises(ValueError):
            parse_zone_patterns("1111", 4, zone_names=("a", "b"))  # names length mismatch

    def test_capacity_feasibility(self):
        spec = parse_zone_patterns("1111,2101,4000", 4,
                                   zone_names=("zone0", "zone1", "zone2", "zone3"))
        # zone0 capacity 3 blocks 4000 (needs 4 in zone0)
        feas = feasible_zone_patterns(spec, [3, 20, 20, 20])
        self.assertEqual(feas, [(1, 1, 1, 1), (2, 1, 0, 1)])
        # 2101 needs zone2=0, so [2,1,0,1] is feasible even when zone2 capacity is 0
        spec_a = parse_zone_patterns("1111,2101", 4,
                                     zone_names=("zone0", "zone1", "zone2", "zone3"))
        self.assertEqual(feasible_zone_patterns(spec_a, [20, 20, 0, 20]), [(2, 1, 0, 1)])
        with self.assertRaises(ValueError):
            feasible_zone_patterns(spec, [20, 20])  # capacities length mismatch
        with self.assertRaises(ValueError):
            check_zone_pattern_feasible(spec, [1, 1, 0, 1])
        # shallow 40 needs zone0 >= 4
        s = parse_zone_patterns("31,40", 2, zone_names=("main", "secondary"))
        self.assertEqual(check_zone_pattern_feasible(s, [3, 20]), [(3, 1)])
        with self.assertRaises(ValueError):
            check_zone_pattern_feasible(s, [2, 2])

    def test_json_loader_and_migration(self):
        tmp = tempfile.mkdtemp()
        pp = os.path.join(tmp, "patterns_v4.json")
        doc = {
            "schema": "ti_planner.patterns.v4",
            "targets": {
                "S1|M1_L": {"allowed_zone_patterns": ["31", "40"], "n_zones": 2,
                            "zone_order": ["main", "secondary"]},
            },
        }
        with open(pp, "w", encoding="utf-8") as f:
            json.dump(doc, f)
        spec = parse_zone_pattern_from_json(pp, "S1", "M1_L")
        self.assertEqual(spec.allowed_codes, ("31", "40"))
        self.assertEqual(spec.zone_names, ("main", "secondary"))
        with self.assertRaises(KeyError):
            parse_zone_pattern_from_json(pp, "S1", "SMA_L")
        with self.assertRaises(FileNotFoundError):
            parse_zone_pattern_from_json(os.path.join(tmp, "missing.json"), "S1", "M1_L")
        old = os.path.join(tmp, "patterns_v2.json")
        with open(old, "w", encoding="utf-8") as f:
            json.dump({"schema": "ti_planner.patterns.v2",
                       "targets": {"S1|M1_L": {"allowed_masks": ["1110"]}}}, f)
        with self.assertRaises(ValueError) as cm:
            parse_zone_pattern_from_json(old, "S1", "M1_L")
        self.assertIn("v3", str(cm.exception))

    def test_any_and_old_binary_migration(self):
        any_spec = parse_pattern("any")
        self.assertFalse(any_spec.constrained)
        self.assertIsNone(any_spec.allowed_patterns)
        self.assertEqual(check_zone_pattern_feasible(any_spec, [1]), [])
        p = parse_pattern("prior_v4", allowed_zone_patterns="1111,2101",
                          zone_names=("zone0", "zone1", "zone2", "zone3"))
        self.assertEqual(p.allowed_codes, ("1111", "2101"))
        with self.assertRaises(ValueError):
            parse_pattern("prior_v4")  # missing allowed patterns
        with self.assertRaises(ValueError) as cm:
            parse_pattern("prior_v2", allowed_masks="1110,1101")
        self.assertIn("allowed-masks", str(cm.exception))
        self.assertIn("prior_v4", str(cm.exception))
        for old_name in ("three_in_one_out", "one_in", "two_in", "pair_in", "all_in", "custom"):
            with self.assertRaises(ValueError):
                parse_pattern(old_name)
        with self.assertRaises(ValueError):
            parse_pattern("custom", k_in="1,3")
        with self.assertRaises(ValueError):
            parse_pattern("any", allowed_zone_patterns="1111,2101")
        with self.assertRaises(ValueError):
            parse_pattern("bogus_pattern")

    def test_description(self):
        txt = describe_patterns()
        for tok in ("any", "prior_v4", "1111", "2101", "31", "40"):
            self.assertIn(tok, txt)


if __name__ == "__main__":
    unittest.main()
