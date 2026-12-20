# -*- coding: utf-8 -*-
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from ti_planner.benchmark.objective import (  # noqa: E402
    ratio_to_fitness, select_official_current,
)


class TestOfficialObjectivePure(unittest.TestCase):
    def test_ratio_to_fitness(self):
        self.assertAlmostEqual(ratio_to_fitness(0.5, 2.0), 2500.0)
        self.assertAlmostEqual(ratio_to_fitness(0.5, 0.0), 0.5 / 1e-12 * 10000.0)

    def test_select_passing_current(self):
        # threshold 0.2: currents 0 and 2 pass; current 2 has larger fitness
        sel = select_official_current([10.0, 999.0, 25.0], [0.15, 0.1, 0.25], 0.2)
        self.assertEqual(sel["current_index"], 2)
        self.assertAlmostEqual(sel["raw_fitness"], 25.0)
        self.assertEqual(sel["n_passed"], 1)
        self.assertTrue(sel["passed"])
        self.assertAlmostEqual(sel["official_objective"], -25.0)

    def test_select_passing_ignores_higher_failed(self):
        # current 1 has highest fitness but max TI below threshold -> ignored
        sel = select_official_current([10.0, 50.0], [0.19, 0.3], 0.2)
        self.assertEqual(sel["current_index"], 1)
        self.assertAlmostEqual(sel["raw_fitness"], 50.0)
        sel2 = select_official_current([30.0, 50.0], [0.25, 0.19], 0.2)
        self.assertEqual(sel2["current_index"], 0)
        self.assertAlmostEqual(sel2["raw_fitness"], 30.0)

    def test_select_no_passing_penalty(self):
        # no current passes: penalty=100*(0.2-mean(max_TI))^2+1000; raw=min(fit)-penalty
        fits = [40.0, 30.0, 50.0]
        maxs = [0.10, 0.15, 0.05]  # mean=0.10 -> penalty=100*(0.1)^2+1000=1001
        sel = select_official_current(fits, maxs, 0.2)
        self.assertFalse(sel["passed"])
        self.assertEqual(sel["n_passed"], 0)
        self.assertEqual(sel["current_index"], 1)  # index of min fitness 30
        self.assertAlmostEqual(sel["raw_fitness"], 30.0 - 1001.0)
        self.assertAlmostEqual(sel["official_objective"], -round(-971.0, 2))

    def test_select_rounding(self):
        sel = select_official_current([139.0110626], [0.5], 0.2)
        self.assertEqual(sel["fitness_rounded"], 139.01)
        self.assertEqual(sel["official_objective"], -139.01)

    def test_official6_protocol_loads(self):
        import json
        proto = json.load(open(os.path.join(ROOT, "examples", "official_ga",
                                            "protocol.json"), encoding="utf-8"))
        self.assertEqual(len(proto["subjects"]), 30)
        self.assertEqual(proto["seeds"], 8)
        self.assertEqual(proto["objective"]["total_current_mA"], 2.0)
        self.assertEqual(proto["ga_parameters"]["official"]["bounds"], [0, 74])


if __name__ == "__main__":
    unittest.main()
