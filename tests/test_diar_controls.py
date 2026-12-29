"""Verify comparisons after anonymous clustering and the reference-only run."""
import csv
from pathlib import Path
from itertools import product
import unittest


ROOT = Path(__file__).resolve().parents[1] / "speech" / "results"
SYSTEMS = ("neural", "acoustic")


def load(stem):
    with (ROOT / f"diar_{stem}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class DiarizationControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q = {r["system"]: r for r in load("quality") if r["stratum"] == "all"}
        cls.s = {(r["system"], r["rule"]): r for r in load("scores") if r["stratum"] == "all"}

    def test_only_same_predictions_can_change(self):
        rows = load("changes")
        self.assertCountEqual([(r["system"], r["subset"]) for r in rows],
                              product(SYSTEMS, ("unchanged", "changed")))
        for system, q in self.q.items():
            groups = {r["subset"]: r for r in rows if r["system"] == system}
            for key in ("calls", "reference", "missed", "confusion", "joint_eligible"):
                self.assertEqual(sum(int(r[key]) for r in groups.values()), int(q[key]))
            self.assertEqual(groups["changed"]["calls"], q["same_label"])
            self.assertGreaterEqual(int(groups["unchanged"]["calls"]), int(q["calls"]) - int(q["rankable"]))
            for part, r in groups.items():
                self.assertLessEqual(int(r["multi_both"]), int(r["calls"]))
                self.assertEqual(sum(int(r[k]) for k in ("improved", "worsened", "tied")), int(r["calls"]))
                if part != "changed":
                    self.assertEqual(r["relative_wrong"], r["threshold_wrong"])
                    self.assertEqual(r["tied"], r["calls"])
            for rule in ("relative", "threshold"):
                expected = self.s[system, rule]
                self.assertEqual(sum(int(r[rule + "_wrong"]) for r in groups.values()),
                                 int(expected["wrong"]))
            self.assertEqual(sum(int(r["relative_joint_correct"]) for r in groups.values()),
                             int(self.s[system, "relative"]["joint_correct"]))

    def test_controls_use_identical_inputs(self):
        rows = load("controls")
        pairs = (("first", "relative"), ("raw_threshold", "raw_relative"),
                 ("median_threshold", "median_relative"), ("relative", "median_relative"),
                 ("band_threshold", "band_relative"), ("pad_threshold", "pad_relative"))
        self.assertCountEqual([(r["system"], (r["reference_rule"], r["alternative_rule"]), r["metric"])
                               for r in rows], product(SYSTEMS, pairs, ("micro", "macro")))
        for r in rows:
            system = r["system"]
            self.assertEqual(r["scored_calls"], self.q[system]["scored_calls"])
            a, b = [self.s[system, r[side + "_rule"]] for side in ("reference", "alternative")]
            name = r["metric"] + "_pct"
            self.assertAlmostEqual(float(b[name]) - float(a[name]), float(r["delta_pp"]), delta=1.6e-8)
            self.assertTrue(-100 <= float(r["lower_pp"]) <= float(r["upper_pp"]) <= 100)
            self.assertEqual((int(r["draws"]), int(r["seed"])), (10000, 1192026))

    def test_reference_control_scores_same_duration(self):
        rows = load("reference")
        self.assertCountEqual([r["rule"] for r in rows],
                              [prefix + rule for prefix in ("", "raw_", "band_", "pad_")
                               for rule in ("threshold", "relative")])
        for r in rows:
            self.assertEqual(r["reference"], self.q["neural"]["reference"])
            n, pairs = int(r["calls"]), int(r["joint_correct"])
            self.assertEqual(n, 400)
            self.assertTrue(0 <= int(r["complete"]) <= n)
            self.assertTrue(n - pairs <= int(r["wrong"]) <= 2 * (n - pairs))
            self.assertAlmostEqual(float(r["wrong_pct"]), 50 * int(r["wrong"]) / n)
            self.assertAlmostEqual(float(r["micro_pct"]), 100 * int(r["wrong_samples"]) / int(r["reference"]))
