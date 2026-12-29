"""Cross-check published diarization aggregates without recordings or NumPy."""

import csv
from itertools import product
from pathlib import Path
import unittest


RESULTS = Path(__file__).resolve().parents[1] / "speech" / "results"
SYSTEMS = ("neural", "acoustic")
STRATA = ("all", "complete", "good", "poor")
RULES = ("threshold", "relative", "first", "median_threshold", "median_relative",
         "raw_threshold", "raw_relative",
         "band_threshold", "band_relative", "pad_threshold", "pad_relative")


def read(name, *keys):
    with (RESULTS / f"diar_{name}.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    table = {tuple(row[k] for k in ("system", "stratum", *keys)): row for row in rows}
    if len(table) != len(rows):
        raise AssertionError(f"Duplicate {name} key")
    return table


class DiarizationResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.quality = read("quality")
        cls.scores = read("scores", "rule")
        cls.intervals = read("intervals", "metric")

    def check_pct(self, value, numerator, denominator):
        if denominator:
            self.assertAlmostEqual(float(value), 100 * numerator / denominator, delta=5.1e-9)
        else:
            self.assertEqual(value, "")

    def test_same_calls_and_reference_durations(self):
        self.assertCountEqual(self.quality, product(SYSTEMS, STRATA))
        self.assertCountEqual(self.scores, product(SYSTEMS, STRATA, RULES))
        for system in SYSTEMS:
            all_calls = self.quality[system, "all"]
            self.assertEqual(int(all_calls["calls"]), 400)
            self.assertEqual(all_calls["complete"], self.quality[system, "complete"]["calls"])
            self.assertGreater(int(all_calls["reference"]), 0)
        for key in ("n_samples", "reference", "reference_0", "reference_1",
                    "overlap", "nonspeech", "scored_calls"):
            self.assertEqual(self.quality["neural", "all"][key], self.quality["acoustic", "all"][key])

    def test_quality_accounting(self):
        for (system, stratum), row in self.quality.items():
            with self.subTest(system=system, stratum=stratum):
                q = {k: int(x) for k, x in row.items() if k not in ("system", "stratum")
                     and not k.endswith("_pct")}
                ref, n = q["reference"], q["calls"]
                self.assertTrue(all(v >= 0 for v in q.values()))
                self.assertEqual(q["n_samples"], ref + q["overlap"] + q["nonspeech"])
                self.assertEqual(ref, q["reference_0"] + q["reference_1"])
                self.assertEqual(q["missed"], q["missed_0"] + q["missed_1"])
                detected = ref - q["missed"]
                self.assertEqual(detected, q["detected_0"] + q["detected_1"])
                self.assertLessEqual(2 * q["confusion"], detected)
                self.assertLessEqual(q["false_alarm"], q["nonspeech"])
                self.assertTrue(q["same_label"] <= q["rankable"] <= n)
                self.assertTrue(q["both_supported"] <= q["joint_eligible"] <= n - q["mapping_tie"])
                self.assertTrue(q["no_detection"] <= q["mapping_tie"] <= n - q["mapping_swapped"])
                self.assertTrue(q["scored_calls"] <= n and q["complete"] <= n)
                if stratum == "complete":
                    self.assertEqual(q["complete"], n)
                if stratum in ("good", "poor"):
                    self.assertEqual(q["no_detection"], 0)
                    if n:
                        self.assertGreater(detected, 0)
                        self.assertEqual(10 * q["confusion"] <= detected, stratum == "good")
                for field in ("missed", "false_alarm", "confusion"):
                    self.check_pct(row[field + "_pct"], q[field], ref)
                self.check_pct(row["confusion_detected_pct"], q["confusion"], detected)
                self.check_pct(row["der_pct"], q["missed"] + q["false_alarm"] + q["confusion"], ref)

    def test_role_and_joint_denominators(self):
        for (system, stratum, rule), row in self.scores.items():
            q = self.quality[system, stratum]
            with self.subTest(system=system, stratum=stratum, rule=rule):
                for key in ("calls", "reference", "reference_0", "reference_1", "joint_eligible"):
                    self.assertEqual(row[key], q[key])
                ref, wrong, abstain = (int(row[k]) for k in ("reference", "wrong", "abstain"))
                self.assertEqual(wrong, int(row["wrong_0"]) + int(row["wrong_1"]))
                self.assertTrue(0 <= abstain <= wrong - int(q["missed"]))
                self.check_pct(row["micro_pct"], wrong, ref)
                self.check_pct(row["abstain_pct"], abstain, ref)
                for role in ("0", "1"):
                    errors = int(row["wrong_" + role])
                    duration = int(row["reference_" + role])
                    self.assertTrue(int(q["missed_" + role]) <= errors <= duration)
                    self.check_pct(row[f"error_{role}_pct"], errors, duration)
                correct, covered, eligible = (int(row["joint_" + k]) for k in ("correct", "covered", "eligible"))
                self.assertTrue(0 <= correct <= covered <= eligible)
                self.check_pct(row["joint_accuracy_pct"], correct, eligible)
                if int(q["scored_calls"]):
                    self.assertTrue(0 <= float(row["macro_pct"]) <= 100)
                else:
                    self.assertEqual(row["macro_pct"], "")

    def test_partition_at_ten_percent(self):
        for system in SYSTEMS:
            q, good, poor = (self.quality[system, s] for s in ("all", "good", "poor"))
            self.assertEqual(int(q["calls"]), int(good["calls"]) + int(poor["calls"]) + int(q["no_detection"]))
            for k in ("confusion", "detected_0", "detected_1", "joint_eligible", "both_supported"):
                self.assertEqual(int(q[k]), int(good[k]) + int(poor[k]))
            # Calls without detected speech have only misses, and their macro
            # error is 100% whenever they contain positive reference speech.
            unscoped = int(q["scored_calls"]) - int(good["scored_calls"]) - int(poor["scored_calls"])
            self.assertTrue(0 <= unscoped <= int(q["no_detection"]))
            for rule in RULES:
                rows = [self.scores[system, s, rule] for s in ("all", "good", "poor")]
                for k in ("joint_correct", "joint_covered", "abstain"):
                    self.assertEqual(int(rows[0][k]), int(rows[1][k]) + int(rows[2][k]))
                for suffix in ("_0", "_1"):
                    correct = [int(r["reference" + suffix]) - int(r["wrong" + suffix]) for r in rows]
                    self.assertEqual(correct[0], correct[1] + correct[2])
                totals = [float(r["macro_pct"] or 0) * int(part["scored_calls"])
                          for r, part in zip(rows, (q, good, poor))]
                self.assertAlmostEqual(totals[0], totals[1] + totals[2] + 100 * unscoped, delta=5e-6)

    def test_paired_effect_direction(self):
        expected = [(sys, s, metric) for (sys, s), q in self.quality.items()
                    if int(q["scored_calls"]) for metric in ("micro", "macro")]
        self.assertCountEqual(self.intervals, expected)
        for (system, stratum, metric), row in self.intervals.items():
            q = self.quality[system, stratum]
            self.assertEqual((row["calls"], row["scored_calls"]), (q["calls"], q["scored_calls"]))
            self.assertEqual((row["reference_rule"], row["alternative_rule"]), ("threshold", "relative"))
            self.assertEqual((int(row["draws"]), int(row["seed"])), (10000, 1192026))
            a, b = (self.scores[system, stratum, rule] for rule in ("threshold", "relative"))
            gap = float(b[metric + "_pct"]) - float(a[metric + "_pct"])
            self.assertAlmostEqual(float(row["delta_pp"]), gap, delta=1.6e-8)
            self.assertTrue(-100 <= float(row["lower_pp"]) <= float(row["upper_pp"]) <= 100)
