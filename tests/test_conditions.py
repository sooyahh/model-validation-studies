"""Reconcile the additional call-level comparisons with their role counts."""

import csv
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1] / "speech" / "results"


def records(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class AcousticConditions(unittest.TestCase):
    def test_threshold_shift_preserves_ranking(self):
        rows = records("score_shift.csv")
        self.assertEqual([r["condition"] for r in rows],
                         ["original", "filtered", "filtered_recentered"])
        self.assertTrue(all(int(r["roles"]) == 800 for r in rows))
        baseline, filtered, adjusted = rows
        self.assertEqual((int(filtered["predicted_caller"]), int(filtered["wrong"])), (0, 400))
        self.assertAlmostEqual(float(filtered["mean_logit"]) - float(adjusted["cutoff"]),
                               float(adjusted["mean_logit"]), delta=2e-6)
        self.assertEqual(filtered["auc"], adjusted["auc"])
        self.assertGreater(float(baseline["auc"]), float(filtered["auc"]))

    def test_matched_samples(self):
        rows = records("condition_scores.csv")
        expected = {
            "at_least_3s": {"raw3", "level3", "band3", "both3", "test_only3",
                            "band_to_raw3", "mixed_raw3", "mixed_band3"},
            "at_least_15s": {"raw3", "band3", "raw15", "band15"},
        }
        self.assertEqual(len(rows), sum(map(len, expected.values())))
        counts = []
        for group, names in expected.items():
            subset = [r for r in rows if r["cohort"] == group]
            self.assertCountEqual([r["condition"] for r in subset], names)
            sizes = {(int(r["train_calls"]), int(r["test_calls"])) for r in subset}
            self.assertEqual(len(sizes), 1)
            train, test = sizes.pop()
            self.assertTrue(0 < train <= 1000 and 0 < test <= 3640 - 400)
            counts.append((train, test))
            for r in subset:
                dispatch, caller = int(r["dispatcher_wrong"]), int(r["caller_wrong"])
                self.assertTrue(0 <= dispatch <= test and 0 <= caller <= test)
                self.assertEqual(dispatch + caller, int(r["wrong"]))
                self.assertAlmostEqual(50 * (dispatch + caller) / test,
                                       float(r["error_pct"]), delta=0.000001)
        self.assertEqual(counts, [(999, 3235), (795, 2616)])
        actual = {r["condition"]: int(r["wrong"]) for r in rows if r["cohort"] == "at_least_3s"}
        self.assertEqual(actual, {
            "raw3": 587, "band3": 660, "level3": 599, "both3": 669,
            "test_only3": 3235, "band_to_raw3": 2959, "mixed_raw3": 631, "mixed_band3": 716,
        })
        shifted = next(r for r in rows if r["condition"] == "test_only3")
        self.assertEqual((int(shifted["dispatcher_wrong"]), int(shifted["caller_wrong"])), (0, 3235))

    def test_paired_error_totals(self):
        scores = {(r["cohort"], r["condition"]): r for r in records("condition_scores.csv")}
        pairs = records("condition_pairs.csv")
        self.assertEqual(len(pairs), 14)
        self.assertEqual(len({(r["cohort"], r["reference"], r["alternative"])
                              for r in pairs}), len(pairs))
        for r in pairs:
            ref = scores[r["cohort"], r["reference"]]
            alt = scores[r["cohort"], r["alternative"]]
            n = int(ref["test_calls"])
            freq = [int(r[k]) for k in ("minus2", "minus1", "same", "plus1", "plus2")]
            self.assertEqual(sum(freq), n)
            self.assertGreaterEqual(min(freq), 0)
            change = sum(d * count for d, count in enumerate(freq, -2))
            self.assertEqual(change, int(alt["wrong"]) - int(ref["wrong"]))
            self.assertAlmostEqual(50 * change / n, float(r["delta_pp"]), delta=0.000001)
            self.assertLessEqual(float(r["low_pp"]), float(r["delta_pp"]))
            self.assertLessEqual(float(r["delta_pp"]), float(r["high_pp"]))
