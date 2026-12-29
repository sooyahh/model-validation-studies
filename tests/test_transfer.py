"""Check saved call-level transfer results with the standard library only."""

import csv
from itertools import combinations, product
from pathlib import Path
import unittest


RESULTS = Path(__file__).resolve().parents[1] / "speech" / "results"
COHORTS = ("dev", "final")
PRIMARY = ("raw", "band", "upper3000", "order2", "gain", "silence")
METHODS = ("raw", "mixed", "expanded", "centered", "matched")
METRICS = ("overall", "caller")
WRONG = {"overall": "wrong", "caller": "caller_wrong"}


def read(name):
    with (RESULTS / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cohorts = read("study_cohorts")
        cls.calls = {r["cohort"]: int(r["calls"]) for r in cls.cohorts}
        cls.scores = read("study_scores")
        cls.score = {(r["cohort"], r["method"], r["condition"]): r for r in cls.scores}

    def test_cohorts_and_role_counts(self):
        expected = {"train": 1000, "dev": 1000, "final": 3000}
        self.assertCountEqual([r["cohort"] for r in self.cohorts], expected.keys())
        self.assertEqual(self.calls["train"], 999)
        for r in self.cohorts:
            n = self.calls[r["cohort"]]
            self.assertEqual(int(r["candidates"]), expected[r["cohort"]])
            self.assertTrue(0 < n <= int(r["candidates"]))
            self.assertEqual(n + int(r["short"]), int(r["candidates"]))
            self.assertEqual(int(r["roles"]), 2 * n)

        conditions = PRIMARY + ("highpass", "lowpass", "short")
        self.assertEqual(len(self.scores), len(self.score))
        self.assertCountEqual(self.score.keys(), product(COHORTS, METHODS, conditions))
        for (cohort, method, condition), r in self.score.items():
            with self.subTest(cohort=cohort, method=method, condition=condition):
                n = self.calls[cohort]
                self.assertEqual(int(r["calls"]), n)
                self.assertEqual(int(r["primary"]), int(condition in PRIMARY))
                d, c = int(r["dispatcher_wrong"]), int(r["caller_wrong"])
                self.assertTrue(0 <= d <= n and 0 <= c <= n)
                self.assertEqual(int(r["wrong"]), d + c)
                self.assertAlmostEqual(float(r["error_pct"]), 100 * (d + c) / (2 * n))
                self.assertAlmostEqual(float(r["dispatcher_error_pct"]), 100 * d / n)
                self.assertAlmostEqual(float(r["caller_error_pct"]), 100 * c / n)

    def test_adaptation_uses_training_condition(self):
        for (cohort, method, condition), r in self.score.items():
            source = "band" if condition in ("silence", "short") else condition
            expected = source if method in ("centered", "matched") else "none"
            self.assertEqual(r["adaptation"], expected)
            if method != "centered":
                self.assertEqual(float(r["offset"]), 0)
                continue
            # A training-derived offset is shared across cohorts. Moving the
            # threshold cannot alter pooled or within-call score rankings.
            self.assertEqual(r["offset"], self.score["dev", "centered", source]["offset"])
            raw = self.score[cohort, "raw", condition]
            self.assertAlmostEqual(float(r["mean_logit"]), float(raw["mean_logit"]) - float(r["offset"]))
            for field in ("auc", "pair_order_pct", "mean_pair_margin"):
                self.assertEqual(r[field], raw[field])

    def test_direction_of_collapse_and_control(self):
        for cohort, n in (("dev", 1000), ("final", 2999)):
            self.assertEqual(self.calls[cohort], n)
            for condition in ("band", "lowpass"):
                r = self.score[cohort, "raw", condition]
                self.assertEqual((int(r["dispatcher_wrong"]), int(r["caller_wrong"])), (0, n))
            base = self.score[cohort, "raw", "raw"]
            low_removed = self.score[cohort, "raw", "highpass"]
            self.assertGreater(float(low_removed["mean_logit"]), float(base["mean_logit"]))
            for method in ("expanded", "mixed"):
                padded = self.score[cohort, method, "silence"]
                short = self.score[cohort, method, "short"]
                self.assertEqual((int(padded["dispatcher_wrong"]), int(padded["caller_wrong"])), (n, 0))
                self.assertLess(float(short["error_pct"]), float(padded["error_pct"]))
                self.assertGreater(float(padded["pair_order_pct"]), 90)
        previous = next(row for row in read("score_shift") if row["condition"] == "filtered_recentered")
        self.assertAlmostEqual(float(self.score["final", "centered", "band"]["offset"]),
                               float(previous["cutoff"]), places=6)

    def check_comparison(self, row, ref, alt):
        n = self.calls[row["cohort"]]
        metric = row["metric"]
        denominator = n if metric == "caller" else 2 * n
        self.assertEqual(int(row["calls"]), n)
        self.assertEqual(int(row["denominator"]), denominator)
        a, b = int(ref[WRONG[metric]]), int(alt[WRONG[metric]])
        self.assertEqual((int(row["ref_wrong"]), int(row["alt_wrong"])), (a, b))
        for key, count in (("ref_error_pct", a), ("alt_error_pct", b), ("delta_pp", b - a)):
            self.assertAlmostEqual(float(row[key]), 100 * count / denominator, delta=5.1e-7)
        self.assertEqual((int(row["draws"]), int(row["seed"])), (10000, 1192026))
        lo, hi = float(row["lower_pp"]), float(row["upper_pp"])
        self.assertTrue(-100 <= lo <= hi <= 100)
        # Replicates have integer count differences. With 10,000 draws the
        # linear 2.5% and 97.5% quantiles interpolate by multiples of 1/40.
        for endpoint in (lo, hi):
            scaled = endpoint * denominator * 40 / 100
            self.assertAlmostEqual(scaled, round(scaled), delta=5.1e-7 * denominator * 40 / 100)

    def test_fixed_condition_and_silence_pairs(self):
        for name, contrasts, field, values in (
            ("paired_conditions", METHODS, "condition", PRIMARY),
            ("silence_pairs", ("band", "short", "silence"), "method", METHODS[:3]),
        ):
            rows = read(name)
            keys = [(r["cohort"], (r["reference"], r["alternative"]), r[field], r["metric"])
                    for r in rows]
            self.assertCountEqual(keys, product(COHORTS, combinations(contrasts, 2), values, METRICS))
            for row in rows:
                with self.subTest(table=name, contrast=(row["reference"], row["alternative"]),
                                  cohort=row["cohort"], value=row[field], metric=row["metric"]):
                    a, b = row["reference"], row["alternative"]
                    cohort, value = row["cohort"], row[field]
                    pair = ((a, value), (b, value)) if field == "condition" else ((value, a), (value, b))
                    self.check_comparison(row, *(self.score[cohort, m, c] for m, c in pair))
                    freq = [int(row[k]) for k in ("minus_2", "minus_1", "equal", "plus_1", "plus_2")]
                    self.assertGreaterEqual(min(freq), 0)
                    self.assertEqual(sum(freq), self.calls[cohort])
                    if row["metric"] == "caller":
                        self.assertEqual(freq[0] + freq[4], 0)
                    diff = sum(delta * count for delta, count in zip(range(-2, 3), freq))
                    self.assertEqual(diff, int(row["alt_wrong"]) - int(row["ref_wrong"]))
                    support = [100 * delta * self.calls[cohort] / int(row["denominator"])
                               for delta, count in zip(range(-2, 3), freq) if count]
                    self.assertGreaterEqual(float(row["lower_pp"]), min(support))
                    self.assertLessEqual(float(row["upper_pp"]), max(support))

    def test_worst_conditions_recomputed_from_primary_scores(self):
        rows = read("paired_worst")
        keys = [(r["cohort"], (r["reference"], r["alternative"]), r["metric"]) for r in rows]
        self.assertCountEqual(keys, product(COHORTS, combinations(METHODS, 2), METRICS))
        for row in rows:
            worst = []
            for side, field in (("reference", "ref_condition"), ("alternative", "alt_condition")):
                scores = [self.score[row["cohort"], row[side], c] for c in PRIMARY]
                # Preserve input order for ties. Each method has its own maximum.
                selected = max(scores, key=lambda r: int(r[WRONG[row["metric"]]]))
                self.assertEqual(row[field], selected["condition"])
                worst.append(selected)
            self.check_comparison(row, *worst)
