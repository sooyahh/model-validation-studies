"""Reconcile fixed-target diagnostics with the original folds and LOGO results."""

import csv
from itertools import product
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
import unittest


RESULTS = Path(__file__).resolve().parents[1] / "extrapolation" / "results"


def read(stem):
    def value(s):
        try:
            return float(s)
        except ValueError:
            return s

    with (RESULTS / f"{stem}.csv").open(encoding="utf-8", newline="") as f:
        return [SimpleNamespace(**{k: value(v) for k, v in row.items()})
                for row in csv.DictReader(f)]


class MechanismChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.knots = read("knot_control")
        cls.reference = next(r for r in cls.knots if r.fitted == r.knots == "with30"
                             and r.scope == "all")
        cls.profile = {r.segment: r for r in read("distance_profile")}

    def test_co_holdout_and_original_folds(self):
        runs = read("co_holdout")
        original = {r.seed: r for r in read("by_seed") if r.split == "covariates"}
        summary = next(r for r in read("summary") if r.split == "covariates")
        self.assertCountEqual([r.seed for r in runs], range(1, 221))
        for r in runs:
            rest = (30 * r.peer_delta + 344 * r.other_delta) / 374
            self.assertAlmostEqual(r.rest_delta, rest, places=11)
            self.assertAlmostEqual(r.full_delta, (132 * r.target_delta + 374 * rest) / 506, places=11)
            self.assertEqual(r.together, "TRUE" if r.full_delta < 0 else "FALSE")
            if r.seed <= 20:
                self.assertAlmostEqual(r.full_delta, original[r.seed].delta_bs5_minus_poly3, places=9)
        initial = [r for r in runs if r.seed <= 20]
        self.assertEqual({r.seed for r in initial if r.together == "TRUE"}, {5, 12})
        self.assertAlmostEqual(mean(r.full_delta for r in initial), summary.mean_delta, places=9)
        later = [r for r in runs if r.seed > 20 and r.together == "TRUE"]
        self.assertEqual(len(later), 17)
        self.assertEqual(sum(r.target_delta < 0 for r in later), 15)
        self.assertEqual(sum(r.peer_delta < 0 for r in later), 17)
        self.assertEqual(sum(132 * r.target_delta + 344 * r.other_delta < 0 for r in later), 10)
        apart = [r for r in runs if r.seed > 20 and r.together == "FALSE"]
        self.assertTrue(all(r.target_delta > 0 and r.peer_delta > 0 for r in apart))
        for sample, n, field, share in ((later, 30, "peer_delta", 0.936),
                                        (apart, 132, "target_delta", 0.981)):
            part = n * mean(getattr(r, field) for r in sample)
            total = 506 * mean(r.full_delta for r in sample)
            self.assertAlmostEqual(part / total, share, places=3)

    def test_reversing_the_target(self):
        rows = read("reverse_holdout")
        scores = {}
        for sample, size in (("with132", 476), ("without132", 344)):
            subset = {r.scope: r for r in rows if r.fitted == sample}
            full, high, low = (subset[k] for k in ("all", "high", "low"))
            self.assertEqual((full.n_train, full.n_test, high.n_test, low.n_test), (size, 30, 16, 14))
            for metric in ("poly3", "bs5", "delta"):
                weighted = (16 * getattr(high, metric) + 14 * getattr(low, metric)) / 30
                self.assertAlmostEqual(weighted, getattr(full, metric), places=11)
            scores[sample] = full
        a, b = scores["with132"], scores["without132"]
        self.assertTrue(a.poly3 < a.bs5 < b.bs5 < b.poly3)

    def test_omission_and_crossed_knots(self):
        omitted = read("peer_omission")
        self.assertEqual((len(omitted), sum(r.omitted_size for r in omitted)), (77, 374))
        for r in omitted:
            self.assertEqual((r.n_train + r.omitted_size, r.n_test), (374, 132))
            self.assertEqual(r.delta < 0, r.omitted_size == 30)
        peer, = [r for r in omitted if r.second_largest == "TRUE"]
        control, = read("size_control")
        self.assertEqual((control.n_train, control.n_test, control.removed), (344, 132, 30))
        self.assertEqual((control.n_draws, control.spline_wins), (999, 0))
        self.assertEqual(control.observed, peer.delta)
        self.assertTrue(control.observed < 0 < control.lo < control.median < control.hi)
        levels = ("with30", "without30")
        self.assertCountEqual([(r.fitted, r.knots, r.scope) for r in self.knots],
                              product(levels, levels, ("all", "common")))
        for r in self.knots:
            self.assertEqual(r.n_train, 374 if r.fitted == "with30" else 344)
            self.assertEqual(r.n_test, 132 if r.scope == "all" else 114)
            self.assertEqual(r.delta < 0, r.fitted == "without30")
            if r.fitted == r.knots == "without30" and r.scope == "all":
                self.assertEqual(r.delta, peer.delta)
        for r in self.knots + omitted + read("representation"):
            self.assertAlmostEqual(r.bs5 - r.poly3, r.delta, places=11)

    def test_within_peer_shuffle(self):
        r, = read("alignment")
        self.assertEqual((r.low_n, r.high_n, r.n_shuffle, r.spline_wins), (14, 16, 999, 52))
        self.assertLess(r.low_nox, r.high_nox)
        self.assertGreater(r.low_mean_dis, r.high_mean_dis)
        self.assertEqual(r.observed, self.reference.delta)
        self.assertTrue(r.lo < r.p025 < 0 < r.median < r.p975 < r.hi < r.observed)

    def test_fixed_size_substitution(self):
        rows = sorted(read("representation"), key=lambda r: r.included)
        self.assertEqual([r.included for r in rows], [0, 5, 15, 33, 66, 99])
        self.assertEqual([r.spline_wins for r in rows], [0, 0, 0, 0, 56, 151])
        for r in rows:
            self.assertEqual((r.runs, r.n_train, r.n_test), (200, 374, 33))
            self.assertLessEqual(r.included + r.n_test, 132)
            self.assertTrue(r.p10_delta < r.delta < r.p90_delta)
        self.assertTrue(all(a.delta > b.delta for a, b in zip(rows, rows[1:])))
        self.assertTrue(rows[-1].delta < 0 < rows[-2].delta)

    def test_support_reconstructs_logo(self):
        rows = read("support")
        logo = {r.weighting: r for r in read("logo")}
        largest = [r for r in rows if r.population == "largest"]
        self.assertEqual({r.zone: r.n for r in largest}, {"near": 48, "far": 76, "outside": 8})
        self.assertEqual(sum(r.outside for r in rows), 9)
        for r in rows:
            self.assertAlmostEqual(r.n * (r.mse_bs5 - r.mse_poly3), r.delta_sse, places=9)
        for sample, n, ref in ((largest, 132, logo["largest"]), (rows, 506, logo["per_row"])):
            self.assertEqual(sum(r.n for r in sample), n)
            self.assertAlmostEqual(sum(r.n * r.mse_bs5 for r in sample) / n, ref.mse_bs5, places=9)
            self.assertAlmostEqual(sum(r.n * r.mse_poly3 for r in sample) / n, ref.mse_poly3, places=9)

    def test_distance_partition_and_fixed_target(self):
        self.assertEqual(set(self.profile), set(range(9)))
        rows = self.profile.values()
        self.assertEqual(sum(r.n for r in rows), 132)
        self.assertEqual(sum(r.training_n for r in rows), 374)
        self.assertEqual(sum(r.peer_n for r in rows), 30)
        self.assertAlmostEqual(sum(r.delta_sse for r in rows) / 132, self.reference.delta, places=11)
        for r in read("nested_summary"):
            if r.largest_choice in ("poly3", "bs5"):
                self.assertAlmostEqual(r.largest_mse, getattr(self.reference, r.largest_choice), places=11)
        outside = next(r for r in read("support") if r.zone == "outside")
        self.assertEqual(self.profile[0].delta_sse, outside.delta_sse)
        self.assertEqual(self.profile[1].peer_n, 15)
        short = self.profile[0].delta_sse + self.profile[1].delta_sse
        self.assertAlmostEqual(short / sum(r.delta_sse for r in rows), 0.8025, places=4)

    def test_matching_coverage_and_bias_direction(self):
        rows = read("matched_bins")
        coverage = {(10, "bin_only"): 120, (20, "bin_only"): 117,
                    (30, "bin_only"): 112, (20, 0.05): 80}
        self.assertEqual({(r.n_bins, r.max_gap) for r in rows}, set(coverage))
        for key, n in coverage.items():
            sample = [r for r in rows if (r.n_bins, r.max_gap) == key]
            self.assertEqual(sum(r.n_target for r in sample), n)
            for r in sample:
                self.assertTrue(5 <= r.n_controls <= r.n_candidates)
                self.assertTrue(0 < r.n_control_groups <= r.n_controls)
                if r.max_gap == 0.05:
                    self.assertLessEqual(r.mean_abs_distance, 0.05)
                if key == (20, "bin_only"):
                    cell = self.profile[r.bin]
                    self.assertEqual((r.n_target, r.n_candidates), (cell.n, cell.training_n))
                    self.assertEqual(r.target_nox, cell.nox)
                # The same fitted curve predicts each pair. The concentration
                # gap should oppose the bias gap at these nearby distances.
                gap = r.target_nox - r.control_nox
                self.assertAlmostEqual(gap + r.target_bias_poly3 - r.control_bias_poly3, 0, delta=0.003)
                self.assertAlmostEqual(gap + r.target_bias_bs5 - r.control_bias_bs5, 0, delta=0.003)
                if r.n_bins == 20:
                    self.assertEqual(gap < 0, r.bin == 1)
