"""Reconcile the repeated Boston CV runs with the published error decomposition."""

import csv
from pathlib import Path
from statistics import mean
import unittest


RESULTS = Path(__file__).resolve().parents[1] / "extrapolation" / "results"
MODELS = ("poly3", "bs5", "ns5")


def load(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def total(rows, key):
    return sum(float(row[key]) for row in rows)


class ExtrapolationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folds = load("folds.csv")
        cls.cells = load("decomposition.csv")
        cls.scenarios = load("scenarios.csv")

    def test_leave_one_group_out_weighting(self):
        logo = {row["weighting"]: row for row in load("logo.csv")}
        for model in MODELS:
            key = "mse_" + model
            equal_groups = (float(logo["largest"][key]) + 77 * float(logo["other_groups"][key])) / 78
            self.assertAlmostEqual(float(logo["per_group"][key]), equal_groups, places=9)
        for weighting, delta in [("per_row", 0.003588), ("per_group", 0.000120)]:
            row = logo[weighting]
            self.assertLess(float(row["mse_poly3"]), float(row["mse_ns5"]))
            self.assertLess(float(row["mse_ns5"]), float(row["mse_bs5"]))
            self.assertEqual(round(float(row["mse_bs5"]) - float(row["mse_poly3"]), 6), delta)

    def test_same_sized_random_groups(self):
        control = load("group_control.csv")
        self.assertEqual([int(r["replicate"]) for r in control], list(range(100)))
        original = next(r for r in load("summary.csv") if r["split"] == "covariates")
        self.assertEqual(control[0]["mean_delta"], original["mean_delta"])
        self.assertEqual(control[0]["bs5_wins"], original["bs5_wins"])
        for row in control:
            self.assertAlmostEqual(float(row["mean_bs5"]) - float(row["mean_poly3"]),
                                   float(row["mean_delta"]), places=9)
        self.assertTrue(all(r["assignment"] == "shuffled" and int(r["bs5_wins"]) == 20
                            for r in control[1:]))
        gaps = [float(r["mean_delta"]) for r in control[1:]]
        self.assertEqual([round(f(gaps), 6) for f in (min, max)], [-0.000201, -0.000111])

    def test_per_fold_scores_and_ranges(self):
        self.assertEqual(len(self.folds), 400)
        for refit, scenario, n in [("FALSE", "all", 506), ("TRUE", "refit_without_largest", 374)]:
            for result in (r for r in self.scenarios if r["scenario"] == scenario):
                rows = [f for f in self.folds if f["refit"] == refit and f["seed"] == result["seed"]]
                self.assertCountEqual([int(f["fold"]) for f in rows], range(1, 11))
                self.assertEqual(total(rows, "n"), n)
                self.assertEqual(total(rows, "n_largest"), 132 if refit == "FALSE" else 0)
                for f in rows:
                    self.assertIn(int(f["n_largest"]), (0, 132))
                    self.assertLess(float(f["train_min"]), float(f["train_max"]))
                    self.assertLessEqual(int(f["n_below"]) + int(f["n_above"]), int(f["n"]))
                for model in MODELS:
                    self.assertAlmostEqual(total(rows, "sse_" + model) / n,
                                           float(result["mse_" + model]), places=9)
                inside = "inside" if refit == "FALSE" else "refit_inside"
                retained = next(r for r in self.scenarios
                                if r["scenario"] == inside and r["seed"] == result["seed"])
                self.assertEqual(n - total(rows, "n_below") - total(rows, "n_above"),
                                 int(retained["n"]))

    def test_six_cells_account_for_original_holdouts(self):
        expected = {"largest": (2460, 180), "same_fold": (680, 9), "other_folds": (6772, 19)}
        self.assertEqual(len(self.cells), 6)
        for role, (inside, outside) in expected.items():
            cells = [r for r in self.cells if r["role"] == role]
            self.assertEqual({r["inside"]: int(r["n"]) for r in cells},
                             {"TRUE": inside, "FALSE": outside})
            self.assertEqual(total(cells, "n_below") + total(cells, "n_above"), outside)
            original = [r for r in self.folds if r["refit"] == "FALSE"
                        and (int(r["n_largest"]) > 0) == (role != "other_folds")]
            if role == "largest":  # The other rows in these folds are counted separately.
                continue
            parts = cells + ([r for r in self.cells if r["role"] == "largest"]
                             if role == "same_fold" else [])
            for key in ("n", "n_below", "n_above", "sse_poly3", "sse_bs5", "sse_ns5"):
                self.assertAlmostEqual(total(original, key), total(parts, key), places=7)
        for r in self.cells:
            for model in ("bs5", "ns5"):
                self.assertAlmostEqual(float(r["sse_" + model]) - float(r["sse_poly3"]),
                                       float(r["delta_sse_" + model]), places=9)
        original = [r for r in load("by_seed.csv") if r["split"] == "covariates"]
        delta = total(self.cells, "delta_sse_bs5")
        self.assertAlmostEqual(delta / (20 * 506), mean(float(r["delta_bs5_minus_poly3"])
                                                      for r in original), places=9)
        largest = [r for r in self.cells if r["role"] == "largest"]
        inside = [r for r in self.cells if r["inside"] == "TRUE"]
        self.assertEqual(round(100 * total(largest, "delta_sse_bs5") / delta, 1), 99.0)
        self.assertEqual(round(100 * total(inside, "delta_sse_bs5") / delta, 1), 58.1)

    def test_ranking_and_comparable_denominators(self):
        wins = {"all": 2, "inside": 2, "score_without_largest": 5,
                "refit_without_largest": 20, "refit_inside": 20}
        self.assertEqual(len(self.scenarios), len(wins) * 20)
        for scenario, count in wins.items():
            rows = [r for r in self.scenarios if r["scenario"] == scenario]
            self.assertCountEqual([int(r["seed"]) for r in rows], range(1, 21))
            self.assertEqual(sum(float(r["mse_bs5"]) < float(r["mse_poly3"]) for r in rows), count)
            if scenario == "all":
                self.assertEqual(sum(float(r["mse_ns5"]) < float(r["mse_bs5"]) for r in rows), 19)
            if scenario in ("all", "inside", "score_without_largest"):
                cells = [c for c in self.cells if (scenario != "inside" or c["inside"] == "TRUE")
                         and (scenario != "score_without_largest" or c["role"] != "largest")]
                for model in MODELS:
                    pooled = sum(int(r["n"]) * float(r["mse_" + model]) for r in rows)
                    self.assertAlmostEqual(pooled, total(cells, "sse_" + model), delta=1e-6)
        scored = [r for r in self.scenarios if r["scenario"] == "score_without_largest"]
        refit = [r for r in self.scenarios if r["scenario"] == "refit_without_largest"]
        self.assertTrue(all(int(r["n"]) == 374 for r in scored + refit))
        for model, expected in [("poly3", 24.0), ("bs5", 2.6)]:
            key = "mse_" + model
            self.assertEqual(round(100 * (total(refit, key) / total(scored, key) - 1), 1), expected)
