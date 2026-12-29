"""Cross-check nested LOGO selection, outer scoring and deletion diagnostics."""

import csv
import itertools
from pathlib import Path
import unittest


RESULTS = Path(__file__).resolve().parents[1] / "extrapolation" / "results"
METRICS = ("group_mse", "row_mse", "worst10_group_mae", "p90_group_mae")
RULES = ("group_mse", "row_mse")


def read(filename):
    with (RESULTS / filename).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class NestedValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = {r["rule"]: r for r in read("nested_summary.csv")}
        cls.model = {r["model"]: r for r in read("nested_selection.csv")}
        cls.deletion = read("nested_deletion.csv")

    def test_fixed_curves_reproduce_independent_logo(self):
        logo = {r["weighting"]: r for r in read("logo.csv")}
        for curve in ("poly3", "bs5", "ns5"):
            for weight in ("group", "row"):
                self.assertAlmostEqual(float(self.model[curve][f"full_logo_{weight}_mse"]),
                                       float(logo[f"per_{weight}"][f"mse_{curve}"]), places=9)
        fixed = self.summary["fixed_poly3"]
        for metric in RULES:
            self.assertEqual(fixed[metric], self.model["poly3"][f"full_logo_{metric}"])
        self.assertAlmostEqual(float(fixed["largest_mse"]), float(logo["largest"]["mse_poly3"]))
        self.assertAlmostEqual(float(fixed["p90_group_mae"]), 0.06854256)
        self.assertAlmostEqual(float(fixed["worst10_group_mae"]), 0.08450071)

    def test_candidate_grid_and_largest_group_choice(self):
        expected = {"poly1", "poly2", "poly3"} | {
            f"{family}{df}" for family in ("bs", "ns") for df in range(3, 8)
        }
        self.assertSetEqual(set(self.model), expected)
        for metric, winners in (("group_mse", {"ns3"}), ("row_mse", {"poly3", "bs3"})):
            values = {m: float(r["full_logo_" + metric]) for m, r in self.model.items()}
            self.assertEqual({m for m, v in values.items() if v == min(values.values())}, winners)
        self.assertEqual(int(self.summary["group_mse"]["better_groups"]), 40)
        self.assertEqual(int(self.summary["row_mse"]["better_groups"]), 0)
        for weight, counts in (("group", {"ns3": 76, "poly3": 1, "bs5": 1}),
                               ("row", {"poly3": 74, "poly2": 2, "bs4": 1, "ns3": 1})):
            rule = self.summary[f"{weight}_mse"]
            inner = f"inner_{weight}_mse_without_largest"
            self.assertEqual(rule["largest_choice"], min(self.model, key=lambda m: float(self.model[m][inner])))
            self.assertEqual(self.model["poly3"][inner], self.model["bs3"][inner])
            freq = {m: int(x[f"chosen_by_{weight}"]) for m, x in self.model.items()}
            self.assertEqual(sum(freq.values()), 78)
            self.assertEqual({m: n for m, n in freq.items() if n}, counts)
            self.assertEqual(int(rule["tied_groups"]), freq["poly3"])
            self.assertLessEqual(int(rule["better_groups"]) + int(rule["tied_groups"]), 78)

    def test_deletion_signs_and_denominators(self):
        pairs = [(d["rule"], d["metric"]) for d in self.deletion]
        self.assertCountEqual(pairs, itertools.product(RULES, METRICS))
        fixed = self.summary["fixed_poly3"]
        for d in self.deletion:
            chosen = self.summary[d["rule"]]
            metric = d["metric"]
            gap = float(chosen[metric]) - float(fixed[metric])
            self.assertAlmostEqual(gap, float(d["delta_all"]), places=10)
            excluded = float(d["delta_without_largest"])
            self.assertLessEqual(float(d["min_delta"]), excluded)
            self.assertLessEqual(excluded, float(d["max_delta"]))
            self.assertEqual(sum(int(d[k]) for k in ("wins", "ties", "losses")), 78)
            if metric in RULES:
                n, drop = (78, 1) if metric == "group_mse" else (506, 132)
                largest_gap = float(chosen["largest_mse"]) - float(fixed["largest_mse"])
                self.assertAlmostEqual((n * gap - drop * largest_gap) / (n - drop), excluded, places=10)
            if metric != "p90_group_mae":
                self.assertGreater(gap, 0)
                if d["rule"] == "group_mse":
                    self.assertLess(excluded, 0)
                    self.assertEqual(int(d["wins"]), 1)
                else:
                    self.assertGreater(float(d["min_delta"]), 0)
            elif d["rule"] == "group_mse":
                self.assertLess(float(d["max_delta"]), 0)
                self.assertEqual(int(d["wins"]), 78)
