"""Validate the paired College results using only the standard library."""

import csv
from math import sqrt
from pathlib import Path
from statistics import mean
import unittest


RESULTS = Path(__file__).resolve().parents[1] / "college" / "results"


def read_csv(filename):
    with (RESULTS / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class CollegeAvailability(unittest.TestCase):
    def test_same_splits_and_published_metrics(self):
        ols = {int(r["seed"]): sqrt(float(r["test_mse"]))
               for r in read_csv("splits.csv") if r["model"] == "OLS"}
        rows = read_csv("availability.csv")
        # Values reported in the README: predictor count, mean MAE, mean RMSE.
        expected = {
            "full": (17, 650, 1134),
            "no_counts": (15, 1070, 1820),
            "no_entering_class": (13, 1069, 1825),
            "no_enrollment_size": (10, 1840, 2912),
            "type_and_fees": (3, 1949, 3113),
            "type_only": (1, 2165, 3438),
        }
        self.assertEqual(set(ols), set(range(1, 21)))
        self.assertEqual({r["scenario"] for r in rows}, set(expected))
        paired = {}
        for scenario, (n_features, mae, rmse) in expected.items():
            subset = [r for r in rows if r["scenario"] == scenario]
            self.assertCountEqual([int(r["seed"]) for r in subset], ols.keys())
            for r in subset:
                self.assertEqual(int(r["n_features"]), n_features)
                self.assertEqual((int(r["n_train"]), int(r["n_test"])), (543, 234))
                self.assertTrue(0 <= float(r["mae"]) <= float(r["rmse"]))
                paired[scenario, int(r["seed"])] = float(r["mae"]), float(r["rmse"])
            self.assertEqual(round(mean(float(r["mae"]) for r in subset)), mae)
            self.assertEqual(round(mean(float(r["rmse"]) for r in subset)), rmse)

        for seed, original in ols.items():
            full = paired["full", seed]
            restricted = paired["no_counts", seed]
            self.assertAlmostEqual(full[1], original, delta=1e-6)
            self.assertGreater(restricted[0], full[0])
            self.assertGreater(restricted[1], full[1])


if __name__ == "__main__":
    unittest.main()
