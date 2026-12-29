"""Check the public results without installing scientific packages or private data."""

import csv
import itertools
import math
from pathlib import Path
from statistics import mean, median
import unittest

from speech.compare import distribution, summarize


ROOT = Path(__file__).resolve().parents[1]


def records(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class ValidationStudies(unittest.TestCase):
    def test_repeated_cv(self):
        runs = records("extrapolation/results/by_seed.csv")
        summary = records("extrapolation/results/summary.csv")
        expected = {"row": 20, "covariates": 2, "legacy_with_nox": 12}
        self.assertEqual(len(runs), 60)
        self.assertCountEqual([r["split"] for r in summary], expected.keys())
        for row in summary:
            split = row["split"]
            subset = [r for r in runs if r["split"] == split]
            self.assertCountEqual([int(r["seed"]) for r in subset], range(1, 21))
            diff = [float(r["mse_bs5"]) - float(r["mse_poly3"]) for r in subset]
            wins = sum(x < 0 for x in diff)
            self.assertEqual(wins, expected[split])
            self.assertEqual(wins, int(row["bs5_wins"]))
            self.assertAlmostEqual(mean(diff), float(row["mean_delta"]), places=8)
            for curve in ("poly3", "bs5", "poly9"):
                errors = [float(r["mse_" + curve]) for r in subset]
                self.assertAlmostEqual(mean(errors), float(row["mean_mse_" + curve]), places=8)
                shares = [float(r["max_dis_share_" + curve]) for r in subset]
                self.assertTrue(all(0 <= p <= 1 for p in shares))
                self.assertAlmostEqual(median(shares), float(row["median_max_dis_share_" + curve]), places=8)

    def test_same_holdouts(self):
        splits = records("college/results/splits.csv")
        summary = records("college/results/summary.csv")
        models = ["OLS", "Ridge", "Lasso", "PCR", "PLS"]
        self.assertCountEqual([r["model"] for r in summary], models)
        self.assertCountEqual([(r["model"], int(r["seed"])) for r in splits],
                              itertools.product(models, range(1, 21)))
        ols = {r["seed"]: float(r["test_mse"]) for r in splits if r["model"] == "OLS"}
        self.assertEqual([round(math.sqrt(f(ols.values()))) for f in (min, max)], [802, 1478])
        for row in summary:
            model = row["model"]
            data = [r for r in splits if r["model"] == model]
            mse = [float(r["test_mse"]) for r in data]
            diffs = [100 * (float(r["test_mse"]) / ols[r["seed"]] - 1) for r in data]
            self.assertAlmostEqual(float(row["mean_delta_vs_ols_pct"]), mean(diffs), places=5)
            self.assertAlmostEqual(float(row["median_top10_sse_pct"]),
                                   median(float(r["top10_sse_pct"]) for r in data), places=5)
            for key, fn in [("mean_mse", mean), ("min_mse", min), ("max_mse", max)]:
                self.assertAlmostEqual(float(row[key]), fn(mse), delta=0.00001)
            if model in ("Ridge", "Lasso"):
                n_boundary = sum(float(r["alpha"]) == 1e-6 for r in data)
                self.assertEqual(n_boundary, {"Ridge": 15, "Lasso": 9}[model])
                self.assertTrue(all(float(r["original_alpha"]) >= 0.01 for r in data))

    def test_bootstrap_matches_enumeration(self):
        # Three artificial calls. Enumerate all 27 possible ordered resamples.
        draws = list(itertools.product([-2, 0, 1], repeat=3))
        pmf = distribution([1, 0, 1, 1, 0])
        self.assertEqual(len(pmf), 13)
        for i, probability in enumerate(pmf):
            exact = sum(sum(draw) == i - 6 for draw in draws) / len(draws)
            self.assertAlmostEqual(probability, exact)

    def test_paired_errors(self):
        results = summarize(ROOT / "speech/results/paired_counts.csv")
        saved = records("speech/results/comparisons.csv")
        self.assertEqual([{k: str(v) for k, v in r.items()} for r in results], saved)
        self.assertEqual([(r["ref_wrong"], r["alt_wrong"]) for r in results],
                         [(58, 85), (85, 103), (58, 240)])
        self.assertEqual([r["delta_pp"] for r in results], [3.375, 2.25, 22.75])
        for r in results:
            self.assertLessEqual(r["lower_pp"], r["delta_pp"])
            self.assertLessEqual(r["delta_pp"], r["upper_pp"])

    def test_one_se(self):
        selection = records("speech/results/selection.csv")
        self.assertCountEqual([r["model"] for r in selection],
                              ["full_15s", "full_3s", "no_mean_3s", "bands_15s"])
        for row in selection:
            self.assertLessEqual(float(row["C_1se"]), float(row["C_min"]))
            extra = int(row["cv_wrong_1se"]) - int(row["cv_wrong_min"])
            self.assertGreaterEqual(extra, 0)
            self.assertLessEqual(extra, float(row["se_at_min"]) * int(row["cv_rows"]))


if __name__ == "__main__":
    unittest.main()
