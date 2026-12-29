"""Audit the fresh-call ranking experiment and padded-input feature sums."""
import csv
from itertools import product
from pathlib import Path
import unittest


BASE = Path(__file__).resolve().parents[1] / "speech" / "results"
MODELS = ("raw", "mixed", "expanded")
PRIMARY = ("raw", "band", "upper3000", "order2", "gain", "silence")
RULES = ("threshold", "within_call")


def rows(stem):
    with (BASE / (stem + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class PairCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = rows("pair_check")
        cls.recs = {(r["model"], r["condition"], r["rule"]): r for r in cls.table}

    def test_one_of_each_role(self):
        self.assertCountEqual(self.recs.keys(), list(product(MODELS, (*PRIMARY, "short"), RULES)))
        self.assertEqual(len(self.recs), len(self.table))
        self.assertEqual(len({r["calls"] for r in self.table}), 1)
        for (model, key, rule), r in self.recs.items():
            n = int(r["calls"])
            self.assertTrue(0 < n <= int(r["candidates"]) == 2000)
            self.assertEqual(int(r["primary"]), int(key in PRIMARY))
            d, c = int(r["dispatcher_wrong"]), int(r["caller_wrong"])
            self.assertTrue(0 <= d <= n and 0 <= c <= n)
            self.assertEqual(d + c, int(r["wrong"]))
            self.assertAlmostEqual(float(r["error_pct"]), 50 * (d + c) / n)
            if rule == "within_call":
                self.assertEqual(d, c)
                self.assertEqual(r["mean_logit"], self.recs[model, key, "threshold"]["mean_logit"])

    def test_paired_maxima_and_differences(self):
        results = rows("pair_deltas")
        keys = []
        for r in results:
            model, metric = r["model"], r["metric"]
            key = r["reference_input"] if r["worst"] == "0" else "max"
            keys.append((model, key, metric))
            self.assertEqual((r["reference"], r["alternative"]), RULES)
            field = "wrong" if metric == "overall" else "caller_wrong"
            n = int(r["calls"])
            denominator = (2 if metric == "overall" else 1) * n
            self.assertEqual(denominator, int(r["denominator"]))
            for side, short, rule in zip(("reference", "alternative"), ("ref", "alt"), RULES):
                selected = key if key != "max" else max(
                    PRIMARY, key=lambda k: int(self.recs[model, k, rule][field]))
                ref = self.recs[model, selected, rule]
                self.assertEqual(r[side + "_input"], selected)
                self.assertEqual(r[short + "_wrong"], ref[field])
                self.assertEqual(n, int(ref["calls"]))
            gap = int(r["alt_wrong"]) - int(r["ref_wrong"])
            self.assertAlmostEqual(float(r["delta_pp"]), gap * 100 / denominator, delta=5.1e-7)
            self.assertTrue(-100 <= float(r["lower_pp"]) <= float(r["upper_pp"]) <= 100)
            self.assertEqual((int(r["draws"]), int(r["seed"])), (10000, 1192026))
        self.assertCountEqual(keys, product(MODELS, (*PRIMARY, "max"), ("overall", "caller")))

    def test_padding_reconstruction(self):
        effects = rows("padding_effect")
        base = {r["feature"]: r for r in rows("attribution_features")
                if (r["cohort"], r["condition"], r["role"]) == ("final", "band", "all")}
        for model in MODELS:
            subset = [r for r in effects if r["model"] == model]
            self.assertCountEqual([r["feature"] for r in subset], base.keys())
            total = 0.0
            for r in subset:
                beta, dz = float(r["coefficient"]), float(r["mean_delta_z"])
                self.assertEqual(r["block"], base[r["feature"]]["block"])
                self.assertAlmostEqual(float(r["mean_delta_logit"]), beta * dz,
                                       delta=1e-9 * (1 + abs(beta) + abs(dz)))
                if model == "raw":
                    self.assertAlmostEqual(beta, float(base[r["feature"]]["coefficient"]))
                total += float(r["mean_delta_logit"])
            short, padded = [self.recs[model, k, "threshold"] for k in ("short", "silence")]
            expected = float(padded["mean_logit"]) - float(short["mean_logit"])
            self.assertAlmostEqual(total, expected, delta=3e-8)
