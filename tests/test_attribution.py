"""Verify the public score decomposition using only the aggregate CSVs."""

import csv
from itertools import product
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1] / "speech" / "results"
COHORTS = ("dev", "final")
FILTERS = ("band", "highpass", "lowpass")
ROLES = {"all": "mean_logit", "dispatcher": "dispatcher_mean_logit",
         "caller": "caller_mean_logit"}
BLOCKS = {
    "base": ("rms_mean", "rms_std", "zcr_mean", "spectral_centroid_mean",
             "spectral_rolloff_mean", "spectral_bandwidth_mean", "spectral_flatness_mean",
             "silence_ratio_abs_le_0_01"),
    "mfcc_mean": tuple(f"mfcc_mean_{i}" for i in range(20)),
    "mfcc_std": tuple(f"mfcc_std_{i}" for i in range(20)),
}
RETAINED = {"none": 48, "base": 40, "mfcc_mean": 28, "mfcc_std": 28, "mfcc_all": 8}


def indexed(stem, *keys):
    with (ROOT / (stem + ".csv")).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    lookup = {tuple(r[k] for k in keys): r for r in rows}
    if len(rows) != len(lookup):
        raise AssertionError(f"Duplicate keys in {stem}")
    return lookup


class Attribution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        key = ("cohort", "condition", "role")
        cls.features = indexed("attribution_features", *key, "feature")
        cls.blocks = indexed("attribution_blocks", *key, "block")
        cls.mel = indexed("mel_effects", "cohort", "role", "region")
        cls.refits = indexed("attribution_refits", "cohort", "omitted", "condition", "recentered")
        cls.study = indexed("study_scores", "cohort", "condition", "method")

    def test_signed_contributions_recover_unadjusted_scores(self):
        self.assertEqual(len(self.features), 2 * 3 * 3 * 48)
        self.assertEqual(len(self.blocks), 2 * 3 * 3 * 4)
        for cohort, condition, role in product(COHORTS, FILTERS, ROLES):
            key = cohort, condition, role
            total = 0.0
            for block, names in BLOCKS.items():
                subtotal = 0.0
                for name in names:
                    row = self.features[key + (name,)]
                    self.assertEqual(row["block"], block)
                    baseline = self.features["dev", "band", "all", name]
                    self.assertEqual(row["coefficient"], baseline["coefficient"])
                    beta, dz = float(row["coefficient"]), float(row["mean_delta_z"])
                    effect = float(row["mean_delta_logit"])
                    # The published factors are rounded separately to ten decimals.
                    self.assertAlmostEqual(effect, beta * dz, delta=1e-10 * (1 + abs(beta) + abs(dz)))
                    subtotal += effect
                record = self.blocks[key + (block,)]
                self.assertAlmostEqual(subtotal, float(record["mean_delta_logit"]), delta=2e-9)
                self.assertGreaterEqual(float(record["mean_abs_delta_logit"]) + 2e-9, abs(subtotal))
                total += subtotal
            self.assertAlmostEqual(total, float(self.blocks[key + ("total",)]["mean_delta_logit"]),
                                   delta=4e-9)
            metric = ROLES[role]
            raw = float(self.study[cohort, "raw", "raw"][metric])
            transformed = float(self.study[cohort, condition, "raw"][metric])
            self.assertAlmostEqual(total, transformed - raw, delta=1e-8)

    def test_mel_projection_recovers_only_mfcc_means(self):
        # Peak FFT bins of the 128 triangular filters at an 8 kHz sample rate.
        regions = {"below300": 24, "middle": 95, "above3400": 9}
        self.assertEqual(len(self.mel), len(COHORTS) * len(ROLES) * len(regions))
        for cohort, role in product(COHORTS, ROLES):
            effect = 0.0
            for region, channels in regions.items():
                record = self.mel[cohort, role, region]
                self.assertEqual(int(record["channels"]), channels)
                effect += float(record["mean_delta_logit"])
                if role == "all":
                    for col in ("mean_db_change", "mean_delta_logit"):
                        avg = sum(float(self.mel[cohort, r, region][col])
                                  for r in ("dispatcher", "caller")) / 2
                        self.assertAlmostEqual(float(record[col]), avg, delta=2e-8)
            block = self.blocks[cohort, "band", role, "mfcc_mean"]
            # The original feature vectors pass through float32 before scaling.
            self.assertAlmostEqual(effect, float(block["mean_delta_logit"]), delta=1e-4)

    def test_refit_role_counts_and_study_parity(self):
        self.assertEqual(len(self.refits), 2 * 5 * 7)
        for cohort, omitted, condition in product(COHORTS, RETAINED, ("raw", *FILTERS)):
            for flag in (("0",) if condition == "raw" else ("0", "1")):
                r = self.refits[cohort, omitted, condition, flag]
                s = self.study[cohort, condition, "raw" if flag == "0" else "centered"]
                self.assertEqual(int(r["n_features"]), RETAINED[omitted])
                self.assertEqual(int(r["train_calls"]), 999)
                n = int(r["test_calls"])
                self.assertEqual(n, int(s["calls"]))
                d, c = int(r["dispatcher_wrong"]), int(r["caller_wrong"])
                self.assertTrue(0 <= d <= n and 0 <= c <= n)
                self.assertEqual(int(r["wrong"]), d + c)
                self.assertAlmostEqual(float(r["error_pct"]), 50 * (d + c) / n)
                self.assertAlmostEqual(float(r["dispatcher_error_pct"]), 100 * d / n)
                self.assertAlmostEqual(float(r["caller_error_pct"]), 100 * c / n)
                self.assertTrue(0 <= float(r["auc"]) <= 1)
                self.assertTrue(0 <= float(r["pair_order_pct"]) <= 100)
                a, b = float(r["dispatcher_mean_logit"]), float(r["caller_mean_logit"])
                self.assertAlmostEqual(float(r["mean_logit"]), (a + b) / 2)
                self.assertAlmostEqual(float(r["mean_pair_margin"]), b - a)
                if omitted == "none":
                    for field in ("offset", "wrong", "dispatcher_wrong", "caller_wrong",
                                  "auc", "mean_pair_margin", "pair_order_pct", *ROLES.values()):
                        self.assertAlmostEqual(float(r[field]), float(s[field]), delta=1e-8)

    def test_recentering_is_one_shared_offset(self):
        for cohort, omitted, condition in product(COHORTS, RETAINED, FILTERS):
            before = self.refits[cohort, omitted, condition, "0"]
            after = self.refits[cohort, omitted, condition, "1"]
            self.assertEqual(float(before["offset"]), 0)
            self.assertEqual(after["offset"], self.refits["dev", omitted, condition, "1"]["offset"])
            for field in ROLES.values():
                shifted = float(before[field]) - float(after["offset"])
                self.assertAlmostEqual(float(after[field]), shifted, delta=2e-9)
            for field in ("auc", "mean_pair_margin", "pair_order_pct"):
                self.assertEqual(after[field], before[field])
