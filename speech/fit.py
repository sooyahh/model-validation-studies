"""Re-fit the four role classifiers using authorized, local feature tables."""

import argparse
import csv
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


BASE = [
    "rms_mean", "rms_std", "zcr_mean", "spectral_centroid_mean",
    "spectral_rolloff_mean", "spectral_bandwidth_mean", "spectral_flatness_mean",
    "silence_ratio_abs_le_0_01",
]
MEAN = [f"mfcc_mean_{i}" for i in range(20)]
STD = [f"mfcc_std_{i}" for i in range(20)]
FULL = BASE + MEAN + STD
FEATURES = {
    "full_15s": FULL,
    "full_3s": ["l3_" + x for x in FULL],
    "no_mean_3s": ["l3_" + x for x in BASE + STD],
    "bands_15s": ["energy_ratio_le300", "energy_ratio_ge3400", "energy_ratio_300_3400"],
}
PAIRS = [
    ("full_15s", "full_3s"),
    ("full_3s", "no_mean_3s"),
    ("full_15s", "bands_15s"),
]
GRID = np.logspace(-4, 4, 33)
SEED = 42


def read_split(inputs, split, n_calls, raw=False):
    columns = sorted(set().union(*FEATURES.values()))
    if raw:
        from extract import extract_split
        # Preserve the original CSV parsing precision without writing individual rows.
        path = StringIO(extract_split(inputs, split).to_csv(index=False))
    else:
        path = inputs / ("features_v2_train.csv" if split == "Training" else "features_v2_test.csv")
    df = pd.read_csv(path, usecols=["split", "stem", "speaker", *columns],
                     dtype={"stem": str})
    if len(df) != n_calls * 2 or not df["split"].eq(split).all():
        raise ValueError(f"Expected {n_calls} pairs from {split}")
    if (df["stem"].isna().any() or df["stem"].str.strip().eq("").any()
            or df["stem"].nunique() != n_calls or not df["speaker"].isin([0, 1]).all()
            or df.duplicated(["stem", "speaker"]).any()):
        raise ValueError("Each call must have exactly one row per role")
    if not np.isfinite(df[columns].to_numpy(dtype=float)).all():
        raise ValueError("Missing or non-finite features")
    return df.sort_values(["stem", "speaker"]).reset_index(drop=True)


def model(c):
    return make_pipeline(StandardScaler(), LogisticRegression(
        l1_ratio=1.0, solver="liblinear", C=c, max_iter=10000, random_state=SEED
    ))


def select_c(x, y, folds):
    """All folds have 100 calls. Break ties in favor of stronger regularization."""
    losses = np.empty((len(GRID), len(folds)), dtype=int)
    for i, c in enumerate(GRID):
        for j, (train, held) in enumerate(folds):
            fit = model(c).fit(x[train], y[train])
            losses[i, j] = np.count_nonzero(fit.predict(x[held]) != y[held])
    totals = losses.sum(axis=1)
    best = totals.argmin()
    sizes = np.array([len(held) for _, held in folds])
    se = (losses[best] / sizes).std(ddof=1) / np.sqrt(len(folds))
    limit = totals[best] + se * len(y)
    chosen = np.flatnonzero(totals <= limit + 1e-9)[0]
    return GRID[chosen], GRID[best], totals[chosen], totals[best], se


def run(inputs, output, raw=False):
    train = read_split(inputs, "Training", 1000, raw)
    y = train["speaker"].to_numpy()
    cv = GroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    folds = list(cv.split(train, y, groups=train["stem"]))
    fits, selection = {}, []
    for name, cols in FEATURES.items():
        x = train[cols].to_numpy()
        c, best, wrong, minimum, se = select_c(x, y, folds)
        fits[name] = model(c).fit(x, y)
        selection.append([name, len(cols), f"{c:.10g}", f"{best:.10g}", wrong,
                          minimum, len(train), f"{se:.9f}"])
        print(f"{name}   C={c:.5g}   CV errors={wrong}/{len(train)}", flush=True)

    # Read validation data only after all hyperparameters are fixed.
    test = read_split(inputs, "Validation", 400, raw)
    if train["stem"].isin(test["stem"]).any():
        raise ValueError("Call IDs overlap between training and validation")
    errors = {}
    for name, cols in FEATURES.items():
        predictions = fits[name].predict(test[cols].to_numpy())
        wrong = test["speaker"].ne(predictions)
        errors[name] = wrong.groupby(test["stem"], sort=True).sum().to_numpy(dtype=int)

    output.mkdir(parents=True, exist_ok=True)
    with (output / "selection.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["model", "features", "C_1se", "C_min", "cv_wrong_1se",
                         "cv_wrong_min", "cv_rows", "se_at_min"])
        writer.writerows(selection)
    with (output / "paired_counts.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["reference", "alternative", "ref_errors", "alt_0", "alt_1", "alt_2"])
        for ref, alt in PAIRS:
            table = np.zeros((3, 3), dtype=int)
            np.add.at(table, (errors[ref], errors[alt]), 1)
            for k, row in enumerate(table):
                writer.writerow([ref, alt, k, *row])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="Local directory with feature CSVs or raw splits")
    parser.add_argument("--raw", action="store_true", help="Use authorized JSON and WAV files")
    parser.add_argument("--out", type=Path, default=Path("build/speech"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.inputs, args.out, args.raw)
