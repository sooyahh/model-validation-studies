"""Check model, split and predictor availability effects in the ISLP College data."""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from ISLP import load_data
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


RESULTS = Path(__file__).resolve().parent / "results"
LOWER_GRID = np.logspace(-6, -2, 41)[:-1]  # 0.01 is already in the original grid.
SEEDS = range(1, 21)


def load_college():
    data = load_data("College")
    if data.shape != (777, 18) or data.isna().any().any():
        raise ValueError("Unexpected College data dimensions or missing values")
    y = data.pop("Apps").to_numpy(dtype=float)
    data["Private"] = (data["Private"] == "Yes").astype(int)
    return data.astype(float), y


def holdout_indices(n, seed):
    return train_test_split(np.arange(n), test_size=0.3, random_state=seed)


def models(n_features):
    components = range(1, n_features + 1)
    return {
        "OLS": (lambda _: LinearRegression(), [None]),
        "Ridge": (lambda a: Ridge(alpha=a), np.r_[LOWER_GRID, np.logspace(-2, 5, 200)]),
        "Lasso": (lambda a: Lasso(alpha=a, max_iter=1_000_000),
                  np.r_[LOWER_GRID, np.logspace(-2, 4, 200)]),
        "PCR": (lambda m: make_pipeline(PCA(n_components=m), LinearRegression()), components),
        "PLS": (lambda m: PLSRegression(n_components=m, scale=False), components),
    }


def scaled_split(x, y, train, test):
    scaler = StandardScaler().fit(x[train])
    return scaler.transform(x[train]), y[train], scaler.transform(x[test]), y[test]


def errors(estimator, train_x, train_y, test_x, test_y):
    predicted = estimator.fit(train_x, train_y).predict(test_x).ravel()
    return (predicted - test_y) ** 2


def evaluate(x, y, seed):
    train, test = holdout_indices(len(y), seed)
    cv = KFold(n_splits=10, shuffle=True, random_state=seed)
    # Cache transformations shared by all candidates, always fitted within each fold.
    folds = [scaled_split(x, y, train[a], train[b]) for a, b in cv.split(train)]
    holdout = scaled_split(x, y, train, test)
    rows = []
    for name, (build, grid) in models(x.shape[1]).items():
        scores = np.array([np.mean([errors(build(p), *f).mean() for f in folds]) for p in grid])
        if not np.isfinite(scores).all():
            raise ValueError(f"Non-finite score for {name} on split {seed}")
        best = scores.argmin()
        # Record the original grid choice for comparison. Only the full grid drives the fit.
        original = None
        if name in {"Ridge", "Lasso"}:
            start = len(LOWER_GRID)
            original = grid[start + scores[start:].argmin()]
        param = grid[best]
        squared = errors(build(param), *holdout)
        rows.append({
            "seed": seed, "model": name, "original_alpha": original,
            "alpha": param if original is not None else None,
            "components": param if name in {"PCR", "PLS"} else None,
            "cv_mse": scores[best], "test_mse": squared.mean(),
            "top10_sse_pct": 100 * np.sort(squared)[-10:].sum() / squared.sum(),
        })
    return rows


def summarize(results):
    mse = results.pivot(index="seed", columns="model", values="test_mse")
    relative = 100 * (mse.div(mse["OLS"], axis="index") - 1)
    return pd.DataFrame({
        "mean_mse": mse.mean(), "min_mse": mse.min(), "max_mse": mse.max(),
        "mean_delta_vs_ols_pct": relative.mean(),
        "median_top10_sse_pct": results.groupby("model")["top10_sse_pct"].median(),
    }).reindex(results["model"].unique())


def availability(data, y):
    """Refit OLS on nested predictor sets with exactly the original holdouts."""
    no_counts = data.drop(columns=["Accept", "Enroll"])
    no_class = no_counts.drop(columns=["Top10perc", "Top25perc"])
    no_size = no_class.drop(columns=["F.Undergrad", "P.Undergrad", "S.F.Ratio"])
    scenarios = {
        "full": data,
        "no_counts": no_counts,
        "no_entering_class": no_class,
        "no_enrollment_size": no_size,
        "type_and_fees": data[["Private", "Outstate", "Room.Board"]],
        "type_only": data[["Private"]],
    }
    rows = []
    for seed in SEEDS:
        train, test = holdout_indices(len(y), seed)
        for name, frame in scenarios.items():
            split = scaled_split(frame.to_numpy(), y, train, test)
            squared = errors(LinearRegression(), *split)
            rows.append({
                "seed": seed, "scenario": name, "n_features": frame.shape[1],
                "n_train": len(train), "n_test": len(test),
                "mae": np.sqrt(squared).mean(), "rmse": np.sqrt(squared.mean()),
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--availability-only", action="store_true",
                        help="Skip the five-model comparison and run the OLS sensitivity check.")
    args = parser.parse_args()
    warnings.filterwarnings("error", category=ConvergenceWarning)
    data, y = load_college()
    RESULTS.mkdir(exist_ok=True)
    timing = availability(data, y)
    timing.to_csv(RESULTS / "availability.csv", index=False, float_format="%.6f", lineterminator="\n")
    print(timing.groupby("scenario", sort=False)[["mae", "rmse"]].mean().round(3).to_string())
    if args.availability_only:
        return

    x = data.to_numpy()
    rows = []
    for seed in SEEDS:
        rows.extend(evaluate(x, y, seed))
        print(f"Split {seed}/20", flush=True)
    results = pd.DataFrame(rows)
    summary = summarize(results)
    results.to_csv(RESULTS / "splits.csv", index=False, float_format="%.12g", lineterminator="\n")
    summary.to_csv(RESULTS / "summary.csv", float_format="%.6f", lineterminator="\n")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
