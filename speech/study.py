"""Run the 119 transfer study locally. Only aggregate tables leave memory."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from attribution import analyze, _metrics
from conditions import C, SR
from extract import _DCT, N_FFT
from fit import FULL, MEAN, model
from paired import compare
from study_data import BANK, DIAGNOSTIC, EXPANDED, MIX, PRIMARY, load_cohorts


METHODS = ("raw", "mixed", "expanded", "centered", "matched")


def fit_views(train, views):
    x = np.vstack([train[k] for k in views])
    y = np.tile([0, 1], len(x) // 2)
    # All views occur equally often, so ordinary scaling weights them equally.
    # Keep the total weight in the logistic loss fixed as more views are added.
    weights = np.full(len(x), 1.0 / len(views))
    return model(C).fit(x, y, logisticregression__sample_weight=weights)


def fit_models(train):
    if "silence" in train or "short" in train:
        raise ValueError("No padded or shortened clips may enter training")
    singles = {key: fit_views(train, [key]) for key in (*EXPANDED, "highpass", "lowpass")}
    raw = singles["raw"]
    original = raw.decision_function(train["raw"])
    offsets = {k: (raw.decision_function(train[k]) - original).mean() for k in singles}
    universal = {"raw": raw, "mixed": fit_views(train, MIX),
                 "expanded": fit_views(train, EXPANDED)}
    return universal, singles, offsets


def evaluate(fits, test, cohort):
    universal, singles, offsets = fits
    y = np.tile([0, 1], len(test["raw"]) // 2)
    rows, errors = [], {}
    for key in (*PRIMARY, *DIAGNOSTIC):
        # Known front end, unknown padding. A band-only reference is used
        # for silence and its short control. No offsets estimated on test.
        source = key if key in singles else "band"
        scores = {k: (fit.decision_function(test[key]), 0.0) for k, fit in universal.items()}
        scores["centered"] = (scores["raw"][0], offsets[source])
        scores["matched"] = (singles[source].decision_function(test[key]), 0.0)
        for method, (z, offset) in scores.items():
            error = ((z > offset) != y).reshape(-1, 2)
            errors[method, key] = error
            summary = _metrics(z, y, offset)
            if summary["wrong"] != error.sum():
                raise AssertionError("Score and decision mismatch")
            rows.append(dict(cohort=cohort, condition=key, method=method, calls=len(error),
                             primary=int(key in PRIMARY),
                             adaptation=source if method in ("centered", "matched") else "none",
                             **summary))
    return rows, errors


def mel_attribution(raw, test, cohort):
    """Project just the MFCC mean part of the linear score back to log mel channels."""
    columns = [FULL.index(name) for name in MEAN]
    weights = raw[1].coef_[0][columns] / raw[0].scale_[columns]
    effects = test["mel_delta"] * (_DCT.T @ weights)
    expected = (test["band"][:, columns] - test["raw"][:, columns]) @ weights
    # The original 48 features pass through float32 before scaling.
    if not np.allclose(effects.sum(axis=1), expected, rtol=1e-5, atol=1e-4):
        raise AssertionError("Mel projection does not recover MFCC mean effects")
    peak = np.fft.rfftfreq(N_FFT, 1 / SR)[BANK.argmax(axis=1)]
    out = []
    for label, mask in [("below300", peak < 300), ("middle", (peak >= 300) & (peak <= 3400)),
                        ("above3400", peak > 3400)]:
        for role, idx in [("all", slice(None)), ("dispatcher", slice(0, None, 2)),
                          ("caller", slice(1, None, 2))]:
            change = test["mel_delta"][idx][:, mask]
            contribution = effects[idx][:, mask].sum(axis=1)
            out.append(dict(cohort=cohort, role=role, region=label, channels=int(mask.sum()),
                            mean_db_change=round(change.mean(), 8),
                            mean_delta_logit=round(contribution.mean(), 8)))
    return out


def analyze_all(data, counts, out):
    fits = fit_models(data["train"])
    tables = defaultdict(list)
    tables["study_cohorts"] = counts
    for cohort in ("dev", "final"):
        test = data[cohort]
        scores, errors = evaluate(fits, test, cohort)
        tables["study_scores"].extend(scores)
        tables["mel_effects"].extend(mel_attribution(fits[0]["raw"], test, cohort))
        for name, rows in analyze(data["train"], test, cohort).items():
            tables[name].extend(rows)
        for name, rows in compare(errors, cohort, PRIMARY, METHODS).items():
            tables[name].extend(rows)
        # Compare the same 2.25 s of speech with and without a zero tail.
        # The comparison of interest here is between inputs within a method.
        # Swap keys so that compare resamples whole calls across those inputs.
        swapped = {(k, m): errors[m, k] for m in METHODS[:3] for k in ("band", "short", "silence")}
        control = compare(swapped, cohort, METHODS[:3], ("band", "short", "silence"))
        for row in control["paired_conditions"]:
            row["method"] = row.pop("condition")
            tables["silence_pairs"].append(row)
        print(f"Completed {cohort} comparisons", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (out / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Local AI-Hub root containing Training/")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("build/study"))
    args = parser.parse_args()
    with threadpool_limits(1):
        datasets, counts = load_cohorts(args.root, args.workers)
        analyze_all(datasets, counts, args.out)
