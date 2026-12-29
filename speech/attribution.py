"""Aggregate paired logit shifts and raw-trained block exclusion experiments.

Input arrays share FULL column order and adjacent dispatcher/caller rows.
High-pass removes low frequencies, low-pass removes high frequencies. Each
contrast uses the raw signal as reference. Filter effects need not add up.
"""

import numpy as np
from sklearn.metrics import roc_auc_score

from conditions import C
from fit import BASE, FULL, MEAN, STD, model


FILTERS = ("band", "highpass", "lowpass")
BLOCKS = {"base": BASE, "mfcc_mean": MEAN, "mfcc_std": STD}
OMIT = {"none": [], **BLOCKS, "mfcc_all": MEAN + STD}
ROLES = {"all": slice(None), "dispatcher": slice(0, None, 2), "caller": slice(1, None, 2)}


def _check(views):
    n = len(views["raw"])
    if n == 0 or n % 2:
        raise ValueError("Expected complete dispatcher/caller pairs")
    for key in ("raw", *FILTERS):
        if views[key].shape != (n, len(FULL)) or not np.isfinite(views[key]).all():
            raise ValueError(f"Invalid or unmatched {key} feature matrix")
    return np.tile([0, 1], n // 2)


def _rounded(value):
    return round(float(value), 10)


def _decompose(fit, views, cohort):
    scaler, classifier = fit[0], fit[1]
    beta = classifier.coef_[0]
    raw = scaler.transform(views["raw"]).astype(float, copy=False)
    raw_score = fit.decision_function(views["raw"])
    blocks, features = [], []
    for condition in FILTERS:
        # Both views use the same fitted scaler. The intercept cancels.
        delta_z = scaler.transform(views[condition]) - raw
        contributions = delta_z * beta
        change = fit.decision_function(views[condition]) - raw_score
        sums = {name: contributions[:, [FULL.index(f) for f in names]].sum(axis=1)
                for name, names in BLOCKS.items()}
        # Check every role row before averaging. Never log a residual vector.
        if not np.allclose(sum(sums.values()), change, atol=1e-8, rtol=1e-8):
            raise AssertionError("Block contributions do not recover score changes")
        for role, rows in ROLES.items():
            keys = dict(cohort=cohort, condition=condition, role=role)
            for block, values in {**sums, "total": change}.items():
                # Take the absolute value AFTER summing the signed block terms.
                blocks.append(dict(**keys, block=block,
                                   mean_delta_logit=_rounded(values[rows].mean()),
                                   mean_abs_delta_logit=_rounded(np.abs(values[rows]).mean())))
            for block, names in BLOCKS.items():
                for name in names:
                    j = FULL.index(name)
                    features.append(dict(
                        **keys, feature=name, block=block, coefficient=_rounded(beta[j]),
                        mean_delta_z=_rounded(delta_z[rows, j].mean()),
                        mean_delta_logit=_rounded(contributions[rows, j].mean())
                    ))
    return blocks, features


def _metrics(score, y, offset):
    """One training-derived constant moves the cutoff but preserves both rankings."""
    centered = score - offset
    dispatcher, caller = centered.reshape(-1, 2).T
    d = int(np.count_nonzero(dispatcher > 0))
    c = int(np.count_nonzero(caller <= 0))
    margin = score[1::2] - score[0::2]
    # Within-call comparison gives half credit to ties, like the pooled AUC.
    ordered = (margin > 0).mean() + 0.5 * (margin == 0).mean()
    n = len(margin)
    return dict(
        offset=_rounded(offset), dispatcher_wrong=d, caller_wrong=c, wrong=d + c,
        error_pct=_rounded(50 * (d + c) / n), dispatcher_error_pct=_rounded(100 * d / n),
        caller_error_pct=_rounded(100 * c / n), auc=_rounded(roc_auc_score(y, score)),
        mean_logit=_rounded(centered.mean()), dispatcher_mean_logit=_rounded(dispatcher.mean()),
        caller_mean_logit=_rounded(caller.mean()), mean_pair_margin=_rounded(margin.mean()),
        pair_order_pct=_rounded(100 * ordered)
    )


def analyze(train, test, cohort):
    """Return only aggregate CSV records. Fit each specification on raw training data."""
    if cohort not in ("dev", "final"):
        raise ValueError("Expected dev or final cohort")
    y_train, y_test = _check(train), _check(test)
    refits = []
    for omitted, excluded in OMIT.items():
        cols = [j for j, name in enumerate(FULL) if name not in excluded]
        keep = slice(None) if not excluded else cols
        x = train["raw"][:, keep]
        fit = model(C).fit(x, y_train)
        if omitted == "none":
            blocks, features = _decompose(fit, test, cohort)
        baseline = fit.decision_function(x)
        for condition in ("raw", *FILTERS):
            offsets = [0.0]
            if condition != "raw":
                filtered = fit.decision_function(train[condition][:, keep])
                offsets.append((filtered - baseline).mean())
            scores = fit.decision_function(test[condition][:, keep])
            for recentered, offset in enumerate(offsets):
                refits.append(dict(
                    cohort=cohort, omitted=omitted, condition=condition, recentered=recentered,
                    n_features=len(cols), train_calls=len(y_train) // 2, test_calls=len(y_test) // 2,
                    **_metrics(scores, y_test, offset)
                ))
    return {"attribution_blocks": blocks, "attribution_features": features,
            "attribution_refits": refits}
