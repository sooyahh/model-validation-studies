"""Paired call-level bootstrap for fixed classifiers under input changes."""

from itertools import combinations

import numpy as np


SEED = 1192026


def _call_counts(errors, methods, conditions):
    """Return calls x methods x conditions x metrics (both roles, caller)."""
    arrays = []
    for method in methods:
        for condition in conditions:
            x = np.asarray(errors[method, condition])
            if x.ndim != 2 or x.shape[1] != 2 or not len(x):
                raise ValueError("Expected nonempty (calls, 2) arrays in dispatcher, caller order")
            if arrays and x.shape != arrays[0].shape:
                raise ValueError("Methods and conditions must use the same calls in the same order")
            if x.dtype.kind != "b" and not np.isin(x, [0, 1]).all():
                raise ValueError("Each error flag must be boolean or 0/1")
            arrays.append(x)
    counts = np.stack(arrays, axis=1).astype(np.int8)
    counts[:, :, 0] += counts[:, :, 1]
    return counts.reshape(len(counts), len(methods), len(conditions), 2)


def _bootstrap(counts, draws):
    # Identical *joint* call outcomes are exchangeable. Drawing their frequencies
    # is equivalent to sampling whole calls with replacement, for all models,
    # conditions and roles together. Sorting patterns also removes row-order effects.
    n = len(counts)
    patterns, freq = np.unique(counts.reshape(n, -1), axis=0, return_counts=True)
    rng = np.random.default_rng(SEED)
    probs = freq / n
    batch = max(1, min(1024, 16 * 1024**2 // (8 * len(freq))))
    totals = np.empty((draws, patterns.shape[1]), dtype=np.int64)
    outcomes = patterns.astype(np.int64)
    for start in range(0, draws, batch):
        block = totals[start:start + batch]
        weights = rng.multinomial(n, probs, size=len(block))
        block[:] = weights @ outcomes
    return totals.reshape(draws, *counts.shape[1:])


def compare(errors, cohort, conditions, methods, draws=10000):
    """Return pairwise worst-case and fixed-condition error differences.

    errors[method, condition] must align the same calls on every row and contain
    [dispatcher_wrong, caller_wrong]. Method order sets the sign (later minus
    earlier). The first listed condition labels a tied maximum. Each bootstrap
    replicate recomputes its own maximum separately for each method and metric.
    """
    conditions, methods = tuple(conditions), tuple(methods)
    if not conditions or len(methods) < 2 or not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError("Need conditions, at least two methods and a positive integer draw count")
    if len(set(conditions)) != len(conditions) or len(set(methods)) != len(methods):
        raise ValueError("Duplicate method or condition")

    counts = _call_counts(errors, methods, conditions)
    n = len(counts)
    observed = counts.sum(axis=0, dtype=np.int64)
    sampled = _bootstrap(counts, draws)
    worst = observed.max(axis=1)
    worst_idx = observed.argmax(axis=1)
    sampled_worst = sampled.max(axis=2)
    rows, maxima = [], []

    def record(a, b, metric, ref, alt, diffs):
        denominator = 2 * n if metric == "overall" else n
        lower, upper = np.percentile(diffs, [2.5, 97.5], method="linear")

        def pct(x):
            return round(100 * float(x) / denominator, 6)

        return dict(cohort=cohort, reference=methods[a], alternative=methods[b], metric=metric,
                    calls=n, denominator=denominator, ref_wrong=int(ref), alt_wrong=int(alt),
                    ref_error_pct=pct(ref), alt_error_pct=pct(alt), delta_pp=pct(alt - ref),
                    lower_pp=pct(lower), upper_pp=pct(upper), draws=int(draws), seed=SEED)

    for a, b in combinations(range(len(methods)), 2):
        for m, metric in enumerate(("overall", "caller")):
            comparison = record(a, b, metric, worst[a, m], worst[b, m],
                                sampled_worst[:, b, m] - sampled_worst[:, a, m])
            maxima.append(dict(**comparison, ref_condition=conditions[worst_idx[a, m]],
                               alt_condition=conditions[worst_idx[b, m]]))
            for j, condition in enumerate(conditions):
                comparison = record(a, b, metric, observed[a, j, m], observed[b, j, m],
                                    sampled[:, b, j, m] - sampled[:, a, j, m])
                delta = counts[:, b, j, m] - counts[:, a, j, m]
                freq = np.bincount(delta + 2, minlength=5).tolist()
                rows.append(dict(**comparison, condition=condition, minus_2=freq[0], minus_1=freq[1],
                                 equal=freq[2], plus_1=freq[3], plus_2=freq[4]))
    return {"paired_worst": maxima, "paired_conditions": rows}
