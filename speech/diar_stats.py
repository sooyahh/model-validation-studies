"""Aggregate timeline.tally counts and bootstrap paired role errors by call."""

import numpy as np


RULES = ("threshold", "relative", "first", "median_threshold", "median_relative",
         "raw_threshold", "raw_relative",
         "band_threshold", "band_relative", "pad_threshold", "pad_relative")
SEED = 1192026
BASE = ("n_samples", "reference", "reference_0", "reference_1", "overlap", "nonspeech",
        "false_alarm", "missed", "missed_0", "missed_1", "detected_0", "detected_1",
        "confusion", "mapping_tie", "mapping_swapped", "joint_eligible", "both_supported",
        "complete", "rankable", "same_label")


def _pct(part, total):
    return round(100 * float(part) / total, 8) if total else ""


def _intervals(key, ref, delta, draws):
    """Recompute both ratios on paired whole-call draws, keeping models fixed."""
    n = len(ref)
    if not n:
        return []
    rng = np.random.default_rng(SEED)
    rates = delta / ref
    observed = (delta.sum() / ref.sum(), rates.mean())
    bootstrap = np.empty((draws, 2))
    batch = max(1, min(512, 1_000_000 // n))
    for start in range(0, draws, batch):
        block = bootstrap[start:start + batch]
        idx = rng.integers(n, size=(len(block), n), dtype=np.int32)
        block[:, 0] = delta[idx].sum(axis=1) / ref[idx].sum(axis=1)
        block[:, 1] = rates[idx].mean(axis=1)
    lower, upper = np.percentile(bootstrap, [2.5, 97.5], axis=0, method="linear")
    return [
        dict(**key, scored_calls=n, reference_rule="threshold", alternative_rule="relative",
             metric=metric, delta_pp=_pct(observed[i], 1), lower_pp=_pct(lower[i], 1),
             upper_pp=_pct(upper[i], 1), draws=int(draws), seed=SEED)
        for i, metric in enumerate(("micro", "macro"))
    ]


def summarize(rows, system, draws=10000):
    """Return aggregate CSV tables for a single diarizer, with durations in samples.

    Speech error charges misses, abstentions and incorrect roles once each.
    False alarms enter DER only. Macro means and paired intervals use calls
    with positive reference speech. Empty denominators yield a blank field.
    Good/poor strata use the optimal confusion fraction on detected speech
    within each call. Calls without detections enter neither of those strata.
    """
    if not rows or not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError("Expected calls and a positive integer draw count")

    def column(name):
        values = np.asarray([row[name] for row in rows])
        if values.dtype.kind not in "iubf" or not np.isfinite(values).all():
            raise ValueError(f"Invalid counts for {name}")
        counts = values.astype(np.int64)
        if (counts < 0).any() or not np.array_equal(counts, values):
            raise ValueError(f"Expected nonnegative integer counts for {name}")
        return counts

    base = {name: column(name) for name in BASE}
    ref = base["reference"]
    detected = ref - base["missed"]
    if not (np.array_equal(ref, base["reference_0"] + base["reference_1"])
            and np.array_equal(ref + base["nonspeech"] + base["overlap"], base["n_samples"])
            and np.array_equal(detected, base["detected_0"] + base["detected_1"])
            and np.array_equal(base["missed"], base["missed_0"] + base["missed_1"])
            and (base["false_alarm"] <= base["nonspeech"]).all()
            and (2 * base["confusion"] <= detected).all()):
        raise ValueError("Inconsistent reference, detection or error durations")

    errors = {}
    for rule in RULES:
        e = {name: column(f"{rule}_{name}") for name in (
            "wrong", "wrong_0", "wrong_1", "abstain", "joint_covered", "joint_correct")}
        if not (np.array_equal(e["wrong"], e["wrong_0"] + e["wrong_1"])
                and (e["wrong"] >= base["missed"] + e["abstain"]).all()
                and (e["joint_correct"] <= e["joint_covered"]).all()
                and (e["joint_covered"] <= base["joint_eligible"]).all()
                and all(((base[f"missed_{k}"] <= e[f"wrong_{k}"])
                         & (e[f"wrong_{k}"] <= base[f"reference_{k}"])).all() for k in (0, 1))):
            raise ValueError(f"Inconsistent role counts for {rule}")
        errors[rule] = e

    strata = {
        "all": np.ones(len(rows), dtype=bool),
        "complete": base["complete"] == 1,
        "good": (detected > 0) & (10 * base["confusion"] <= detected),
        "poor": (detected > 0) & (10 * base["confusion"] > detected),
    }
    quality, scores, intervals = [], [], []
    for stratum, mask in strata.items():
        key = dict(system=system, stratum=stratum, calls=int(mask.sum()))
        valid = mask & (ref > 0)
        totals = {name: int(v[mask].sum()) for name, v in base.items()}
        n, eligible = totals["reference"], totals["joint_eligible"]
        der = totals["missed"] + totals["false_alarm"] + totals["confusion"]
        quality.append(dict(
            **key, **totals, scored_calls=int(valid.sum()), no_detection=int((mask & (detected == 0)).sum()),
            missed_pct=_pct(totals["missed"], n), false_alarm_pct=_pct(totals["false_alarm"], n),
            confusion_pct=_pct(totals["confusion"], n), der_pct=_pct(der, n),
            confusion_detected_pct=_pct(totals["confusion"], n - totals["missed"])
        ))
        for rule, e in errors.items():
            sums = {name: int(v[mask].sum()) for name, v in e.items()}
            macro = (e["wrong"][valid] / ref[valid]).mean() if valid.any() else None
            scores.append(dict(
                **key, rule=rule, reference=n, **sums,
                micro_pct=_pct(sums["wrong"], n), macro_pct=_pct(macro, 1) if macro is not None else "",
                reference_0=totals["reference_0"], reference_1=totals["reference_1"],
                error_0_pct=_pct(sums["wrong_0"], totals["reference_0"]),
                error_1_pct=_pct(sums["wrong_1"], totals["reference_1"]),
                abstain_pct=_pct(sums["abstain"], n), joint_eligible=eligible,
                joint_accuracy_pct=_pct(sums["joint_correct"], eligible)
            ))
        delta = errors["relative"]["wrong"][valid] - errors["threshold"]["wrong"][valid]
        intervals.extend(_intervals(key, ref[valid], delta, draws))
    return {"diar_quality": quality, "diar_scores": scores, "diar_intervals": intervals}
