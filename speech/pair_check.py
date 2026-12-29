"""Independent follow-up: compare two scores within a pre-separated call."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from attribution import BLOCKS
from conditions import init_worker
from fit import FULL
from paired import compare
from study import fit_views
from study_data import EXPANDED, MIX, PRIMARY, read_clips, split_calls, variants


def load_one(task):
    cohort, (label, wav, training) = task
    digest, prints, clips = read_clips(label, wav)
    if clips is None or cohort in ("dev", "final"):
        # Original evaluation sets are read only for exact duplicate checks.
        return digest, prints, None
    rows = [variants(clip, training) for clip in clips]
    needed = EXPANDED if training else PRIMARY + ("short",)
    return digest, prints, {k: np.stack([r[k] for r in rows]) for k in needed}


def data_for_check(root, workers):
    full, seen, data = set(), set(), {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for group, calls in split_calls(root, with_check=True).items():
            items = ((group, rec) for rec in calls)
            rows, current = [], set()
            for digest, prints, values in pool.map(load_one, items, chunksize=8):
                if digest in full:
                    raise ValueError("Repeated full waveform")
                full.add(digest)
                if prints:
                    current.update(prints)
                if values is not None:
                    rows.append(values)
            if current & seen:
                raise ValueError("Repeated 3 s clip between cohorts")
            seen.update(current)
            if rows:
                data[group] = {k: np.vstack([r[k] for r in rows]) for k in rows[0]}
            print(f"Verified {len(calls)} {group} candidates", flush=True)
    if len(full) != 7000 or len(data["train"]["raw"]) != 1998:
        raise ValueError("Unexpected split")
    return data["train"], data["check"]


def decide(z):
    """Exactly one caller per pair. This operation does not see the labels."""
    if np.any(z[:, 0] == z[:, 1]):
        raise ValueError("Specify a label-blind tie rule if ties occur")
    return z > z[:, ::-1]


def padding_effect(fit, test, name):
    # Both inputs contain the same speech. Only the 0.75 s zero tail changes.
    a, b = test["short"], test["silence"]
    d = fit[0].transform(b) - fit[0].transform(a)
    shift = d * fit[1].coef_[0]
    observed = fit.decision_function(b) - fit.decision_function(a)
    if not np.allclose(shift.sum(axis=1), observed, rtol=1e-8, atol=1e-8):
        raise AssertionError("Incomplete decomposition")
    return [dict(model=name, calls=len(a)//2, block=block, feature=f,
                 mean_delta_z=round(d[:, j].mean(), 9),
                 coefficient=round(fit[1].coef_[0, j], 9),
                 mean_delta_logit=round(shift[:, j].mean(), 9))
            for j, f in enumerate(FULL) for block, names in BLOCKS.items() if f in names]


def run(root, workers, out):
    train, check = data_for_check(root, workers)
    calls = len(check["raw"]) // 2
    actual = np.tile([False, True], (calls, 1))
    metrics, padding, intervals = [], [], []
    for name, views in (("raw", ("raw",)), ("mixed", MIX), ("expanded", EXPANDED)):
        fit = fit_views(train, views)
        padding.extend(padding_effect(fit, check, name))
        errors = {}
        for condition in PRIMARY + ("short",):
            score = fit.decision_function(check[condition]).reshape(calls, 2)
            relative = decide(score)
            if not np.array_equal(relative, decide(score[:, ::-1])[:, ::-1]):
                raise AssertionError("Decision depends on presentation order")
            for rule, pred in (("threshold", score > 0), ("within_call", relative)):
                e = pred != actual
                errors[rule, condition] = e
                metrics.append(dict(model=name, condition=condition, rule=rule,
                                    candidates=2000, calls=calls, primary=int(condition in PRIMARY),
                                    dispatcher_wrong=int(e[:, 0].sum()), caller_wrong=int(e[:, 1].sum()),
                                    wrong=int(e.sum()), error_pct=round(100 * e.mean(), 8),
                                    mean_logit=round(score.mean(), 9)))
        diffs = compare(errors, "check", PRIMARY, ("threshold", "within_call"))
        for r in diffs["paired_conditions"]:
            intervals.append(dict(model=name, reference_input=r["condition"],
                                  alternative_input=r["condition"], worst=0,
                                  **{k: v for k, v in r.items() if k not in
                                     ("condition", "minus_2", "minus_1", "equal", "plus_1", "plus_2")}))
        for r in diffs["paired_worst"]:
            intervals.append(dict(model=name, reference_input=r["ref_condition"],
                                  alternative_input=r["alt_condition"], worst=1,
                                  **{k: v for k, v in r.items() if k not in ("ref_condition", "alt_condition")}))
    out.mkdir(parents=True, exist_ok=True)
    for stem, rows in [("pair_check", metrics), ("pair_deltas", intervals), ("padding_effect", padding)]:
        with (out / f"{stem}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"Check set: {calls} calls, no ties", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("build/study"))
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args.root, args.workers, args.out)
