"""Measure role error after blind two-speaker diarization of complete calls."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from auto_inputs import SYSTEMS, COUNT, N, snippets, prepare
from conditions import SR, features
from diar_rules import assignment
from diar_stats import RULES, summarize, _intervals
from extract import read_wav, speaker_intervals
from study import fit_views
from study_data import EXPANDED
from timeline import tally


def fit_previous(train):
    fits = {"expanded": fit_views(train, EXPANDED), "raw": fit_views(train, ["raw"])}
    raw = fits["raw"]
    offset = (raw.decision_function(train["band"]) - raw.decision_function(train["raw"])).mean()
    if not np.isclose(offset, -31.2659853362, atol=1e-6, rtol=0):
        raise ValueError("Training does not replicate the earlier paired study")
    return fits


def classify(fits, views):
    segments, clips = views
    rules = {}
    flags = dict(complete=int(min(length for length, _ in clips) == N))
    for prefix, model, signal in (("", "expanded", "raw"), ("raw_", "raw", "raw"),
                                  ("band_", "expanded", "band"), ("pad_", "expanded", "pad")):
        scores = [float(fits[model].decision_function([v[signal]])[0]) if v else None
                  for _, v in clips]
        threshold, relative, rankable = assignment(scores)
        if assignment(scores[::-1])[1][::-1] != relative:
            raise AssertionError("Cluster order determined the assignment")
        rules[prefix + "threshold"] = threshold
        rules[prefix + "relative"] = relative
        if not prefix:
            flags["rankable"] = int(rankable)
            flags["same_label"] = int(rankable and threshold[0] == threshold[1])
    # The first detected speaker is called dispatcher, the other caller.
    rules["first"] = tuple(int(k != segments[0][2]) if segments else -1 for k in (0, 1))
    return segments, rules, flags


def add_medians(fit, audio, segments, clips, rules, flags):
    """Use the median over complete, non-overlapping 3 s blocks per cluster."""
    scores = []
    multi = 0
    for k, (_, view) in enumerate(clips):
        if not view:
            scores.append(None)
            continue
        stream = np.concatenate([audio[a:b] for a, b, c in segments if c == k])
        blocks = [view["raw"]]
        for start in range(N, len(stream) - N + 1, N):
            blocks.append(features(stream[start:start + N]))
        multi += int(len(blocks) >= 2)
        scores.append(float(np.median(fit.decision_function(np.stack(blocks)))))
    rules["median_threshold"], rules["median_relative"], _ = assignment(scores)
    flags["multi_both"] = int(multi == 2)
    if not multi and rules["relative"] != rules["median_relative"]:
        raise AssertionError("Single-window decision mismatch")
    if set(rules) != set(RULES):
        raise AssertionError("Unexpected rule set")


def freeze(fits, tests, blind):
    frozen = []
    for (size, views), wav in zip(tests, blind, strict=True):
        audio, sr = read_wav(wav)
        if sr != SR or len(audio) != size:
            raise ValueError("Changed input")
        answers = {}
        for system in SYSTEMS:
            segments, rules, flags = classify(fits, views[system])
            add_medians(fits["expanded"], audio, segments, views[system][1], rules, flags)
            answers[system] = segments, rules, flags
        frozen.append((size, answers))
    return frozen


def adjudicate(fits, frozen, blind, lab):
    """Only entered after both systems have made every automatic decision."""
    systems = defaultdict(list)
    oracle = []
    for (size, answers), wav in zip(frozen, blind, strict=True):
        meta = json.loads((lab / (wav.stem + ".json")).read_text(encoding="utf-8-sig"))
        ref = speaker_intervals(meta, SR, size)
        for system, (segments, decisions, flags) in answers.items():
            stats = tally(ref, segments, decisions, size)
            stats.update(flags)
            systems[system].append(stats)
        # Separate diagnostic. Reference-based clips are never passed to the
        # automatic systems. Clip assembly follows the earlier experiment.
        audio, sr = read_wav(wav)
        if sr != SR or len(audio) != size:
            raise ValueError("Changed test waveform")
        oracle_turns = [(a, b, k) for k in (0, 1) for a, b in ref[k]]
        _, labels, flags = classify(fits, (oracle_turns, snippets(audio, oracle_turns)))
        oracle.append((flags, labels, (stats["reference_0"], stats["reference_1"])))
    return systems, oracle


def reference_scores(oracle):
    rows = []
    for rule in RULES:
        if rule == "first" or rule.startswith("median_"):
            continue
        wrong = np.array([[decision[rule][i] != i for i in (0, 1)] for _, decision, _ in oracle])
        durations = np.array([lengths for _, _, lengths in oracle])
        rows.append(dict(rule=rule, calls=len(oracle), complete=sum(f["complete"] for f, _, _ in oracle),
                         wrong=int(wrong.sum()), wrong_pct=round(100 * wrong.mean(), 8),
                         joint_correct=int((~wrong.any(axis=1)).sum()),
                         reference=int(durations.sum()), wrong_samples=int(durations[wrong].sum()),
                         micro_pct=round(100 * durations[wrong].sum() / durations.sum(), 8)))
    return rows


def mechanism(rows, system):
    """Separate calls on which rank actually changes a threshold decision."""
    groups = {
        "changed": [r for r in rows if r["same_label"]],
        # Keep rare fallbacks pooled with all other unchanged decisions.
        "unchanged": [r for r in rows if not r["same_label"]],
    }
    out = []
    for key, subset in groups.items():
        diffs = [r["relative_wrong"] - r["threshold_wrong"] for r in subset]
        if key != "changed" and any(diffs):
            raise AssertionError("Unexpected change without a same-label pair")
        sums = {k: sum(r[k] for r in subset) for k in (
            "reference", "missed", "confusion", "threshold_wrong", "relative_wrong",
            "joint_eligible", "relative_joint_correct", "multi_both")}
        out.append(dict(system=system, subset=key, calls=len(subset), **sums,
                        improved=sum(d < 0 for d in diffs), tied=diffs.count(0),
                        worsened=sum(d > 0 for d in diffs)))
    return out


def contrasts(rows, system):
    """Additional paired controls. All transformations follow diarization."""
    pairs = [("first", "relative"), ("raw_threshold", "raw_relative"),
             ("median_threshold", "median_relative"), ("relative", "median_relative"),
             ("band_threshold", "band_relative"), ("pad_threshold", "pad_relative")]
    valid = [r for r in rows if r["reference"]]
    ref = np.array([r["reference"] for r in valid], dtype=np.int64)
    out = []
    for before, after in pairs:
        delta = np.array([r[after + "_wrong"] - r[before + "_wrong"] for r in valid])
        for item in _intervals(dict(system=system), ref, delta, 10000):
            item.update(reference_rule=before, alternative_rule=after)
            out.append(item)
    return out


def evaluate(train, tests, blind, lab, out):
    if not len(tests) == len(blind) == COUNT:
        raise ValueError("Incomplete test set")
    fits = fit_previous(train)
    frozen = freeze(fits, tests, blind)
    print("Automatic predictions fixed. Beginning reference scoring.", flush=True)
    systems, oracle = adjudicate(fits, frozen, blind, lab)
    tables = defaultdict(list)
    tables["diar_reference"] = reference_scores(oracle)
    for system, rows in systems.items():
        for name, table in summarize(rows, system).items():
            tables[name].extend(table)
        tables["diar_changes"].extend(mechanism(rows, system))
        tables["diar_controls"].extend(contrasts(rows, system))
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in tables.items():
        with (out / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    print(f"Completed: {len(blind)} full calls, {len(tables)} aggregate tables", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--training-list", type=Path, help="Original training CSV with a stem column")
    parser.add_argument("--models", type=Path, default=Path("build/diar_models"))
    parser.add_argument("--out", type=Path, default=Path("build/auto119"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with threadpool_limits(1):
        batch = prepare(args.root, args.training_list, args.models, args.workers)
        evaluate(*batch, args.out)
