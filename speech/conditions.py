"""Measure sensitivity to duration, common filtering and level on unused validation calls.

Only aggregate tables leave memory. Run as python speech/conditions.py DATA_ROOT.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
from threadpoolctl import threadpool_limits

from extract import ACOUSTIC_52, acoustic_vector_52, read_wav, sample_calls, speaker_intervals
from fit import FULL, model


SR = 8000
# Freeze the 3-second model's original training-CV choice across all conditions.
C = 10 ** (-0.5)
FILTER = butter(6, [300, 3400], btype="bandpass", fs=SR, output="sos")
INDEX = [ACOUSTIC_52.index(name) for name in FULL if name in ACOUSTIC_52]
FEATURE_ORDER = [ACOUSTIC_52[i] for i in INDEX]
SILENCE = "silence_ratio_abs_le_0_01"
assert FEATURE_ORDER[:7] + [SILENCE] + FEATURE_ORDER[7:] == FULL


def features(signal):
    vec = acoustic_vector_52(signal, SR)[INDEX].astype(float)
    return np.insert(vec, FULL.index(SILENCE), np.mean(np.abs(signal) <= 0.01))


def match_level(signal):
    rms = np.sqrt(np.mean(signal.astype(float) ** 2))
    if rms == 0:
        raise ValueError("Zero RMS in a complete role segment")
    return (signal * (0.05 / rms)).astype(np.float32)


def transform(joined, seconds):
    raw = joined[:seconds * SR]
    if len(raw) != seconds * SR:
        raise ValueError("Incomplete role segment")
    # Filter the selected window only. Do not let later speech enter a short clip.
    band = sosfiltfilt(FILTER, raw).astype(np.float32)
    out = {f"raw{seconds}": features(raw), f"band{seconds}": features(band)}
    if seconds == 3:
        out["level3"] = features(match_level(raw))
        out["both3"] = features(match_level(band))
    return out


def process_call(paths):
    label, wav = paths
    audio, sr = read_wav(wav)
    if sr != SR:
        raise ValueError("Expected mono 8 kHz")
    intervals = speaker_intervals(json.loads(label.read_text(encoding="utf-8-sig")), sr, len(audio))
    duration = min(sum(b - a for a, b in iv) for iv in intervals.values())
    # Compare PCM content across splits without recording any digest in the output.
    fingerprint = hashlib.sha256(audio).digest()
    if duration < 3 * sr:
        return fingerprint, None
    roles = []
    for role in (0, 1):
        joined = np.concatenate([audio[a:b] for a, b in intervals[role]])[:15 * sr]
        row = transform(joined, 3)
        if duration >= 15 * sr:
            row.update(transform(joined, 15))
        roles.append(row)
    return fingerprint, {k: np.stack([r[k] for r in roles]) for k in roles[0]}


def paths(root, split):
    train = split == "Training"
    prefix, total, n, seed = ("T", 29200, 1000, 42) if train else ("V", 3640, 400, 43)
    wav = root / split / "1.원천데이터" / f"{prefix}S_서울_구급"
    labels = root / split / "2.라벨링데이터" / f"{prefix}L_서울_구급"
    files = sorted(labels.glob("*.json"), key=lambda p: p.stem)
    if len(files) != total or {p.stem for p in files} != {p.stem for p in wav.glob("*.wav")}:
        raise ValueError(f"Check {split} directory and file counts")
    original = set(sample_calls(files, n, seed))
    return [(p, wav / (p.stem + ".wav")) for p in files if (p in original) == train]


def init_worker():
    threadpool_limits(1)


def load(items, workers):
    seen, rows = set(), []
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for i, (digest, row) in enumerate(pool.map(process_call, items, chunksize=12), 1):
            if digest in seen:
                raise ValueError("Duplicate waveform within a split")
            seen.add(digest)
            if row is not None:
                rows.append(row)
            if i % 500 == 0 or i == len(items):
                print(f"Processed {i}/{len(items)} calls", flush=True)
    return seen, rows


def matrix(rows, name):
    x = np.concatenate([row[name] for row in rows])
    if x.shape != (len(rows) * 2, 48) or not np.isfinite(x).all():
        raise ValueError("Invalid features")
    return x


def evaluate(train, test, settings):
    """Each adjacent pair has role order dispatcher, caller. Fit once per training input."""
    y_train = np.tile([0, 1], len(train))
    y_test = np.tile([0, 1], len(test))
    fitted = {name: model(C).fit(matrix(train, name), y_train) for name in settings}
    errors = {name: (fit.predict(matrix(test, name)) != y_test).reshape(-1, 2)
              for name, fit in fitted.items()}
    if "level3" in settings:
        # Fixed estimators under a change of input and an augmentation control.
        # Each training call keeps the same total weight when we add its second view.
        views = np.vstack([matrix(train, k) for k in ("raw3", "band3")])
        mixed = model(C).fit(views, np.tile(y_train, 2),
                             logisticregression__sample_weight=np.full(len(views), 0.5))
        for label, fit, window in [
            ("test_only3", fitted["raw3"], "band3"),
            ("band_to_raw3", fitted["band3"], "raw3"),
            ("mixed_raw3", mixed, "raw3"),
            ("mixed_band3", mixed, "band3"),
        ]:
            pred = fit.predict(matrix(test, window))
            errors[label] = (pred != y_test).reshape(-1, 2)
    return errors


def interval(freq):
    """Paired bootstrap percentiles via the sum of n iid call differences."""
    n = sum(freq)
    mass = np.array([1.0])
    step = np.array(freq) / n
    for _ in range(n):
        mass = np.convolve(mass, step)
    q = np.searchsorted(mass.cumsum(), [0.025, 0.975])
    return (q - 2 * n) * 100 / (2 * n)


def tabulate(group, train, test, settings, comparisons):
    errors = evaluate(train, test, settings)
    scores, pairs = [], []
    for name, arr in errors.items():
        d, c = arr.sum(axis=0)
        scores.append(dict(cohort=group, condition=name, train_calls=len(train),
                           test_calls=len(test), dispatcher_wrong=d, caller_wrong=c,
                           wrong=d + c, error_pct=round(100 * arr.mean(), 6)))
    for ref, alt in comparisons:
        diff = errors[alt].sum(axis=1) - errors[ref].sum(axis=1)
        freq = np.bincount(diff + 2, minlength=5)
        low, high = interval(freq)
        pairs.append(dict(cohort=group, reference=ref, alternative=alt,
                          **dict(zip(["minus2", "minus1", "same", "plus1", "plus2"], freq)),
                          delta_pp=round(50 * diff.mean(), 6),
                          low_pp=round(low, 6), high_pp=round(high, 6)))
    return scores, pairs


def run(root, out, workers):
    training, validation = paths(root, "Training"), paths(root, "Validation")
    if {p.stem for p, _ in training} & {p.stem for p, _ in validation}:
        raise ValueError("Train and evaluation calls overlap")
    train_ids, tr = load(training, workers)
    test_ids, te = load(validation, workers)
    if train_ids & test_ids:
        raise ValueError("Identical waveform across splits")

    scores, pairs = tabulate("at_least_3s", tr, te, ["raw3", "band3", "level3", "both3"], [
        ("raw3", "band3"), ("raw3", "level3"), ("raw3", "both3"),
        ("raw3", "test_only3"), ("test_only3", "band3"), ("band3", "both3"),
        ("raw3", "band_to_raw3"), ("raw3", "mixed_raw3"),
        ("test_only3", "mixed_band3"), ("band3", "mixed_band3")
    ])
    # Restrict both splits before varying duration. Never compare across cohorts.
    long_tr = [r for r in tr if "raw15" in r]
    long_te = [r for r in te if "raw15" in r]
    s, p = tabulate("at_least_15s", long_tr, long_te, ["raw3", "band3", "raw15", "band15"], [
        ("raw15", "raw3"), ("band15", "band3"), ("raw3", "band3"), ("raw15", "band15")
    ])
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("condition_scores", scores + s), ("condition_pairs", pairs + p)]:
        with (out / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"Training {len(tr)} / {len(long_tr)}   Evaluation {len(te)} / {len(long_te)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("build/conditions"))
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args.root, args.out, args.workers)
