"""Diagnose score shift on the original 400 calls, separate from the extra sample."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from scipy.signal import sosfiltfilt

from conditions import C, FILTER, SR, features
from extract import read_wav, sample_calls, speaker_intervals
from fit import model


def original_pairs(root, split, prefix, n, seed):
    lab = root / split / "2.라벨링데이터" / f"{prefix}L_서울_구급"
    wav = root / split / "1.원천데이터" / f"{prefix}S_서울_구급"
    labels = sorted(lab.glob("*.json"), key=lambda p: p.stem)
    if len(labels) != (29200 if split == "Training" else 3640):
        raise ValueError("Expected the entire source split")
    raw, band, ids = [], [], set()
    for path in sample_calls(labels, n, seed):
        x, sr = read_wav(wav / (path.stem + ".wav"))
        if sr != SR:
            raise ValueError("Expected 8 kHz")
        meta = json.loads(path.read_text(encoding="utf-8-sig"))
        iv = speaker_intervals(meta, sr, len(x))
        if min(sum(b - a for a, b in spans) for spans in iv.values()) < 3 * sr:
            continue
        ids.add(path.stem)
        for role in (0, 1):
            clip = np.concatenate([x[a:b] for a, b in iv[role]])[:3 * sr]
            raw.append(features(clip))
            band.append(features(sosfiltfilt(FILTER, clip).astype(np.float32)))
    return np.array(raw), np.array(band), ids


def run(root, out):
    x, xb, train = original_pairs(root, "Training", "T", 1000, 42)
    if len(train) != 999:
        raise ValueError("Unexpected training sample")
    fit = model(C).fit(x, np.tile([0, 1], len(train)))
    # One scalar estimated on paired training inputs. No evaluation scores in this step.
    shift = np.mean(fit.decision_function(xb) - fit.decision_function(x))
    z, zb, test = original_pairs(root, "Validation", "V", 400, 43)
    if len(test) != 400 or train & test:
        raise ValueError("Unexpected evaluation sample or call overlap")
    y = np.tile([0, 1], len(test))
    rows = []
    for condition, inputs, offset in [("original", z, 0), ("filtered", zb, 0),
                                       ("filtered_recentered", zb, shift)]:
        score = fit.decision_function(inputs) - offset
        pred = (score > 0).astype(int)
        rows.append(dict(condition=condition, roles=len(y), predicted_caller=pred.sum(),
                         wrong=(y != pred).sum(), mean_logit=round(score.mean(), 6),
                         cutoff=round(offset, 6), auc=round(roc_auc_score(y, score), 6)))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "score_shift.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=Path("build/conditions"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.root, args.out)
