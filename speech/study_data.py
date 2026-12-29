"""Fixed Training-only cohorts for the 119 follow-up. No row data are written."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import random

import numpy as np
from scipy.signal import butter, sosfiltfilt

from conditions import SR, FILTER, features, init_worker
from extract import (read_wav, sample_calls, speaker_intervals, frame_signal,
                     stft_power, mel_filterbank)


SPLIT_SEED = 1192026
N = 3 * SR
BANK = mel_filterbank(SR)
FILTERS = {
    "band": FILTER,
    "highpass": butter(6, 300, "highpass", fs=SR, output="sos"),
    "lowpass": butter(6, 3400, "lowpass", fs=SR, output="sos"),
    "upper3000": butter(6, [300, 3000], "bandpass", fs=SR, output="sos"),
    "order2": butter(2, [300, 3400], "bandpass", fs=SR, output="sos"),
}
# Only the first two forms enter the original mixture. None of the training
# sets contains artificial silence. The last three settings are diagnostics.
MIX = ("raw", "band")
EXPANDED = MIX + ("upper3000", "order2", "gain")
PRIMARY = EXPANDED + ("silence",)
DIAGNOSTIC = ("highpass", "lowpass", "short")


def split_calls(root, with_check=False):
    directory = root / "Training"
    labels = sorted((directory / "2.라벨링데이터" / "TL_서울_구급").glob("*.json"),
                    key=lambda p: p.stem)
    wav = directory / "1.원천데이터" / "TS_서울_구급"
    if len(labels) != 29200 or {p.stem for p in labels} != {p.stem for p in wav.glob("*.wav")}:
        raise ValueError("Expected 29,200 paired Training files")
    train = sample_calls(labels, 1000, 42)
    used = set(train)
    remaining = [p for p in labels if p not in used]
    random.Random(SPLIT_SEED).shuffle(remaining)
    subsets = {"train": train, "dev": remaining[:1000], "final": remaining[1000:4000]}
    if len(set().union(*subsets.values())) != 5000:
        raise ValueError("Overlapping cohorts")
    if with_check:
        subsets["check"] = remaining[4000:6000]
        if len(set().union(*subsets.values())) != 7000:
            raise ValueError("Overlapping follow-up cohort")
    return {name: [(p, wav / (p.stem + ".wav"), name == "train")
                   for p in sorted(items, key=lambda p: p.stem)]
            for name, items in subsets.items()}


def log_mel_mean(clip):
    # The exact filterbank, log floor and window from extract.mfcc_frames.
    power = stft_power(frame_signal(clip))[1]
    return (10 * np.log10(np.maximum(power @ BANK.T, 1e-12))).mean(axis=0)


def variants(clip, training):
    if len(clip) != N:
        raise ValueError("Expected three seconds per role")
    signals = {"raw": clip}
    for key, sos in FILTERS.items():
        signals[key] = sosfiltfilt(sos, clip).astype(np.float32)
    signals["gain"] = signals["band"] * np.float32(0.5)
    if not training:
        # Keep the exact same first 2.25 s in both controls. Padding after
        # filtering avoids ringing at the newly inserted silence boundary.
        signals["short"] = signals["band"][:3 * N // 4]
        signals["silence"] = np.pad(signals["short"], (0, N // 4))
    data = {name: features(signal) for name, signal in signals.items()}
    if not training:
        data["mel_delta"] = log_mel_mean(signals["band"]) - log_mel_mean(clip)
    return data


def read_clips(label, path):
    audio, sr = read_wav(path)
    if sr != SR:
        raise ValueError("Expected 8 kHz")
    spans = speaker_intervals(json.loads(label.read_text(encoding="utf-8-sig")), sr, len(audio))
    digest = sha256(audio).digest()
    if min(sum(b - a for a, b in intervals) for intervals in spans.values()) < N:
        return digest, None, None
    clips = [np.concatenate([audio[a:b] for a, b in spans[role]])[:N] for role in (0, 1)]
    fingerprints = [sha256(clip).digest() for clip in clips]
    return digest, fingerprints, clips


def process(item):
    label, path, training = item
    digest, fingerprints, clips = read_clips(label, path)
    if clips is None:
        return digest, None, None
    data = [variants(clip, training) for clip in clips]
    return digest, fingerprints, {k: np.stack([r[k] for r in data]) for k in data[0]}


def load_cohorts(root, workers):
    groups = split_calls(root)
    full_seen, clip_seen, data, counts = set(), set(), {}, []
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
        for name, items in groups.items():
            rows, clips = [], set()
            for i, (digest, short, point) in enumerate(pool.map(process, items, chunksize=6), 1):
                if digest in full_seen:
                    raise ValueError("Duplicate decoded waveform")
                full_seen.add(digest)
                if point is not None:
                    clips.update(short)
                    rows.append(point)
                if i % 500 == 0 or i == len(items):
                    print(f"{name}: processed {i}/{len(items)} calls", flush=True)
            if clip_seen & clips:
                raise ValueError("Repeated exact role clip across cohorts")
            clip_seen.update(clips)
            data[name] = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
            for key, x in data[name].items():
                if x.shape != (2 * len(rows), 128 if key == "mel_delta" else 48) or not np.isfinite(x).all():
                    raise ValueError("Invalid features")
            counts.append(dict(cohort=name, candidates=len(items), short=len(items)-len(rows),
                               calls=len(rows), roles=2*len(rows)))
    if counts[0]["calls"] != 999 or "silence" in data["train"]:
        raise ValueError("Unexpected training inputs")
    return data, counts
