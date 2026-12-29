"""Blind waveform pass. Isolate evaluation annotations from diarization."""
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
import random

import numpy as np
from scipy.signal import sosfiltfilt

import acoustic_diarizer
import neural_diarizer
from conditions import SR, FILTER, features, init_worker
from extract import read_wav, sample_calls
from study_data import N, SPLIT_SEED, EXPANDED, read_clips, variants


SYSTEMS = ("neural", "acoustic")
MIN_LEN = SR // 4
COUNT = 400


def choose(root, previous=None):
    """Use only membership in the old training split and sorted WAV stems."""
    directory = Path(root) / "Training"
    lab = directory / "2.라벨링데이터" / "TL_서울_구급"
    wav = directory / "1.원천데이터" / "TS_서울_구급"
    files = sorted(wav.glob("*.wav"), key=lambda p: p.stem)
    if previous is None:
        # Reconstruct the course sample using gender alone when the original
        # membership list is unavailable. No utterance labels are used here.
        labels = sorted(lab.glob("*.json"), key=lambda p: p.stem)
        used = {p.stem for p in sample_calls(labels, 1000, 42)}
    else:
        with previous.open(encoding="utf-8-sig", newline="") as f:
            used = {row["stem"] for row in csv.DictReader(f)}
    train = [p for p in files if p.stem in used]
    remaining = [p for p in files if p.stem not in used]
    if len(files) != 29200 or len(used) != 1000 or len(train) != 1000:
        raise ValueError("Check original training membership")
    random.Random(SPLIT_SEED).shuffle(remaining)
    # The previous studies used the first 6000 for dev, final and check.
    blind = remaining[6000:6000 + COUNT]
    if len(set(train + remaining[:6000] + blind)) != 7000 + COUNT:
        raise ValueError("Repeated call")
    return lab, train, blind


def enroll(item):
    """Only original *training* calls have access to role labels here."""
    label, wave = item
    digest, _, clips = read_clips(label, wave)
    if clips is None:
        return digest, None
    views = [variants(clip, True) for clip in clips]
    return digest, {k: np.stack([r[k] for r in views]) for k in EXPANDED}


def init_engine(models):
    global engine
    init_worker()
    engine = neural_diarizer.load(models)


def snippets(audio, segments):
    """First up-to-three seconds of each anonymous cluster, in time order."""
    features_by_cluster = []
    for k in (0, 1):
        pieces = [audio[a:b] for a, b, c in segments if c == k]
        clip = np.concatenate(pieces)[:N] if pieces else np.zeros(0, np.float32)
        signals = {}
        if len(clip) >= MIN_LEN:
            band = sosfiltfilt(FILTER, clip).astype(np.float32)
            padded = band.copy()
            padded[3 * len(band) // 4:] = 0
            signals = {"raw": features(clip), "band": features(band), "pad": features(padded)}
        features_by_cluster.append((len(clip), signals))
    return features_by_cluster


def infer(wave):
    """This function receives only a WAV path; neither model receives a name."""
    audio, sr = read_wav(wave)
    if sr != SR:
        raise ValueError("Expected 8 kHz mono PCM")
    segments = {"neural": neural_diarizer.diarize(engine, audio),
                "acoustic": acoustic_diarizer.diarize(audio)}
    views = {k: (v, snippets(audio, v)) for k, v in segments.items()}
    return sha256(audio).digest(), len(audio), views


def prepare(root, previous, models, workers):
    lab, training, blind = choose(root, previous)
    items = [(lab / (p.stem + ".json"), p) for p in training]
    train, tests, seen = [], [], set()
    with ProcessPoolExecutor(workers, initializer=init_engine, initargs=(models,)) as pool:
        for key, result in pool.map(enroll, items, chunksize=10):
            seen.add(key)
            if result is not None:
                train.append(result)
        if len(seen) != 1000 or len(train) != 999:
            raise ValueError("Unexpected training data")
        print("Verified 999 paired training calls", flush=True)
        for i, (key, size, views) in enumerate(pool.map(infer, blind, chunksize=1), 1):
            if key in seen:
                raise ValueError("Identical full waveform")
            seen.add(key)
            tests.append((size, views))
            if i % 25 == 0:
                print(f"Blind pass {i}/{len(blind)}", flush=True)
    x = {k: np.vstack([r[k] for r in train]) for k in EXPANDED}
    return x, tests, blind, lab
