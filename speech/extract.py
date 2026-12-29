"""Reconstruct the course sample and extract features without saving call data."""

from collections import defaultdict
import json
import math
from pathlib import Path
import random
import wave

import numpy as np
import pandas as pd

N_FFT, HOP, N_MELS, N_MFCC = 512, 160, 128, 20
MAX_SECONDS = 15
LOW_CUT_HZ, HIGH_CUT_HZ = 300, 3400
MFCC_MEAN = [f"mfcc_mean_{i}" for i in range(N_MFCC)]
MFCC_STD = [f"mfcc_std_{i}" for i in range(N_MFCC)]
ACOUSTIC_52 = MFCC_MEAN + MFCC_STD + [
    "rms_mean", "rms_std", "zcr_mean", "zcr_std",
    "spectral_centroid_mean", "spectral_centroid_std",
    "spectral_rolloff_mean", "spectral_rolloff_std",
    "spectral_bandwidth_mean", "spectral_bandwidth_std",
    "spectral_flatness_mean", "spectral_flatness_std",
]


def _mel(hz):
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _inv_mel(mel):
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(sr: int) -> np.ndarray:
    mel_points = np.linspace(_mel(0.0), _mel(sr / 2), N_MELS + 2)
    freqs = _inv_mel(mel_points)
    bins = np.clip(np.floor((N_FFT + 1) * freqs / sr).astype(int), 0, N_FFT // 2)
    fb = np.zeros((N_MELS, N_FFT // 2 + 1), dtype=np.float64)
    for i in range(N_MELS):
        left, centre, right = bins[i : i + 3]
        if centre <= left:
            centre = min(left + 1, N_FFT // 2)
        if right <= centre:
            right = min(centre + 1, N_FFT // 2)
        if centre > left:
            fb[i, left:centre] = (np.arange(left, centre) - left) / (centre - left)
        if right > centre:
            fb[i, centre:right] = (right - np.arange(centre, right)) / (right - centre)
    return fb


def dct_basis(n_in: int, n_out: int) -> np.ndarray:
    samples = np.arange(n_in, dtype=np.float64) + 0.5
    k = np.arange(n_out, dtype=np.float64)[:, None]
    basis = np.cos(np.pi / n_in * k * samples)
    basis[0] *= math.sqrt(1 / n_in)
    basis[1:] *= math.sqrt(2 / n_in)
    return basis


_FB_CACHE: dict[int, np.ndarray] = {}
_DCT = dct_basis(N_MELS, N_MFCC)


def n_frames_of(n_samples: int) -> int:
    """frame_signal 이 만드는 프레임 수 (짧으면 0으로 채워 1프레임)."""
    return 1 + max(0, (n_samples - N_FFT) // HOP)


def frame_signal(signal: np.ndarray) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float32).reshape(-1)
    if len(signal) < N_FFT:
        signal = np.pad(signal, (0, N_FFT - len(signal)))
    n = n_frames_of(len(signal))
    starts = np.arange(n) * HOP
    return np.stack([signal[s : s + N_FFT] for s in starts])


def stft_power(frames: np.ndarray):
    windowed = frames.astype(np.float64) * np.hanning(N_FFT)
    spectrum = np.abs(np.fft.rfft(windowed, axis=1))
    return spectrum, spectrum**2


def mfcc_frames(power: np.ndarray, sr: int) -> np.ndarray:
    if sr not in _FB_CACHE:
        _FB_CACHE[sr] = mel_filterbank(sr)
    mel_energy = power @ _FB_CACHE[sr].T
    log_mel = 10.0 * np.log10(np.maximum(mel_energy, 1e-12))
    return log_mel @ _DCT.T


def acoustic_vector_52(segment: np.ndarray, sr: int, max_seconds: float = MAX_SECONDS) -> np.ndarray:
    """Features in ACOUSTIC_52 order, before subset selection."""
    signal = np.asarray(segment, dtype=np.float32).reshape(-1)
    signal = signal[: int(round(max_seconds * sr))]
    frames = frame_signal(signal)
    spectrum, power = stft_power(frames)
    mfcc = mfcc_frames(power, sr)

    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    signs = np.signbit(frames)
    zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1)
    freqs = np.fft.rfftfreq(N_FFT, d=1 / sr)
    mag_sum = np.maximum(spectrum.sum(axis=1), 1e-12)
    centroid = (spectrum * freqs).sum(axis=1) / mag_sum
    bandwidth = np.sqrt((spectrum * (freqs[None, :] - centroid[:, None]) ** 2).sum(axis=1) / mag_sum)
    cum = np.cumsum(spectrum, axis=1)
    rolloff = freqs[np.argmax(cum >= 0.85 * cum[:, -1:], axis=1)]
    flatness = np.exp(np.mean(np.log(np.maximum(spectrum, 1e-12)), axis=1)) / np.maximum(
        np.mean(spectrum, axis=1), 1e-12)

    parts = [mfcc.mean(axis=0), mfcc.std(axis=0),
             [rms.mean(), rms.std()], [zcr.mean(), zcr.std()],
             [centroid.mean(), centroid.std()], [rolloff.mean(), rolloff.std()],
             [bandwidth.mean(), bandwidth.std()], [flatness.mean(), flatness.std()]]
    vec = np.concatenate([np.asarray(p, dtype=np.float64).ravel() for p in parts])
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        ch, sr, sw, n = w.getnchannels(), w.getframerate(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if ch != 1 or sw != 2:
        raise ValueError(f"expected mono 16-bit, got ch={ch} width={sw}")
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0, sr


def ms_to_frame(ms: float, sr: int) -> int:
    return int(round(ms / 1000.0 * sr))


def speaker_intervals(doc: dict, sr: int, n_frames: int) -> dict[int, list[tuple[int, int]]]:
    out: dict[int, list[tuple[int, int]]] = {0: [], 1: []}
    for u in doc.get("utterances", []):
        if not isinstance(u, dict):
            continue
        spk, s_at, e_at = u.get("speaker"), u.get("startAt"), u.get("endAt")
        if spk not in {0, 1}:
            continue
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                   and math.isfinite(float(v)) for v in (s_at, e_at)):
            continue
        s, e = ms_to_frame(float(s_at), sr), ms_to_frame(float(e_at), sr)
        if s < 0 or e <= s or e > n_frames:
            continue
        out[int(spk)].append((s, e))
    return out


def channel_features(signal: np.ndarray, sr: int) -> dict[str, float]:
    """앞 15초·같은 STFT의 파워를 모든 프레임에서 합산해 대역 비율을 계산."""
    frames = frame_signal(signal)
    _, power = stft_power(frames)
    freqs = np.fft.rfftfreq(N_FFT, d=1 / sr)
    total_by_bin = power.sum(axis=0)
    total = float(total_by_bin.sum())
    low = float(total_by_bin[freqs <= LOW_CUT_HZ].sum())
    high = float(total_by_bin[freqs >= HIGH_CUT_HZ].sum())
    band = float(total_by_bin[(freqs > LOW_CUT_HZ) & (freqs < HIGH_CUT_HZ)].sum())
    if total <= 0:
        raise ValueError("No spectral energy")
    return {"energy_ratio_le300": low / total, "energy_ratio_ge3400": high / total,
            "energy_ratio_300_3400": band / total}


def sample_calls(labels, size, seed):
    """Replicate the original gender-stratified sample with largest remainders."""
    groups = defaultdict(list)
    for path in labels:
        gender = json.loads(path.read_text(encoding="utf-8-sig")).get("gender")
        key = gender if isinstance(gender, str) and gender else "__missing__"
        groups[key].append(path)
    quotas, remainders = {}, []
    for key, group in groups.items():
        quotas[key], rem = divmod(len(group) * size, len(labels))
        remainders.append((rem, key))
    for _, key in sorted(remainders, reverse=True)[:size - sum(quotas.values())]:
        quotas[key] += 1
    rng = random.Random(seed)
    selected = []
    for key in sorted(groups):
        selected.extend(rng.sample(groups[key], quotas[key]))
    return sorted(selected, key=lambda p: p.stem)


def extract_split(root, split):
    train = split == "Training"
    prefix, n, size, seed = ("T", 29200, 1000, 42) if train else ("V", 3640, 400, 43)
    wav_dir = root / split / "1.원천데이터" / f"{prefix}S_서울_구급"
    label_dir = root / split / "2.라벨링데이터" / f"{prefix}L_서울_구급"
    labels = sorted(label_dir.glob("*.json"), key=lambda p: p.stem)
    if len(labels) != n or {p.stem for p in labels} != {p.stem for p in wav_dir.glob("*.wav")}:
        raise ValueError(f"Expected {n} matching JSON/WAV pairs in {split}")
    print(f"Sampling {size} calls from {split}", flush=True)
    rows = []
    for path in sample_calls(labels, size, seed):
        wave_data, sr = read_wav(wav_dir / (path.stem + ".wav"))
        if sr != 8000:
            raise ValueError("Expected 8 kHz audio")
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
        for role, intervals in speaker_intervals(doc, sr, len(wave_data)).items():
            if not intervals:
                raise ValueError("Missing role or invalid intervals")
            joined = np.concatenate([wave_data[a:b] for a, b in intervals])[:15 * sr]
            row = {"stem": path.stem, "speaker": role, "split": split}
            row.update(channel_features(joined, sr))
            for pre, signal in [("", joined), ("l3_", joined[:3 * sr])]:
                values = acoustic_vector_52(signal, sr)
                row.update({pre + k: float(v) for k, v in zip(ACOUSTIC_52, values)})
                row[pre + "silence_ratio_abs_le_0_01"] = float(np.mean(np.abs(signal) <= 0.01))
            rows.append(row)
    return pd.DataFrame(rows)
