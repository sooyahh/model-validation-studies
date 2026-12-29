"""Offline two-speaker acoustic baseline for mono 8 kHz calls.

All estimates use only this recording. The two cluster IDs have no role meaning.
The output cannot represent simultaneous speech.
"""

import numpy as np
from scipy.fft import dct, irfft, rfft
from scipy.ndimage import uniform_filter1d


SR, HOP, FRAME, FFT = 8000, 80, 320, 512
FREQ = np.fft.rfftfreq(FFT, 1 / SR)
WINDOW = np.hanning(FRAME).astype(np.float32)
LAGS = np.arange(20, 115)  # Roughly 70–400 Hz.
AC = np.correlate(WINDOW, WINDOW, mode="full")[FRAME - 1:]


def _frames(audio):
    """Return log energy, periodicity, log pitch and spectral shape every 10 ms."""
    pad = (FRAME - HOP) // 2
    x = np.pad(audio, (pad, pad + (-len(audio)) % HOP))
    frames = np.lib.stride_tricks.sliding_window_view(x, FRAME)[::HOP]
    power = np.abs(rfft(frames * WINDOW, n=FFT, workers=1)) ** 2
    power[:, FREQ < 70] = 0
    total = power.sum(axis=1).clip(min=1e-16)
    level = 10 * np.log10(total)

    # Autocorrelation peaks decay under the Hann window. Partially compensate
    # for this decay while preferring the shortest strong period.
    corr = irfft(power, n=FFT, workers=1)
    peaks = corr[:, LAGS] / corr[:, :1].clip(min=1e-16) * (AC[0] / AC[LAGS]) ** .8
    periodicity = peaks.max(axis=1)
    pitch = np.log2(SR / LAGS[peaks.argmax(axis=1)])

    # Average log spectral shape in 24 mel-spaced bands. Drop the energy term.
    edges = 700 * np.expm1(np.linspace(np.log1p(70 / 700), np.log1p(4000 / 700), 25))
    starts = np.searchsorted(FREQ, edges[:-1])
    relative = np.add.reduceat(power, starts, axis=1) / total[:, None]
    cepstra = dct(10 * np.log10(relative.clip(min=1e-7)), norm="ortho", workers=1)[:, 1:13]
    edges_power = np.column_stack([power[:, FREQ < 300].sum(axis=1),
                                   power[:, FREQ > 3400].sum(axis=1)])
    edges_db = 10 * np.log10((edges_power / total[:, None]).clip(min=1e-7))
    return level, periodicity, pitch, np.column_stack([cepstra, edges_db])


def _regions(level, periodicity):
    """Adaptive energy gate, with a lower threshold for periodic speech."""
    smooth = uniform_filter1d(level, 5)
    low, high = np.percentile(smooth, [10, 90])
    floor = np.array([np.percentile(smooth[i:i + 400], 10)
                      for i in range(0, len(level), 400)])
    local = np.interp(np.arange(len(level)), np.arange(len(floor)) * 400 + 200, floor)
    threshold = np.maximum(np.minimum(local, low + 8) + 6, high - 27)
    active = (smooth > threshold) | ((periodicity > .52) & (smooth > high - 20))
    starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    stops = np.flatnonzero(active & ~np.r_[active[1:], False]) + 1
    regions = []
    for a, b in zip(starts, stops):
        if regions and a - regions[-1][1] <= 12:
            regions[-1][1] = b
        else:
            regions.append([a, b])
    # Keep a little context for consonants. Partition continuous speech into
    # roughly 600 ms units so a speaker change does not require silence.
    units = []
    for a, b in regions:
        if active[a:b].sum() < 9:
            continue
        cuts = np.linspace(max(0, a - 4), min(len(level), b + 5),
                           max(1, round((b - a) / 60)) + 1, dtype=int)
        units.extend(zip(cuts[:-1], cuts[1:]))
    return active, units


def _cluster(x, weights, units):
    """Duration-weighted two-means followed by a two-state minimum-cost path."""
    x = x - np.average(x, axis=0, weights=weights)
    scales = np.sqrt(np.average(x ** 2, axis=0, weights=weights))
    x = (x / np.maximum(scales, [5.] * 12 + [4., 4., .15, 4.])).clip(-3, 3)
    x[:, 12:] *= [1.3, 1.5, 2., .8]
    _, axes = np.linalg.eigh((x.T * weights) @ x)
    labels = (x @ axes[:, -1] > 0).astype(int)
    for _ in range(30):
        if labels.min() == labels.max():
            return np.zeros(len(units), dtype=int)
        centers = np.array([np.average(x[labels == k], axis=0, weights=weights[labels == k])
                            for k in (0, 1)])
        distances = ((x[:, None, :] - centers) ** 2).sum(axis=2)
        nearest = distances.argmin(axis=1)
        if np.array_equal(labels, nearest):
            break
        labels = nearest

    separation = max(np.sum((centers[0] - centers[1]) ** 2), 1e-9)
    cost = weights[:, None] * distances / separation
    previous = np.zeros_like(cost, dtype=int)
    for i in range(1, len(units)):
        switch = .28 if units[i - 1][1] == units[i][0] else .04
        transitions = cost[i - 1, :, None] + np.array([[0, switch], [switch, 0]])
        previous[i] = transitions.argmin(axis=0)
        cost[i] += transitions.min(axis=0)
    labels[-1] = cost[-1].argmin()
    for i in range(len(units) - 1, 0, -1):
        labels[i - 1] = previous[i, labels[i]]
    return labels


def diarize(audio):
    """Return disjoint (start, stop, cluster) tuples, in samples, stop exclusive."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError("Expected a finite mono waveform")
    if len(audio) < FRAME or np.ptp(audio) == 0:
        return []
    level, strength, pitch, shape = _frames(audio)
    active, units = _regions(level, strength)
    if not units:
        return []
    voiced = active & (strength > .4)
    fallback = np.median(pitch[voiced]) if voiced.any() else 0
    features, duration = [], []
    for a, b in units:
        keep = active[a:b]
        local_pitch = pitch[a:b][voiced[a:b]]
        f0 = np.median(local_pitch) if len(local_pitch) >= 5 else fallback
        features.append(np.r_[shape[a:b][keep].mean(axis=0), f0, np.median(level[a:b][keep])])
        duration.append(keep.sum() / 60)
    labels = _cluster(np.array(features), np.array(duration), units)
    out = []
    for (a, b), label in zip(units, labels):
        start, stop = int(a * HOP), min(len(audio), int(b * HOP))
        if out and out[-1][1] == start and out[-1][2] == label:
            start = out.pop()[0]
        out.append((start, stop, int(label)))
    return out
