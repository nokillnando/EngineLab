"""Spectrogram harmonic ridge / track extraction for interactive click-to-lock tracking."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .spectral_peaks import find_frame_peaks
from .stft import StftResult


@dataclass
class HarmonicTrackLine:
    id: int
    times: np.ndarray  # (K,) seconds
    freqs_hz: np.ndarray  # (K,) Hz
    mean_db: float
    harmonic_hint: float = 1.0


def extract_harmonic_tracks(
    stft_res: StftResult,
    min_freq_hz: float = 20.0,
    max_freq_hz: float = 2400.0,
    threshold_db: float = -38.0,
    max_tracks: int = 24,
    min_track_frames: int = 8,
) -> list[HarmonicTrackLine]:
    """Extract continuous spectral ridges across the spectrogram (for interactive TRACKS mode).

    Users can inspect these glowing harmonic lines directly over the spectrogram and
    click any line to lock the RPM contour to it!
    """
    n_frames = stft_res.times.size
    if n_frames < min_track_frames:
        return []

    dt = float(np.median(np.diff(stft_res.times))) if n_frames > 1 else 0.01
    # Allow reasonable sweep frequency jump per frame
    max_jump_frac = 0.075
    max_jump_abs = max(12.0, 220.0 * dt)

    active: list[dict] = []
    finished: list[dict] = []

    for t_idx in range(n_frames):
        t_val = float(stft_res.times[t_idx])
        p_freqs, p_dbs, _ = find_frame_peaks(
            stft_res.freqs,
            stft_res.db[:, t_idx],
            min_freq_hz=min_freq_hz,
            max_freq_hz=max_freq_hz,
            threshold_db=threshold_db,
            max_peaks=14,
        )

        used_peaks: set[int] = set()
        next_active: list[dict] = []

        # Greedily extend existing tracks to closest matching peak
        for tr in active:
            last_f = tr["freqs"][-1]
            vel = tr["freqs"][-1] - tr["freqs"][-2] if len(tr["freqs"]) >= 2 else 0.0
            pred_f = last_f + 0.6 * vel
            tol = max(max_jump_abs, pred_f * max_jump_frac)

            best_k = -1
            best_dist = tol
            for k in range(p_freqs.size):
                if k in used_peaks:
                    continue
                d = abs(float(p_freqs[k]) - pred_f)
                if d < best_dist:
                    best_dist = d
                    best_k = k

            if best_k >= 0:
                used_peaks.add(best_k)
                tr["times"].append(t_val)
                tr["freqs"].append(float(p_freqs[best_k]))
                tr["dbs"].append(float(p_dbs[best_k]))
                tr["missed"] = 0
                next_active.append(tr)
            else:
                tr["missed"] += 1
                if tr["missed"] <= 3:
                    next_active.append(tr)
                elif len(tr["times"]) >= min_track_frames:
                    finished.append(tr)

        # Spawn new tracks for unmatched strong peaks
        for k in range(p_freqs.size):
            if k in used_peaks:
                continue
            next_active.append(
                {
                    "times": [t_val],
                    "freqs": [float(p_freqs[k])],
                    "dbs": [float(p_dbs[k])],
                    "missed": 0,
                }
            )

        active = next_active

    for tr in active:
        if len(tr["times"]) >= min_track_frames:
            finished.append(tr)

    # Rank tracks by duration * energy so main engine harmonics come first
    scored = []
    for tr in finished:
        length_frac = len(tr["times"]) / float(max(1, n_frames))
        mean_db = float(np.mean(tr["dbs"]))
        strength = length_frac * max(1.0, (mean_db + 60.0))
        scored.append((strength, tr, mean_db))

    scored.sort(key=lambda item: item[0], reverse=True)

    result: list[HarmonicTrackLine] = []
    for idx, (_, tr, mean_db) in enumerate(scored[:max_tracks]):
        result.append(
            HarmonicTrackLine(
                id=idx + 1,
                times=np.array(tr["times"], dtype=np.float64),
                freqs_hz=np.array(tr["freqs"], dtype=np.float64),
                mean_db=mean_db,
            )
        )
    return result
