"""Per-frame spectral peak detection with parabolic interpolation and ridge tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.signal import find_peaks

from .stft import StftResult


@dataclass
class SpectralTrackResult:
    freqs_hz: np.ndarray  # (T,) tracked frequency per frame
    prominences_db: np.ndarray  # (T,) peak prominence in dB


def find_frame_peaks(
    freqs: np.ndarray,
    frame_db: np.ndarray,
    min_freq_hz: float,
    max_freq_hz: float,
    threshold_db: float = -45.0,
    max_peaks: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detect local spectral peaks in a single dB frame with parabolic interpolation."""
    if freqs.size < 3 or frame_db.size != freqs.size:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty

    mask = (freqs >= min_freq_hz) & (freqs <= max_freq_hz)
    indices = np.flatnonzero(mask)
    if indices.size < 3:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty

    start_idx = int(indices[0])
    sub_db = frame_db[indices].astype(np.float64)
    floor_db = float(np.median(sub_db))
    eff_thresh = max(threshold_db, floor_db + 3.0)

    peaks_rel, props = find_peaks(sub_db, height=eff_thresh, prominence=2.0, distance=2)
    if peaks_rel.size == 0:
        # Relax to strongest local maximum if nothing cleared prominence
        peaks_rel, props = find_peaks(sub_db, height=threshold_db, distance=2)
    if peaks_rel.size == 0:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty

    heights = props["peak_heights"]
    proms = props.get("prominences", heights - floor_db)

    order = np.argsort(heights)[::-1][:max_peaks]
    peaks_rel = peaks_rel[order]
    heights = heights[order]
    proms = proms[order]

    df = float(freqs[1] - freqs[0]) if freqs.size > 1 else 1.0
    refined_freqs = np.empty(peaks_rel.size, dtype=np.float64)

    for k, rel_i in enumerate(peaks_rel):
        gi = start_idx + int(rel_i)
        if 0 < gi < freqs.size - 1:
            y0 = float(frame_db[gi - 1])
            y1 = float(frame_db[gi])
            y2 = float(frame_db[gi + 1])
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-9:
                delta = 0.5 * (y0 - y2) / denom
                delta = float(np.clip(delta, -0.5, 0.5))
            else:
                delta = 0.0
            refined_freqs[k] = float(freqs[gi]) + delta * df
        else:
            refined_freqs[k] = float(freqs[gi])

    return refined_freqs, heights.astype(np.float64), proms.astype(np.float64)


def track_spectral_peaks(
    stft_res: StftResult,
    min_freq_hz: float,
    max_freq_hz: float,
    threshold_db: float = -45.0,
    max_freq_rate_hz_per_s: float = 200.0,
) -> SpectralTrackResult:
    """Track the dominant continuous spectral peak across frames."""
    n_frames = stft_res.times.size
    if n_frames == 0:
        empty = np.array([], dtype=np.float64)
        return SpectralTrackResult(empty, empty)

    dt = float(np.median(np.diff(stft_res.times))) if n_frames > 1 else 0.01
    max_step = max(8.0, max_freq_rate_hz_per_s * dt * 1.5)

    tracked = np.zeros(n_frames, dtype=np.float64)
    proms = np.zeros(n_frames, dtype=np.float64)

    prev_f: Optional[float] = None
    for t_idx in range(n_frames):
        p_freqs, p_dbs, p_proms = find_frame_peaks(
            stft_res.freqs,
            stft_res.db[:, t_idx],
            min_freq_hz=min_freq_hz,
            max_freq_hz=max_freq_hz,
            threshold_db=threshold_db,
            max_peaks=12,
        )
        if p_freqs.size == 0:
            tracked[t_idx] = prev_f if prev_f is not None else 0.0
            proms[t_idx] = 0.0
            continue

        if prev_f is None or prev_f <= 0.0:
            best = 0
        else:
            # Balance peak strength and temporal continuity
            dist = np.abs(p_freqs - prev_f)
            penalty = np.where(dist <= max_step, (dist / max_step) * 8.0, 25.0 + (dist / max_step) * 15.0)
            score = p_dbs - penalty
            best = int(np.argmax(score))

        tracked[t_idx] = float(p_freqs[best])
        proms[t_idx] = float(p_proms[best])
        prev_f = tracked[t_idx]

    return SpectralTrackResult(freqs_hz=tracked, prominences_db=proms)


def track_ridge_from_seed(
    stft_res: StftResult,
    seed_time: float,
    seed_freq_hz: float,
    min_freq_hz: float,
    max_freq_hz: float,
    max_freq_rate_hz_per_s: float = 350.0,
    direction: str = "bidirectional",
    threshold_db: float = -55.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Track a user-clicked spectrogram ridge forward, backward, or bidirectionally.

    Returns (frame_indices, tracked_freqs_hz, confidence_per_frame).
    """
    times = stft_res.times
    n_frames = times.size
    if n_frames == 0:
        empty = np.array([], dtype=np.float64)
        return np.array([], dtype=np.int64), empty, empty

    seed_idx = int(np.argmin(np.abs(times - seed_time)))
    dt = float(np.median(np.diff(times))) if n_frames > 1 else 0.01
    df_bin = float(stft_res.freqs[1] - stft_res.freqs[0]) if stft_res.freqs.size > 1 else 1.0
    max_step = max(df_bin * 3.0, max_freq_rate_hz_per_s * dt * 1.5)

    def refine_near(t_idx: int, target_f: float, radius_hz: float) -> tuple[float, float]:
        lo = max(min_freq_hz, target_f - radius_hz)
        hi = min(max_freq_hz, target_f + radius_hz)
        p_freqs, p_dbs, p_proms = find_frame_peaks(
            stft_res.freqs,
            stft_res.db[:, t_idx],
            min_freq_hz=lo,
            max_freq_hz=hi,
            threshold_db=threshold_db,
            max_peaks=6,
        )
        if p_freqs.size == 0:
            # Fallback to local bin maximum in neighborhood
            mask = (stft_res.freqs >= lo) & (stft_res.freqs <= hi)
            idx = np.flatnonzero(mask)
            if idx.size == 0:
                return target_f, 0.2
            local_db = stft_res.db[idx, t_idx]
            rel = int(np.argmax(local_db))
            best_f = float(stft_res.freqs[idx[rel]])
            prom = float(local_db[rel] - np.median(stft_res.db[:, t_idx]))
            conf = float(np.clip(prom / 25.0, 0.1, 0.7))
            return best_f, conf

        dist = np.abs(p_freqs - target_f)
        score = p_dbs - (dist / max(radius_hz, 1.0)) * 12.0
        best = int(np.argmax(score))
        conf = float(np.clip(p_proms[best] / 25.0, 0.25, 1.0))
        return float(p_freqs[best]), conf

    seed_f, seed_conf = refine_near(seed_idx, seed_freq_hz, max(15.0, seed_freq_hz * 0.08))
    out_freqs = np.full(n_frames, np.nan, dtype=np.float64)
    out_confs = np.zeros(n_frames, dtype=np.float64)
    out_freqs[seed_idx] = seed_f
    out_confs[seed_idx] = max(seed_conf, 0.85)

    if direction in ("forward", "bidirectional"):
        cur_f = seed_f
        vel = 0.0
        for t_idx in range(seed_idx + 1, n_frames):
            pred = float(np.clip(cur_f + vel, min_freq_hz, max_freq_hz))
            nxt_f, conf = refine_near(t_idx, pred, max_step)
            vel = 0.5 * vel + 0.5 * (nxt_f - cur_f)
            cur_f = nxt_f
            out_freqs[t_idx] = cur_f
            out_confs[t_idx] = conf

    if direction in ("backward", "bidirectional"):
        cur_f = seed_f
        vel = 0.0
        for t_idx in range(seed_idx - 1, -1, -1):
            pred = float(np.clip(cur_f + vel, min_freq_hz, max_freq_hz))
            nxt_f, conf = refine_near(t_idx, pred, max_step)
            vel = 0.5 * vel + 0.5 * (nxt_f - cur_f)
            cur_f = nxt_f
            out_freqs[t_idx] = cur_f
            out_confs[t_idx] = conf

    valid = np.flatnonzero(~np.isnan(out_freqs))
    return valid, out_freqs[valid], out_confs[valid]
