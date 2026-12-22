"""Peak, RMS, clipping, DC offset, loudness normalization, and gain/pan processing."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

EPS = 1e-12


@dataclass
class AudioStats:
    peak_linear: float
    peak_db: float
    rms_linear: float
    rms_db: float
    dc_offset: float
    has_clipping: bool
    has_dc_offset: bool


def linear_to_db(value: float) -> float:
    return float(20.0 * np.log10(max(abs(value), EPS)))


def db_to_linear(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def compute_audio_stats(samples: np.ndarray) -> AudioStats:
    """Compute peak, RMS, DC offset, and warning flags on float audio."""
    if samples.size == 0:
        return AudioStats(0.0, -120.0, 0.0, -120.0, 0.0, False, False)

    arr = np.asarray(samples, dtype=np.float64)
    peak = float(np.max(np.abs(arr)))
    rms = float(np.sqrt(np.mean(arr * arr)))
    dc = float(np.mean(arr))

    clipped_count = int(np.sum(np.abs(arr) >= 0.999))
    has_clipping = clipped_count >= 3 or peak >= 1.0
    has_dc_offset = abs(dc) >= 0.01

    return AudioStats(
        peak_linear=peak,
        peak_db=linear_to_db(peak),
        rms_linear=rms,
        rms_db=linear_to_db(rms),
        dc_offset=dc,
        has_clipping=has_clipping,
        has_dc_offset=has_dc_offset,
    )


def compute_loudness_gain_db(samples: np.ndarray, mode: str = "rms", target_db: float = -18.0) -> float:
    """Compute gain delta in dB needed to match target RMS-I or Peak dBFS."""
    if mode == "none" or samples.size == 0:
        return 0.0
    stats = compute_audio_stats(samples)
    measured = stats.rms_db if mode == "rms" else stats.peak_db
    if measured <= -90.0:
        return 0.0
    return float(np.clip(target_db - measured, -36.0, 36.0))


def apply_gain_and_pan(samples: np.ndarray, gain_db: float = 0.0, pan: float = 0.0) -> np.ndarray:
    """Apply gain trim (dB) and optional stereo pan (-1..+1)."""
    out = np.asarray(samples, dtype=np.float32)
    if abs(gain_db) > 1e-4:
        out = out * float(db_to_linear(gain_db))
    p = float(np.clip(pan, -1.0, 1.0))
    if abs(p) > 1e-3:
        angle = (p + 1.0) * 0.25 * np.pi
        gl = float(np.cos(angle))
        gr = float(np.sin(angle))
        if out.ndim == 1:
            out = np.column_stack((out * gl, out * gr)).astype(np.float32)
        elif out.shape[1] >= 2:
            out = out.copy()
            out[:, 0] *= gl
            out[:, 1] *= gr
    return out.astype(np.float32, copy=False)
