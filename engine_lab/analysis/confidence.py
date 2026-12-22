"""Multi-factor RPM tracking confidence calculation."""

from __future__ import annotations

import numpy as np


def compute_tracking_confidence(
    times: np.ndarray,
    rpms: np.ndarray,
    frame_rms: np.ndarray,
    harmonic_consistency: np.ndarray,
    prominence_db: np.ndarray,
    autocorr_freqs_hz: np.ndarray,
    autocorr_strength: np.ndarray,
    tracked_freqs_hz: np.ndarray,
    idle_rpm: float,
    redline_rpm: float,
    max_rpm_rate: float,
) -> np.ndarray:
    """Compute per-frame confidence in [0, 1] from five diagnostic factors.

    Factors:
    1. Harmonic-family consistency.
    2. Peak prominence above noise floor.
    3. Temporal continuity vs max_rpm_rate.
    4. Agreement between spectral/harmonic and autocorrelation estimators.
    5. Plausibility against configured RPM bounds and non-silence signal level.
    """
    n = times.size
    if n == 0:
        return np.array([], dtype=np.float64)

    # 1. Harmonic consistency (already in [0, 1])
    c_harm = np.clip(harmonic_consistency, 0.0, 1.0)

    # 2. Peak prominence: 0 dB -> 0.0, 22+ dB -> 1.0
    c_prom = np.clip((prominence_db - 2.0) / 20.0, 0.0, 1.0)

    # 3. Temporal continuity
    c_cont = np.ones(n, dtype=np.float64)
    if n > 1:
        dt = np.maximum(np.diff(times), 1e-4)
        rates = np.abs(np.diff(rpms)) / dt
        step_score = np.clip(1.0 - np.maximum(0.0, rates - max_rpm_rate * 0.6) / max(max_rpm_rate, 100.0), 0.0, 1.0)
        c_cont[:-1] = np.minimum(c_cont[:-1], step_score)
        c_cont[1:] = np.minimum(c_cont[1:], step_score)

    # 4. Estimator agreement (allowing harmonic/octave ratio tolerance when autocorr locks on 2x or 0.5x)
    c_agree = np.full(n, 0.5, dtype=np.float64)
    valid_ac = (autocorr_freqs_hz > 1.0) & (tracked_freqs_hz > 1.0) & (autocorr_strength > 0.15)
    if np.any(valid_ac):
        ratio = autocorr_freqs_hz[valid_ac] / tracked_freqs_hz[valid_ac]
        # Exact match (ratio ~ 1.0) gets full credit; 2x or 0.5x partial credit
        err_exact = np.abs(ratio - 1.0)
        err_oct = np.minimum(np.abs(ratio - 2.0), np.abs(ratio - 0.5))
        exact_score = np.clip(1.0 - err_exact / 0.10, 0.0, 1.0)
        oct_score = np.clip(1.0 - err_oct / 0.10, 0.0, 1.0) * 0.65
        c_agree[valid_ac] = np.maximum(exact_score, oct_score) * np.clip(autocorr_strength[valid_ac] / 0.4, 0.4, 1.0)

    # 5. Plausibility against RPM limits and signal level
    lo_rpm = max(100.0, idle_rpm * 0.55)
    hi_rpm = max(lo_rpm + 200.0, redline_rpm * 1.15)
    in_bounds = (rpms >= lo_rpm) & (rpms <= hi_rpm)
    c_plaus = np.where(in_bounds, 1.0, 0.15)

    # Silence / near-silence attenuation
    rms_ref = float(np.percentile(frame_rms, 90)) if frame_rms.size > 0 else 1.0
    rms_ref = max(rms_ref, 1e-6)
    rel_rms = frame_rms / rms_ref
    c_level = np.clip((rel_rms - 0.02) / 0.12, 0.0, 1.0)

    raw = (
        0.30 * c_harm
        + 0.25 * c_prom
        + 0.20 * c_cont
        + 0.15 * c_agree
        + 0.10 * c_plaus
    )
    confidence = np.clip(raw * c_level * np.where(in_bounds, 1.0, 0.35), 0.0, 1.0)
    return confidence.astype(np.float64)
