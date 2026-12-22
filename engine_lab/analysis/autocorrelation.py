"""Time-domain autocorrelation periodicity estimator for RPM tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np

from ..workers import CancellationToken


@dataclass
class AutocorrelationResult:
    freqs_hz: np.ndarray  # (T,) estimated fundamental frequency in Hz
    strength: np.ndarray  # (T,) periodicity strength in [0, 1]


def estimate_autocorrelation_track(
    mono_samples: np.ndarray,
    sample_rate: int,
    times: np.ndarray,
    min_freq_hz: float,
    max_freq_hz: float,
    window_samples: int = 4096,
    token: Optional[CancellationToken] = None,
) -> AutocorrelationResult:
    """Estimate periodicity per frame center via FFT-accelerated normalized autocorrelation."""
    n_frames = times.size
    if n_frames == 0 or mono_samples.size == 0:
        empty = np.array([], dtype=np.float64)
        return AutocorrelationResult(empty, empty)

    if token is not None:
        token.report(70, "Running autocorrelation periodicity estimator...")

    x = np.asarray(mono_samples, dtype=np.float32)
    n = x.size
    win_len = min(max(512, int(window_samples)), n)
    half = win_len // 2
    nfft = 1 << (2 * win_len - 1).bit_length()

    min_lag = max(2, int(np.floor(sample_rate / max(max_freq_hz, 1.0))))
    max_lag = min(win_len - 2, int(np.ceil(sample_rate / max(min_freq_hz, 1.0))))
    if max_lag <= min_lag + 2:
        empty = np.zeros(n_frames, dtype=np.float64)
        return AutocorrelationResult(empty, empty)

    freqs_out = np.zeros(n_frames, dtype=np.float64)
    strength_out = np.zeros(n_frames, dtype=np.float64)
    window = np.hanning(win_len).astype(np.float32)

    for idx, t in enumerate(times):
        if token is not None and idx % 50 == 0:
            token.check_cancelled()

        center = int(round(float(t) * sample_rate))
        i0 = max(0, min(n - win_len, center - half))
        frame = x[i0 : i0 + win_len]
        if frame.size < win_len:
            padded = np.zeros(win_len, dtype=np.float32)
            padded[: frame.size] = frame
            frame = padded

        frame = frame - float(np.mean(frame))
        energy = float(np.dot(frame, frame))
        if energy < 1e-9:
            continue

        wframe = frame * window
        w_energy = float(np.dot(wframe, wframe))
        if w_energy < 1e-9:
            continue

        spec = np.fft.rfft(wframe, n=nfft)
        ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[:win_len]
        ac0 = float(ac[0])
        if ac0 <= 1e-12:
            continue

        norm_ac = ac / ac0
        # Compensate for Hanning window triangular autocorrelation decay at larger lags
        search = norm_ac[min_lag : max_lag + 1]
        if search.size < 3:
            continue

        # Find local maxima in valid lag range
        mid = search[1:-1]
        is_peak = (mid > search[:-2]) & (mid >= search[2:])
        peak_idxs = np.flatnonzero(is_peak) + 1
        if peak_idxs.size == 0:
            best_rel = int(np.argmax(search))
        else:
            # Prefer first strong peak (closest to fundamental, avoiding 2*period sub-peaks)
            peak_vals = search[peak_idxs]
            max_val = float(np.max(peak_vals))
            strong = peak_idxs[peak_vals >= max_val * 0.85]
            best_rel = int(strong[0]) if strong.size > 0 else int(peak_idxs[np.argmax(peak_vals)])

        lag = min_lag + best_rel
        # Parabolic interpolation on lag
        if 0 < lag < win_len - 1:
            y0, y1, y2 = float(norm_ac[lag - 1]), float(norm_ac[lag]), float(norm_ac[lag + 1])
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-9:
                delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
            else:
                delta = 0.0
            refined_lag = lag + delta
        else:
            refined_lag = float(lag)

        if refined_lag > 0:
            freqs_out[idx] = float(sample_rate / refined_lag)
            strength_out[idx] = float(np.clip(norm_ac[lag], 0.0, 1.0))

    return AutocorrelationResult(freqs_hz=freqs_out, strength=strength_out)
