"""Windowed STFT and dB spectrogram computation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.signal import stft as scipy_stft

from ..workers import CancellationToken

EPS = 1e-10


@dataclass
class StftResult:
    times: np.ndarray  # (T,) seconds
    freqs: np.ndarray  # (F,) Hz
    magnitude: np.ndarray  # (F, T) float32 linear magnitude
    db: np.ndarray  # (F, T) float32 dB relative to full-scale peak (<= 0 dB)
    frame_rms: np.ndarray  # (T,) float32 RMS energy per frame
    sample_rate: int
    fft_size: int
    hop_size: int
    window: str


def compute_stft(
    mono_samples: np.ndarray,
    sample_rate: int,
    fft_size: int = 4096,
    hop_size: int = 512,
    window: str = "hann",
    token: Optional[CancellationToken] = None,
) -> StftResult:
    """Compute STFT magnitude and dB spectrogram for 1D mono float audio."""
    if token is not None:
        token.report(5, "Computing STFT spectrogram...")

    x = np.asarray(mono_samples, dtype=np.float32)
    if x.ndim > 1:
        x = np.mean(x, axis=1, dtype=np.float32)

    n = x.size
    if n == 0:
        empty = np.array([], dtype=np.float32)
        return StftResult(
            times=empty,
            freqs=empty,
            magnitude=np.zeros((0, 0), dtype=np.float32),
            db=np.zeros((0, 0), dtype=np.float32),
            frame_rms=empty,
            sample_rate=sample_rate,
            fft_size=fft_size,
            hop_size=hop_size,
            window=window,
        )

    nperseg = min(int(fft_size), max(64, n))
    hop = max(16, min(int(hop_size), nperseg // 2))
    noverlap = nperseg - hop

    if token is not None:
        token.check_cancelled()

    freqs, times, zxx = scipy_stft(
        x,
        fs=sample_rate,
        window=window,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=int(fft_size),
        boundary="zeros",
        padded=True,
    )

    if token is not None:
        token.report(25, "Converting STFT to dB...")

    mag = np.abs(zxx).astype(np.float32)
    ref = float(np.max(mag)) if mag.size > 0 else 1.0
    ref = max(ref, EPS)
    db = (20.0 * np.log10(np.maximum(mag, EPS) / ref)).astype(np.float32)

    # Compute local time-domain RMS around each frame center for silence/confidence checks
    frame_rms = np.zeros(times.size, dtype=np.float32)
    half = nperseg // 2
    for idx, t in enumerate(times):
        center = int(round(t * sample_rate))
        i0 = max(0, center - half)
        i1 = min(n, center + half)
        if i1 > i0:
            seg = x[i0:i1]
            frame_rms[idx] = float(np.sqrt(np.mean(seg * seg)))

    return StftResult(
        times=times.astype(np.float64),
        freqs=freqs.astype(np.float64),
        magnitude=mag,
        db=db,
        frame_rms=frame_rms,
        sample_rate=int(sample_rate),
        fft_size=int(fft_size),
        hop_size=int(hop),
        window=window,
    )
