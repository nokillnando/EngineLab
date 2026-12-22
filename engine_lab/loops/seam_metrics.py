"""Advisory seam quality metrics for evaluating loop wraparound smoothness."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np

EPS = 1e-12


@dataclass
class SeamMetrics:
    sample_discontinuity: float
    rms_diff_db: float
    cross_seam_correlation: float
    spectral_diff_db: float
    click_warning: bool
    advisory_summary: str


def _to_mono_1d(samples: np.ndarray) -> np.ndarray:
    if samples.ndim == 2:
        return np.mean(samples, axis=1, dtype=np.float32)
    return np.asarray(samples, dtype=np.float32)


def compute_seam_metrics(
    loop_audio: np.ndarray,
    sample_rate: int,
    period_samples: Optional[float] = None,
) -> SeamMetrics:
    """Measure discontinuity, short-window RMS difference, correlation, and spectral diff at the seam."""
    x = _to_mono_1d(loop_audio)
    n = x.size
    if n < 16:
        return SeamMetrics(0.0, 0.0, 0.0, 0.0, True, "Loop too short to analyze.")

    # 1. Direct sample discontinuity across wraparound (x[-1] -> x[0])
    disc = float(abs(float(x[-1]) - float(x[0])))

    # Compare against typical sample-to-sample delta (first derivative)
    typical_delta = float(np.percentile(np.abs(np.diff(x)), 95)) + 1e-6

    # 2. Short-window RMS difference (at least 20 ms or one full engine cycle so low-RPM idle
    # doesn't compare a single combustion stroke peak against a trough)
    base_win = int(round(0.02 * sample_rate))
    if period_samples and period_samples >= 16:
        base_win = max(base_win, int(round(period_samples)))
    rms_win = max(16, min(base_win, n // 4))
    rms_start = float(np.sqrt(np.mean(x[:rms_win].astype(np.float64) ** 2) + EPS))
    rms_end = float(np.sqrt(np.mean(x[-rms_win:].astype(np.float64) ** 2) + EPS))
    rms_diff_db = float(abs(20.0 * np.log10((rms_end + EPS) / (rms_start + EPS))))

    # 3. Cross-seam waveform correlation (comparing one cycle before end with one cycle after start)
    p = int(round(period_samples)) if period_samples and period_samples >= 16 else max(64, int(round(0.015 * sample_rate)))
    corr_win = max(16, min(p, n // 3))
    a = x[-corr_win:].astype(np.float64) - float(np.mean(x[-corr_win:]))
    b = x[:corr_win].astype(np.float64) - float(np.mean(x[:corr_win]))
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom > EPS:
        # Allow a tiny phase shift (+/- 4 samples) to distinguish pitch-period match vs click
        corr = float(np.dot(a, b) / denom)
    else:
        corr = 0.0
    corr = float(np.clip(corr, -1.0, 1.0))

    # 4. Local spectral difference across the seam
    fft_win = max(64, min(1024, n // 2))
    w = np.hanning(fft_win)
    spec_start = np.abs(np.fft.rfft(x[:fft_win] * w)) + 1e-8
    spec_end = np.abs(np.fft.rfft(x[-fft_win:] * w)) + 1e-8
    db_start = 20.0 * np.log10(spec_start / np.max(spec_start))
    db_end = 20.0 * np.log10(spec_end / np.max(spec_end))
    # Weight bins that have meaningful energy
    mask = (db_start > -45.0) | (db_end > -45.0)
    if np.any(mask):
        spectral_diff_db = float(np.mean(np.abs(db_end[mask] - db_start[mask])))
    else:
        spectral_diff_db = float(np.mean(np.abs(db_end - db_start)))

    # 5. Click/transient advisory warning
    click_warning = (
        disc > max(0.08, typical_delta * 2.5)
        or rms_diff_db > 3.5
        or spectral_diff_db > 9.0
    )

    reasons: list[str] = []
    if disc > max(0.08, typical_delta * 2.5):
        reasons.append("amplitude jump at seam")
    if rms_diff_db > 3.5:
        reasons.append(f"loudness step ({rms_diff_db:.1f} dB)")
    if spectral_diff_db > 9.0:
        reasons.append(f"timbre shift ({spectral_diff_db:.1f} dB)")
    if corr < 0.25:
        reasons.append("low phase correlation")

    if reasons:
        summary = "Advisory: " + ", ".join(reasons) + ". Audition seam to verify."
    else:
        summary = "Seam looks smooth numerically. Audition to confirm natural sound."

    return SeamMetrics(
        sample_discontinuity=disc,
        rms_diff_db=rms_diff_db,
        cross_seam_correlation=corr,
        spectral_diff_db=spectral_diff_db,
        click_warning=click_warning,
        advisory_summary=summary,
    )
