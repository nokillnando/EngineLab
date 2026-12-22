"""Synthetic engine audio generator with known ground-truth RPM curves for testing."""

from __future__ import annotations

from typing import Callable
import numpy as np

from engine_lab.analysis.rpm_math import firing_frequency_from_rpm


def synthesize_engine_audio(
    rpm_fn: Callable[[np.ndarray], np.ndarray],
    duration_seconds: float = 4.0,
    sample_rate: int = 48000,
    cylinders: int = 4,
    strokes: int = 4,
    harmonic_amps: tuple[float, ...] = (1.0, 0.8, 0.55, 0.35, 0.2, 0.12),
    noise_level: float = 0.03,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a synthetic engine recording with exact ground-truth RPM trajectory.

    Returns (samples_float32, times_seconds, true_rpm_per_sample).
    """
    rng = np.random.default_rng(seed)
    n = int(round(duration_seconds * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rpm_curve = np.asarray(rpm_fn(t), dtype=np.float64)

    f0 = np.array(
        [firing_frequency_from_rpm(r, cylinders, strokes) for r in rpm_curve],
        dtype=np.float64,
    )
    phase = 2.0 * np.pi * np.cumsum(f0) / float(sample_rate)

    signal = np.zeros(n, dtype=np.float64)
    for h_idx, amp in enumerate(harmonic_amps, start=1):
        if amp <= 0.0:
            continue
        # Slight phase offset per harmonic for realistic asymmetric waveform
        signal += amp * np.sin(h_idx * phase + 0.25 * h_idx)

    if noise_level > 0.0:
        signal += rng.normal(0.0, noise_level, size=n)

    peak = float(np.max(np.abs(signal)))
    if peak > 1e-6:
        signal = 0.75 * (signal / peak)

    return signal.astype(np.float32), t, rpm_curve
