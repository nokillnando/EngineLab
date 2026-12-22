"""Tests for RPM analysis, missing-fundamental recovery, confidence, ridge tracking, and locks."""

import numpy as np
import pytest

from engine_lab.analysis.rpm_math import firing_frequency_from_rpm
from engine_lab.analysis.rpm_tracker import (
    analyze_rpm,
    interpolate_curve_range,
    smooth_curve_range,
    track_manual_harmonic_ridge,
)
from engine_lab.project.project_model import (
    EngineConfig,
    LockedRegion,
    RpmAnalysisSettings,
    RpmCurve,
    RpmPoint,
)
from tests.synth_audio import synthesize_engine_audio


@pytest.mark.parametrize(
    "cyl,strokes,start_rpm,end_rpm",
    [
        (4, 4, 1200.0, 5200.0),
        (6, 4, 1000.0, 5500.0),
        (8, 4, 900.0, 5000.0),
        (2, 2, 1500.0, 6000.0),
    ],
)
def test_sweep_rpm_accuracy(cyl, strokes, start_rpm, end_rpm):
    sr = 48000
    dur = 3.5
    samples, _, _ = synthesize_engine_audio(
        rpm_fn=lambda t: start_rpm + (end_rpm - start_rpm) * (t / dur),
        duration_seconds=dur,
        sample_rate=sr,
        cylinders=cyl,
        strokes=strokes,
        noise_level=0.04,
    )
    eng = EngineConfig(cylinders=cyl, strokes=strokes, idle_rpm=700.0, redline_rpm=7000.0)
    settings = RpmAnalysisSettings(fft_size=4096, hop_size=512, smoothing_strength=0.2)

    out = analyze_rpm(samples, sr, eng, settings)
    assert not out.curve.is_empty()

    # Check interior (excluding boundary padding effects)
    eval_t = np.linspace(0.3, dur - 0.3, 40)
    est = out.curve.rpm_at(eval_t)
    truth = start_rpm + (end_rpm - start_rpm) * (eval_t / dur)
    abs_err = np.abs(est - truth)

    assert float(np.median(abs_err)) < 60.0
    assert float(np.percentile(abs_err, 95)) < 140.0
    assert float(np.mean(out.curve.confidence_at(eval_t))) > 0.60


def test_missing_fundamental_recovery():
    """Verify harmonic summation recovers true RPM even when the fundamental (h=1) is completely absent."""
    sr = 48000
    dur = 3.0
    # h=1 amplitude = 0.0, harmonics 2..6 strong
    samples, _, _ = synthesize_engine_audio(
        rpm_fn=lambda t: 1500.0 + 1000.0 * (t / dur),
        duration_seconds=dur,
        sample_rate=sr,
        cylinders=4,
        strokes=4,
        harmonic_amps=(0.0, 1.0, 0.9, 0.7, 0.5, 0.35),
        noise_level=0.03,
    )
    eng = EngineConfig(cylinders=4, strokes=4, idle_rpm=800.0, redline_rpm=6500.0)
    settings = RpmAnalysisSettings(estimator_mode="harmonic", fft_size=4096, hop_size=512)

    out = analyze_rpm(samples, sr, eng, settings)
    eval_t = np.linspace(0.3, dur - 0.3, 30)
    est = out.curve.rpm_at(eval_t)
    truth = 1500.0 + 1000.0 * (eval_t / dur)

    assert float(np.median(np.abs(est - truth))) < 75.0


def test_silence_gap_produces_low_confidence():
    sr = 48000
    dur = 3.0
    samples, t, _ = synthesize_engine_audio(
        rpm_fn=lambda arr: np.full_like(arr, 3000.0),
        duration_seconds=dur,
        sample_rate=sr,
        cylinders=4,
        strokes=4,
    )
    # Zero out middle second
    samples[(t >= 1.0) & (t <= 2.0)] = 0.0

    eng = EngineConfig(cylinders=4, strokes=4, idle_rpm=800.0, redline_rpm=6500.0)
    out = analyze_rpm(samples, sr, eng, RpmAnalysisSettings())

    conf_active = float(out.curve.confidence_at(0.5))
    conf_silent = float(out.curve.confidence_at(1.5))
    assert conf_active > 0.65
    assert conf_silent < 0.25


def test_locked_region_survives_reanalysis():
    sr = 48000
    dur = 2.5
    samples, _, _ = synthesize_engine_audio(
        rpm_fn=lambda arr: np.full_like(arr, 2500.0),
        duration_seconds=dur,
        sample_rate=sr,
    )
    eng = EngineConfig(cylinders=4, strokes=4)
    manual_curve = RpmCurve(
        points=[
            RpmPoint(0.5, 4200.0, 1.0, "manual"),
            RpmPoint(0.75, 4200.0, 1.0, "manual"),
            RpmPoint(1.0, 4200.0, 1.0, "manual"),
        ],
        locked_regions=[LockedRegion(0.45, 1.05)],
    )
    out = analyze_rpm(samples, sr, eng, RpmAnalysisSettings(), existing_curve=manual_curve)
    # Locked manual value must remain untouched while unlocked portion tracks 2500 RPM
    assert out.curve.rpm_at(0.75) == pytest.approx(4200.0, abs=10.0)
    assert out.curve.rpm_at(2.0) == pytest.approx(2500.0, abs=120.0)


def test_manual_ridge_tracking_and_editing():
    sr = 48000
    dur = 2.5
    samples, _, _ = synthesize_engine_audio(
        rpm_fn=lambda t: 1800.0 + 600.0 * (t / dur),
        duration_seconds=dur,
        sample_rate=sr,
    )
    eng = EngineConfig(cylinders=4, strokes=4)
    settings = RpmAnalysisSettings()
    out = analyze_rpm(samples, sr, eng, settings)

    # Click the 2nd harmonic at t = 1.25s (true RPM = 2100 -> f_firing = 70 Hz -> 2nd harmonic = 140 Hz)
    seed_f2 = 2.0 * firing_frequency_from_rpm(2100.0, 4, 4)
    ridge_curve = track_manual_harmonic_ridge(
        out.stft,
        seed_time=1.25,
        seed_freq_hz=seed_f2,
        harmonic_number=2.0,
        engine_config=eng,
        settings=settings,
    )
    assert ridge_curve.rpm_at(1.25) == pytest.approx(2100.0, abs=90.0)

    # Test smoothing & interpolation helpers
    interp = interpolate_curve_range(ridge_curve, 0.5, 1.5)
    assert interp.rpm_at(1.0) == pytest.approx(0.5 * (interp.rpm_at(0.5) + interp.rpm_at(1.5)), abs=15.0)
    smoothed = smooth_curve_range(ridge_curve, 0.3, 2.0, strength=0.6)
    assert not smoothed.is_empty()
