"""Tests for target RPM generation, stable-segment scoring, and bounded extraction."""

import numpy as np
import pytest

from engine_lab.audio.loader import AudioBuffer
from engine_lab.extraction.segment_extractor import extract_segment_from_candidate, slice_segment_audio
from engine_lab.extraction.stability import find_stable_candidates
from engine_lab.extraction.targets import generate_target_rpms
from engine_lab.project.project_model import (
    EngineConfig,
    RpmCurve,
    RpmPoint,
    SourceRecording,
    TargetRpmConfig,
)
from tests.synth_audio import synthesize_engine_audio


def test_target_rpm_generation_modes():
    eng = EngineConfig(cylinders=4, strokes=4, idle_rpm=850.0, redline_rpm=6800.0)
    curve = RpmCurve(
        points=[
            RpmPoint(0.0, 900.0, 0.9),
            RpmPoint(5.0, 5200.0, 0.9),
        ]
    )

    cfg = TargetRpmConfig(
        mode="range",
        start_rpm=1000.0,
        end_rpm=6500.0,
        step_rpm=1000.0,
        include_idle=True,
        include_redline=True,
        clamp_to_detected=True,
        max_rpm_deviation=100.0,
    )
    targets = generate_target_rpms(cfg, eng, curve)
    # 6000 and 6800 should be clamped out; 850 (within margin of 900) through 5000 remain sorted
    assert targets == sorted(targets)
    assert 1000.0 in targets
    assert 5000.0 in targets
    assert 6000.0 not in targets

    custom_cfg = TargetRpmConfig(
        mode="custom",
        custom_targets=[4000.0, 1500.0, 2500.0, 1500.0],
        include_idle=False,
        clamp_to_detected=False,
    )
    assert generate_target_rpms(custom_cfg, eng, curve) == [1500.0, 2500.0, 4000.0]


def test_stability_prefers_steady_plateau_over_ramp():
    """Recording ramps quickly past 3000 RPM at t=1s, then holds steady at 3000 RPM from t=3.5..5.5s."""
    sr = 48000
    dur = 6.0

    def rpm_profile(t: np.ndarray) -> np.ndarray:
        out = np.empty_like(t)
        # 0..2s: steep ramp 1500 -> 4500 (crosses 3000 at t=1.0s with 1500 RPM/s slope)
        m1 = t < 2.0
        out[m1] = 1500.0 + 1500.0 * t[m1]
        # 2..3.5s: ramp back down 4500 -> 3000
        m2 = (t >= 2.0) & (t < 3.5)
        out[m2] = 4500.0 - 1000.0 * (t[m2] - 2.0)
        # 3.5..6.0s: rock-steady plateau at 3000 RPM
        m3 = t >= 3.5
        out[m3] = 3000.0
        return out

    samples, _, _ = synthesize_engine_audio(rpm_profile, duration_seconds=dur, sample_rate=sr)
    t_pts = np.linspace(0.0, dur, 241)
    r_pts = rpm_profile(t_pts)
    curve = RpmCurve(points=[RpmPoint(float(ti), float(ri), 0.95) for ti, ri in zip(t_pts, r_pts)])

    rec = SourceRecording(
        id="rec_test",
        name="test.wav",
        file_path="test.wav",
        sample_rate=sr,
        channels=1,
        duration_seconds=dur,
        rpm_curve=curve,
    )
    cfg = TargetRpmConfig(segment_duration_seconds=0.8, max_alternatives=3, search_window_seconds=1.5)
    cands = find_stable_candidates(rec, samples, sr, [3000.0], cfg)
    assert len(cands) >= 1

    best = cands[0]
    assert best.rank == 0
    # Must select the steady plateau (t >= 3.5s) rather than the fast crossing at t=1.0s
    assert best.start_seconds >= 3.4
    assert best.end_seconds <= dur
    assert best.rpm_std < 25.0
    assert abs(best.rpm_slope) < 50.0

    # Verify extracted segment matches bounds and slice
    buf = AudioBuffer(samples=samples[:, None], sample_rate=sr, subtype="FLOAT", source_path="test.wav")
    seg = extract_segment_from_candidate(best, rec, buf)
    assert 0.0 <= seg.start_seconds < seg.end_seconds <= dur
    sliced = slice_segment_audio(seg, buf, channel_mode="mono")
    assert sliced.size == int(round((seg.end_seconds - seg.start_seconds) * sr))
