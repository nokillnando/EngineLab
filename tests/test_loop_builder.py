"""Tests for zero-crossing snap, cycle detection, seam metrics, and granular loop builder."""

import numpy as np
import pytest

from engine_lab.loops.cycle_detection import estimate_period_samples, suggest_cycle_snap_candidates
from engine_lab.loops.loop_builder import (
    build_granular_loop,
    build_seam_preview_audio,
    create_default_loop_definition,
)
from engine_lab.loops.zero_crossing import snap_pair_to_zero_crossings
from engine_lab.project.project_model import EngineConfig, ExtractedSegment
from tests.synth_audio import synthesize_engine_audio


def test_granular_loop_builder_produces_clean_loop():
    sr = 48000
    dur = 1.2
    rpm = 3000.0
    samples, _, _ = synthesize_engine_audio(
        rpm_fn=lambda arr: np.full_like(arr, rpm),
        duration_seconds=dur,
        sample_rate=sr,
        cylinders=4,
        strokes=4,
        noise_level=0.01,
    )
    eng = EngineConfig(cylinders=4, strokes=4)
    # Expected firing freq = 100 Hz -> period = 480 samples
    est_period = estimate_period_samples(samples, sr, rpm, cylinders=4, strokes=4)
    assert est_period == pytest.approx(480.0, abs=4.0)

    seg = ExtractedSegment(
        id="seg_1",
        name="3000 RPM",
        recording_id="rec_1",
        target_rpm=rpm,
        measured_rpm=rpm,
        rpm_std=1.0,
        confidence=0.95,
        start_seconds=0.0,
        end_seconds=dur,
        sample_rate=sr,
    )
    loop_def = create_default_loop_definition(seg, samples, sr, eng, crossfade_ms=20.0)
    built = build_granular_loop(samples, sr, loop_def, eng)

    assert built.audio.size > 0
    assert np.all(np.isfinite(built.audio))
    assert float(np.max(np.abs(built.audio))) <= 1.0
    assert built.metrics.sample_discontinuity < 0.05
    assert built.metrics.cross_seam_correlation > 0.75
    assert not built.metrics.click_warning


def test_swap_halves_and_repeat_duration():
    sr = 48000
    samples, _, _ = synthesize_engine_audio(
        rpm_fn=lambda arr: np.full_like(arr, 2400.0),
        duration_seconds=1.0,
        sample_rate=sr,
        noise_level=0.01,
    )
    eng = EngineConfig(cylinders=4, strokes=4)
    seg = ExtractedSegment(
        id="seg_2",
        name="2400 RPM",
        recording_id="rec_1",
        target_rpm=2400.0,
        measured_rpm=2400.0,
        rpm_std=0.5,
        confidence=0.95,
        start_seconds=0.0,
        end_seconds=1.0,
        sample_rate=sr,
    )
    lp = create_default_loop_definition(seg, samples, sr, eng)
    base = build_granular_loop(samples, sr, lp, eng)

    # Swap halves is an exact circular rotation preserving energy and sample multiset
    lp_rot = lp.copy()
    lp_rot.rotation_offset_samples = base.base_loop_length // 2
    rotated = build_granular_loop(samples, sr, lp_rot, eng)
    assert rotated.audio.shape == base.audio.shape
    assert np.allclose(np.roll(base.audio, -(base.base_loop_length // 2)), rotated.audio)

    # Repeat loop to target duration
    lp_rep = lp.copy()
    lp_rep.duration_mode = "repeat_loop"
    lp_rep.target_duration_seconds = 2.0
    repeated = build_granular_loop(samples, sr, lp_rep, eng)
    assert repeated.audio.shape[0] % base.base_loop_length == 0
    assert repeated.audio.shape[0] >= base.base_loop_length * 2

    # Seam preview audio length check
    seam_prev = build_seam_preview_audio(base.audio, sr, half_window_seconds=0.2)
    assert seam_prev.shape[0] == int(round(0.4 * sr))


def test_zero_crossing_and_cycle_candidates():
    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr
    sig = np.sin(2.0 * np.pi * 80.0 * t).astype(np.float32)  # period = 600 samples
    s, e = snap_pair_to_zero_crossings(sig, 1220, 12000 + 25, search_radius=300)
    assert sig[s - 1] <= 0.0 and sig[s] > 0.0
    assert sig[e - 1] <= 0.0 and sig[e] > 0.0

    cands = suggest_cycle_snap_candidates(sig, sr, start_idx=s, current_end_idx=e, rpm=2400.0, cylinders=4, strokes=4)
    assert len(cands) >= 1
    assert cands[0].correlation > 0.95
