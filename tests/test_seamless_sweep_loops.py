"""Rigorous DSP tests verifying pitch flattening, exact 720-degree cycle length, WSOLA seamlessness, and Engine Simulator."""

import numpy as np
import pytest

from engine_lab.analysis.harmonic_tracks import extract_harmonic_tracks
from engine_lab.analysis.rpm_tracker import analyze_rpm
from engine_lab.extraction.targets import auto_pick_sweep_targets
from engine_lab.loops.loop_builder import build_sweep_seamless_loop, create_sweep_loop_definition
from engine_lab.loops.seamless_synth import full_engine_cycle_samples
from engine_lab.project.project_model import EngineConfig, RpmAnalysisSettings
from engine_lab.simulator.engine_simulator import EngineSimulatorAudio, SimSampleSlot
from tests.synth_audio import synthesize_engine_audio


def test_fast_continuous_sweep_produces_flat_pitch_seamless_loops():
    """Simulate a 4.65s continuous rev-up sweep (1800 -> 6800 RPM, ~1075 RPM/s) like a real car pull.

    Verifies that every extracted 1.0s loop:
    1. Has FLAT constant RPM (no rev-up glide!)
    2. Is snapped to an exact integer multiple of the full 720-degree 4-stroke cycle
    3. Wraps seamlessly across the loop boundary with high correlation and no click warning
    """
    sr = 44100
    dur = 4.65
    samples, t, _ = synthesize_engine_audio(
        rpm_fn=lambda x: 1800.0 + 5000.0 * (x / dur),
        duration_seconds=dur,
        sample_rate=sr,
        cylinders=4,
        strokes=4,
        noise_level=0.02,
    )
    # Add realistic sweep loudness increase (+8 dB from idle to redline) to test envelope leveling
    samples = (samples * np.linspace(0.45, 1.1, samples.size, dtype=np.float32)).astype(np.float32)

    eng = EngineConfig(cylinders=4, strokes=4, idle_rpm=800.0, redline_rpm=7500.0)
    analysis = analyze_rpm(samples, sr, eng, RpmAnalysisSettings(fft_size=4096, hop_size=512))

    # Harmonic track extraction finds multiple tracks
    tracks = extract_harmonic_tracks(analysis.stft, min_freq_hz=20.0, max_freq_hz=1500.0)
    assert len(tracks) >= 2

    # Auto-pick 5 targets across the sweep
    targets = auto_pick_sweep_targets(analysis.curve, eng, duration_seconds=dur, count=5, loop_duration_ms=1000)
    assert len(targets) == 5

    sim_slots: list[SimSampleSlot] = []
    for tgt in targets:
        lp = create_sweep_loop_definition(
            recording_id="rec_sweep",
            recording_stem="nissan_240sx",
            target_rpm=tgt.target_rpm,
            center_seconds=tgt.center_seconds,
            start_seconds=tgt.start_seconds,
            end_seconds=tgt.end_seconds,
            sample_rate=sr,
            engine_config=eng,
            target_duration_seconds=1.0,
        )
        built = build_sweep_seamless_loop(samples, sr, analysis.curve, lp, eng)
        audio = built.audio

        assert audio.size > int(0.85 * sr)
        assert np.all(np.isfinite(audio))
        assert float(np.max(np.abs(audio))) <= 1.0

        # 1. Verify exact integer multiple of full 720-degree cycle period
        expected_cycle = full_engine_cycle_samples(tgt.target_rpm, sr, strokes=4)
        n_cycles = audio.shape[0] / expected_cycle
        assert abs(n_cycles - round(n_cycles)) < 0.08

        # 2. Verify pitch flattening removed the ~1075 RPM/s sweep glide!
        # Re-analyze the built loop itself: its RPM must be rock-steady at target_rpm!
        loop_analysis = analyze_rpm(audio, sr, eng, RpmAnalysisSettings(fft_size=4096, hop_size=512))
        eval_t = np.linspace(0.15, (audio.shape[0] / sr) - 0.15, 25)
        est_rpms = loop_analysis.curve.rpm_at(eval_t)
        assert float(np.std(est_rpms)) < 45.0, f"Loop at {tgt.target_rpm} RPM still has pitch glide: std={np.std(est_rpms)}"
        assert float(np.median(est_rpms)) == pytest.approx(tgt.target_rpm, abs=90.0)

        # 3. Verify seamless wraparound quality (no click, high correlation, flat loudness)
        assert built.metrics.cross_seam_correlation > 0.80
        assert built.metrics.rms_diff_db < 2.0
        assert not built.metrics.click_warning

        sim_slots.append(
            SimSampleSlot(
                loop_id=lp.id,
                name=lp.name,
                rpm=lp.target_rpm,
                audio=audio,
                sample_rate=sr,
            )
        )

    # 4. Verify Engine Simulator smoothly revs through all 5 synthesized loops
    sim = EngineSimulatorAudio(sample_rate=sr)
    sim.load_slots(sim_slots, sr)
    sim.start_ramp(targets[0].target_rpm, targets[-1].target_rpm, duration_s=2.0, loop=False)
    blocks = [sim.render_block(1024) for _ in range(30)]
    rendered = np.concatenate(blocks, axis=0)
    assert rendered.shape == (30 * 1024, 2)
    assert np.all(np.isfinite(rendered))
    assert float(np.sqrt(np.mean(rendered * rendered))) > 0.05
    assert sim.current_rpm > targets[0].target_rpm + 500.0


@pytest.mark.parametrize("mode", ["resynthesis", "granular", "concatenative", "harmonic", "standard"])
def test_all_five_refine_modes_produce_clean_seamless_loops(mode):
    sr = 44100
    dur = 3.0
    samples, _, _ = synthesize_engine_audio(
        rpm_fn=lambda x: 2000.0 + 3000.0 * (x / dur),
        duration_seconds=dur,
        sample_rate=sr,
        cylinders=4,
        strokes=4,
        noise_level=0.03,
    )
    eng = EngineConfig(cylinders=4, strokes=4, idle_rpm=600.0, redline_rpm=7500.0)
    analysis = analyze_rpm(samples, sr, eng, RpmAnalysisSettings(min_freq_hz=10.0))
    lp = create_sweep_loop_definition(
        "rec", "car", 3500.0, 1.5, 1.15, 1.85, sr, eng, target_duration_seconds=1.0,
        refine_mode=mode, natural_drift=0.15, noise_texture=0.25,
    )
    built = build_sweep_seamless_loop(samples, sr, analysis.curve, lp, eng)
    assert built.audio.size > int(0.8 * sr)
    assert np.all(np.isfinite(built.audio))
    assert built.metrics.cross_seam_correlation > 0.75
    assert not built.metrics.click_warning


def test_resynthesis_recovers_from_mismatched_cylinder_count():
    """If a user leaves 8-cyl selected on a 5-cyl / V10 engine (non-integer period mismatch),
    resynthesis must auto-recover the true harmonic cycle period instead of turning into white noise."""
    from engine_lab.loops.resynthesis import resynthesize_engine_loop

    sr = 44100
    # True 5-cyl 4-stroke engine holding 3600 RPM (f_cycle = 30 Hz, f_fire = 150 Hz)
    samples, _, _ = synthesize_engine_audio(
        rpm_fn=lambda t: np.full_like(t, 3600.0),
        duration_seconds=0.8,
        sample_rate=sr,
        cylinders=5,
        strokes=4,
        noise_level=0.04,
    )
    # User mistakenly leaves 8-cyl 4-stroke selected on the 150 Hz ridge -> nominal RPM = 150 * 15 = 2250 RPM!
    res = resynthesize_engine_loop(
        samples, sr, target_rpm=2250.0, target_duration_seconds=1.0, cylinders=8, strokes=4, include_noise=True
    )
    # Output must stay harmonic (not collapsed into white noise) and preserve true 150 Hz / 30 Hz comb
    W = np.abs(np.fft.rfft(res.audio)) ** 2
    fr = np.fft.rfftfreq(res.audio.size, 1.0 / sr)
    f_c = sr / res.cycle_period_samples
    sub = (fr >= 20.0) & (fr < 2500.0)
    rem = np.abs(np.mod(fr[sub] + 0.5 * f_c, f_c) - 0.5 * f_c)
    on_harm_frac = float(W[sub][rem <= 2.5].sum() / (W[sub].sum() + 1e-12))
    assert on_harm_frac > 0.70, f"Expected harmonic recovery (>70%), got {100*on_harm_frac:.1f}%"
    assert res.metrics.cross_seam_correlation > 0.85
    assert not res.metrics.click_warning
