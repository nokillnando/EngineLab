"""Tests for project save/load round-trip, hash verification, and portable copy."""

import soundfile as sf

from engine_lab.project.project_io import compute_file_hash, load_project, save_project
from engine_lab.project.project_model import (
    CrossfadeSettings,
    EngineConfig,
    ExtractedSegment,
    LockedRegion,
    LoopDefinition,
    Project,
    RpmCurve,
    RpmPoint,
    SourceRecording,
)
from tests.synth_audio import synthesize_engine_audio


def test_project_save_load_roundtrip_and_portable(tmp_path):
    wav_path = tmp_path / "sweep.wav"
    samples, _, _ = synthesize_engine_audio(lambda t: 1200.0 + 500.0 * t, duration_seconds=1.0, sample_rate=48000)
    sf.write(str(wav_path), samples, 48000, subtype="PCM_16")

    rec = SourceRecording(
        id="rec_001",
        name="sweep.wav",
        file_path=str(wav_path),
        file_hash=compute_file_hash(wav_path),
        sample_rate=48000,
        channels=1,
        duration_seconds=1.0,
        engine_config=EngineConfig(cylinders=6, strokes=4, idle_rpm=750.0, redline_rpm=7200.0),
        rpm_curve=RpmCurve(
            points=[RpmPoint(0.2, 1300.0, 0.92, "automatic"), RpmPoint(0.5, 1450.0, 1.0, "manual")],
            locked_regions=[LockedRegion(0.4, 0.6)],
        ),
    )
    seg = ExtractedSegment(
        id="seg_001",
        name="1500 RPM",
        recording_id="rec_001",
        target_rpm=1500.0,
        measured_rpm=1495.0,
        rpm_std=8.0,
        confidence=0.94,
        start_seconds=0.1,
        end_seconds=0.9,
        sample_rate=48000,
    )
    lp = LoopDefinition(
        id="loop_001",
        name="1500 RPM Loop",
        segment_id="seg_001",
        recording_id="rec_001",
        target_rpm=1500.0,
        measured_rpm=1495.0,
        loop_start_sample=1000,
        loop_end_sample=32000,
        rotation_offset_samples=5000,
        crossfade=CrossfadeSettings(length_ms=30.0, curve="cosine"),
    )
    proj = Project(
        name="Inline6 Test",
        engine_name="RedFox_I6",
        recordings=[rec],
        active_recording_id="rec_001",
        extracted_segments=[seg],
        loops=[lp],
    )

    proj_path = tmp_path / "inline6.rfel.json"
    save_project(proj, proj_path, portable=False)

    reloaded, warnings = load_project(proj_path)
    assert warnings == []
    assert reloaded.name == "Inline6 Test"
    assert reloaded.engine_name == "RedFox_I6"
    assert len(reloaded.recordings) == 1
    assert reloaded.recordings[0].engine_config.cylinders == 6
    assert len(reloaded.recordings[0].rpm_curve.points) == 2
    assert reloaded.recordings[0].rpm_curve.points[1].source == "manual"
    assert len(reloaded.recordings[0].rpm_curve.locked_regions) == 1
    assert len(reloaded.extracted_segments) == 1
    assert len(reloaded.loops) == 1
    assert reloaded.loops[0].rotation_offset_samples == 5000
    assert reloaded.loops[0].crossfade.curve == "cosine"

    # Test portable export copies audio into sources/
    portable_dir = tmp_path / "portable_bundle"
    portable_proj = portable_dir / "portable.rfel.json"
    save_project(proj, portable_proj, portable=True)
    p_loaded, p_warn = load_project(portable_proj)
    assert p_warn == []
    assert "sources" in p_loaded.recordings[0].file_path
