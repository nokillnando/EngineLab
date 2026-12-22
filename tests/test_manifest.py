"""Tests for batch WAV export, filename sanitization, resampling, and manifest schema."""

import json
import numpy as np
import pytest
import soundfile as sf

from engine_lab.export.manifest import build_manifest, build_manifest_entry, write_manifest
from engine_lab.export.ogg_export import export_ogg_file
from engine_lab.export.wav_export import export_wav_file, render_filename, sanitize_filename


def test_filename_sanitization_and_templates():
    assert sanitize_filename("Red Fox: V8 / Turbo?*") == "Red_Fox_V8_Turbo"
    fname = render_filename("{engine}_{rpm}.wav", "Red Fox: I4", "Base", 2500.4)
    assert fname == "Red_Fox_I4_2500.wav"
    fname2 = render_filename("{bank}_{rpm}_{type}.wav", "Eng", "High Load", 4000, "idle")
    assert fname2 == "High_Load_4000_idle.wav"


@pytest.mark.parametrize(
    "fmt,expected_subtype",
    [
        ("wav_16", "PCM_16"),
        ("wav_24", "PCM_24"),
        ("wav_float", "FLOAT"),
    ],
)
def test_wav_export_formats_resampling_and_reproducibility(tmp_path, fmt, expected_subtype):
    sr = 48000
    t = np.arange(sr // 2, dtype=np.float32) / sr
    audio = 0.5 * np.sin(2.0 * np.pi * 120.0 * t)

    out1 = export_wav_file(
        audio,
        sample_rate=sr,
        output_path=tmp_path / f"sample_{fmt}.wav",
        audio_format=fmt,
        target_sample_rate=44100,
        target_channels=1,
        overwrite=True,
    )
    info = sf.info(str(out1.file_path))
    assert info.samplerate == 44100
    assert info.channels == 1
    assert info.subtype == expected_subtype
    assert out1.num_samples == info.frames

    # Prevent accidental overwrite when overwrite=False
    out2 = export_wav_file(
        audio,
        sample_rate=sr,
        output_path=tmp_path / f"sample_{fmt}.wav",
        audio_format=fmt,
        target_sample_rate=44100,
        target_channels=1,
        overwrite=False,
    )
    assert out2.file_path != out1.file_path
    assert out2.file_path.exists()

    # Exact reproducibility
    data1, _ = sf.read(str(out1.file_path))
    data2, _ = sf.read(str(out2.file_path))
    assert np.array_equal(data1, data2)


def test_manifest_schema_and_integer_loop_indices(tmp_path):
    entries = [
        build_manifest_entry("s2", "3000.wav", 3000.0, 3012.4, 0, 48000, gain_db=-1.0, tags=["steady"]),
        build_manifest_entry("s1", "1000.wav", 1000.0, 998.2, 0, 44100, gain_db=0.0, tags=["idle"]),
    ]
    manifest = build_manifest("RedFox_Inline4", "Base", 48000, 1, entries)
    mpath = write_manifest(manifest, tmp_path / "manifest.json")

    loaded = json.loads(mpath.read_text(encoding="utf-8"))
    assert loaded["format_version"] == 1
    assert loaded["loop_position_units"] == "samples"
    assert loaded["engine"] == "RedFox_Inline4"
    assert [s["rpm"] for s in loaded["samples"]] == [1000, 3000]
    for s in loaded["samples"]:
        assert isinstance(s["loop_start"], int)
        assert isinstance(s["loop_end"], int)
        assert s["loop_end"] > s["loop_start"]


def test_wav_gmod_source_loop_cues_embedded(tmp_path):
    sr = 44100
    t = np.arange(sr // 2, dtype=np.float32) / sr
    audio = 0.5 * np.sin(2.0 * np.pi * 100.0 * t)
    info = export_wav_file(
        audio,
        sample_rate=sr,
        output_path=tmp_path / "gmod_loop.wav",
        audio_format="wav_16",
        overwrite=True,
        embed_loop_cues=True,
    )
    raw = info.file_path.read_bytes()
    assert raw[:4] == b"RIFF"
    assert b"cue " in raw
    assert b"adtl" in raw
    assert b"ltxt" in raw
    assert b"smpl" in raw
    # Ensure standard audio decoders (soundfile / Source Engine) still read exact frame count cleanly
    decoded, dec_sr = sf.read(str(info.file_path))
    assert dec_sr == sr
    assert decoded.shape[0] == info.num_samples

    # Verify export volume scaling (gain_linear=0.5 halves peak amplitude cleanly)
    half_info = export_wav_file(
        audio,
        sample_rate=sr,
        output_path=tmp_path / "gmod_loop_half.wav",
        audio_format="wav_16",
        overwrite=True,
        gain_linear=0.5,
    )
    dec_half, _ = sf.read(str(half_info.file_path))
    assert float(np.max(np.abs(dec_half))) == pytest.approx(0.25, abs=0.005)


def test_ogg_vorbis_export_and_decode(tmp_path):
    sr = 48000
    t = np.arange(sr // 2, dtype=np.float32) / sr
    audio = 0.6 * np.sin(2.0 * np.pi * 150.0 * t)
    info = export_ogg_file(
        audio,
        sample_rate=sr,
        output_path=tmp_path / "loop_3000.wav",  # should auto-switch suffix to .ogg
        target_sample_rate=44100,
        target_channels=1,
        quality=0.8,
        overwrite=True,
        gain_linear=0.5,
    )
    assert info.file_path.suffix == ".ogg"
    assert info.file_path.exists()
    decoded, dec_sr = sf.read(str(info.file_path))
    assert dec_sr == 44100
    assert decoded.ndim == 1
    assert decoded.shape[0] > 20000
    assert float(np.max(np.abs(decoded))) == pytest.approx(0.30, abs=0.04)
