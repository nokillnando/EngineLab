"""OGG Vorbis audio export (native libsndfile/SoundFile with FFmpeg fallback)."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
from typing import Optional

import numpy as np
import soundfile as sf

from ..audio.resampler import resample_audio
from .wav_export import ExportedAudioInfo, _convert_channels, _unique_path


def _export_ogg_via_ffmpeg(
    samples: np.ndarray,
    sample_rate: int,
    target: Path,
    quality: float,
) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("OGG Vorbis encoding failed in SoundFile and FFmpeg was not found on PATH.")
    arr = np.ascontiguousarray(samples, dtype=np.float32)
    channels = 1 if arr.ndim == 1 else int(arr.shape[1])
    q_val = float(np.clip(quality, 0.0, 1.0)) * 10.0  # ffmpeg libvorbis -q:a 0..10
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-i",
        "pipe:0",
        "-c:a",
        "libvorbis",
        "-q:a",
        f"{q_val:.1f}",
        str(target),
    ]
    res = subprocess.run(cmd, input=arr.tobytes(), capture_output=True, check=False)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg OGG encoding failed: {err}")


def export_ogg_file(
    samples: np.ndarray,
    sample_rate: int,
    output_path: str | Path,
    target_sample_rate: Optional[int] = None,
    target_channels: Optional[int] = None,
    quality: float = 0.7,
    overwrite: bool = False,
    gain_linear: float = 1.0,
) -> ExportedAudioInfo:
    """Export float audio to OGG Vorbis with resampling, channel conversion, volume scaling, and quality setting."""
    out_sr = int(target_sample_rate or sample_rate)
    arr = np.asarray(samples, dtype=np.float32)
    if abs(float(gain_linear) - 1.0) > 1e-5:
        arr = (arr * float(gain_linear)).astype(np.float32)
    if target_channels is not None:
        arr = _convert_channels(arr, int(target_channels))
    if out_sr != int(sample_rate):
        arr = resample_audio(arr, int(sample_rate), out_sr)

    arr = np.clip(arr, -1.0, 1.0)

    target = Path(output_path)
    if target.suffix.lower() != ".ogg":
        target = target.with_suffix(".ogg")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and target.exists():
        target = _unique_path(target)

    # SoundFile compression_level: 0.0 (highest quality) .. 1.0 (smallest), whereas user quality is 0..1 (1 = best)
    comp_level = float(np.clip(1.0 - float(quality), 0.0, 1.0))
    try:
        try:
            sf.write(str(target), arr, out_sr, format="OGG", subtype="VORBIS", compression_level=comp_level)
        except TypeError:
            sf.write(str(target), arr, out_sr, format="OGG", subtype="VORBIS")
    except Exception:
        _export_ogg_via_ffmpeg(arr, out_sr, target, quality=quality)

    channels = 1 if arr.ndim == 1 else int(arr.shape[1])
    return ExportedAudioInfo(
        file_path=target,
        filename=target.name,
        sample_rate=out_sr,
        channels=channels,
        num_samples=int(arr.shape[0]),
        subtype="VORBIS",
    )
