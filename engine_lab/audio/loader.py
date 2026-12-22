"""Non-destructive audio file loading (SoundFile + FFmpeg fallback)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
from typing import Optional

import numpy as np
import soundfile as sf

from .loudness import AudioStats, compute_audio_stats


SUPPORTED_EXTENSIONS = (".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac", ".aiff", ".aif")


@dataclass
class AudioBuffer:
    samples: np.ndarray  # float32, shape (N, C)
    sample_rate: int
    subtype: str
    source_path: str

    @property
    def num_frames(self) -> int:
        return int(self.samples.shape[0])

    @property
    def channels(self) -> int:
        return int(self.samples.shape[1]) if self.samples.ndim == 2 else 1

    @property
    def duration_seconds(self) -> float:
        return self.num_frames / float(self.sample_rate) if self.sample_rate > 0 else 0.0

    def stats(self) -> AudioStats:
        return compute_audio_stats(self.samples)

    def get_channel_view(self, channel_mode: str = "mono") -> np.ndarray:
        """Return 1D float32 array for mono/left/right or 2D (N, C) for stereo."""
        arr = self.samples
        if arr.ndim == 1:
            return arr.astype(np.float32, copy=False)
        if channel_mode == "stereo":
            return arr.astype(np.float32, copy=False)
        if channel_mode == "left":
            return arr[:, 0].astype(np.float32, copy=False)
        if channel_mode == "right":
            idx = 1 if arr.shape[1] > 1 else 0
            return arr[:, idx].astype(np.float32, copy=False)
        # Default: mono downmix
        if arr.shape[1] == 1:
            return arr[:, 0].astype(np.float32, copy=False)
        return np.mean(arr, axis=1, dtype=np.float32)

    def get_mono(self, channel_mode: str = "mono") -> np.ndarray:
        """Always return a 1D float32 array suitable for DSP analysis."""
        view = self.get_channel_view(channel_mode if channel_mode != "stereo" else "mono")
        if view.ndim == 2:
            return np.mean(view, axis=1, dtype=np.float32)
        return view

    def slice_seconds(
        self,
        start_seconds: float = 0.0,
        end_seconds: Optional[float] = None,
        channel_mode: str = "mono",
    ) -> np.ndarray:
        """Non-destructively slice audio between start_seconds and end_seconds."""
        view = self.get_channel_view(channel_mode)
        n = view.shape[0]
        i0 = max(0, min(n, int(round(start_seconds * self.sample_rate))))
        if end_seconds is None:
            i1 = n
        else:
            i1 = max(i0, min(n, int(round(end_seconds * self.sample_rate))))
        return view[i0:i1].copy()


def _probe_ffmpeg_audio(path: Path) -> tuple[int, int]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return 48000, 2
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=sample_rate,channels",
        "-of",
        "csv=p=0",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode == 0 and res.stdout.strip():
        parts = res.stdout.strip().splitlines()[0].split(",")
        if len(parts) >= 2:
            return int(parts[0]), int(parts[1])
    return 48000, 2


def _load_via_ffmpeg(path: Path) -> AudioBuffer:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            f"Cannot decode '{path.name}' with soundfile and FFmpeg was not found on PATH."
        )
    sr, ch = _probe_ffmpeg_audio(path)
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ar",
        str(sr),
        "-ac",
        str(ch),
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg failed to decode '{path.name}': {err}")
    raw = np.frombuffer(res.stdout, dtype=np.float32)
    frames = raw.size // ch
    data = raw[: frames * ch].reshape((frames, ch)).copy()
    return AudioBuffer(
        samples=data,
        sample_rate=sr,
        subtype="FFMPEG_F32",
        source_path=str(path.resolve()),
    )


def load_audio(path: str | Path) -> AudioBuffer:
    """Load an audio file without modifying or silently resampling the source."""
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")

    try:
        info = sf.info(str(p))
        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        return AudioBuffer(
            samples=np.ascontiguousarray(data, dtype=np.float32),
            sample_rate=int(sr),
            subtype=str(info.subtype or "UNKNOWN"),
            source_path=str(p),
        )
    except Exception:
        return _load_via_ffmpeg(p)
