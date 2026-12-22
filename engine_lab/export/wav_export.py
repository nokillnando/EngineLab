"""WAV export with bit-depth selection, resampling, channel conversion, and sanitized filenames."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import struct
from typing import Optional

import numpy as np
import soundfile as sf

from ..audio.resampler import resample_audio

FORMAT_TO_SUBTYPE = {
    "wav_16": "PCM_16",
    "wav_24": "PCM_24",
    "wav_float": "FLOAT",
}

INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


@dataclass
class ExportedAudioInfo:
    file_path: Path
    filename: str
    sample_rate: int
    channels: int
    num_samples: int
    subtype: str


def sanitize_filename(name: str) -> str:
    """Sanitize a filename (not a full path) for safe cross-platform/Windows use."""
    cleaned = INVALID_FILENAME_CHARS.sub("_", name.strip())
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned)
    cleaned = cleaned.strip("._ ")
    if not cleaned:
        cleaned = "sample"
    return cleaned


def render_filename(
    template: str,
    engine_name: str,
    bank_name: str,
    rpm: float,
    sample_type: str = "steady",
    default_ext: str = ".wav",
) -> str:
    """Render and sanitize a filename template such as `{engine}_{rpm}.wav`."""
    rpm_int = int(round(rpm))
    try:
        raw = template.format(
            engine=sanitize_filename(engine_name),
            bank=sanitize_filename(bank_name),
            rpm=rpm_int,
            type=sanitize_filename(sample_type),
        )
    except Exception:
        raw = f"{sanitize_filename(engine_name)}_{rpm_int}{default_ext}"

    p = Path(raw)
    stem = sanitize_filename(p.stem)
    ext = default_ext if default_ext.startswith(".") else f".{default_ext}"
    return f"{stem}{ext.lower()}"


def _convert_channels(samples: np.ndarray, target_channels: int) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if target_channels <= 1:
        if arr.ndim == 2:
            return np.mean(arr, axis=1, dtype=np.float32)
        return arr
    # Stereo
    if arr.ndim == 1:
        return np.column_stack((arr, arr)).astype(np.float32)
    if arr.shape[1] == 1:
        return np.column_stack((arr[:, 0], arr[:, 0])).astype(np.float32)
    return arr[:, :2].astype(np.float32)


def _unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    parent = path.parent
    idx = 1
    while True:
        candidate = parent / f"{stem}_{idx}{suffix}"
        if not candidate.exists():
            return candidate
        idx += 1


def embed_wav_loop_markers(
    wav_path: Path,
    sample_rate: int,
    loop_start: int,
    loop_end: int,
) -> None:
    """Embed standard RIFF `cue `, `LIST/adtl/ltxt`, and `smpl` loop chunks into a WAV file.

    - `cue ` + `LIST/adtl/ltxt` makes the WAV loop natively in Source Engine / Garry's Mod
      (ACF, StarfallEx, Wiremod, CreateSound) without requiring Wavosaur or Audacity!
    - `smpl` makes the WAV loop natively in Wwise, FMOD, Unreal, Unity, and DAWs.
    """
    raw = wav_path.read_bytes()
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        return

    l_start = max(0, int(loop_start))
    l_end = max(l_start, int(loop_end))
    l_len = max(1, l_end - l_start + 1)

    # 1. `cue ` chunk (1 cue point at loop_start)
    cue_payload = struct.pack(
        "<II I 4s III",
        1,          # dwCuePoints
        1,          # dwName (cue ID = 1)
        l_start,    # dwPosition
        b"data",    # fccChunk
        0,          # dwChunkStart
        0,          # dwBlockStart
        l_start,    # dwSampleOffset
    )
    cue_chunk = b"cue " + struct.pack("<I", len(cue_payload)) + cue_payload

    # 2. `LIST` (`adtl` + `ltxt` defining loop region length for Source Engine / GMod)
    ltxt_payload = struct.pack(
        "<II 4s HHHH",
        1,          # dwName (matches cue ID = 1)
        l_len,      # dwSampleLength
        b"rgn ",    # dwPurposeID
        0, 0, 0, 0, # country, language, dialect, codepage
    )
    ltxt_chunk = b"ltxt" + struct.pack("<I", len(ltxt_payload)) + ltxt_payload
    adtl_payload = b"adtl" + ltxt_chunk
    list_chunk = b"LIST" + struct.pack("<I", len(adtl_payload)) + adtl_payload

    # 3. `smpl` chunk (standard sampler forward loop for Wwise/FMOD/DAWs)
    sample_period_ns = int(round(1_000_000_000.0 / max(1, int(sample_rate))))
    smpl_header = struct.pack(
        "<9I",
        0,                  # dwManufacturer
        0,                  # dwProduct
        sample_period_ns,   # dwSamplePeriod
        60,                 # dwMIDIUnityNote
        0,                  # dwMIDIPitchFraction
        0,                  # dwSMPTEFormat
        0,                  # dwSMPTEOffset
        1,                  # cSampleLoops
        0,                  # cbSamplerData
    )
    smpl_loop = struct.pack(
        "<6I",
        0,        # dwIdentifier
        0,        # dwType (0 = forward loop)
        l_start,  # dwStart
        l_end,    # dwEnd (inclusive)
        0,        # dwFraction
        0,        # dwPlayCount (0 = infinite)
    )
    smpl_payload = smpl_header + smpl_loop
    smpl_chunk = b"smpl" + struct.pack("<I", len(smpl_payload)) + smpl_payload

    # Ensure word-alignment before appending new RIFF chunks
    padded = raw + (b"\x00" if len(raw) % 2 == 1 else b"")
    combined = padded + cue_chunk + list_chunk + smpl_chunk
    riff_size = len(combined) - 8
    final_bytes = b"RIFF" + struct.pack("<I", riff_size) + combined[8:]
    wav_path.write_bytes(final_bytes)


def export_wav_file(
    samples: np.ndarray,
    sample_rate: int,
    output_path: str | Path,
    audio_format: str = "wav_16",
    target_sample_rate: Optional[int] = None,
    target_channels: Optional[int] = None,
    overwrite: bool = False,
    embed_loop_cues: bool = False,
    gain_linear: float = 1.0,
) -> ExportedAudioInfo:
    """Export float audio to WAV PCM 16-bit, PCM 24-bit, or 32-bit float (with optional gain & GMod/Source loop cues)."""
    if audio_format not in FORMAT_TO_SUBTYPE:
        raise ValueError(f"Unsupported WAV format '{audio_format}'. Expected one of {list(FORMAT_TO_SUBTYPE)}.")

    out_sr = int(target_sample_rate or sample_rate)
    arr = np.asarray(samples, dtype=np.float32)
    if abs(float(gain_linear) - 1.0) > 1e-5:
        arr = (arr * float(gain_linear)).astype(np.float32)
    if target_channels is not None:
        arr = _convert_channels(arr, int(target_channels))
    if out_sr != int(sample_rate):
        arr = resample_audio(arr, int(sample_rate), out_sr)

    # Soft safety clamp for integer PCM formats to prevent wraparound
    subtype = FORMAT_TO_SUBTYPE[audio_format]
    if subtype != "FLOAT":
        arr = np.clip(arr, -1.0, 1.0)

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and target.exists():
        target = _unique_path(target)

    sf.write(str(target), arr, out_sr, subtype=subtype, format="WAV")
    n_samples = int(arr.shape[0])
    if embed_loop_cues and n_samples > 1:
        embed_wav_loop_markers(target, out_sr, loop_start=0, loop_end=n_samples - 1)

    channels = 1 if arr.ndim == 1 else int(arr.shape[1])
    return ExportedAudioInfo(
        file_path=target,
        filename=target.name,
        sample_rate=out_sr,
        channels=channels,
        num_samples=n_samples,
        subtype=subtype,
    )
