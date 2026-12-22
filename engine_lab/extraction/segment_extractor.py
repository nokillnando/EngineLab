"""Raw segment extraction from source recordings (kept separate from loop objects)."""

from __future__ import annotations

import numpy as np

from ..audio.loader import AudioBuffer
from ..audio.loudness import compute_audio_stats
from ..project.project_model import (
    CandidateSegment,
    ExtractedSegment,
    SourceRecording,
    new_id,
)


def extract_segment_from_candidate(
    candidate: CandidateSegment,
    recording: SourceRecording,
    audio_buffer: AudioBuffer,
    name: str | None = None,
) -> ExtractedSegment:
    """Create a non-destructive ExtractedSegment referencing the source recording."""
    s = max(0.0, min(candidate.start_seconds, audio_buffer.duration_seconds))
    e = max(s, min(candidate.end_seconds, audio_buffer.duration_seconds))
    if e <= s:
        raise ValueError("Candidate segment has zero or negative duration.")

    sliced = audio_buffer.slice_seconds(s, e, channel_mode=recording.channel_mode)
    stats = compute_audio_stats(sliced)
    ch = 1 if sliced.ndim == 1 else int(sliced.shape[1])

    label = name or f"{int(round(candidate.target_rpm))} RPM Segment"
    tags = ["steady"]
    if abs(candidate.target_rpm - recording.engine_config.idle_rpm) <= 100.0:
        tags = ["idle"]

    return ExtractedSegment(
        id=new_id("seg"),
        name=label,
        recording_id=recording.id,
        target_rpm=candidate.target_rpm,
        measured_rpm=candidate.measured_rpm,
        rpm_std=candidate.rpm_std,
        confidence=candidate.confidence,
        start_seconds=s,
        end_seconds=e,
        sample_rate=audio_buffer.sample_rate,
        channels=ch,
        peak_linear=stats.peak_linear,
        rms_linear=stats.rms_linear,
        tags=tags,
    )


def slice_segment_audio(
    segment: ExtractedSegment,
    audio_buffer: AudioBuffer,
    channel_mode: str = "mono",
) -> np.ndarray:
    """Slice raw audio samples for an ExtractedSegment without modifying source audio."""
    return audio_buffer.slice_seconds(
        segment.start_seconds,
        segment.end_seconds,
        channel_mode=channel_mode,
    )
