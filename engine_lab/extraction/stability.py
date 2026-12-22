"""Sliding-window stable-segment search and quality scoring for sweep extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np

from ..audio.loudness import compute_audio_stats
from ..project.project_model import (
    CandidateSegment,
    SourceRecording,
    TargetRpmConfig,
    new_id,
)
from ..workers import CancellationToken
from .targets import compute_target_duration


@dataclass
class StabilityWeights:
    rpm_variance: float = 0.35
    rpm_slope: float = 0.25
    low_confidence: float = 0.25
    transient: float = 0.15
    rpm_offset: float = 0.45


def _compute_transient_penalty(segment: np.ndarray, sample_rate: int) -> tuple[float, float, float]:
    """Return (transient_penalty [0..2], peak_linear, rms_linear) for a mono segment."""
    if segment.size == 0:
        return 2.0, 0.0, 0.0

    stats = compute_audio_stats(segment)
    penalty = 0.0

    # Silence penalty
    if stats.rms_linear < 1e-3:
        penalty += 1.5
    # Clipping penalty
    if stats.has_clipping:
        penalty += 0.6

    # Short-frame RMS envelope variation to catch knocks, coughs, throttle snaps, mic bumps
    frame_len = max(64, int(round(0.03 * sample_rate)))
    if segment.size >= frame_len * 3:
        n_frames = segment.size // frame_len
        blocks = segment[: n_frames * frame_len].reshape(n_frames, frame_len)
        rms_env = np.sqrt(np.mean(blocks * blocks, axis=1) + 1e-12)
        med = float(np.median(rms_env))
        if med > 1e-6:
            max_jump = float(np.max(np.abs(np.diff(rms_env))) / med)
            peak_to_med = float(np.max(rms_env) / med)
            penalty += float(np.clip((max_jump - 0.35) * 0.6, 0.0, 1.0))
            penalty += float(np.clip((peak_to_med - 1.45) * 0.5, 0.0, 1.0))

    return float(min(penalty, 2.5)), stats.peak_linear, stats.rms_linear


def evaluate_segment_window(
    recording: SourceRecording,
    mono_samples: np.ndarray,
    sample_rate: int,
    target_rpm: float,
    start_seconds: float,
    end_seconds: float,
    config: TargetRpmConfig,
    weights: StabilityWeights = StabilityWeights(),
    rank: int = 0,
    candidate_id: Optional[str] = None,
    status: str = "pending",
) -> CandidateSegment:
    """Evaluate a specific [start_seconds, end_seconds] window against a target RPM."""
    dur = recording.duration_seconds
    s = float(np.clip(start_seconds, 0.0, max(0.0, dur - 0.02)))
    e = float(np.clip(end_seconds, s + 0.02, dur))

    n_samples_curve = max(8, int(round((e - s) / 0.02)))
    t_grid = np.linspace(s, e, n_samples_curve)
    rpm_vals = np.asarray(recording.rpm_curve.rpm_at(t_grid), dtype=np.float64)
    conf_vals = np.asarray(recording.rpm_curve.confidence_at(t_grid), dtype=np.float64)

    measured_rpm = float(np.mean(rpm_vals))
    rpm_min = float(np.min(rpm_vals))
    rpm_max = float(np.max(rpm_vals))
    rpm_std = float(np.std(rpm_vals))
    mean_conf = float(np.mean(conf_vals))

    # Linear fit slope (RPM/s)
    t_rel = t_grid - t_grid[0]
    if t_rel[-1] > 1e-6:
        slope = float(np.polyfit(t_rel, rpm_vals, 1)[0])
    else:
        slope = 0.0

    i0 = max(0, min(mono_samples.size, int(round(s * sample_rate))))
    i1 = max(i0 + 1, min(mono_samples.size, int(round(e * sample_rate))))
    seg_audio = mono_samples[i0:i1]
    transient_pen, peak, rms = _compute_transient_penalty(seg_audio, sample_rate)

    max_dev = max(15.0, float(config.max_rpm_deviation))
    max_slope = max(25.0, float(config.max_rpm_slope))

    norm_var = (rpm_std / max_dev) ** 2
    norm_slope = abs(slope) / max_slope
    norm_offset = abs(measured_rpm - target_rpm) / max_dev

    score = (
        weights.rpm_variance * norm_var
        + weights.rpm_slope * norm_slope
        + weights.low_confidence * (1.0 - mean_conf)
        + weights.transient * transient_pen
        + weights.rpm_offset * norm_offset
    )

    # Soft constraint penalties for violating user bounds
    if mean_conf < config.min_confidence:
        score += 2.0 + (config.min_confidence - mean_conf) * 4.0
    if rpm_std > max_dev:
        score += 1.0 + (rpm_std - max_dev) / max_dev
    if abs(slope) > max_slope:
        score += 1.0 + (abs(slope) - max_slope) / max_slope

    return CandidateSegment(
        id=candidate_id or new_id("cand"),
        recording_id=recording.id,
        target_rpm=float(target_rpm),
        start_seconds=s,
        end_seconds=e,
        measured_rpm=measured_rpm,
        rpm_min=rpm_min,
        rpm_max=rpm_max,
        rpm_std=rpm_std,
        rpm_slope=slope,
        confidence=mean_conf,
        peak_linear=peak,
        rms_linear=rms,
        transient_penalty=transient_pen,
        score=float(score),
        status=status,
        rank=rank,
    )


def find_stable_candidates(
    recording: SourceRecording,
    mono_samples: np.ndarray,
    sample_rate: int,
    target_rpms: list[float],
    config: TargetRpmConfig,
    weights: StabilityWeights = StabilityWeights(),
    token: Optional[CancellationToken] = None,
) -> list[CandidateSegment]:
    """Search for the steadiest candidate segments near each target RPM."""
    if recording.rpm_curve.is_empty() or not target_rpms or mono_samples.size == 0:
        return []

    trim_lo = max(0.0, recording.trim_start_seconds)
    trim_hi = min(recording.duration_seconds, recording.effective_trim_end)
    if trim_hi <= trim_lo + 0.05:
        return []

    times, rpms, confs = recording.rpm_curve.arrays()
    in_trim = (times >= trim_lo) & (times <= trim_hi)
    if not np.any(in_trim):
        return []

    t_valid = times[in_trim]
    r_valid = rpms[in_trim]

    all_candidates: list[CandidateSegment] = []
    n_targets = len(target_rpms)

    for idx, target in enumerate(target_rpms):
        if token is not None:
            pct = int(round(100.0 * idx / max(1, n_targets)))
            token.report(pct, f"Searching stable segments for {target:.0f} RPM...")

        seg_dur = compute_target_duration(target, config, recording.engine_config)
        if trim_hi - trim_lo < seg_dur:
            seg_dur = max(0.05, trim_hi - trim_lo)

        # Locate timestamps near target RPM
        tol = max(config.max_rpm_deviation, 100.0)
        diffs = np.abs(r_valid - target)
        near_idxs = np.flatnonzero(diffs <= tol)
        if near_idxs.size == 0:
            # Fallback to closest point on curve so user can still inspect & decide
            near_idxs = np.array([int(np.argmin(diffs))], dtype=np.int64)

        # Build merged search intervals around matching timestamps
        win_rad = max(0.2, float(config.search_window_seconds))
        intervals: list[tuple[float, float]] = []
        for ni in near_idxs:
            center_t = float(t_valid[ni])
            lo = max(trim_lo, center_t - win_rad)
            hi = min(trim_hi - seg_dur, center_t + win_rad - seg_dur * 0.5)
            if hi < lo:
                lo = max(trim_lo, min(center_t - seg_dur * 0.5, trim_hi - seg_dur))
                hi = lo
            if intervals and lo <= intervals[-1][1] + 0.05:
                intervals[-1] = (intervals[-1][0], max(intervals[-1][1], hi))
            else:
                intervals.append((lo, hi))

        step = max(0.025, min(0.08, seg_dur / 8.0))
        evaluated: list[CandidateSegment] = []
        for lo, hi in intervals:
            if hi <= lo + 1e-6:
                starts = [lo]
            else:
                n_steps = max(2, int(np.ceil((hi - lo) / step)) + 1)
                starts = list(np.linspace(lo, hi, n_steps))
            for s in starts:
                e = s + seg_dur
                if e > trim_hi + 1e-6:
                    continue
                cand = evaluate_segment_window(
                    recording=recording,
                    mono_samples=mono_samples,
                    sample_rate=sample_rate,
                    target_rpm=target,
                    start_seconds=s,
                    end_seconds=e,
                    config=config,
                    weights=weights,
                )
                evaluated.append(cand)

        if not evaluated:
            continue

        evaluated.sort(key=lambda c: c.score)

        # Non-maximum suppression: keep best + distinct non-heavily-overlapping alternatives
        max_alts = max(1, int(config.max_alternatives))
        chosen: list[CandidateSegment] = []
        min_sep = seg_dur * 0.45
        for cand in evaluated:
            if all(abs(cand.start_seconds - prev.start_seconds) >= min_sep for prev in chosen):
                cand.rank = len(chosen)
                chosen.append(cand)
                if len(chosen) >= max_alts:
                    break

        all_candidates.extend(chosen)

    if token is not None:
        token.report(100, f"Found {len(all_candidates)} candidate segments.")

    return all_candidates
