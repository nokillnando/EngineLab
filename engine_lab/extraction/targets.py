"""Target RPM list generation and extraction duration calculation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np

from ..analysis.rpm_math import firing_period_seconds
from ..loops.pitch_flatten import select_sweep_source_window
from ..project.project_model import EngineConfig, RpmCurve, TargetRpmConfig


@dataclass
class SweepTargetItem:
    target_rpm: float
    center_seconds: float
    start_seconds: float
    end_seconds: float
    duration_ms: int = 1000
    category: str = "On-load"


def find_best_crossing_time(
    rpm_curve: RpmCurve,
    target_rpm: float,
    trim_start: float = 0.0,
    trim_end: float | None = None,
) -> float:
    """Find the highest-confidence, steadiest timestamp where the RPM curve crosses target_rpm."""
    times, rpms, confs = rpm_curve.arrays()
    if times.size == 0:
        return trim_start
    hi = trim_end if trim_end is not None else float(times[-1])
    mask = (times >= trim_start) & (times <= hi)
    if not np.any(mask):
        mask = np.ones(times.size, dtype=bool)
    t = times[mask]
    r = rpms[mask]
    c = confs[mask]
    err = np.abs(r - target_rpm)
    # Prefer steadier low-slope pockets when the same RPM appears multiple times (multi-rev / gear-shift clips)
    if t.size >= 3:
        dt_safe = np.maximum(np.gradient(t), 1e-3)
        slope = np.abs(np.gradient(r) / dt_safe)
        slope_pen = np.minimum(slope, 4000.0) * 0.045
    else:
        slope_pen = 0.0
    # Score combines RPM closeness + tracking confidence + steadiness
    score = err + (1.0 - np.clip(c, 0.0, 1.0)) * 400.0 + slope_pen
    return float(t[int(np.argmin(score))])


def auto_pick_sweep_targets(
    rpm_curve: RpmCurve,
    engine_config: EngineConfig,
    duration_seconds: float,
    count: int = 5,
    loop_duration_ms: int = 1000,
    trim_start: float = 0.0,
    trim_end: float | None = None,
) -> list[SweepTargetItem]:
    """Automatically pick `count` well-spaced RPM targets along the detected sweep."""
    if rpm_curve.is_empty() or duration_seconds <= 0.1:
        return []

    lo_t = max(0.0, trim_start)
    hi_t = min(duration_seconds, trim_end if trim_end is not None else duration_seconds)
    times, rpms, confs = rpm_curve.arrays()
    valid = (times >= lo_t + 0.08) & (times <= hi_t - 0.08) & (confs >= 0.30) & (rpms > 100.0)
    if not np.any(valid):
        valid = (times >= lo_t) & (times <= hi_t) & (rpms > 100.0)
    if not np.any(valid):
        return []

    r_valid = rpms[valid]
    r_min = float(np.percentile(r_valid, 5))
    r_max = float(np.percentile(r_valid, 95))
    if r_max < r_min + 100.0:
        r_min, r_max = float(np.min(r_valid)), float(np.max(r_valid))

    n = max(1, int(count))
    if n == 1:
        raw_rpms = [0.5 * (r_min + r_max)]
    else:
        raw_rpms = list(np.linspace(r_min, r_max, n))

    # Round cleanly to nearest 50 or 100 RPM for neat labels
    targets: list[SweepTargetItem] = []
    for idx, r_val in enumerate(raw_rpms):
        rpm_clean = float(max(100.0, round(r_val / 50.0) * 50.0))
        center_t = find_best_crossing_time(rpm_curve, rpm_clean, trim_start=lo_t, trim_end=hi_t)
        s_t, e_t = select_sweep_source_window(
            rpm_curve=rpm_curve,
            target_rpm=rpm_clean,
            center_seconds=center_t,
            duration_seconds=duration_seconds,
            target_loop_duration=loop_duration_ms / 1000.0,
            trim_start=lo_t,
            trim_end=hi_t,
        )
        cat = "Idle" if (idx == 0 and rpm_clean <= engine_config.idle_rpm + 350.0) else "On-load"
        targets.append(
            SweepTargetItem(
                target_rpm=rpm_clean,
                center_seconds=center_t,
                start_seconds=s_t,
                end_seconds=e_t,
                duration_ms=int(loop_duration_ms),
                category=cat,
            )
        )
    return targets


def generate_target_rpms(
    config: TargetRpmConfig,
    engine_config: EngineConfig,
    rpm_curve: Optional[RpmCurve] = None,
) -> list[float]:
    """Generate a sorted, deduplicated list of target RPM values."""
    targets: list[float] = []

    if config.mode == "custom":
        targets = [float(x) for x in config.custom_targets if x > 0]
    elif config.mode == "auto_count":
        count = max(1, int(config.auto_count))
        lo, hi = config.start_rpm, config.end_rpm
        if config.clamp_to_detected and rpm_curve is not None and not rpm_curve.is_empty():
            det_lo, det_hi = rpm_curve.rpm_range(min_confidence=config.min_confidence)
            if det_hi > det_lo:
                lo, hi = det_lo, det_hi
        if count == 1:
            targets = [round(0.5 * (lo + hi), 1)]
        else:
            targets = [round(float(v), 1) for v in np.linspace(lo, hi, count)]
    else:
        # Range + step
        step = max(10.0, float(config.step_rpm))
        lo = min(config.start_rpm, config.end_rpm)
        hi = max(config.start_rpm, config.end_rpm)
        val = lo
        while val <= hi + 1e-6:
            targets.append(round(float(val), 1))
            val += step

    if config.include_idle and engine_config.idle_rpm > 0:
        targets.append(round(float(engine_config.idle_rpm), 1))
    if config.include_redline and engine_config.redline_rpm > 0:
        targets.append(round(float(engine_config.redline_rpm), 1))

    if config.clamp_to_detected and rpm_curve is not None and not rpm_curve.is_empty():
        det_lo, det_hi = rpm_curve.rpm_range(min_confidence=config.min_confidence)
        if det_hi > det_lo:
            margin = max(25.0, config.max_rpm_deviation * 0.5)
            targets = [t for t in targets if (det_lo - margin) <= t <= (det_hi + margin)]

    # Deduplicate within 1 RPM tolerance and sort ascending
    targets.sort()
    deduped: list[float] = []
    for t in targets:
        if not deduped or abs(t - deduped[-1]) >= 1.0:
            deduped.append(t)
    return deduped


def compute_target_duration(
    target_rpm: float,
    config: TargetRpmConfig,
    engine_config: EngineConfig,
) -> float:
    """Calculate requested segment extraction duration in seconds for a target RPM."""
    min_d = max(0.05, float(config.min_duration_seconds))
    max_d = max(min_d, float(config.max_duration_seconds))

    if config.duration_mode == "cycles" and target_rpm > 0:
        period = firing_period_seconds(target_rpm, engine_config.cylinders, engine_config.strokes)
        raw = period * max(4, int(config.target_cycles))
    else:
        raw = float(config.segment_duration_seconds)

    return float(np.clip(raw, min_d, max_d))
