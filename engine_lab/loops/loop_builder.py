"""Loop builder uniting pitch-flattened WSOLA synthesis and classic granular boundary editing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np

from ..audio.loudness import apply_gain_and_pan, compute_loudness_gain_db
from ..project.project_model import (
    CrossfadeSettings,
    EngineConfig,
    ExtractedSegment,
    LoopDefinition,
    RpmCurve,
    new_id,
)
from .crossfade import apply_loop_crossfade
from .cycle_detection import estimate_period_samples, find_best_correlated_end
from .pitch_flatten import flatten_sweep_pitch, select_sweep_source_window
from .resynthesis import concatenative_cycle_loop, resynthesize_engine_loop
from .seam_metrics import SeamMetrics, compute_seam_metrics
from .seamless_synth import full_engine_cycle_samples, synthesize_seamless_loop
from .zero_crossing import find_nearest_zero_crossing


@dataclass
class BuiltLoop:
    audio: np.ndarray  # float32 (N,) or (N, C)
    metrics: SeamMetrics
    base_loop_length: int  # samples before optional repeat_loop / repeat_cycles
    synthesis_method: str = "granular"
    max_warp_percent: float = 0.0
    cycle_period_samples: float = 0.0


def build_sweep_seamless_loop(
    full_recording_audio: np.ndarray,
    sample_rate: int,
    rpm_curve: RpmCurve,
    loop_def: LoopDefinition,
    engine_config: EngineConfig,
) -> BuiltLoop:
    """Build a pitch-flattened, cycle-exact seamless loop directly from a sweep recording.

    This is the primary sweep-to-loop algorithm:
    1. Extracts a tight timbre-pure window around the target RPM crossing.
    2. Flattens instantaneous RPM across that window to exact `target_rpm` via
       RPM-locked cubic-spline time-warping + gentle RMS envelope leveling.
    3. Synthesizes an exact integer-multiple-of-720-degree-engine-cycle loop via
       phase-locked WSOLA (or direct cycle-locked overlap if recording is steady).
    4. Applies optional manual loop sub-trim/crossfade, circular rotation, loudness
       normalization, gain trim, and pan.
    """
    dur = full_recording_audio.shape[0] / float(sample_rate)
    s_sec = loop_def.source_start_seconds
    e_sec = loop_def.source_end_seconds
    if e_sec <= s_sec + 0.05:
        center = loop_def.source_center_seconds if loop_def.source_center_seconds > 0 else dur * 0.5
        s_sec, e_sec = select_sweep_source_window(
            rpm_curve=rpm_curve,
            target_rpm=loop_def.target_rpm,
            center_seconds=center,
            duration_seconds=dur,
            target_loop_duration=loop_def.target_duration_seconds,
        )

    # Determine the actual RPM of the source slice on the curve:
    # - Synthetic low-RPM Idle (category="Idle" & target << slice): flatten at slice_rpm, then transpose down to target_rpm.
    # - Decoupled user-assigned RPM label (>12% away from curve): flatten & synthesize at slice_rpm (100% natural sound,
    #   zero chipmunk pitch-warping!), while preserving loop_def.target_rpm as the user's chosen RPM label & slot!
    # - Normal target (within 12% of curve): flatten & lock cleanly to exact target_rpm.
    center_t = 0.5 * (s_sec + e_sec)
    slice_rpm = float(rpm_curve.rpm_at(center_t)) if not rpm_curve.is_empty() else loop_def.target_rpm
    if slice_rpm <= 50.0:
        slice_rpm = loop_def.target_rpm
    rel_diff = abs(slice_rpm - loop_def.target_rpm) / max(loop_def.target_rpm, 1.0)
    is_synthetic_idle = ("idle" in loop_def.category.lower()) and (loop_def.target_rpm < slice_rpm * 0.85)
    if is_synthetic_idle:
        flatten_rpm = slice_rpm
        synth_rpm = loop_def.target_rpm
    elif rel_diff > 0.12:
        flatten_rpm = slice_rpm
        synth_rpm = slice_rpm
    else:
        flatten_rpm = loop_def.target_rpm
        synth_rpm = loop_def.target_rpm

    if loop_def.pitch_flatten and not rpm_curve.is_empty():
        flat = flatten_sweep_pitch(
            full_audio=full_recording_audio,
            sample_rate=sample_rate,
            start_seconds=s_sec,
            end_seconds=e_sec,
            rpm_curve=rpm_curve,
            target_rpm=flatten_rpm,
            level_envelope=loop_def.level_envelope,
        )
        src_for_synth = flat.audio
        max_warp = flat.max_warp_percent
    else:
        i0 = max(0, int(round(s_sec * sample_rate)))
        i1 = min(full_recording_audio.shape[0], max(i0 + 64, int(round(e_sec * sample_rate))))
        src_for_synth = full_recording_audio[i0:i1].astype(np.float32, copy=True)
        max_warp = 0.0

    xf_curve = loop_def.crossfade.curve
    mode = loop_def.mode
    if mode in ("resynthesis", "harmonic"):
        res = resynthesize_engine_loop(
            flat_audio=src_for_synth,
            sample_rate=sample_rate,
            target_rpm=synth_rpm,
            target_duration_seconds=max(0.2, loop_def.target_duration_seconds),
            cylinders=engine_config.cylinders,
            strokes=engine_config.strokes,
            include_noise=(mode == "resynthesis"),
            natural_drift=loop_def.natural_drift,
            noise_texture=loop_def.noise_texture,
            growl_amount=loop_def.growl_amount,
            source_measured_rpm=flatten_rpm,
        )
        base = res.audio
        method = res.method
        period = res.cycle_period_samples
    elif mode == "concatenative":
        res = concatenative_cycle_loop(
            flat_audio=src_for_synth,
            sample_rate=sample_rate,
            target_rpm=synth_rpm,
            target_duration_seconds=max(0.2, loop_def.target_duration_seconds),
            strokes=engine_config.strokes,
        )
        base = res.audio
        method = res.method
        period = res.cycle_period_samples
    elif mode in ("granular", "seamless_wsola"):
        synth = synthesize_seamless_loop(
            flat_audio=src_for_synth,
            sample_rate=sample_rate,
            target_rpm=synth_rpm,
            target_duration_seconds=max(0.2, loop_def.target_duration_seconds),
            cylinders=engine_config.cylinders,
            strokes=engine_config.strokes,
            prefer_direct_overlap=False,
            crossfade_ms=loop_def.crossfade.length_ms,
            crossfade_curve="cosine" if xf_curve == "auto_seamless" else xf_curve,
        )
        base = synth.audio
        method = synth.synthesis_method
        period = synth.cycle_period_samples
    else:
        # Standard (direct pitch-warped continuous slice + single phase-locked circular overlap)
        synth = synthesize_seamless_loop(
            flat_audio=src_for_synth,
            sample_rate=sample_rate,
            target_rpm=loop_def.target_rpm,
            target_duration_seconds=max(0.2, loop_def.target_duration_seconds),
            cylinders=engine_config.cylinders,
            strokes=engine_config.strokes,
            prefer_direct_overlap=True,
            crossfade_ms=max(40.0, loop_def.crossfade.length_ms),
            crossfade_curve="cosine" if xf_curve == "auto_seamless" else xf_curve,
        )
        base = synth.audio
        method = synth.synthesis_method
        period = synth.cycle_period_samples

    # Apply optional user loop sub-boundaries if explicitly narrowed inside base
    n_base = base.shape[0]
    if 0 < loop_def.loop_start_sample < loop_def.loop_end_sample <= n_base and (
        loop_def.loop_start_sample > 0 or loop_def.loop_end_sample < n_base
    ):
        xf_s = int(round((loop_def.crossfade.length_ms / 1000.0) * sample_rate))
        curve_name = "cosine" if xf_curve == "auto_seamless" else xf_curve
        base = apply_loop_crossfade(
            base,
            loop_start=loop_def.loop_start_sample,
            loop_end=loop_def.loop_end_sample,
            crossfade_samples=xf_s,
            curve=curve_name,
            exponent=loop_def.crossfade.curve_exponent,
        )

    # Circular seam relocation (Swap Halves)
    base_len = base.shape[0]
    rot = int(loop_def.rotation_offset_samples) % max(1, base_len)
    if rot != 0:
        base = np.roll(base, -rot, axis=0)

    out = base
    # Loudness normalization + manual gain trim + pan
    norm_db = compute_loudness_gain_db(out, mode=loop_def.loudness_mode, target_db=loop_def.loudness_target_db)
    total_gain_db = norm_db + float(loop_def.gain_db)
    out = apply_gain_and_pan(out, gain_db=total_gain_db, pan=loop_def.pan)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    metrics = compute_seam_metrics(out, sample_rate, period_samples=period)
    return BuiltLoop(
        audio=out,
        metrics=metrics,
        base_loop_length=base_len,
        synthesis_method=method,
        max_warp_percent=max_warp,
        cycle_period_samples=period,
    )


def build_granular_loop(
    segment_audio: np.ndarray,
    sample_rate: int,
    loop_def: LoopDefinition,
    engine_config: Optional[EngineConfig] = None,
) -> BuiltLoop:
    """Build a repeatable granular loop from a pre-sliced or steady-RPM segment."""
    arr = np.asarray(segment_audio, dtype=np.float32)
    n = arr.shape[0]
    if n < 32:
        raise ValueError("Source segment audio is too short to build a loop.")

    s = max(0, min(n - 32, int(loop_def.loop_start_sample)))
    e = max(s + 32, min(n, int(loop_def.loop_end_sample)))

    xf_curve = "cosine" if loop_def.crossfade.curve == "auto_seamless" else loop_def.crossfade.curve
    xf_samples = int(round((loop_def.crossfade.length_ms / 1000.0) * sample_rate))
    base = apply_loop_crossfade(
        arr,
        loop_start=s,
        loop_end=e,
        crossfade_samples=xf_samples,
        curve=xf_curve,
        exponent=loop_def.crossfade.curve_exponent,
    )

    base_len = base.shape[0]
    rot = int(loop_def.rotation_offset_samples) % max(1, base_len)
    if rot != 0:
        base = np.roll(base, -rot, axis=0)

    out = base
    if loop_def.duration_mode in ("repeat_loop", "repeat_cycles") and loop_def.target_duration_seconds > 0:
        target_samples = int(round(loop_def.target_duration_seconds * sample_rate))
        if target_samples > base_len:
            reps = max(1, int(round(target_samples / float(base_len))))
            out = np.tile(base, (reps, 1)) if base.ndim == 2 else np.tile(base, reps)

    norm_db = compute_loudness_gain_db(out, mode=loop_def.loudness_mode, target_db=loop_def.loudness_target_db)
    out = apply_gain_and_pan(out, gain_db=norm_db + float(loop_def.gain_db), pan=loop_def.pan)

    if not np.all(np.isfinite(out)):
        out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
    out = out.astype(np.float32, copy=False)

    cyl = engine_config.cylinders if engine_config else 4
    strokes = engine_config.strokes if engine_config else 4
    period = estimate_period_samples(out, sample_rate, loop_def.measured_rpm or loop_def.target_rpm, cyl, strokes)
    metrics = compute_seam_metrics(out, sample_rate, period_samples=period)

    return BuiltLoop(
        audio=out,
        metrics=metrics,
        base_loop_length=base_len,
        synthesis_method="granular",
        cycle_period_samples=period,
    )


def create_sweep_loop_definition(
    recording_id: str,
    recording_stem: str,
    target_rpm: float,
    center_seconds: float,
    start_seconds: float,
    end_seconds: float,
    sample_rate: int,
    engine_config: EngineConfig,
    target_duration_seconds: float = 1.0,
    category: str = "On-load",
    segment_id: str = "",
    refine_mode: str = "resynthesis",
    natural_drift: float = 0.0,
    noise_texture: float = 0.0,
    growl_amount: float = 0.0,
) -> LoopDefinition:
    """Create a seamless LoopDefinition for a sweep target RPM (defaults to Resynthesis mode)."""
    cycle = full_engine_cycle_samples(target_rpm, sample_rate, engine_config.strokes)
    n_cycles = max(2, int(round((target_duration_seconds * sample_rate) / max(cycle, 16.0))))
    est_len = max(64, int(round(n_cycles * cycle)))
    rpm_int = int(round(target_rpm))
    cat = "Idle" if target_rpm <= max(1050.0, engine_config.idle_rpm + 150.0) else category

    return LoopDefinition(
        id=new_id("loop"),
        name=f"{recording_stem}_{rpm_int}rpm",
        segment_id=segment_id,
        recording_id=recording_id,
        target_rpm=float(target_rpm),
        measured_rpm=float(target_rpm),
        loop_start_sample=0,
        loop_end_sample=est_len,
        rotation_offset_samples=0,
        crossfade=CrossfadeSettings(length_ms=0.0, curve="auto_seamless", curve_exponent=1.0),
        duration_mode="preserve",
        target_duration_seconds=float(target_duration_seconds),
        gain_db=0.0,
        pan=0.0,
        category=cat,
        pitch_flatten=True,
        level_envelope=True,
        source_center_seconds=float(center_seconds),
        source_start_seconds=float(start_seconds),
        source_end_seconds=float(end_seconds),
        tags=[cat.lower()],
        processing_history=[
            f"{refine_mode} loop ({n_cycles} full engine cycles, ~{est_len} smp)"
        ],
        mode=refine_mode,
        natural_drift=float(natural_drift),
        noise_texture=float(noise_texture),
        growl_amount=float(growl_amount),
    )


def create_default_loop_definition(
    segment: ExtractedSegment,
    segment_audio: np.ndarray,
    sample_rate: int,
    engine_config: EngineConfig,
    crossfade_ms: float = 25.0,
) -> LoopDefinition:
    """Create a cycle-aligned, correlation-snapped initial LoopDefinition for a steady segment."""
    n = segment_audio.shape[0]
    if n < 64:
        raise ValueError("Segment audio too short for loop generation.")

    xf_samples = min(int(round((crossfade_ms / 1000.0) * sample_rate)), n // 6)
    margin = max(xf_samples, int(round(0.02 * sample_rate)))
    margin = min(margin, n // 5)

    start_guess = margin
    end_guess = n - margin
    if end_guess <= start_guess + 64:
        start_guess = 0
        end_guess = n

    period = estimate_period_samples(
        segment_audio,
        sample_rate,
        rpm=segment.measured_rpm or segment.target_rpm,
        cylinders=engine_config.cylinders,
        strokes=engine_config.strokes,
    )
    zc_radius = max(16, min(int(round(period * 0.35)), 512))
    s = find_nearest_zero_crossing(segment_audio, start_guess, search_radius=zc_radius, slope_direction=+1)

    avail = end_guess - s
    n_cycles = max(2, int(avail // max(period, 16.0)))
    target_e = min(n - 16, s + int(round(n_cycles * period)))

    corr_radius = max(16, int(round(period * 0.25)))
    corr_win = max(64, min(int(round(period * 1.5)), 1536))
    best_e, corr = find_best_correlated_end(
        segment_audio,
        start_idx=s,
        target_end_idx=target_e,
        search_radius=corr_radius,
        window_len=corr_win,
    )
    e = find_nearest_zero_crossing(segment_audio, best_e, search_radius=max(8, zc_radius // 4), slope_direction=+1)
    if e <= s + 64:
        e = max(s + 64, min(n, end_guess))

    default_curve = "cosine" if corr >= 0.60 else "equal_power"

    return LoopDefinition(
        id=new_id("loop"),
        name=f"{int(round(segment.target_rpm))} RPM Loop",
        segment_id=segment.id,
        recording_id=segment.recording_id,
        target_rpm=segment.target_rpm,
        measured_rpm=segment.measured_rpm,
        loop_start_sample=int(s),
        loop_end_sample=int(e),
        rotation_offset_samples=0,
        crossfade=CrossfadeSettings(length_ms=crossfade_ms, curve=default_curve, curve_exponent=1.0),
        duration_mode="preserve",
        target_duration_seconds=(e - s) / float(sample_rate),
        pitch_flatten=True,
        level_envelope=True,
        source_center_seconds=0.5 * (segment.start_seconds + segment.end_seconds),
        source_start_seconds=segment.start_seconds,
        source_end_seconds=segment.end_seconds,
        tags=list(segment.tags),
        processing_history=[
            f"Auto-granular loop created ({n_cycles} cycles, seam corr {corr:.2f}, {crossfade_ms:.1f} ms {default_curve} crossfade)"
        ],
        mode="granular",
    )


def build_seam_preview_audio(
    loop_audio: np.ndarray,
    sample_rate: int,
    half_window_seconds: float = 0.35,
) -> np.ndarray:
    """Build a short preview buffer placing the loop seam directly in the middle."""
    n = loop_audio.shape[0]
    if n < 8:
        return loop_audio.copy()
    half = max(16, min(int(round(half_window_seconds * sample_rate)), n // 2))
    return np.concatenate([loop_audio[-half:], loop_audio[:half]], axis=0)
