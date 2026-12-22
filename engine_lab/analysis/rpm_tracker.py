"""Unified RPM Tracker combining estimators, smoothing, manual ridge tracking, and region locks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

from ..project.project_model import (
    EngineConfig,
    LockedRegion,
    RpmAnalysisSettings,
    RpmCurve,
    RpmPoint,
)
from ..workers import CancellationToken
from .autocorrelation import estimate_autocorrelation_track
from .confidence import compute_tracking_confidence
from .harmonic_tracker import track_harmonic_fundamental
from .rpm_math import firing_frequency_from_rpm, rpm_bounds_to_freq_bounds, rpm_from_firing_frequency
from .spectral_peaks import track_ridge_from_seed, track_spectral_peaks
from .stft import StftResult, compute_stft


@dataclass
class RpmAnalysisOutput:
    curve: RpmCurve
    stft: StftResult


def _smooth_rpm_series(rpms: np.ndarray, strength: float) -> np.ndarray:
    """Apply median outlier rejection + Savitzky-Golay smoothing based on strength in [0, 1]."""
    n = rpms.size
    if n < 5 or strength <= 0.01:
        return rpms.copy()

    # Light median filter first to kill single-frame glitches
    med_k = 3 if strength < 0.5 else 5
    med_k = min(med_k, n if n % 2 == 1 else n - 1)
    y = median_filter(rpms, size=max(1, med_k), mode="nearest")

    # Savitzky-Golay preserves linear sweep ramps without rounding endpoints
    win = int(round(5 + strength * 24))
    if win % 2 == 0:
        win += 1
    win = min(win, n if n % 2 == 1 else n - 1)
    if win >= 5:
        y = savgol_filter(y, window_length=win, polyorder=2, mode="interp")
    return y.astype(np.float64)


def analyze_rpm(
    mono_samples: np.ndarray,
    sample_rate: int,
    engine_config: EngineConfig,
    settings: RpmAnalysisSettings,
    existing_curve: Optional[RpmCurve] = None,
    region: Optional[tuple[float, float]] = None,
    stft_res: Optional[StftResult] = None,
    token: Optional[CancellationToken] = None,
) -> RpmAnalysisOutput:
    """Run RPM estimation over the full recording or a selected region.

    Respects locked regions in `existing_curve` so manual corrections survive re-analysis.
    """
    if stft_res is None:
        dur_s = mono_samples.size / float(max(1, sample_rate))
        eff_hop = int(settings.hop_size)
        if dur_s > 24.0:
            eff_hop = max(eff_hop, 2048)
        elif dur_s > 10.0:
            eff_hop = max(eff_hop, 1024)
        stft_res = compute_stft(
            mono_samples,
            sample_rate=sample_rate,
            fft_size=settings.fft_size,
            hop_size=eff_hop,
            window="hann",
            token=token,
        )

    times = stft_res.times
    if times.size == 0:
        return RpmAnalysisOutput(curve=existing_curve.copy() if existing_curve else RpmCurve(), stft=stft_res)

    f_min, f_max = rpm_bounds_to_freq_bounds(
        idle_rpm=engine_config.idle_rpm,
        redline_rpm=engine_config.redline_rpm,
        cylinders=engine_config.cylinders,
        strokes=engine_config.strokes,
        min_freq_hz=settings.min_freq_hz,
        max_freq_hz=settings.max_freq_hz,
        sample_rate=sample_rate,
    )

    max_freq_rate = firing_frequency_from_rpm(
        settings.max_rpm_rate, engine_config.cylinders, engine_config.strokes
    )

    # Always compute harmonic & autocorrelation so confidence can cross-check estimators
    harm_res = track_harmonic_fundamental(
        stft_res,
        min_freq_hz=f_min,
        max_freq_hz=f_max,
        max_freq_rate_hz_per_s=max_freq_rate,
        direction=settings.tracking_direction,
        token=token,
    )

    # Multi-hypothesis subharmonic escape for multi-cylinder engines (e.g., cross-plane V8 where
    # 1x-crank = f_fire/4 or 1.5x-crank has dense low-frequency harmonics that trap Pass 1 in
    # a sub-2000 RPM basement while the true firing ridge sits cleanly inside [idle..redline]).
    if harm_res.freqs_hz.size >= 16:
        f1 = harm_res.freqs_hz
        p05 = float(np.percentile(f1, 5))
        p95 = float(np.percentile(f1, 95))
        span_oct = float(np.log2(max(p95, 5.0) / max(p05, 5.0)))
        r1_min = rpm_from_firing_frequency(p05, engine_config.cylinders, engine_config.strokes)
        r1_max = rpm_from_firing_frequency(p95, engine_config.cylinders, engine_config.strokes)
        if span_oct >= 0.25 and r1_max < engine_config.redline_rpm * 0.55:
            freqs_s = stft_res.freqs
            mag_s = stft_res.magnitude
            df_s = float(freqs_s[1] - freqs_s[0]) if freqs_s.size > 1 else 1.0
            nmag_s = mag_s / np.maximum(np.max(mag_s, axis=0, keepdims=True), 1e-8)

            def _eval_core_and_oct(f_arr: np.ndarray) -> tuple[float, float, float]:
                n_t = f_arr.size
                step_t = max(1, n_t // 90)
                h1_l, h2_l, h3_l, oct_l = [], [], [], []
                for ti in range(0, n_t, step_t):
                    f0 = float(f_arr[ti])

                    def _pr(fc: float) -> float:
                        if fc >= freqs_s[-1] - df_s or fc <= 0.0:
                            return 0.0
                        k = int(round(fc / df_s))
                        return float(np.max(nmag_s[max(0, k - 1) : min(freqs_s.size, k + 2), ti]))

                    h1_l.append(_pr(f0))
                    h2_l.append(_pr(2.0 * f0))
                    h3_l.append(_pr(3.0 * f0))
                    # Detect BOTH 2x-octave aliases (1.5*f0 & 2.5*f0 strong) AND 3x-harmonic aliases (2/3*f0 & 4/3*f0 strong)
                    oct2 = min(_pr(1.5 * f0), _pr(2.5 * f0))
                    oct3 = min(_pr((2.0 / 3.0) * f0), _pr((4.0 / 3.0) * f0))
                    # 3x alias requires very strong 2/3 & 4/3 (>0.55*h1) so V8 cross-plane orders aren't false-flagged
                    oct_l.append(max(oct2, 0.52 * oct3))
                c_h1 = float(np.mean(h1_l))
                core = c_h1 + 0.70 * float(np.mean(h2_l)) + 0.40 * float(np.mean(h3_l))
                oct_ev = float(np.mean(oct_l))
                return c_h1, core, oct_ev

            _, core1, _ = _eval_core_and_oct(f1)
            s1_m = float(np.mean(harm_res.scores))
            deep_basement = (r1_min < engine_config.idle_rpm * 1.25) and (r1_max < engine_config.redline_rpm * 0.35)
            oct_thresh = 0.38 if deep_basement else 0.28
            core_thresh = 0.65 if deep_basement else 0.80

            # Try escaping 2x subharmonic (f/2) and 3x/4x crank subharmonic (f/3 on I6, f/4 on V8)
            for floor_mul in (2.15, 2.75):
                f_lo_2 = max(f_min, p05 * floor_mul)
                if f_max <= f_lo_2 * 1.8:
                    continue
                harm_res2 = track_harmonic_fundamental(
                    stft_res,
                    min_freq_hz=f_lo_2,
                    max_freq_hz=f_max,
                    max_freq_rate_hz_per_s=max_freq_rate,
                    direction=settings.tracking_direction,
                    token=token,
                )
                f2 = harm_res2.freqs_hz
                r2_min = rpm_from_firing_frequency(float(np.percentile(f2, 5)), engine_config.cylinders, engine_config.strokes)
                r2_max = rpm_from_firing_frequency(float(np.percentile(f2, 95)), engine_config.cylinders, engine_config.strokes)
                # Ensure Pass 2 actually escaped into a genuinely higher ridge (not stuck on f1's tail!)
                if r2_max < r1_max * 1.55:
                    continue
                h1_2, core2, oct2 = _eval_core_and_oct(f2)
                s2_m = float(np.mean(harm_res2.scores))
                not_octave_alias = oct2 < oct_thresh * max(h1_2, 0.15)
                if (
                    not_octave_alias
                    and core2 >= core1 * core_thresh
                    and s2_m >= s1_m * 0.50
                    and r2_min >= engine_config.idle_rpm * 0.90
                    and r2_max <= engine_config.redline_rpm * 1.15
                ):
                    harm_res = harm_res2
                    break

    ac_res = estimate_autocorrelation_track(
        mono_samples,
        sample_rate=sample_rate,
        times=times,
        min_freq_hz=f_min,
        max_freq_hz=f_max,
        window_samples=settings.fft_size,
        token=token,
    )

    mode = settings.estimator_mode
    if mode == "spectral":
        spec_res = track_spectral_peaks(
            stft_res,
            min_freq_hz=f_min,
            max_freq_hz=f_max,
            threshold_db=settings.peak_threshold_db,
            max_freq_rate_hz_per_s=max_freq_rate,
        )
        tracked_freqs = spec_res.freqs_hz
        prom_db = spec_res.prominences_db
        consistency = harm_res.consistency
    elif mode == "autocorrelation":
        tracked_freqs = ac_res.freqs_hz
        prom_db = harm_res.prominence_db
        consistency = np.clip(ac_res.strength, 0.0, 1.0)
    elif mode == "harmonic":
        tracked_freqs = harm_res.freqs_hz
        prom_db = harm_res.prominence_db
        consistency = harm_res.consistency
    else:
        # Combined: primary velocity-guided harmonic tracker, refined by autocorrelation ONLY
        # when autocorrelation agrees closely (never allow raw AC to jump down onto f/2!)
        tracked_freqs = harm_res.freqs_hz.copy()
        strong_ac = (ac_res.strength > 0.65) & (ac_res.freqs_hz >= f_min) & (ac_res.freqs_hz <= f_max)
        rel_diff = np.abs(ac_res.freqs_hz - tracked_freqs) / np.maximum(tracked_freqs, 1.0)
        close_agree = strong_ac & (rel_diff < 0.04)
        tracked_freqs = np.where(close_agree, 0.75 * tracked_freqs + 0.25 * ac_res.freqs_hz, tracked_freqs)
        # Only fall back to raw AC when harmonic evidence is virtually absent AND AC doesn't octave-jump
        very_weak_harm = (harm_res.scores < 0.08) & (rel_diff < 0.20)
        tracked_freqs = np.where(very_weak_harm & strong_ac, ac_res.freqs_hz, tracked_freqs)
        prom_db = harm_res.prominence_db
        consistency = harm_res.consistency

    if token is not None:
        token.report(88, "Computing RPM curve and confidence...")

    mult = max(0.1, float(settings.harmonic_multiplier))
    firing_freqs = tracked_freqs / mult
    raw_rpms = np.array(
        [rpm_from_firing_frequency(f, engine_config.cylinders, engine_config.strokes) for f in firing_freqs],
        dtype=np.float64,
    )
    smoothed_rpms = _smooth_rpm_series(raw_rpms, settings.smoothing_strength)

    confidences = compute_tracking_confidence(
        times=times,
        rpms=smoothed_rpms,
        frame_rms=stft_res.frame_rms,
        harmonic_consistency=consistency,
        prominence_db=prom_db,
        autocorr_freqs_hz=ac_res.freqs_hz / mult,
        autocorr_strength=ac_res.strength,
        tracked_freqs_hz=firing_freqs,
        idle_rpm=engine_config.idle_rpm,
        redline_rpm=engine_config.redline_rpm,
        max_rpm_rate=settings.max_rpm_rate,
    )

    # Decimate dense STFT frames to ~25-40 Hz curve resolution for clean editing & JSON storage
    target_dt = 0.025
    step = max(1, int(round(target_dt / max(float(np.median(np.diff(times))) if times.size > 1 else target_dt, 1e-4))))
    indices = list(range(0, times.size, step))
    if indices[-1] != times.size - 1:
        indices.append(times.size - 1)

    new_points = [
        RpmPoint(
            time_seconds=float(times[i]),
            rpm=float(max(0.0, smoothed_rpms[i])),
            confidence=float(confidences[i]),
            source="automatic",
        )
        for i in indices
    ]

    if existing_curve is None:
        curve = RpmCurve(points=new_points)
    else:
        curve = merge_curve_points(
            existing_curve,
            new_points,
            t_start=region[0] if region is not None else float(times[0]) - 1e-6,
            t_end=region[1] if region is not None else float(times[-1]) + 1e-6,
            respect_locks=True,
        )

    if token is not None:
        token.report(100, "RPM analysis complete.")

    return RpmAnalysisOutput(curve=curve, stft=stft_res)


def track_manual_harmonic_ridge(
    stft_res: StftResult,
    seed_time: float,
    seed_freq_hz: float,
    harmonic_number: float,
    engine_config: EngineConfig,
    settings: RpmAnalysisSettings,
    existing_curve: Optional[RpmCurve] = None,
    direction: str = "bidirectional",
) -> RpmCurve:
    """Track a clicked spectrogram ridge and convert it into an RPM curve."""
    harm_num = max(0.25, float(harmonic_number))
    f_min, f_max = rpm_bounds_to_freq_bounds(
        idle_rpm=engine_config.idle_rpm,
        redline_rpm=engine_config.redline_rpm,
        cylinders=engine_config.cylinders,
        strokes=engine_config.strokes,
        min_freq_hz=settings.min_freq_hz,
        max_freq_hz=settings.max_freq_hz,
        sample_rate=stft_res.sample_rate,
    )
    ridge_min = max(10.0, f_min * harm_num * 0.7)
    ridge_max = min(stft_res.sample_rate * 0.45, f_max * harm_num * 1.3)
    max_rate = firing_frequency_from_rpm(
        settings.max_rpm_rate, engine_config.cylinders, engine_config.strokes
    ) * harm_num

    frame_idxs, ridge_freqs, confs = track_ridge_from_seed(
        stft_res,
        seed_time=seed_time,
        seed_freq_hz=seed_freq_hz,
        min_freq_hz=ridge_min,
        max_freq_hz=ridge_max,
        max_freq_rate_hz_per_s=max_rate,
        direction=direction,
        threshold_db=settings.peak_threshold_db - 10.0,
    )

    if frame_idxs.size == 0:
        return existing_curve.copy() if existing_curve else RpmCurve()

    times = stft_res.times[frame_idxs]
    rpms = np.array(
        [rpm_from_firing_frequency(f / harm_num, engine_config.cylinders, engine_config.strokes) for f in ridge_freqs],
        dtype=np.float64,
    )
    rpms = _smooth_rpm_series(rpms, min(0.25, settings.smoothing_strength))

    step = max(1, int(round(0.025 / max(float(np.median(np.diff(times))) if times.size > 1 else 0.025, 1e-4))))
    idxs = list(range(0, times.size, step))
    if idxs[-1] != times.size - 1:
        idxs.append(times.size - 1)

    pts = [
        RpmPoint(
            time_seconds=float(times[i]),
            rpm=float(max(0.0, rpms[i])),
            confidence=float(confs[i]),
            source="ridge",
        )
        for i in idxs
    ]

    if existing_curve is None:
        return RpmCurve(points=pts)
    return merge_curve_points(
        existing_curve,
        pts,
        t_start=float(times[0]),
        t_end=float(times[-1]),
        respect_locks=True,
    )


def merge_curve_points(
    base_curve: RpmCurve,
    new_points: list[RpmPoint],
    t_start: float,
    t_end: float,
    respect_locks: bool = True,
) -> RpmCurve:
    """Replace points in [t_start, t_end] while preserving locked regions and points outside range."""
    lo, hi = min(t_start, t_end), max(t_start, t_end)
    kept: list[RpmPoint] = []
    for p in base_curve.points:
        in_range = lo <= p.time_seconds <= hi
        if not in_range or (respect_locks and base_curve.is_locked(p.time_seconds)):
            kept.append(p)

    for p in new_points:
        if lo <= p.time_seconds <= hi:
            if respect_locks and base_curve.is_locked(p.time_seconds):
                continue
            kept.append(p)

    result = RpmCurve(
        points=kept,
        locked_regions=[LockedRegion(r.start_seconds, r.end_seconds) for r in base_curve.locked_regions],
    )
    result.sort()
    return result


def smooth_curve_range(curve: RpmCurve, t_start: float, t_end: float, strength: float = 0.5) -> RpmCurve:
    """Smooth RPM points within [t_start, t_end] without altering locked points."""
    out = curve.copy()
    out.sort()
    lo, hi = min(t_start, t_end), max(t_start, t_end)
    idxs = [
        i
        for i, p in enumerate(out.points)
        if lo <= p.time_seconds <= hi and not out.is_locked(p.time_seconds)
    ]
    if len(idxs) < 3:
        return out
    vals = np.array([out.points[i].rpm for i in idxs], dtype=np.float64)
    smoothed = _smooth_rpm_series(vals, strength=float(np.clip(strength, 0.1, 1.0)))
    for k, i in enumerate(idxs):
        out.points[i].rpm = float(smoothed[k])
        out.points[i].source = "manual"
        out.points[i].confidence = max(out.points[i].confidence, 0.9)
    return out


def interpolate_curve_range(curve: RpmCurve, t_start: float, t_end: float) -> RpmCurve:
    """Linearly interpolate RPM between the anchors at t_start and t_end."""
    out = curve.copy()
    out.sort()
    lo, hi = min(t_start, t_end), max(t_start, t_end)
    if hi - lo < 1e-6 or out.is_empty():
        return out

    rpm_lo = float(out.rpm_at(lo))
    rpm_hi = float(out.rpm_at(hi))

    updated = False
    for p in out.points:
        if lo <= p.time_seconds <= hi and not out.is_locked(p.time_seconds):
            alpha = (p.time_seconds - lo) / (hi - lo)
            p.rpm = float(rpm_lo + alpha * (rpm_hi - rpm_lo))
            p.confidence = 1.0
            p.source = "interpolated"
            updated = True

    if not updated:
        # Insert anchor points if none existed inside the interval
        for frac in np.linspace(0.0, 1.0, 5):
            t = lo + frac * (hi - lo)
            if not out.is_locked(t):
                out.points.append(
                    RpmPoint(
                        time_seconds=float(t),
                        rpm=float(rpm_lo + frac * (rpm_hi - rpm_lo)),
                        confidence=1.0,
                        source="interpolated",
                    )
                )
        out.sort()
    return out
