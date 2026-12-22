"""Clean phase-locked WSOLA Granular & Direct Pitch-Warp seamless loop synthesizer.

Fixes WSOLA phase-locking by correlating each incoming grain directly against the
UNWINDOWED continuous tail of the previous placed grain (never dividing Hann tails by
near-zero weights!), eliminating comb-filtering, volume dips, and harsh mid-band buzz.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.interpolate import CubicSpline

from .crossfade import generate_crossfade_gains
from .seam_metrics import SeamMetrics, compute_seam_metrics


def _periodic_resample_exact_length(audio: np.ndarray, target_len: int) -> np.ndarray:
    """Circularly resample a seamless loop to exact integer-cycle length using C2-periodic cubic spline."""
    n = audio.shape[0]
    if n == target_len or n < 16 or target_len < 16:
        return audio
    x_in = np.arange(n + 1, dtype=np.float64)
    x_out = np.arange(target_len, dtype=np.float64) * (n / float(target_len))
    if audio.ndim == 1:
        y_in = np.concatenate([audio.astype(np.float64), audio[:1].astype(np.float64)])
        cs = CubicSpline(x_in, y_in, bc_type="periodic")
        return cs(x_out).astype(np.float32)
    ch_out = []
    for ch in range(audio.shape[1]):
        y_in = np.concatenate([audio[:, ch].astype(np.float64), audio[:1, ch].astype(np.float64)])
        cs = CubicSpline(x_in, y_in, bc_type="periodic")
        ch_out.append(cs(x_out).astype(np.float32))
    return np.stack(ch_out, axis=1)


@dataclass
class SeamlessLoopResult:
    audio: np.ndarray  # float32 (N,) or (N, C)
    sample_rate: int
    cycle_period_samples: float
    num_cycles: int
    metrics: SeamMetrics
    synthesis_method: str


def full_engine_cycle_samples(
    rpm: float,
    sample_rate: int,
    strokes: int = 4,
) -> float:
    """Duration in samples of ONE complete crankshaft combustion cycle across all cylinders."""
    if rpm <= 0 or sample_rate <= 0:
        return float(max(64, sample_rate // 25))
    revs_per_cycle = 2.0 if strokes == 4 else 1.0
    return (60.0 * revs_per_cycle / float(rpm)) * float(sample_rate)


def refine_cycle_period_autocorr(
    flat_audio: np.ndarray,
    expected_period: float,
    tolerance_frac: float = 0.06,
) -> float:
    """Refine the theoretical engine cycle period using autocorrelation on the flattened slice."""
    mono = np.mean(flat_audio, axis=1, dtype=np.float64) if flat_audio.ndim == 2 else flat_audio.astype(np.float64)
    n = mono.size
    if n < int(expected_period * 2.5) or expected_period < 16.0:
        return float(expected_period)

    win = min(n, max(int(expected_period * 8), 4096))
    start = max(0, (n - win) // 2)
    seg = mono[start : start + win]
    seg = seg - float(np.mean(seg))
    if float(np.dot(seg, seg)) < 1e-10:
        return float(expected_period)

    nfft = 1 << (2 * win - 1).bit_length()
    spec = np.fft.rfft(seg, n=nfft)
    ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[:win]
    if ac[0] <= 1e-12:
        return float(expected_period)
    ac = ac / ac[0]

    lo = max(8, int(np.floor(expected_period * (1.0 - tolerance_frac))))
    hi = min(win - 2, int(np.ceil(expected_period * (1.0 + tolerance_frac))))
    if hi <= lo:
        return float(expected_period)

    best_lag = lo + int(np.argmax(ac[lo : hi + 1]))
    if ac[best_lag] < 0.20:
        return float(expected_period)

    if 0 < best_lag < win - 1:
        y0, y1, y2 = float(ac[best_lag - 1]), float(ac[best_lag]), float(ac[best_lag + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-9:
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
            return float(best_lag + delta)
    return float(best_lag)


def _best_corr_offset(
    src_mono: np.ndarray,
    ref_mono: np.ndarray,
    nom_pos: int,
    search_radius: int,
    max_start: int,
) -> int:
    """Find source position near nom_pos that maximizes normalized cross-correlation with ref_mono."""
    win = ref_mono.size
    lo = max(0, nom_pos - search_radius)
    hi = min(max_start, nom_pos + search_radius)
    if hi <= lo or win < 16 or lo + win > src_mono.size:
        return int(np.clip(nom_pos, 0, max(0, max_start)))

    ref = ref_mono - float(np.mean(ref_mono))
    ref_norm = float(np.linalg.norm(ref))
    if ref_norm < 1e-9:
        return int(np.clip(nom_pos, 0, max(0, max_start)))

    block = src_mono[lo : hi + win]
    n_cands = hi - lo + 1
    dots = np.correlate(block, ref, mode="valid")[:n_cands]
    csum = np.concatenate(([0.0], np.cumsum(block)))
    csum2 = np.concatenate(([0.0], np.cumsum(block * block)))
    means = (csum[win : win + n_cands] - csum[:n_cands]) / win
    sq = csum2[win : win + n_cands] - csum2[:n_cands] - win * means * means
    norms = np.sqrt(np.maximum(sq, 1e-12))
    corrs = dots / (norms * ref_norm)
    return int(lo + int(np.argmax(corrs)))


def _soft_limit_rms(audio: np.ndarray, target_rms: float, ceiling: float = 0.96) -> np.ndarray:
    mono = np.mean(audio, axis=1, dtype=np.float64) if audio.ndim == 2 else audio.astype(np.float64)
    cur_rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
    out = audio.astype(np.float64)
    if cur_rms > 1e-6 and target_rms > 1e-6:
        out = out * float(np.clip(target_rms / cur_rms, 0.5, 2.0))
    peak = float(np.max(np.abs(out))) if out.size > 0 else 0.0
    if peak > ceiling:
        knee = 0.88
        hr = ceiling - knee
        mag = np.abs(out)
        over = mag > knee
        out[over] = np.sign(out[over]) * (knee + hr * np.tanh((mag[over] - knee) / max(hr, 1e-4)))
    return out.astype(np.float32)


def synthesize_seamless_loop(
    flat_audio: np.ndarray,
    sample_rate: int,
    target_rpm: float,
    target_duration_seconds: float = 1.0,
    cylinders: int = 4,
    strokes: int = 4,
    prefer_direct_overlap: bool = True,
    crossfade_ms: float = 0.0,
    crossfade_curve: str = "cosine",
) -> SeamlessLoopResult:
    """Synthesize a phase-locked, click-free seamless loop (Direct Pitch-Warp or Clean Granular WSOLA)."""
    arr = np.asarray(flat_audio, dtype=np.float32)
    n_src = arr.shape[0]
    is_stereo = arr.ndim == 2
    if n_src < 64:
        raise ValueError("Source slice is too short to synthesize a loop.")

    mono_src = np.mean(arr, axis=1, dtype=np.float64) if is_stereo else arr.astype(np.float64)

    theo_cycle = full_engine_cycle_samples(target_rpm, sample_rate, strokes=strokes)
    period = refine_cycle_period_autocorr(mono_src, theo_cycle, tolerance_frac=0.06)

    target_samples = max(int(round(period * 2)), int(round(target_duration_seconds * sample_rate)))
    num_cycles = max(2, int(round(target_samples / max(period, 16.0))))
    n_loop = max(64, int(round(num_cycles * period)))

    # Center RMS reference
    mid0 = n_src // 4
    mid1 = max(mid0 + 64, (3 * n_src) // 4)
    center_rms = float(np.sqrt(np.mean(mono_src[mid0:mid1] ** 2) + 1e-12))

    req_xf = int(round((crossfade_ms / 1000.0) * sample_rate)) if crossfade_ms > 0 else int(round(max(period * 2.0, 0.06 * sample_rate)))
    overlap_direct = max(64, min(req_xf, n_src // 4, n_loop // 3))

    # --- Path 1: Standard (Direct Pitch-Warp + Single Phase-Locked Circular Overlap) ---
    # When prefer_direct_overlap is True, ALWAYS use a single continuous slice (even if slightly shorter
    # than target_duration, repeated cleanly by integer cycles if needed) — zero WSOLA grain artifacts!
    if prefer_direct_overlap and n_src >= int(period * 3) + overlap_direct:
        max_body = n_src - overlap_direct - int(period * 0.5)
        body_cycles = max(2, min(num_cycles, int(np.floor(max_body / max(period, 16.0)))))
        body_nom = int(round(body_cycles * period))

        s = max(0, (n_src - body_nom - overlap_direct) // 2)
        search_r = max(16, int(round(period * 0.55)))
        ref = mono_src[s : s + overlap_direct]
        max_end = n_src - overlap_direct
        best_end = _best_corr_offset(mono_src, ref, min(max_end, s + body_nom), search_r, max_end)
        if best_end > s + int(period):
            body = arr[s:best_end].copy()
            fi, fo = generate_crossfade_gains(overlap_direct, curve="cosine" if crossfade_curve == "auto_seamless" else crossfade_curve)
            if is_stereo:
                fi, fo = fi[:, None], fo[:, None]
            tail_cont = arr[best_end : best_end + overlap_direct]
            body[:overlap_direct] = tail_cont * fo + body[:overlap_direct] * fi

            # Repeat exact seamless body cleanly if source slice was shorter than target_duration
            reps = max(1, int(round(n_loop / float(body.shape[0]))))
            out = np.tile(body, (reps, 1)) if is_stereo else np.tile(body, reps)
            # Micro-tune uniformly by (theo_cycle / period) so refined correlation phase is preserved 100%
            exact_len = max(64, int(round(body.shape[0] * (theo_cycle / max(period, 1.0)))) * reps)
            if 0.92 <= (exact_len / float(out.shape[0])) <= 1.08:
                out = _periodic_resample_exact_length(out, exact_len)
                period = theo_cycle
            out = _soft_limit_rms(out, target_rms=center_rms, ceiling=0.96)
            metrics = compute_seam_metrics(out, sample_rate, period_samples=period)
            return SeamlessLoopResult(
                audio=out,
                sample_rate=sample_rate,
                cycle_period_samples=period,
                num_cycles=body_cycles * reps,
                metrics=metrics,
                synthesis_method="standard_pitch_warp",
            )

    # --- Path 2: Clean Phase-Locked Granular WSOLA (strictly correlates UNWINDOWED tails!) ---
    # Restrict read window to the purest center 60% of flat_audio so timbre stays identical throughout
    win_margin = max(0, int(n_src * 0.15))
    src_core = arr[win_margin : n_src - win_margin] if (n_src - 2 * win_margin) >= int(period * 4) else arr
    mono_core = np.mean(src_core, axis=1, dtype=np.float64) if is_stereo else src_core.astype(np.float64)
    n_core = src_core.shape[0]

    # Exact 50% periodic Hann COLA: hop = integer multiple of ~2-3 cycles, grain = 2 * hop!
    cycles_per_hop = max(2, min(4, int(round(0.08 * sample_rate / max(period, 16.0)))))
    hop = max(64, int(round(cycles_per_hop * period)))
    grain_len = 2 * hop
    if grain_len > int(n_core * 0.85):
        grain_len = max(64, int(n_core * 0.80))
        grain_len -= grain_len % 2
        hop = grain_len // 2

    max_src_start = max(0, n_core - grain_len)
    num_hops = max(4, int(round(n_loop / float(hop))))
    actual_len = num_hops * hop

    t_win = np.arange(grain_len, dtype=np.float64) / float(grain_len)
    hann = 0.5 * (1.0 - np.cos(2.0 * np.pi * t_win))

    out_shape = (actual_len, arr.shape[1]) if is_stereo else (actual_len,)
    out_buf = np.zeros(out_shape, dtype=np.float64)

    # Search +/- 0.55 period so every grain locks 100% in phase with the previous grain's UNWINDOWED tail!
    search_r = max(12, int(round(period * 0.55)))

    # Place grain 0 at start
    p0 = min(max_src_start, max(0, max_src_start // 4))
    placed_positions = [p0]

    for m in range(1, num_hops):
        u = m / float(num_hops)
        ping = 0.5 * (1.0 - np.cos(2.0 * np.pi * u))
        nom_p = int(round(p0 + ping * max(0, max_src_start - p0)))

        # TRUE WSOLA REFERENCE: the UNWINDOWED second half of the previous placed grain!
        prev_p = placed_positions[-1]
        ref_left = mono_core[prev_p + hop : prev_p + grain_len]

        if m == num_hops - 1:
            # Final grain must align BOTH its first half with prev grain's second half
            # AND its second half with grain 0's first half!
            ref_right = mono_core[p0 : p0 + hop]
            rl = ref_left - float(np.mean(ref_left))
            rr = ref_right - float(np.mean(ref_right))
            nl = float(np.linalg.norm(rl)) + 1e-12
            nr = float(np.linalg.norm(rr)) + 1e-12
            lo = max(0, nom_p - search_r)
            hi = min(max_src_start, nom_p + search_r)
            best_p = nom_p
            best_sc = -1e9
            for cand in range(lo, hi + 1):
                c1 = mono_core[cand : cand + hop]
                c2 = mono_core[cand + hop : cand + grain_len]
                c1z = c1 - float(np.mean(c1))
                c2z = c2 - float(np.mean(c2))
                s1 = float(np.dot(c1z, rl) / ((float(np.linalg.norm(c1z)) + 1e-12) * nl))
                s2 = float(np.dot(c2z, rr) / ((float(np.linalg.norm(c2z)) + 1e-12) * nr))
                if s1 + s2 > best_sc:
                    best_sc = s1 + s2
                    best_p = cand
        else:
            best_p = _best_corr_offset(mono_core, ref_left, nom_p, search_r, max_src_start)

        placed_positions.append(best_p)

    # Exact 50% Hann COLA sum around the circular buffer (weight sum == 1.0 identically everywhere!)
    for m, src_p in enumerate(placed_positions):
        out_pos = m * hop
        idx = (np.arange(grain_len, dtype=np.int64) + out_pos) % actual_len
        grain = src_core[src_p : src_p + grain_len].astype(np.float64)
        if is_stereo:
            out_buf[idx] += grain * hann[:, None]
        else:
            out_buf[idx] += grain * hann

    final = out_buf.astype(np.float32)

    # Micro-tune circularly to exact target_rpm integer cycles
    final_cycles = max(2, int(round(actual_len / max(period, 16.0))))
    exact_len = max(64, int(round(final_cycles * theo_cycle)))
    if 0.90 <= (exact_len / float(final.shape[0])) <= 1.10:
        final = _periodic_resample_exact_length(final, exact_len)
        period = theo_cycle

    final = _soft_limit_rms(final, target_rms=center_rms, ceiling=0.96)
    final = np.nan_to_num(final, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    metrics = compute_seam_metrics(final, sample_rate, period_samples=period)
    return SeamlessLoopResult(
        audio=final,
        sample_rate=sample_rate,
        cycle_period_samples=period,
        num_cycles=final_cycles,
        metrics=metrics,
        synthesis_method="granular_wsola",
    )
