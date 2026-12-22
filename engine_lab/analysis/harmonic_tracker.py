"""Linear-amplitude harmonic summation scoring and continuity-constrained Viterbi/DP fundamental tracker.

Uses compressed linear magnitude salience (rather than raw dB) so weak -19 dB subharmonics
cannot masquerade as strong -5 dB fundamentals, while preserving missing-fundamental recovery
(via multi-harmonic summation + octave-up rejection) and supporting both rev-up and rev-down sweeps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from .stft import StftResult
from ..workers import CancellationToken


@dataclass
class HarmonicTrackResult:
    freqs_hz: np.ndarray  # (T,) estimated fundamental frequency per frame
    scores: np.ndarray  # (T,) normalized harmonic score [0, 1]
    consistency: np.ndarray  # (T,) fraction of harmonics supported [0, 1]
    prominence_db: np.ndarray  # (T,) average harmonic prominence above noise floor


def _sample_grid_narrow(
    mat: np.ndarray,
    freqs: np.ndarray,
    target_freqs: np.ndarray,
    half_widths_hz: np.ndarray,
) -> np.ndarray:
    """Sample max value in a tight, non-overlapping window around each target frequency."""
    n_freq, n_frames = mat.shape
    df = float(freqs[1] - freqs[0]) if n_freq > 1 else 1.0
    n_grid = target_freqs.size
    out = np.zeros((n_grid, n_frames), dtype=np.float32)

    for offset_mul in (-1.0, 0.0, 1.0):
        probe_f = target_freqs + offset_mul * half_widths_hz
        valid = (probe_f >= freqs[0]) & (probe_f <= freqs[-1] - df)
        if not np.any(valid):
            continue
        f_idx = np.clip(probe_f[valid] / df, 0.0, float(n_freq - 1) - 1e-5)
        i0 = np.floor(f_idx).astype(np.int32)
        frac = (f_idx - i0).astype(np.float32)[:, None]
        vals = mat[i0, :] * (1.0 - frac) + mat[i0 + 1, :] * frac
        out[valid] = np.maximum(out[valid], vals)

    return out


def _compute_harmonic_score_matrix(
    stft_res: StftResult,
    f0_grid: np.ndarray,
    num_harmonics: int = 6,
    token: Optional[CancellationToken] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (G, T) harmonic score, consistency, and dB prominence matrices."""
    freqs = stft_res.freqs
    mag = stft_res.magnitude  # (F, T) linear magnitude
    db = stft_res.db  # (F, T) dB <= 0
    n_freq, n_frames = db.shape
    n_grid = f0_grid.size

    if n_freq == 0 or n_frames == 0 or n_grid == 0:
        empty = np.zeros((n_grid, n_frames), dtype=np.float32)
        return empty, empty, empty

    df = float(freqs[1] - freqs[0]) if n_freq > 1 else 1.0
    # Focus harmonic summation up to 2800 Hz where real engine harmonic lines live —
    # slice to only the needed frequency bins before median_filter (~8x faster on 4096-pt FFT!).
    max_eval_f = min(float(freqs[-1]) - df * 2.0, 2800.0)
    max_bin = min(n_freq, int(np.ceil((max_eval_f + 200.0) / max(df, 1e-6))) + 16)
    freqs_sub = freqs[:max_bin]
    mag_sub = mag[:max_bin, :]
    db_sub = db[:max_bin, :]

    # Frame-normalized compressed linear magnitude salience above local median noise floor.
    # Preserves true amplitude ratios (-5 dB is ~5x stronger than -19 dB!), stopping weak
    # f/2 subharmonics from outscoring the roaring firing fundamental!
    frame_peak = np.maximum(np.max(mag, axis=0, keepdims=True), 1e-8)
    norm_mag = (mag_sub / frame_peak).astype(np.float32)
    local_mag_floor = median_filter(norm_mag, size=(15, 1), mode="nearest").astype(np.float32)
    amp_sal = np.power(np.maximum(0.0, norm_mag - local_mag_floor), 0.75).astype(np.float32)

    # Also compute dB salience purely for confidence prominence reporting
    local_db_floor = median_filter(db_sub, size=(15, 1), mode="nearest").astype(np.float32)
    db_sal = np.maximum(0.0, db_sub - local_db_floor).astype(np.float32)
    freqs = freqs_sub

    # Weights emphasize core firing harmonics (1..4) while keeping h=2,3 strong enough for missing h=1
    base_weights = np.array([1.05, 1.00, 0.85, 0.70, 0.55, 0.42, 0.32, 0.24], dtype=np.float32)
    h_count = min(num_harmonics, base_weights.size)

    pos_score = np.zeros((n_grid, n_frames), dtype=np.float32)
    active_count = np.zeros((n_grid, n_frames), dtype=np.float32)
    possible_count = np.zeros((n_grid, 1), dtype=np.float32)
    odd_amp = np.zeros((n_grid, n_frames), dtype=np.float32)
    even_amp = np.zeros((n_grid, n_frames), dtype=np.float32)
    h1_amp = np.zeros((n_grid, n_frames), dtype=np.float32)
    h2_amp = np.zeros((n_grid, n_frames), dtype=np.float32)
    h3_amp = np.zeros((n_grid, n_frames), dtype=np.float32)
    prom_sum = np.zeros((n_grid, n_frames), dtype=np.float32)

    for h in range(1, h_count + 1):
        if token is not None:
            token.check_cancelled()
        w = float(base_weights[h - 1])
        target_f = f0_grid * h
        valid_g = target_f < max_eval_f
        if not np.any(valid_g):
            break

        half_w = np.minimum(0.20 * f0_grid, np.maximum(df * 0.55, target_f * 0.012))
        h_amp = _sample_grid_narrow(amp_sal, freqs, target_f, half_w)
        h_db = _sample_grid_narrow(db_sal, freqs, target_f, half_w)

        mask_col = valid_g.astype(np.float32)[:, None]
        pos_score += (w * h_amp) * mask_col
        possible_count += mask_col
        active_count += ((h_db >= 5.5).astype(np.float32)) * mask_col
        prom_sum += h_db * mask_col

        if h == 1:
            h1_amp = h_amp * mask_col
        elif h == 2:
            h2_amp = h_amp * mask_col
        elif h == 3:
            h3_amp = h_amp * mask_col

        if h % 2 == 1:
            odd_amp += h_amp * mask_col
        else:
            even_amp += h_amp * mask_col

    # Octave-up (2*f0) rejection: if candidate is 2*f0_true, BOTH 1.5*cand (3*f0) and 2.5*cand (5*f0)
    # have strong linear amplitude simultaneously!
    f15 = f0_grid * 1.5
    f25 = f0_grid * 2.5
    hw15 = np.minimum(0.14 * f0_grid, np.maximum(df * 0.4, f15 * 0.010))
    hw25 = np.minimum(0.14 * f0_grid, np.maximum(df * 0.4, f25 * 0.010))
    sal15 = _sample_grid_narrow(amp_sal, freqs, f15, hw15)
    sal25 = _sample_grid_narrow(amp_sal, freqs, f25, hw25)
    valid_oct = (f25 < max_eval_f).astype(np.float32)[:, None]
    oct_pen = np.minimum(sal15, sal25) * valid_oct

    consistency = active_count / np.maximum(possible_count, 1.0)
    avg_prom = prom_sum / np.maximum(possible_count, 1.0)

    # Anti-f0/2 subharmonic guard (even harmonics dominate when candidate is f0/2)
    odd_ratio = odd_amp / np.maximum(odd_amp + even_amp, 1e-6)
    sub2_factor = np.clip(0.20 + 1.55 * odd_ratio, 0.20, 1.10).astype(np.float32)

    # Anti-f0/3 subharmonic guard (kills 1x-crank subharmonic on inline-6 / V6 where h1 & h2 are
    # weak/missing while h3 hits the true firing fundamental! Still passes missing h1 since h2 is strong.)
    sub3_ratio = (h1_amp + h2_amp) / np.maximum(h1_amp + h2_amp + h3_amp, 1e-6)
    sub3_factor = np.clip(0.18 + 1.65 * sub3_ratio, 0.18, 1.05).astype(np.float32)

    comb = np.maximum(0.0, pos_score - 0.55 * oct_pen)
    combined = comb * sub2_factor * sub3_factor * (0.50 + 0.50 * consistency).astype(np.float32)
    return combined, consistency, avg_prom


def _estimate_logf_velocity(stft_res: StftResult, bins_per_oct: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Estimate octave-invariant pitch slope d(log2 f)/frame via rigid log-spectrum shift correlation.

    Every engine harmonic (0.5x, 1x, 2x, 3x...) shifts rigidly by the exact same log2(f) offset
    when RPM changes, so this velocity is completely immune to mid-sweep subharmonic swaps
    (e.g., VW VR6 1.5x-crank howl or inline-6 1x-crank exhaust boom overtaking f_firing at high RPM).
    """
    freqs = stft_res.freqs
    mag = stft_res.magnitude
    n_f, n_t = mag.shape
    if n_f < 8 or n_t < 6:
        return np.zeros(n_t, dtype=np.float64), np.zeros(n_t, dtype=np.float64)

    f_lo = 45.0
    f_hi = min(2600.0, float(freqs[-1]) * 0.90)
    if f_hi <= f_lo * 1.5:
        return np.zeros(n_t, dtype=np.float64), np.zeros(n_t, dtype=np.float64)

    n_bins = max(32, int(round(np.log2(f_hi / f_lo) * bins_per_oct)))
    f_grid = 2.0 ** np.linspace(np.log2(f_lo), np.log2(f_hi), n_bins)
    df = float(freqs[1] - freqs[0]) if n_f > 1 else 1.0
    idx_f = np.clip(f_grid / df, 0.0, float(n_f - 1) - 1e-4)
    i0 = np.floor(idx_f).astype(np.int32)
    frac = (idx_f - i0).astype(np.float32)[:, None]

    L_mag = mag[i0, :] * (1.0 - frac) + mag[i0 + 1, :] * frac
    L_norm = L_mag / np.maximum(np.max(L_mag, axis=0, keepdims=True), 1e-8)
    L_flr = median_filter(L_norm, size=(11, 1), mode="nearest")
    L_sal = np.power(np.maximum(0.0, L_norm - L_flr), 0.70).astype(np.float64)
    L_sal -= np.mean(L_sal, axis=0, keepdims=True)
    norms = np.sqrt(np.sum(L_sal * L_sal, axis=0, keepdims=True) + 1e-12)
    L_unit = L_sal / norms

    # Gate silent frames out of velocity integration
    frame_energy = np.max(mag, axis=0)
    energy_floor = max(float(np.percentile(frame_energy, 90)) * 0.03, 1e-6)

    step = min(4, max(1, n_t // 10))
    max_shift = 10  # +/- 10/60 oct per 4 frames (~ +/- 3.6 oct/s)
    shifts = np.arange(-max_shift, max_shift + 1)
    vel = np.zeros(n_t, dtype=np.float64)
    conf = np.zeros(n_t, dtype=np.float64)

    # Vectorized shift-correlation across all frames simultaneously (10x faster than Python loop!)
    n_pairs = max(0, n_t - step)
    if n_pairs > 0:
        valid_pair = (frame_energy[:n_pairs] >= energy_floor) & (frame_energy[step : step + n_pairs] >= energy_floor)
        A = L_unit[:, :n_pairs]
        B = L_unit[:, step : step + n_pairs]
        corr_mat = np.empty((shifts.size, n_pairs), dtype=np.float64)
        for k, sh in enumerate(shifts):
            if sh == 0:
                corr_mat[k] = np.sum(A * B, axis=0)
            elif sh > 0:
                corr_mat[k] = np.sum(A[:-sh, :] * B[sh:, :], axis=0)
            else:
                s = -sh
                corr_mat[k] = np.sum(A[s:, :] * B[:-s, :], axis=0)
        bi = np.argmax(corr_mat, axis=0)
        c_best = np.maximum(0.0, corr_mat[bi, np.arange(n_pairs)])
        sh_best = shifts[bi].astype(np.float64)

        # Parabolic sub-bin refinement where interior peak
        interior = (bi > 0) & (bi < shifts.size - 1) & valid_pair & (c_best >= 0.20)
        if np.any(interior):
            idx_int = np.flatnonzero(interior)
            b_int = bi[idx_int]
            y0 = corr_mat[b_int - 1, idx_int]
            y1 = corr_mat[b_int, idx_int]
            y2 = corr_mat[b_int + 1, idx_int]
            denom = y0 - 2.0 * y1 + y2
            ok = np.abs(denom) > 1e-9
            delta = np.zeros_like(denom)
            delta[ok] = np.clip(0.5 * (y0[ok] - y2[ok]) / denom[ok], -0.5, 0.5)
            sh_best[idx_int] += delta

        good = valid_pair & (c_best >= 0.20)
        out_idx = np.arange(n_pairs) + (step // 2)
        vel[out_idx[good]] = (sh_best[good] / float(bins_per_oct)) / float(step)
        conf[out_idx[good]] = c_best[good]

    half_s = step // 2
    if n_t > step:
        vel[:half_s] = vel[half_s]
        tail_idx = n_t - step + half_s
        vel[tail_idx:] = vel[max(0, tail_idx - 1)]
    med_k = min(7, n_t if n_t % 2 == 1 else max(1, n_t - 1))
    if med_k >= 3:
        vel = median_filter(vel, size=med_k, mode="nearest")
    return vel, conf


def _repair_subharmonic_slips(
    freqs_hz: np.ndarray,
    emit_mat: np.ndarray,
    f0_grid: np.ndarray,
    log_grid: np.ndarray,
    vel_sm: np.ndarray,
    conf_sm: np.ndarray,
    max_df: float,
) -> np.ndarray:
    """Detect and repair mid-sweep subharmonic drops where the tracked contour dives downward
    while the rigid log-spectrum velocity confirms the spectrogram is continuously rising
    (e.g., VW VR6 1.5x-crank howl overtaking f_firing around 3500 RPM).
    """
    n_frames = freqs_hz.size
    win = min(45, max(12, n_frames // 8))
    if n_frames < win + 8:
        return freqs_hz

    log_f = np.log2(np.maximum(freqs_hz, 5.0))
    slip_idx = -1
    for t in range(4, n_frames - win):
        d_track = float(log_f[t + win] - log_f[t])
        d_spec = float(np.sum(vel_sm[t : t + win]))
        c_mean = float(np.mean(conf_sm[t : t + win]))
        # Tracked curve dropped >= 0.15 oct while spectrogram clearly rose >= 0.08 oct!
        if d_track < -0.15 and d_spec > 0.08 and c_mean > 0.35:
            # Back up to the true peak right before the drop started
            lo_pk = max(1, t - win // 2)
            hi_pk = min(n_frames - 2, t + win // 2)
            slip_idx = lo_pk + int(np.argmax(log_f[lo_pk:hi_pk]))
            break

    if slip_idx < 0:
        return freqs_hz

    # Re-track tail t >= slip_idx with a fast banded velocity-following forward Viterbi anchored at slip_idx!
    n_grid = f0_grid.size
    tail_len = n_frames - slip_idx
    if tail_len < 4:
        return freqs_hz

    start_g = int(np.argmin(np.abs(log_grid - log_f[slip_idx])))
    dlog_step = float(log_grid[1] - log_grid[0]) if n_grid > 1 else 0.02
    band_r = max(4, min(n_grid - 1, int(np.ceil(0.085 / max(dlog_step, 1e-4))) + 1))
    offsets = np.arange(-band_r, band_r + 1, dtype=np.int32)  # prev = curr - offset -> signed_dlog = log[curr] - log[prev]
    curr_idx = np.arange(n_grid, dtype=np.int32)[:, None]
    prev_idx = curr_idx - offsets[None, :]
    in_bounds = (prev_idx >= 0) & (prev_idx < n_grid)
    prev_safe = np.clip(prev_idx, 0, n_grid - 1)

    signed_dlog = log_grid[:, None] - log_grid[prev_safe]  # (curr, band)
    abs_dlog = np.abs(signed_dlog)
    max_log_step = np.clip(
        1.6 * (max_df / (np.maximum(f0_grid[prev_safe], 15.0) * np.log(2.0))),
        0.025,
        0.08,
    )
    hard_mask = (~in_bounds) | (abs_dlog > max_log_step)

    dp = np.full((n_grid, tail_len), -1e12, dtype=np.float64)
    backptr = np.zeros((n_grid, tail_len), dtype=np.int32)
    dp[start_g, 0] = emit_mat[start_g, slip_idx]
    row_arange = np.arange(n_grid)

    for k in range(1, tail_len):
        t = slip_idx + k
        v = float(vel_sm[t])
        step_mask = hard_mask
        if v > 0.0005 and float(conf_sm[t]) > 0.30:
            step_mask = hard_mask | (signed_dlog < -0.0005)
            step_mask[-1, band_r] = False
            stall = np.maximum(0.0, 0.45 * v - signed_dlog)
            tcost = 4.0 * ((signed_dlog - v) / 0.022) ** 2 + 60.0 * (stall / 0.012) ** 2
        else:
            tcost = 4.0 * ((signed_dlog - max(0.0, v)) / 0.022) ** 2
        tcost = np.where(step_mask, 1e6, tcost)
        candidates = dp[prev_safe, k - 1] - tcost
        best_col = np.argmax(candidates, axis=1)
        dp[:, k] = emit_mat[:, t] + candidates[row_arange, best_col]
        backptr[:, k] = prev_safe[row_arange, best_col]

    tail_path = np.zeros(tail_len, dtype=np.int32)
    tail_path[-1] = int(np.argmax(dp[:, -1]))
    for k in range(tail_len - 2, -1, -1):
        tail_path[k] = backptr[tail_path[k + 1], k + 1]

    repaired = freqs_hz.copy()
    repaired[slip_idx:] = f0_grid[tail_path]
    return repaired


def _maybe_promote_octave_up(
    freqs_hz: np.ndarray,
    rel_mat: np.ndarray,
    log_grid: np.ndarray,
) -> np.ndarray:
    """If the smooth tracked curve locked cleanly onto f/2 (e.g. VW VR6 1.5x-crank howl),
    check whether 2*f(t) is in-bounds AND dominates on the lowest-RPM third of the sweep
    (where real f_firing is strongest before high-RPM exhaust resonances boost f/2).
    """
    n_grid, n_frames = rel_mat.shape
    if n_frames < 12 or n_grid < 10:
        return freqs_hz

    log_cur = np.log2(np.maximum(freqs_hz, 5.0))
    log_up = log_cur + 1.0
    in_b = (log_up >= log_grid[0] - 0.08) & (log_up <= log_grid[-1] + 0.08)
    if float(np.mean(in_b)) < 0.85:
        return freqs_hz

    dlog_step = float(log_grid[1] - log_grid[0])
    rad = max(2, int(round(0.06 / max(dlog_step, 1e-4))))
    sample_t = np.arange(0, n_frames, max(1, n_frames // 120))
    order_low = np.argsort(log_cur[sample_t])
    low_t = sample_t[order_low[: max(3, order_low.size // 3)]]

    def _eval(log_arr: np.ndarray, t_sub: np.ndarray) -> float:
        gi = np.clip(np.round((log_arr[t_sub] - log_grid[0]) / dlog_step).astype(np.int32), 0, n_grid - 1)
        vals = np.empty(t_sub.size, dtype=np.float64)
        for k, ti in enumerate(t_sub):
            lo = max(0, int(gi[k]) - rad)
            hi = min(n_grid, int(gi[k]) + rad + 1)
            vals[k] = float(np.max(rel_mat[lo:hi, ti]))
        return float(np.mean(np.sqrt(np.maximum(vals, 0.0)))) + 0.35 * float(np.percentile(vals, 25))

    sc_cur_all = _eval(log_cur, sample_t)
    sc_up_all = _eval(log_up, sample_t)
    sc_cur_low = _eval(log_cur, low_t)
    sc_up_low = _eval(log_up, low_t)

    if sc_up_low > sc_cur_low * 1.30 and sc_up_all > sc_cur_all * 0.60:
        return freqs_hz * 2.0
    return freqs_hz


def track_harmonic_fundamental(
    stft_res: StftResult,
    min_freq_hz: float,
    max_freq_hz: float,
    max_freq_rate_hz_per_s: float = 200.0,
    direction: str = "bidirectional",
    num_grid_points: int = 380,
    token: Optional[CancellationToken] = None,
) -> HarmonicTrackResult:
    """Estimate fundamental firing frequency over time using linear harmonic summation + velocity-ratchet Viterbi DP."""
    n_frames = stft_res.times.size
    if n_frames == 0:
        empty = np.array([], dtype=np.float64)
        return HarmonicTrackResult(empty, empty, empty, empty)

    if token is not None:
        token.report(35, "Scoring harmonic families...")

    f0_grid = np.geomspace(max(5.0, min_freq_hz), max(min_freq_hz + 5.0, max_freq_hz), num_grid_points)
    log_grid = np.log2(f0_grid)

    score_mat, cons_mat, prom_mat = _compute_harmonic_score_matrix(
        stft_res, f0_grid, num_harmonics=6, token=token
    )

    frame_max = np.maximum(np.max(score_mat, axis=0, keepdims=True), 1e-4)
    global_ref = float(np.percentile(frame_max, 90)) if frame_max.size > 0 else 1.0
    global_ref = max(global_ref, 1e-4)
    energy_gate = np.clip(frame_max / (0.20 * global_ref), 0.15, 1.0)
    rel_mat = ((score_mat / frame_max) * energy_gate).astype(np.float64)
    norm_mat = np.clip(score_mat / global_ref, 0.0, 1.35).astype(np.float64)

    if token is not None:
        token.report(55, "Tracking octave-invariant pitch velocity & Viterbi contour...")

    # Octave-invariant rigid log-spectrum velocity (zero open-loop cumsum drift!).
    # Used as a directional one-way ratchet so rising sweeps cannot stall or dive to 0.75x/0.5x/0.33x,
    # while still climbing freely along any true harmonic ridge (even when stationary formants bias v).
    vel, vconf = _estimate_logf_velocity(stft_res)
    sm_k = min(15, n_frames)
    vel_sm = uniform_filter1d(vel, size=sm_k, mode="nearest") if sm_k >= 3 else vel
    conf_sm = uniform_filter1d(vconf, size=sm_k, mode="nearest") if sm_k >= 3 else vconf

    emit_mat = np.where(rel_mat >= 0.18, rel_mat, rel_mat - 2.0 * (0.18 - rel_mat) / 0.18)

    dt = float(np.median(np.diff(stft_res.times))) if n_frames > 1 else 0.01
    max_df = max(2.2, max_freq_rate_hz_per_s * dt)

    if direction == "backward":
        order = np.arange(n_frames - 1, -1, -1)
        vel_dir = -1.0
    else:
        order = np.arange(n_frames)
        vel_dir = 1.0

    # Exact banded Viterbi DP: max_log_step <= 0.08 oct spans only ~7-10 grid bins,
    # making this ~20x faster than dense (380x380) while mathematically identical!
    dp = np.full((num_grid_points, n_frames), -1e12, dtype=np.float64)
    backptr = np.zeros((num_grid_points, n_frames), dtype=np.int32)
    dp[:, 0] = emit_mat[:, order[0]]

    dlog_step = float(log_grid[1] - log_grid[0]) if num_grid_points > 1 else 0.02
    band_r = max(4, min(num_grid_points - 1, int(np.ceil(0.085 / max(dlog_step, 1e-4))) + 1))
    offsets = np.arange(-band_r, band_r + 1, dtype=np.int32)
    curr_idx = np.arange(num_grid_points, dtype=np.int32)[:, None]
    prev_idx = curr_idx - offsets[None, :]
    in_bounds = (prev_idx >= 0) & (prev_idx < num_grid_points)
    prev_safe = np.clip(prev_idx, 0, num_grid_points - 1)

    signed_dlog = log_grid[:, None] - log_grid[prev_safe]  # (curr, band) = log_curr - log_prev
    abs_dlog = np.abs(signed_dlog)
    df_mat = np.abs(f0_grid[:, None] - f0_grid[prev_safe])
    max_log_step = np.clip(
        1.6 * (max_df / (np.maximum(f0_grid[prev_safe], 15.0) * np.log(2.0))),
        0.025,
        0.08,
    )
    hard_mask = (~in_bounds) | (abs_dlog > max_log_step)
    base_cost = 0.25 * (df_mat / max_df) ** 2 + 1.80 * (abs_dlog / 0.035) ** 2
    base_cost_masked = np.where(hard_mask, 1e6, base_cost)
    row_arange = np.arange(num_grid_points)

    for step in range(1, n_frames):
        if token is not None and step % 40 == 0:
            token.check_cancelled()
        prev_vals = dp[prev_safe, step - 1]  # (curr, band)
        v = vel_dir * float(vel_sm[order[step]])
        c = float(conf_sm[order[step]])
        if c >= 0.35 and abs(v) >= 0.0012:
            w = float(np.clip((c - 0.30) / 0.35, 0.0, 1.0))
            step_mask = hard_mask
            if v > 0.0:
                wrong_dir = np.maximum(0.0, 0.22 * v - signed_dlog)
                if c >= 0.48 and v >= 0.0015:
                    step_mask = hard_mask | (signed_dlog < -0.0005)
            else:
                wrong_dir = np.maximum(0.0, signed_dlog - 0.22 * v)
                if c >= 0.48 and v <= -0.0015:
                    step_mask = hard_mask | (signed_dlog > 0.0005)
            tcost = base_cost + (18.0 * w) * (wrong_dir / 0.015) ** 2 + (0.8 * w) * ((signed_dlog - v) / 0.030) ** 2
            tcost = np.where(step_mask, 1e6, tcost)
        else:
            tcost = base_cost_masked
        candidates = prev_vals - tcost
        best_col = np.argmax(candidates, axis=1)
        dp[:, step] = emit_mat[:, order[step]] + candidates[row_arange, best_col]
        backptr[:, step] = prev_safe[row_arange, best_col]

    path_ord = np.zeros(n_frames, dtype=np.int32)
    path_ord[-1] = int(np.argmax(dp[:, -1]))
    for step in range(n_frames - 2, -1, -1):
        path_ord[step] = backptr[path_ord[step + 1], step + 1]

    path = np.zeros(n_frames, dtype=np.int32)
    path[order] = path_ord

    freqs_out = np.empty(n_frames, dtype=np.float64)
    scores_out = np.empty(n_frames, dtype=np.float64)
    cons_out = np.empty(n_frames, dtype=np.float64)
    prom_out = np.empty(n_frames, dtype=np.float64)

    for t in range(n_frames):
        g = int(path[t])
        if 0 < g < num_grid_points - 1:
            y0 = float(score_mat[g - 1, t])
            y1 = float(score_mat[g, t])
            y2 = float(score_mat[g + 1, t])
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-9 and y1 >= y0 and y1 >= y2:
                delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
                step_log = log_grid[g + 1] - log_grid[g]
                freqs_out[t] = float(2.0 ** (log_grid[g] + delta * step_log))
            else:
                freqs_out[t] = float(f0_grid[g])
        else:
            freqs_out[t] = float(f0_grid[g])

        scores_out[t] = float(np.clip(norm_mat[g, t], 0.0, 1.0))
        cons_out[t] = float(cons_mat[g, t])
        prom_out[t] = float(prom_mat[g, t])

    freqs_out = _repair_subharmonic_slips(
        freqs_out, emit_mat, f0_grid, log_grid, vel_sm, conf_sm, max_df
    )
    freqs_out = _maybe_promote_octave_up(freqs_out, rel_mat, log_grid)

    return HarmonicTrackResult(
        freqs_hz=freqs_out,
        scores=scores_out,
        consistency=cons_out,
        prominence_db=prom_out,
    )
