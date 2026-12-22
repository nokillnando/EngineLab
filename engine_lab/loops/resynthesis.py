"""High-fidelity Harmonic + Shaped Residual Noise Resynthesis, Concatenative, and Harmonic loop engines.

Key fidelity principles:
- Tight center-window cycle extraction (~6-10 cycles right at target_rpm) prevents sweep timbre smear.
- Continuous read-offset alignment in `flat_audio` (NEVER `np.roll` on non-periodic slices) eliminates
  internal cycle clicks and harsh mid-frequency distortion.
- Center-cycle natural phase + true RMS harmonic amplitudes preserve the exact waveform punch and
  saturation character of the original engine recording.
- Transparent soft-ceiling limiting prevents -4 dB loudness drops on hot/compressed game audio.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from .seam_metrics import SeamMetrics, compute_seam_metrics
from .seamless_synth import (
    _periodic_resample_exact_length,
    full_engine_cycle_samples,
    refine_cycle_period_autocorr,
)


@dataclass
class ResynthesisResult:
    audio: np.ndarray  # float32 (N,) or (N, C)
    sample_rate: int
    cycle_period_samples: float
    num_cycles: int
    metrics: SeamMetrics
    method: str


def _soft_limit_preserve_loudness(x: np.ndarray, target_rms: float, ceiling: float = 0.96) -> np.ndarray:
    """Match target RMS cleanly and use a transparent soft knee above 0.90 instead of crushing gain."""
    cur_rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    if cur_rms > 1e-6 and target_rms > 1e-6:
        gain = float(np.clip(target_rms / cur_rms, 0.5, 2.2))
        y = x * gain
    else:
        y = x.copy()

    peak = float(np.max(np.abs(y))) if y.size > 0 else 0.0
    if peak <= ceiling:
        return y

    # Transparent soft saturation knee only on rare spikes above 0.92 so original RMS & dynamics stay intact
    knee = 0.92
    headroom = max(ceiling - knee, 0.02)
    mag = np.abs(y)
    over = mag > knee
    if np.any(over):
        excess = (mag[over] - knee) / max(headroom, 1e-4)
        shaped = knee + headroom * np.tanh(excess)
        y = y.copy()
        y[over] = np.sign(y[over]) * shaped
    return y


def _extract_continuous_aligned_cycles(
    flat_mono: np.ndarray,
    period_samples: float,
    max_cycles: int = 8,
    margin_samples: int = 0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Extract M tightly-centered, continuously phase-aligned cycles of exact integer length L_c.

    Unlike circular rolling (which injects hard clicks inside a cycle!), each cycle's phase
    alignment shifts its continuous read position inside `flat_mono` via cubic spline interpolation.

    Returns:
      - cycles: (M, L_c) float64 phase-aligned cycles
      - starts: (M,) float64 exact start sample position of each cycle inside `flat_mono`
      - L_c: int cycle length in samples
    """
    n = flat_mono.size
    L_c = max(32, int(round(period_samples)))
    pad = max(4, int(margin_samples))
    usable = max(0.0, (n - 2 * pad) - period_samples)
    avail = max(1, int(np.floor(usable / max(period_samples, 16.0))) + 1)
    m_cycles = max(1, min(max_cycles, avail))

    total_span = m_cycles * period_samples
    base_offset = max(float(pad), 0.5 * (n - total_span))

    x_in = np.arange(n, dtype=np.float64)
    cs = CubicSpline(x_in, flat_mono.astype(np.float64), bc_type="natural", extrapolate=True)
    phase_u = np.arange(L_c, dtype=np.float64) / float(L_c)

    # First extract the central reference cycle
    ref_idx = m_cycles // 2
    ref_start = float(np.clip(base_offset + ref_idx * period_samples, pad, max(pad, n - pad - period_samples)))
    ref_cycle = cs(ref_start + phase_u * period_samples)
    ref_z = ref_cycle - float(np.mean(ref_cycle))
    ref_norm = float(np.linalg.norm(ref_z)) + 1e-12

    cycles = np.empty((m_cycles, L_c), dtype=np.float64)
    starts = np.empty(m_cycles, dtype=np.float64)
    cycles[ref_idx] = ref_cycle
    starts[ref_idx] = ref_start

    # Align every other cycle by shifting its CONTINUOUS read offset within +/- 10% of period
    search_rad = max(2, int(round(period_samples * 0.10)))
    for m in range(m_cycles):
        if m == ref_idx:
            continue
        nom_start = base_offset + m * period_samples
        lo_s = max(float(pad), nom_start - search_rad)
        hi_s = min(float(n - pad - period_samples - 1), nom_start + search_rad)
        if hi_s <= lo_s:
            s_best = float(np.clip(nom_start, pad, max(pad, n - pad - period_samples - 1)))
        else:
            # Coarse integer search via fast correlation on flat_mono, then exact spline extraction
            i_lo = int(np.floor(lo_s))
            i_hi = int(np.ceil(hi_s))
            if i_hi + L_c <= n and i_hi > i_lo:
                block = flat_mono[i_lo : i_hi + L_c].astype(np.float64)
                n_c = i_hi - i_lo + 1
                dots = np.correlate(block, ref_z, mode="valid")[:n_c]
                csum = np.concatenate(([0.0], np.cumsum(block)))
                csum2 = np.concatenate(([0.0], np.cumsum(block * block)))
                means = (csum[L_c : L_c + n_c] - csum[:n_c]) / L_c
                sq = csum2[L_c : L_c + n_c] - csum2[:n_c] - L_c * means * means
                corrs = dots / (np.sqrt(np.maximum(sq, 1e-12)) * ref_norm)
                best_rel = int(np.argmax(corrs))
                s_best = float(i_lo + best_rel)
            else:
                s_best = float(np.clip(nom_start, pad, max(pad, n - pad - period_samples - 1)))

        starts[m] = s_best
        cycles[m] = cs(s_best + phase_u * period_samples)

    return cycles, starts, L_c


def _synthesize_circular_shaped_noise(
    noise_psd_cycle: np.ndarray,
    L_c: int,
    n_loop: int,
    num_cycles: int,
    sample_rate: int,
    low_cycle_envelope: np.ndarray,
    hf_cycle_envelope: np.ndarray,
    noise_texture: float,
    seed: int,
) -> np.ndarray:
    """Synthesize fresh, non-repeating, circularly-seamless noise locked to the engine's firing bursts.

    Uses separate low/mid (<2.5 kHz) and high-frequency (>=2.5 kHz) firing-cycle envelopes at full
    authentic modulation depth so exhaust/mechanical air fuses into every cylinder firing stroke
    instead of sounding like a detached steady air hiss.
    """
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n_loop)
    W = np.fft.rfft(white)

    f_cycle = np.linspace(0.0, 1.0, noise_psd_cycle.size)
    f_loop = np.linspace(0.0, 1.0, W.size)
    target_mag = np.interp(f_loop, f_cycle, noise_psd_cycle)
    target_mag[0] = 0.0

    scale = np.sqrt(float(n_loop) / float(max(1, L_c)))
    phases = np.angle(W)
    shaped_spec = (target_mag * scale) * np.exp(1j * phases)
    shaped_spec[0] = 0.0
    if n_loop % 2 == 0:
        shaped_spec[-1] = np.abs(shaped_spec[-1])

    # Smoothly split into low/mid (< 2500 Hz) and high-frequency air/exhaust (>= 2500 Hz)
    freqs_loop = np.fft.rfftfreq(n_loop, 1.0 / float(max(1, sample_rate)))
    hf_xover = 1.0 / (1.0 + np.exp(-(freqs_loop - 2500.0) / 400.0))
    noise_low = np.fft.irfft(shaped_spec * (1.0 - hf_xover), n=n_loop)
    noise_hf = np.fft.irfft(shaped_spec * hf_xover, n=n_loop)

    def _tile_mod(env: np.ndarray, depth: float, sigma_div: float) -> np.ndarray:
        env_mean = float(np.mean(env))
        if env_mean <= 1e-8 or env.size != L_c:
            return np.ones(n_loop, dtype=np.float64)
        norm_env = env / env_mean
        norm_env = gaussian_filter1d(norm_env, sigma=max(1.0, L_c / sigma_div), mode="wrap")
        # Tile over exact integer `num_cycles` so envelope wraps 100% seamlessly across seam N-1 -> 0!
        t_env = np.linspace(0.0, float(max(1, num_cycles)), n_loop, endpoint=False)
        env_idx = np.mod(t_env * L_c, L_c)
        i0 = np.floor(env_idx).astype(np.int64)
        frac = env_idx - i0
        i1 = (i0 + 1) % L_c
        tiled = norm_env[i0] * (1.0 - frac) + norm_env[i1] * frac
        mod = np.clip(1.0 + depth * (tiled - 1.0), 0.12, 2.8)
        # Preserve band RMS so envelope pulsing tightens & fuses air without boosting overall hiss
        rms_m = float(np.sqrt(np.mean(mod * mod) + 1e-12))
        return mod / max(rms_m, 1e-6)

    tex = float(np.clip(noise_texture, 0.0, 1.0))
    mod_low = _tile_mod(low_cycle_envelope, depth=0.95 + 0.35 * tex, sigma_div=64.0)
    mod_hf = _tile_mod(hf_cycle_envelope, depth=1.28 + 0.35 * tex, sigma_div=115.0)

    return (noise_low * mod_low + noise_hf * mod_hf).astype(np.float64)


def _apply_organic_harmonic_skirt(
    tonal_loop: np.ndarray,
    sample_rate: int,
    seed: int,
) -> np.ndarray:
    """Apply whisper-subtle circular 3-11 Hz organic harmonic breathing (zero distortion).

    Prevents static single-cycle harmonics from sounding like a clinical synth tone separated from
    the residual noise bed, matching natural recorded engine harmonic linewidth (~+3-5 dB skirt).
    """
    n = tonal_loop.size
    if n < 256:
        return tonal_loop
    rng = np.random.default_rng(seed + 1909)
    freqs = np.fft.rfftfreq(n, 1.0 / float(sample_rate))

    W1 = np.fft.rfft(rng.standard_normal(n))
    W2 = np.fft.rfft(rng.standard_normal(n))
    band = (freqs >= 2.5) & (freqs <= 11.5)
    am = np.fft.irfft(np.where(band, W1, 0.0 + 0.0j), n=n)
    pm = np.fft.irfft(np.where(band, W2, 0.0 + 0.0j), n=n)
    am = am / (float(np.std(am)) + 1e-9)
    pm = pm / (float(np.std(pm)) + 1e-9)

    # Subtle +/- 1.3% organic amplitude breath + ~0.016 ms micro-timing life (100% circular!)
    amp_env = np.clip(1.0 + 0.013 * am, 0.93, 1.07)
    max_shift = 0.000016 * float(sample_rate)
    pos = np.mod(np.arange(n, dtype=np.float64) + max_shift * pm, float(n))
    x_in = np.arange(n + 1, dtype=np.float64)
    y_in = np.concatenate([tonal_loop, tonal_loop[:1]])
    warped = CubicSpline(x_in, y_in, bc_type="periodic")(pos)
    return warped * amp_env


def _apply_circular_natural_drift(
    audio: np.ndarray,
    sample_rate: int,
    drift_amount: float,
    seed: int,
) -> np.ndarray:
    """Apply subtle circularly-periodic organic micro-pitch and amplitude drift (never breaks the seam!)."""
    if drift_amount <= 1e-3 or audio.size < 128:
        return audio
    rng = np.random.default_rng(seed + 777)
    n = audio.size
    u = np.arange(n, dtype=np.float64) / float(n)

    p1, p2, p3 = rng.uniform(0.0, 2.0 * np.pi, size=3)
    lfo = (
        0.55 * np.sin(2.0 * np.pi * u + p1)
        + 0.30 * np.sin(4.0 * np.pi * u + p2)
        + 0.15 * np.sin(6.0 * np.pi * u + p3)
    )

    amp_mod = 1.0 + (0.035 * drift_amount) * lfo
    max_shift_samples = (0.0020 * drift_amount) * sample_rate * 0.08
    warp_pos = np.mod(np.arange(n, dtype=np.float64) + max_shift_samples * lfo, float(n))
    x_in = np.arange(n + 1, dtype=np.float64)
    y_in = np.concatenate([audio, audio[:1]])
    cs = CubicSpline(x_in, y_in, bc_type="periodic")
    return cs(warp_pos) * amp_mod


def _apply_circular_growl(
    tonal_loop: np.ndarray,
    sample_rate: int,
    target_rpm: float,
    cylinders: int,
    strokes: int,
    growl_amount: float,
    seed: int,
) -> np.ndarray:
    """Inject authentic on-load engine growl / exhaust bark without breaking circular loop seamlessness.

    Real acceleration growl comes from three physical mechanisms absent in a static single-cycle loop:
    1. Inter-harmonic combustion roughness sidebands: stochastic cycle-to-cycle amplitude & micro-phase
       flutter (band-limited 8-45 Hz) on the mid-range exhaust bark (140-2600 Hz), keeping sub-bass solid.
    2. Firing-stroke pulse grittiness: subtle firing-locked bark bursts (rough exhaust gas impulses).
    3. Asymmetric under-load exhaust harmonic saturation (warm 2nd/3rd order exhaust header snarl).

    Every modulator is constructed in the circular FFT domain of length N so the loop remains
    100% seamlessly periodic across sample N-1 -> 0!
    """
    g = float(np.clip(growl_amount, 0.0, 1.0))
    if g <= 1e-3 or tonal_loop.size < 256:
        return tonal_loop

    n = tonal_loop.size
    rng = np.random.default_rng(seed + 4242)
    freqs = np.fft.rfftfreq(n, 1.0 / float(sample_rate))
    X = np.fft.rfft(tonal_loop)

    # Split cleanly in circular FFT domain:
    # - Low core (< 140 Hz) stays rock-solid
    # - Mid exhaust bark (140..2800 Hz) gets stochastic combustion roughness + asymmetric snarl
    # - Air highs (> 2800 Hz) stay clean
    mid_mask = (1.0 / (1.0 + np.exp(-(freqs - 135.0) / 28.0))) * (
        1.0 / (1.0 + np.exp((freqs - 2800.0) / 350.0))
    )
    low_core = np.fft.irfft(X * (1.0 - mid_mask), n=n)
    mid_bark = np.fft.irfft(X * mid_mask, n=n)

    # 1. Circular band-limited stochastic combustion roughness modulator (10..55 Hz)
    # Creates authentic gritty sidebands around every exhaust harmonic (never repeats inside loop!)
    f_fire = max(15.0, float(target_rpm) * float(cylinders) / (30.0 * float(strokes)))
    lo_mod_hz = max(6.0, min(14.0, f_fire * 0.15))
    hi_mod_hz = max(lo_mod_hz + 12.0, min(68.0, f_fire * 0.55))

    W = np.fft.rfft(rng.standard_normal(n))
    band = (freqs >= lo_mod_hz) & (freqs <= hi_mod_hz)
    W_band = np.where(band, W, 0.0 + 0.0j)
    rough = np.fft.irfft(W_band, n=n)
    r_std = float(np.std(rough)) + 1e-9
    rough = rough / r_std  # unit variance, 100% circularly periodic!

    # Second slower lope modulator (3..12 Hz) for throaty chesty engine breathing
    lope_band = (freqs >= 3.0) & (freqs <= 12.0)
    W_lope = np.where(lope_band, np.fft.rfft(rng.standard_normal(n)), 0.0 + 0.0j)
    lope = np.fft.irfft(W_lope, n=n)
    lope = lope / (float(np.std(lope)) + 1e-9)

    # Apply roughness modulation to mid-range exhaust bark (AM sidebands = authentic growl!)
    amp_rough = np.clip(1.0 + (0.24 * g) * rough + (0.10 * g) * lope, 0.45, 1.75)
    bark_mod = mid_bark * amp_rough

    # 2. Subtle circular micro-FM phase jitter on mid-bark (simulates turbulent exhaust pulse timing)
    max_jitter_smp = (0.00055 * g) * sample_rate  # up to ~0.55 ms micro-turbulence
    pos = np.mod(np.arange(n, dtype=np.float64) + max_jitter_smp * rough, float(n))
    x_in = np.arange(n + 1, dtype=np.float64)
    y_in = np.concatenate([bark_mod, bark_mod[:1]])
    bark_mod = CubicSpline(x_in, y_in, bc_type="periodic")(pos)

    # 3. Asymmetric under-load exhaust harmonic saturation (adds throaty 2nd/3rd harmonic bite)
    norm_s = float(np.sqrt(np.mean(tonal_loop ** 2) + 1e-12))
    if norm_s > 1e-5:
        drive = 1.0 + 2.2 * g
        u = tonal_loop / (norm_s * 2.0)
        # Asymmetric bias creates rich even + odd engine header harmonics (classic load growl)
        asym = np.tanh(drive * (u + 0.18 * g)) - np.tanh(drive * 0.18 * g)
        # Keep only newly generated mid-band harmonics (140..3200 Hz) so bass never muddies
        A_spec = np.fft.rfft(asym)
        growl_harm = np.fft.irfft(A_spec * mid_mask, n=n)
        gh_rms = float(np.sqrt(np.mean(growl_harm ** 2) + 1e-12))
        if gh_rms > 1e-6:
            growl_harm = growl_harm * ((0.22 * g * norm_s) / gh_rms)
    else:
        growl_harm = 0.0

    # Combine solid low core + growling modulated mid bark + asymmetric under-load harmonics
    out = low_core + bark_mod + growl_harm
    # Keep RMS identical to un-growled tonal loop so growl adds texture/bite, not just volume
    in_rms = float(np.sqrt(np.mean(tonal_loop ** 2) + 1e-12))
    out_rms = float(np.sqrt(np.mean(out ** 2) + 1e-12))
    if out_rms > 1e-6:
        out = out * (in_rms / out_rms)
    return out


def _score_period_harmonic_coherence(
    cs: CubicSpline,
    n_src: int,
    sample_rate: int,
    period: float,
    max_k: int = 6,
) -> tuple[float, float]:
    """Fast K-cycle inter-harmonic coherence check: returns (tonal_energy_fraction, median_snr_below_1500hz)."""
    L_c = max(32, int(round(period)))
    k_cycles = min(max_k, max(2, int(np.floor((n_src - 8) / max(period, 16.0)))))
    if k_cycles % 2 == 1 and k_cycles > 2:
        k_cycles -= 1
    if k_cycles < 2 or n_src < int(k_cycles * period) + 4:
        return 0.0, 0.0

    total_span = k_cycles * period
    start_pos = max(2.0, 0.5 * (n_src - total_span))
    grid = start_pos + (np.arange(k_cycles * L_c, dtype=np.float64) / float(L_c)) * period
    seg = cs(grid)

    win = np.hanning(k_cycles * L_c)
    P = np.abs(np.fft.rfft(seg * win)) ** 2
    n_harm = L_c // 2 + 1
    half_k = max(1, k_cycles // 2)

    m_idx = np.arange(1, n_harm, dtype=np.int64)
    c_bins = m_idx * k_cycles
    valid = c_bins + 1 < P.size
    m_idx = m_idx[valid]
    c_bins = c_bins[valid]
    if c_bins.size < 4:
        return 0.0, 0.0

    P_peak = np.zeros(n_harm, dtype=np.float64)
    P_noise = np.zeros(n_harm, dtype=np.float64)
    P_peak[m_idx] = P[c_bins - 1] + P[c_bins] + P[c_bins + 1]

    left_b = np.maximum(1, c_bins - half_k)
    right_b = np.minimum(P.size - 1, c_bins + half_k)
    P_noise[m_idx] = 0.5 * (P[left_b] + P[right_b]) * 3.0

    P_noise_sm = gaussian_filter1d(P_noise, sigma=max(1.5, n_harm / 80.0), mode="nearest")
    snr = P_peak / np.maximum(P_noise_sm, 1e-18)
    gate = np.clip((snr - 1.30) / 1.70, 0.0, 1.0)
    gate = gate * gate * (3.0 - 2.0 * gate)

    P_tonal = np.maximum(0.0, P_peak - P_noise_sm) * gate
    tonal_frac = float(np.sum(P_tonal) / (np.sum(P_tonal) + np.sum(P_noise_sm) + 1e-12))
    hi_m = max(4, min(n_harm, int(round(1500.0 * L_c / float(max(1, sample_rate))))))
    med_snr = float(np.median(snr[1:hi_m]))
    return tonal_frac, med_snr


def _verify_or_recover_cycle_period(
    mono: np.ndarray,
    cs: CubicSpline,
    sample_rate: int,
    nom_period: float,
    analysis_rpm: float,
    cylinders: int,
    strokes: int,
) -> tuple[float, bool]:
    """Verify that the nominal cycle period actually aligns with the waveform's true harmonic comb.

    If the user chose a mismatched cylinder count (e.g. 8-cyl selected on an I5/V10) or tracked
    a non-fundamental harmonic order, the nominal comb filter misses all real engine harmonics and
    turns the loop into white-noise static. When nominal coherence is low, automatically search
    harmonic-order multiples + fast FFT autocorrelation peaks to recover the true physical cycle period.
    """
    n_src = mono.size
    nom_tf, nom_snr = _score_period_harmonic_coherence(cs, n_src, sample_rate, nom_period, max_k=6)
    if nom_tf >= 0.54 and nom_snr >= 1.45:
        return nom_period, False

    # Build candidate periods: firing-order multiples + fast FFT autocorrelation peaks
    f_fire = max(8.0, float(analysis_rpm) * float(max(1, cylinders)) / (30.0 * float(max(2, strokes))))
    raw_cands: list[float] = [float(sample_rate) * float(m) / f_fire for m in (1, 2, 3, 4, 5, 6, 8, 10, 12)]

    # Fast O(N log N) FFT autocorrelation on center half of flat slice
    c0 = n_src // 4
    c1 = max(c0 + 256, (3 * n_src) // 4)
    mid = mono[c0:min(n_src, c1)]
    if mid.size >= 512:
        m0 = mid - float(np.mean(mid))
        nfft = 1 << int(np.ceil(np.log2(max(1024, m0.size * 2))))
        spec = np.fft.rfft(m0, n=nfft)
        ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[: m0.size]
        if ac[0] > 1e-12:
            ac = ac / ac[0]
            lag_lo = max(32, int(round(sample_rate / 110.0)))
            lag_hi = min(ac.size - 16, int(round(sample_rate / 7.0)))
            if lag_hi > lag_lo + 20:
                seg_ac = ac[lag_lo:lag_hi]
                # Find top local peaks separated by at least 16 samples
                order = np.argsort(seg_ac)[::-1]
                picked: list[int] = []
                for idx in order:
                    val = float(seg_ac[idx])
                    if val < 0.10 or len(picked) >= 8:
                        break
                    lag = lag_lo + int(idx)
                    if all(abs(lag - p) >= 16 for p in picked):
                        picked.append(lag)
                        raw_cands.append(float(lag))

    # Deduplicate candidates within 4% and keep within valid cycle range (7..110 Hz)
    min_p = max(32.0, float(sample_rate) / 110.0)
    max_p = min(float(n_src) * 0.45, float(sample_rate) / 7.0)
    dedup: list[float] = []
    for c in raw_cands:
        if not (min_p <= c <= max_p):
            continue
        if abs(c - nom_period) / max(nom_period, 1.0) < 0.04:
            continue
        if all(abs(c - d) / max(d, 1.0) >= 0.04 for d in dedup):
            dedup.append(c)

    scored: list[tuple[float, float, float]] = []  # (tonal_frac, med_snr, refined_period)
    for c in dedup:
        p_ref = refine_cycle_period_autocorr(mono, c, tolerance_frac=0.05)
        tf, ms = _score_period_harmonic_coherence(cs, n_src, sample_rate, p_ref, max_k=4)
        scored.append((tf, ms, p_ref))

    if not scored:
        return nom_period, False

    best_tf = max(s[0] for s in scored)
    if best_tf < nom_tf + 0.14 or best_tf < 0.45:
        return nom_period, False

    # Among candidates near the top tonal score, prefer the shortest true fundamental cycle (avoids 2x/3x multiples)
    near_best = [s for s in scored if s[0] >= best_tf - 0.045 and s[1] >= max(1.15, nom_snr * 1.25)]
    if not near_best:
        near_best = [s for s in scored if s[0] >= best_tf - 0.03]
    chosen = min(near_best, key=lambda s: s[2])
    return chosen[2], True


def resynthesize_engine_loop(
    flat_audio: np.ndarray,
    sample_rate: int,
    target_rpm: float,
    target_duration_seconds: float = 1.0,
    cylinders: int = 4,
    strokes: int = 4,
    include_noise: bool = True,
    natural_drift: float = 0.0,
    noise_texture: float = 0.0,
    growl_amount: float = 0.0,
    source_measured_rpm: float | None = None,
) -> ResynthesisResult:
    """Build a crystal-clear, zero-splice seamless loop via Multi-Cycle Inter-Harmonic Resynthesis.

    Separates true engine harmonics from broadband noise in a continuous K-cycle Hann-windowed FFT
    (immune to high-frequency phase-jitter cancellation!), applies a smooth high-frequency comb
    rollover so upper air/exhaust texture stays fresh and non-repeating (zero metallic buzz),
    preserves exact center-cycle natural phase, and maintains natural waveform dynamics.
    """
    arr = np.asarray(flat_audio, dtype=np.float32)
    is_stereo = arr.ndim == 2
    mono = np.mean(arr, axis=1, dtype=np.float64) if is_stereo else arr.astype(np.float64)
    if mono.size < 64:
        raise ValueError("Source audio slice is too short for resynthesis.")

    n_src = mono.size
    x_in = np.arange(n_src, dtype=np.float64)
    cs = CubicSpline(x_in, mono, bc_type="natural", extrapolate=True)

    analysis_rpm = float(source_measured_rpm) if (source_measured_rpm and source_measured_rpm > 50.0) else float(target_rpm)
    theo_analysis_period = full_engine_cycle_samples(analysis_rpm, sample_rate, strokes=strokes)
    nom_period = refine_cycle_period_autocorr(mono, theo_analysis_period, tolerance_frac=0.06)
    measured_period, period_rescued = _verify_or_recover_cycle_period(
        mono=mono,
        cs=cs,
        sample_rate=sample_rate,
        nom_period=nom_period,
        analysis_rpm=analysis_rpm,
        cylinders=cylinders,
        strokes=strokes,
    )

    L_c = max(32, int(round(measured_period)))
    # Continuous K-cycle analysis block (K=4 when period rescued for extra glide tolerance, else K=6)
    max_k = 4 if period_rescued else 6
    k_cycles = min(max_k, max(2, int(np.floor((n_src - 8) / max(measured_period, 16.0)))))
    if k_cycles % 2 == 1 and k_cycles > 2:
        k_cycles -= 1

    if k_cycles >= 2 and n_src >= int(k_cycles * measured_period) + 4:
        total_span = k_cycles * measured_period
        start_pos = max(2.0, 0.5 * (n_src - total_span))
        grid = start_pos + (np.arange(k_cycles * L_c, dtype=np.float64) / float(L_c)) * measured_period
        seg = cs(grid)

        win = np.hanning(k_cycles * L_c)
        win_norm = float(np.sum(win))
        win_pow = float(np.sum(win ** 2))
        S = np.fft.rfft(seg * win)
        P = np.abs(S) ** 2
        n_harm = L_c // 2 + 1
        freqs_c = np.fft.rfftfreq(L_c, 1.0 / float(sample_rate))

        # Measure each harmonic's main-lobe power [m*K-1..m*K+1] vs inter-harmonic noise floor [m*K +/- K//2]
        P_peak = np.zeros(n_harm, dtype=np.float64)
        P_noise = np.zeros(n_harm, dtype=np.float64)
        half_k = max(1, k_cycles // 2)
        for m in range(1, n_harm):
            c = m * k_cycles
            lo = max(1, c - 1)
            hi = min(P.size, c + 2)
            P_peak[m] = float(np.sum(P[lo:hi]))
            nb = []
            if c - half_k >= 1:
                nb.append(float(P[c - half_k]))
            if c + half_k < P.size:
                nb.append(float(P[c + half_k]))
            P_noise[m] = (float(np.median(nb)) if nb else 0.0) * (hi - lo)

        P_noise_sm = gaussian_filter1d(P_noise, sigma=max(1.5, n_harm / 80.0), mode="nearest")

        # Soft SNR gate keeps true engine harmonics and sends weak/random bins cleanly to fresh noise
        snr = P_peak / np.maximum(P_noise_sm, 1e-18)
        snr_gate = np.clip((snr - 1.30) / 1.70, 0.0, 1.0)
        snr_gate = snr_gate * snr_gate * (3.0 - 2.0 * snr_gate)

        # Smooth high-frequency comb rollover: real combustion harmonics dominate below ~3.2-6.8 kHz;
        # above that, seamlessly hand off to fresh non-repeating noise (eliminates buzzy comb sheen!)
        roll_hz = float(np.clip(2800.0 + 0.45 * analysis_rpm, 3200.0, 6800.0))
        hf_tonal_keep = 1.0 / (1.0 + np.exp((freqs_c - roll_hz) / 850.0))
        keep_mask = snr_gate * hf_tonal_keep if include_noise else snr_gate

        P_tonal = np.maximum(0.0, P_peak - P_noise_sm) * keep_mask
        # Use true inter-harmonic noise floor + gentle residual handoff (prevents excess high-freq air hiss)
        P_resid_total = P_noise_sm + 0.55 * np.maximum(0.0, (P_peak - P_noise_sm) * (1.0 - keep_mask))

        # Exact Hann main-lobe Parseval scaling back to single-cycle rfft magnitudes
        lobe_scale = np.sqrt(1.5) * (win_norm / float(L_c))
        tonal_mag = np.sqrt(P_tonal) / max(lobe_scale, 1e-12)
        noise_psd = np.sqrt(np.maximum(0.0, (P_resid_total / 3.0) * (float(L_c) / max(win_pow, 1e-12))))
        noise_psd = gaussian_filter1d(noise_psd, sigma=max(1.2, n_harm / 140.0), mode="nearest")
        # Gentle high-air de-hiss shelf above 6.5 kHz so unpitched upper air sits smoothly inside the tone
        air_tame = 1.0 - 0.22 / (1.0 + np.exp(-(freqs_c - 6500.0) / 1500.0))
        noise_psd = noise_psd * air_tame
        tonal_mag[0] = 0.0
        noise_psd[0] = 0.0

        # Exact natural phase from the single center cycle (zero multi-cycle high-freq phase cancellation!)
        c_start = (k_cycles // 2) * L_c
        center_cycle = seg[c_start : c_start + L_c]
        tonal_phase = np.angle(np.fft.rfft(center_cycle))
        T_spec = tonal_mag * np.exp(1j * tonal_phase)
        T_spec[0] = 0.0
        if L_c % 2 == 0:
            T_spec[-1] = np.real(T_spec[-1])
        tonal_cycle = np.fft.irfft(T_spec, n=L_c)

        # Measure SEPARATE low/mid and high-frequency (>=2.5 kHz) firing-stroke noise envelopes!
        cycles_k = seg.reshape(k_cycles, L_c)
        residual_cycles = cycles_k - tonal_cycle[None, :]
        R_k = np.fft.rfft(residual_cycles, axis=1)
        hf_split = (1.0 / (1.0 + np.exp(-(freqs_c - 2500.0) / 400.0)))[None, :]
        res_low_k = np.fft.irfft(R_k * (1.0 - hf_split), n=L_c, axis=1)
        res_hf_k = np.fft.irfft(R_k * hf_split, n=L_c, axis=1)
        low_cycle_env = np.sqrt(np.mean(res_low_k ** 2, axis=0) + 1e-12)
        hf_cycle_env = np.sqrt(np.mean(res_hf_k ** 2, axis=0) + 1e-12)
        has_noise_est = True
    else:
        # Fallback for very short slices (< 2 full cycles)
        cycles, _, L_c = _extract_continuous_aligned_cycles(mono, measured_period, max_cycles=4)
        center_cycle = cycles[cycles.shape[0] // 2]
        C_c = np.fft.rfft(center_cycle)
        C_c[0] = 0.0
        tonal_cycle = np.fft.irfft(C_c, n=L_c)
        noise_psd = np.zeros(L_c // 2 + 1, dtype=np.float64)
        low_cycle_env = np.ones(L_c, dtype=np.float64)
        hf_cycle_env = np.ones(L_c, dtype=np.float64)
        has_noise_est = False

    if period_rescued:
        # Preserve exact true engine pitch when period was rescued from a cylinder/order mismatch!
        pitch_scale = float(analysis_rpm) / max(1.0, float(target_rpm))
        target_period = max(32.0, measured_period * pitch_scale)
    else:
        target_period = full_engine_cycle_samples(target_rpm, sample_rate, strokes=strokes)
    target_samples = max(int(round(target_period * 2)), int(round(target_duration_seconds * sample_rate)))
    num_cycles = max(2, int(round(target_samples / max(target_period, 16.0))))
    n_loop = max(64, int(round(num_cycles * target_period)))

    raw_tonal_tiled = np.tile(tonal_cycle, num_cycles)
    tonal_loop = _periodic_resample_exact_length(raw_tonal_tiled.astype(np.float32), n_loop).astype(np.float64)

    seed = int(round(target_rpm * 13.7)) & 0x7FFFFFFF
    # Subtle natural harmonic linewidth so harmonics fuse warmly with firing-modulated noise
    if include_noise:
        tonal_loop = _apply_organic_harmonic_skirt(tonal_loop, sample_rate=sample_rate, seed=seed)
    if growl_amount > 1e-3:
        tonal_loop = _apply_circular_growl(
            tonal_loop,
            sample_rate=sample_rate,
            target_rpm=target_rpm,
            cylinders=cylinders,
            strokes=strokes,
            growl_amount=growl_amount,
            seed=seed,
        )
    if natural_drift > 1e-3:
        tonal_loop = _apply_circular_natural_drift(tonal_loop, sample_rate, natural_drift, seed)

    if include_noise and has_noise_est:
        noise_loop = _synthesize_circular_shaped_noise(
            noise_psd_cycle=noise_psd,
            L_c=L_c,
            n_loop=n_loop,
            num_cycles=num_cycles,
            sample_rate=sample_rate,
            low_cycle_envelope=low_cycle_env,
            hf_cycle_envelope=hf_cycle_env,
            noise_texture=noise_texture,
            seed=seed,
        )
        noise_gain = 0.88 + 0.55 * float(np.clip(noise_texture, 0.0, 1.0))
        final_mono = tonal_loop + noise_gain * noise_loop
    else:
        final_mono = tonal_loop

    # Match exact natural RMS of the center cycle; use a high transparent knee (>0.92)
    # so rare single-sample noise spikes don't pull the entire loop down by -3 to -6 dB!
    center_rms = float(np.sqrt(np.mean(center_cycle ** 2) + 1e-12))
    final_mono = _soft_limit_preserve_loudness(final_mono, target_rms=center_rms, ceiling=0.985)

    final_mono = np.nan_to_num(final_mono, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    out = np.column_stack((final_mono, final_mono)).astype(np.float32) if is_stereo else final_mono

    metrics = compute_seam_metrics(out, sample_rate, period_samples=target_period)
    method = "resynthesis" if include_noise else "harmonic_sine_model"
    return ResynthesisResult(
        audio=out,
        sample_rate=sample_rate,
        cycle_period_samples=target_period,
        num_cycles=num_cycles,
        metrics=metrics,
        method=method,
    )


def concatenative_cycle_loop(
    flat_audio: np.ndarray,
    sample_rate: int,
    target_rpm: float,
    target_duration_seconds: float = 1.0,
    strokes: int = 4,
) -> ResynthesisResult:
    """Concatenative mode: chains real continuous recorded cycles with true overlap-crossfaded junctions."""
    arr = np.asarray(flat_audio, dtype=np.float32)
    is_stereo = arr.ndim == 2
    mono = np.mean(arr, axis=1, dtype=np.float64) if is_stereo else arr.astype(np.float64)
    n_src = mono.size

    theo_period = full_engine_cycle_samples(target_rpm, sample_rate, strokes=strokes)
    period = refine_cycle_period_autocorr(mono, theo_period, tolerance_frac=0.06)

    xf = max(16, min(int(round(period * 0.12)), 192))
    cycles, starts, L_c = _extract_continuous_aligned_cycles(mono, period, max_cycles=10, margin_samples=xf + 4)
    m = cycles.shape[0]

    target_samples = max(int(round(theo_period * 2)), int(round(target_duration_seconds * sample_rate)))
    num_cycles = max(2, int(round(target_samples / max(theo_period, 16.0))))
    n_loop = max(64, int(round(num_cycles * theo_period)))

    if m <= 1:
        raw = np.tile(cycles[0], num_cycles)
        out_mono = _periodic_resample_exact_length(raw.astype(np.float32), n_loop)
    else:
        # Pairwise transition cost between cycle i's actual post-tail and cycle j's head
        specs = np.abs(np.fft.rfft(cycles, axis=1))
        specs = specs / (np.linalg.norm(specs, axis=1, keepdims=True) + 1e-9)
        edge = max(16, L_c // 10)

        cost = np.zeros((m, m), dtype=np.float64)
        for i in range(m):
            for j in range(m):
                seam_err = float(np.mean((cycles[i, -edge:] - cycles[j, -edge:]) ** 2))
                head_err = float(np.mean((cycles[i, :edge] - cycles[j, :edge]) ** 2))
                spec_err = float(np.mean((specs[i] - specs[j]) ** 2))
                # Encourage gentle back-and-forth walk across neighboring cycles rather than big jumps
                dist_pen = 0.02 * abs(i - j)
                same_pen = 0.04 if i == j else 0.0
                cost[i, j] = seam_err + head_err + 0.5 * spec_err + dist_pen + same_pen

        chain = [m // 2]
        for step in range(1, num_cycles):
            prev = chain[-1]
            scores = cost[prev, :] + cost[:, chain[0]] if step == num_cycles - 1 else cost[prev, :]
            chain.append(int(np.argmin(scores)))

        # Extract each cycle WITH its true continuous `xf`-sample tail from flat_mono
        # and overlap-crossfade seamlessly into the next cycle's head (ZERO hard clicks!)
        x_in = np.arange(n_src, dtype=np.float64)
        cs = CubicSpline(x_in, mono, bc_type="natural", extrapolate=True)
        phase_ext = np.arange(L_c + xf, dtype=np.float64) / float(L_c)
        ext_cycles = np.array([cs(starts[i] + phase_ext * period) for i in range(m)], dtype=np.float64)

        total_len = num_cycles * L_c
        assembled = np.zeros(total_len, dtype=np.float64)
        fade_in = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, xf)))
        fade_out = 1.0 - fade_in

        # Place core bodies first
        for k, ci in enumerate(chain):
            assembled[k * L_c : (k + 1) * L_c] = ext_cycles[ci, :L_c]

        # Blend each cycle's real continuous post-tail into the head of the next cycle (circular!)
        for k, ci in enumerate(chain):
            nxt_start = ((k + 1) % num_cycles) * L_c
            tail = ext_cycles[ci, L_c : L_c + xf]
            head_idx = (np.arange(xf) + nxt_start) % total_len
            assembled[head_idx] = tail * fade_out + assembled[head_idx] * fade_in

        out_mono = _periodic_resample_exact_length(assembled.astype(np.float32), n_loop)

    center_rms = float(np.sqrt(np.mean(cycles[m // 2] ** 2) + 1e-12))
    out_mono = _soft_limit_preserve_loudness(out_mono.astype(np.float64), target_rms=center_rms, ceiling=0.96).astype(np.float32)

    out = np.column_stack((out_mono, out_mono)).astype(np.float32) if is_stereo else out_mono
    metrics = compute_seam_metrics(out, sample_rate, period_samples=theo_period)
    return ResynthesisResult(
        audio=out,
        sample_rate=sample_rate,
        cycle_period_samples=theo_period,
        num_cycles=num_cycles,
        metrics=metrics,
        method="concatenative",
    )
