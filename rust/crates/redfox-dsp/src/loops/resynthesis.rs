//! Multi-Cycle Inter-Harmonic Resynthesis with Automatic True-Period Harmonic Recovery,
//! Two-Band Firing-Stroke Noise Synthesis, Organic Harmonic Skirt, Growl, and Natural Drift.

use realfft::RealFftPlanner;
use rustfft::num_complex::Complex;
use std::f64::consts::PI;

use crate::audio::resampler::{catmull_rom, resample_periodic};
use crate::loops::seam_metrics::{compute_seam_metrics, SeamMetrics};

#[derive(Debug, Clone)]
pub struct ResynthesisResult {
    pub mono: Vec<f32>,
    pub sample_rate: u32,
    pub cycle_period_samples: f64,
    pub num_cycles: usize,
    pub metrics: SeamMetrics,
    pub method: String,
}

pub fn full_engine_cycle_samples(rpm: f64, sample_rate: u32, strokes: u32) -> f64 {
    let revs_per_cycle = if strokes == 2 { 1.0 } else { 2.0 };
    (revs_per_cycle * 60.0 * sample_rate as f64) / rpm.max(60.0)
}

#[inline]
fn sample_cubic(mono: &[f64], pos: f64) -> f64 {
    let n = mono.len();
    let idx = pos.floor() as isize;
    let frac = pos - idx as f64;
    let i0 = (idx - 1).clamp(0, n as isize - 1) as usize;
    let i1 = idx.clamp(0, n as isize - 1) as usize;
    let i2 = (idx + 1).clamp(0, n as isize - 1) as usize;
    let i3 = (idx + 2).clamp(0, n as isize - 1) as usize;
    catmull_rom(mono[i0], mono[i1], mono[i2], mono[i3], frac)
}

#[inline]
fn sample_periodic_cubic(buf: &[f64], pos: f64) -> f64 {
    let n = buf.len() as isize;
    let idx = pos.floor() as isize;
    let frac = pos - idx as f64;
    let i0 = (idx - 1).rem_euclid(n) as usize;
    let i1 = idx.rem_euclid(n) as usize;
    let i2 = (idx + 1).rem_euclid(n) as usize;
    let i3 = (idx + 2).rem_euclid(n) as usize;
    catmull_rom(buf[i0], buf[i1], buf[i2], buf[i3], frac)
}

pub fn refine_cycle_period_autocorr(mono: &[f64], theo_period: f64, tol_frac: f64) -> f64 {
    let n = mono.len();
    if n < 128 || theo_period < 16.0 {
        return theo_period;
    }
    let lag_lo = ((theo_period * (1.0 - tol_frac)).floor() as usize).max(16);
    let lag_hi = ((theo_period * (1.0 + tol_frac)).ceil() as usize).min(n / 2);
    if lag_hi <= lag_lo + 2 {
        return theo_period;
    }
    let center = n / 2;
    let win_len = ((theo_period * 2.5).round() as usize).clamp(128, n / 2);
    let s0 = center.saturating_sub(win_len / 2).min(n - win_len);
    let mean: f64 = mono[s0..s0 + win_len].iter().sum::<f64>() / win_len as f64;

    let mut best_lag = theo_period.round() as usize;
    let mut best_corr = f64::NEG_INFINITY;
    let mut corrs = Vec::with_capacity(lag_hi - lag_lo + 1);
    for lag in lag_lo..=lag_hi {
        let len = (n - s0 - lag).min(win_len);
        if len < 32 {
            corrs.push(0.0);
            continue;
        }
        let mut num = 0.0;
        let mut da = 1e-12;
        let mut db = 1e-12;
        for i in 0..len {
            let a = mono[s0 + i] - mean;
            let b = mono[s0 + i + lag] - mean;
            num += a * b;
            da += a * a;
            db += b * b;
        }
        let c = num / (da * db).sqrt();
        corrs.push(c);
        if c > best_corr {
            best_corr = c;
            best_lag = lag;
        }
    }
    if best_corr < 0.10 {
        return theo_period;
    }
    let rel = best_lag - lag_lo;
    if rel > 0 && rel + 1 < corrs.len() {
        let (y0, y1, y2) = (corrs[rel - 1], corrs[rel], corrs[rel + 1]);
        let denom = y0 - 2.0 * y1 + y2;
        if denom.abs() > 1e-9 {
            let delta = (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5);
            return best_lag as f64 + delta;
        }
    }
    best_lag as f64
}

fn gaussian_smooth_1d(arr: &[f64], sigma: f64, wrap: bool) -> Vec<f64> {
    let n = arr.len();
    if n < 3 || sigma <= 0.3 {
        return arr.to_vec();
    }
    let rad = ((sigma * 3.0).ceil() as usize).clamp(1, 48);
    let mut ker = vec![0.0; 2 * rad + 1];
    let mut ks = 0.0;
    for k in 0..ker.len() {
        let x = k as f64 - rad as f64;
        let v = (-0.5 * (x / sigma).powi(2)).exp();
        ker[k] = v;
        ks += v;
    }
    for v in &mut ker {
        *v /= ks;
    }
    let mut out = vec![0.0; n];
    for i in 0..n {
        let mut acc = 0.0;
        for (k, &kw) in ker.iter().enumerate() {
            let p = i as isize + k as isize - rad as isize;
            let idx = if wrap {
                p.rem_euclid(n as isize) as usize
            } else {
                p.clamp(0, n as isize - 1) as usize
            };
            acc += arr[idx] * kw;
        }
        out[i] = acc;
    }
    out
}

fn rfft_f64(input: &[f64]) -> Vec<Complex<f64>> {
    let n = input.len();
    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(n);
    let mut buf = input.to_vec();
    let mut out = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();
    let _ = r2c.process_with_scratch(&mut buf, &mut out, &mut scratch);
    out
}

fn irfft_f64(spec: &[Complex<f64>], n: usize) -> Vec<f64> {
    let mut planner = RealFftPlanner::<f64>::new();
    let c2r = planner.plan_fft_inverse(n);
    let mut inp = spec.to_vec();
    inp[0].im = 0.0;
    if n % 2 == 0 {
        if let Some(last) = inp.last_mut() {
            last.im = 0.0;
        }
    }
    let mut out = c2r.make_output_vec();
    let mut scratch = c2r.make_scratch_vec();
    let _ = c2r.process_with_scratch(&mut inp, &mut out, &mut scratch);
    let inv = 1.0 / n.max(1) as f64;
    for v in &mut out {
        *v *= inv;
    }
    out
}

fn score_period_coherence(mono: &[f64], sample_rate: u32, period: f64, max_k: usize) -> (f64, f64) {
    let n_src = mono.len();
    let l_c = (period.round() as usize).max(32);
    let mut k_cycles = (((n_src.saturating_sub(8)) as f64 / period.max(16.0)).floor() as usize).clamp(2, max_k);
    if k_cycles % 2 == 1 && k_cycles > 2 {
        k_cycles -= 1;
    }
    if k_cycles < 2 || n_src < (k_cycles as f64 * period) as usize + 4 {
        return (0.0, 0.0);
    }
    let total_span = k_cycles as f64 * period;
    let start_pos = (0.5 * (n_src as f64 - total_span)).max(2.0);
    let seg_len = k_cycles * l_c;
    let mut seg = Vec::with_capacity(seg_len);
    for i in 0..seg_len {
        let w = 0.5 * (1.0 - (2.0 * PI * i as f64 / seg_len as f64).cos());
        let pos = start_pos + (i as f64 / l_c as f64) * period;
        seg.push(sample_cubic(mono, pos) * w);
    }
    let spec = rfft_f64(&seg);
    let p_pow: Vec<f64> = spec.iter().map(|c| c.re * c.re + c.im * c.im).collect();
    let n_harm = l_c / 2 + 1;
    let half_k = (k_cycles / 2).max(1);
    let mut p_peak = vec![0.0; n_harm];
    let mut p_noise = vec![0.0; n_harm];
    for m in 1..n_harm {
        let c = m * k_cycles;
        if c + 1 >= p_pow.len() {
            break;
        }
        p_peak[m] = p_pow[c - 1] + p_pow[c] + p_pow[c + 1];
        let lb = c.saturating_sub(half_k).max(1);
        let rb = (c + half_k).min(p_pow.len() - 1);
        p_noise[m] = 0.5 * (p_pow[lb] + p_pow[rb]) * 3.0;
    }
    let p_noise_sm = gaussian_smooth_1d(&p_noise, (n_harm as f64 / 80.0).max(1.5), false);
    let mut sum_tonal = 0.0;
    let mut sum_noise = 1e-12;
    let hi_m = ((1500.0 * l_c as f64 / sample_rate.max(1) as f64).round() as usize).clamp(4, n_harm);
    let mut snrs_low = Vec::with_capacity(hi_m);
    for m in 1..n_harm {
        let snr = p_peak[m] / p_noise_sm[m].max(1e-18);
        let g = ((snr - 1.30) / 1.70).clamp(0.0, 1.0);
        let gate = g * g * (3.0 - 2.0 * g);
        sum_tonal += (p_peak[m] - p_noise_sm[m]).max(0.0) * gate;
        sum_noise += p_noise_sm[m];
        if m < hi_m {
            snrs_low.push(snr);
        }
    }
    snrs_low.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_snr = if snrs_low.is_empty() { 0.0 } else { snrs_low[snrs_low.len() / 2] };
    (sum_tonal / (sum_tonal + sum_noise), med_snr)
}

fn verify_or_recover_cycle_period(
    mono: &[f64],
    sample_rate: u32,
    nom_period: f64,
    analysis_rpm: f64,
    cylinders: u32,
    strokes: u32,
) -> (f64, bool) {
    let (nom_tf, nom_snr) = score_period_coherence(mono, sample_rate, nom_period, 6);
    if nom_tf >= 0.54 && nom_snr >= 1.45 {
        return (nom_period, false);
    }

    let f_fire = ((analysis_rpm * cylinders.max(1) as f64) / (30.0 * strokes.max(2) as f64)).max(8.0);
    let mut raw_cands: Vec<f64> = [1, 2, 3, 4, 5, 6, 8, 10, 12]
        .iter()
        .map(|&m| sample_rate as f64 * m as f64 / f_fire)
        .collect();

    // Fast FFT autocorrelation peaks on center half
    let n_src = mono.len();
    let c0 = n_src / 4;
    let c1 = ((3 * n_src) / 4).max(c0 + 256).min(n_src);
    if c1 > c0 + 512 {
        let mid = &mono[c0..c1];
        let mean: f64 = mid.iter().sum::<f64>() / mid.len() as f64;
        let nfft = (mid.len() * 2).next_power_of_two().max(1024);
        let mut buf = vec![0.0; nfft];
        for (i, &v) in mid.iter().enumerate() {
            buf[i] = v - mean;
        }
        let mut sp = rfft_f64(&buf);
        for c in &mut sp {
            c.re = c.re * c.re + c.im * c.im;
            c.im = 0.0;
        }
        let ac = irfft_f64(&sp, nfft);
        if ac[0] > 1e-12 {
            let lag_lo = ((sample_rate as f64 / 110.0).round() as usize).max(32);
            let lag_hi = ((sample_rate as f64 / 7.0).round() as usize).min(mid.len().saturating_sub(16));
            if lag_hi > lag_lo + 20 {
                let mut peaks: Vec<(f64, usize)> = (lag_lo..lag_hi)
                    .map(|l| (ac[l] / ac[0], l))
                    .collect();
                peaks.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                let mut picked: Vec<usize> = Vec::new();
                for (val, lag) in peaks {
                    if val < 0.10 || picked.len() >= 8 {
                        break;
                    }
                    if picked.iter().all(|&p| (lag as isize - p as isize).abs() >= 16) {
                        picked.push(lag);
                        raw_cands.push(lag as f64);
                    }
                }
            }
        }
    }

    let min_p = (sample_rate as f64 / 110.0).max(32.0);
    let max_p = (sample_rate as f64 / 7.0).min(n_src as f64 * 0.45);
    let mut dedup: Vec<f64> = Vec::new();
    for c in raw_cands {
        if c < min_p || c > max_p {
            continue;
        }
        if (c - nom_period).abs() / nom_period.max(1.0) < 0.04 {
            continue;
        }
        if dedup.iter().all(|&d| (c - d).abs() / d.max(1.0) >= 0.04) {
            dedup.push(c);
        }
    }

    let mut scored: Vec<(f64, f64, f64)> = Vec::new();
    for c in dedup {
        let p_ref = refine_cycle_period_autocorr(mono, c, 0.05);
        let (tf, ms) = score_period_coherence(mono, sample_rate, p_ref, 4);
        scored.push((tf, ms, p_ref));
    }

    let Some(best_tf) = scored.iter().map(|s| s.0).reduce(f64::max) else {
        return (nom_period, false);
    };
    if best_tf < nom_tf + 0.14 || best_tf < 0.45 {
        return (nom_period, false);
    }
    let mut near: Vec<(f64, f64, f64)> = scored
        .iter()
        .copied()
        .filter(|s| s.0 >= best_tf - 0.045 && s.1 >= (nom_snr * 1.25).max(1.15))
        .collect();
    if near.is_empty() {
        near = scored.into_iter().filter(|s| s.0 >= best_tf - 0.03).collect();
    }
    near.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
    (near[0].2, true)
}

/// Deterministic Box-Muller standard normal generator (zero external rand dependency).
struct FastRng(u64);

impl FastRng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407))
    }
    fn next_u01(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_u01().max(1e-12);
        let u2 = self.next_u01();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

fn soft_limit_preserve_loudness(x: &mut [f64], target_rms: f64, ceiling: f64) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let cur_rms = (x.iter().map(|&v| v * v).sum::<f64>() / n as f64 + 1e-12).sqrt();
    if cur_rms > 1e-6 && target_rms > 1e-6 {
        let gain = (target_rms / cur_rms).clamp(0.5, 2.2);
        for v in x.iter_mut() {
            *v *= gain;
        }
    }
    let peak = x.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
    if peak <= ceiling {
        return;
    }
    let knee = 0.92;
    let headroom = (ceiling - knee).max(0.02);
    for v in x.iter_mut() {
        let m = v.abs();
        if m > knee {
            *v = v.signum() * (knee + headroom * ((m - knee) / headroom).tanh());
        }
    }
}

pub fn resynthesize_engine_loop(
    flat_mono: &[f32],
    sample_rate: u32,
    target_rpm: f64,
    target_duration_seconds: f64,
    cylinders: u32,
    strokes: u32,
    include_noise: bool,
    natural_drift: f64,
    noise_texture: f64,
    growl_amount: f64,
    source_measured_rpm: Option<f64>,
) -> ResynthesisResult {
    let mono: Vec<f64> = flat_mono.iter().map(|&s| s as f64).collect();
    let n_src = mono.len();
    let analysis_rpm = match source_measured_rpm {
        Some(r) if r > 50.0 => r,
        _ => target_rpm,
    };
    let theo_period = full_engine_cycle_samples(analysis_rpm, sample_rate, strokes);
    let nom_period = refine_cycle_period_autocorr(&mono, theo_period, 0.06);
    let (measured_period, period_rescued) = verify_or_recover_cycle_period(
        &mono,
        sample_rate,
        nom_period,
        analysis_rpm,
        cylinders,
        strokes,
    );

    let l_c = (measured_period.round() as usize).max(32);
    let max_k = if period_rescued { 4 } else { 6 };
    let mut k_cycles = (((n_src.saturating_sub(8)) as f64 / measured_period.max(16.0)).floor() as usize).clamp(2, max_k);
    if k_cycles % 2 == 1 && k_cycles > 2 {
        k_cycles -= 1;
    }

    let n_harm = l_c / 2 + 1;
    let mut tonal_cycle = vec![0.0; l_c];
    let mut noise_psd = vec![0.0; n_harm];
    let mut low_env = vec![1.0; l_c];
    let mut hf_env = vec![1.0; l_c];
    let mut center_rms = 0.1f64;
    let mut has_noise_est = false;

    if k_cycles >= 2 && n_src >= (k_cycles as f64 * measured_period) as usize + 4 {
        let total_span = k_cycles as f64 * measured_period;
        let start_pos = (0.5 * (n_src as f64 - total_span)).max(2.0);
        let seg_len = k_cycles * l_c;
        let mut seg = Vec::with_capacity(seg_len);
        let mut seg_win = Vec::with_capacity(seg_len);
        let mut win_norm = 0.0;
        let mut win_pow = 0.0;
        for i in 0..seg_len {
            let pos = start_pos + (i as f64 / l_c as f64) * measured_period;
            let v = sample_cubic(&mono, pos);
            let w = 0.5 * (1.0 - (2.0 * PI * i as f64 / seg_len as f64).cos());
            seg.push(v);
            seg_win.push(v * w);
            win_norm += w;
            win_pow += w * w;
        }

        let spec = rfft_f64(&seg_win);
        let p_pow: Vec<f64> = spec.iter().map(|c| c.re * c.re + c.im * c.im).collect();
        let half_k = (k_cycles / 2).max(1);

        let mut p_peak = vec![0.0; n_harm];
        let mut p_noise = vec![0.0; n_harm];
        for m in 1..n_harm {
            let c = m * k_cycles;
            if c + 1 >= p_pow.len() {
                break;
            }
            p_peak[m] = p_pow[c - 1] + p_pow[c] + p_pow[c + 1];
            let lb = c.saturating_sub(half_k).max(1);
            let rb = (c + half_k).min(p_pow.len() - 1);
            p_noise[m] = 0.5 * (p_pow[lb] + p_pow[rb]) * 3.0;
        }
        let p_noise_sm = gaussian_smooth_1d(&p_noise, (n_harm as f64 / 80.0).max(1.5), false);

        let roll_hz = (2800.0 + 0.45 * analysis_rpm).clamp(3200.0, 6800.0);
        let lobe_scale = 1.5f64.sqrt() * (win_norm / l_c as f64);
        let mut tonal_mag = vec![0.0; n_harm];
        let mut raw_npsd = vec![0.0; n_harm];
        for m in 1..n_harm {
            let f_hz = (m as f64 * sample_rate as f64) / l_c as f64;
            let snr = p_peak[m] / p_noise_sm[m].max(1e-18);
            let g = ((snr - 1.30) / 1.70).clamp(0.0, 1.0);
            let snr_gate = g * g * (3.0 - 2.0 * g);
            let hf_keep = 1.0 / (1.0 + ((f_hz - roll_hz) / 850.0).exp());
            let keep = if include_noise { snr_gate * hf_keep } else { snr_gate };
            let p_tonal = (p_peak[m] - p_noise_sm[m]).max(0.0) * keep;
            let p_res = p_noise_sm[m] + 0.55 * ((p_peak[m] - p_noise_sm[m]).max(0.0) * (1.0 - keep));
            tonal_mag[m] = p_tonal.sqrt() / lobe_scale.max(1e-12);
            raw_npsd[m] = ((p_res / 3.0) * (l_c as f64 / win_pow.max(1e-12))).max(0.0).sqrt();
        }
        noise_psd = gaussian_smooth_1d(&raw_npsd, (n_harm as f64 / 140.0).max(1.2), false);
        noise_psd[0] = 0.0;
        for m in 1..n_harm {
            let f_hz = (m as f64 * sample_rate as f64) / l_c as f64;
            let air_tame = 1.0 - 0.22 / (1.0 + (-(f_hz - 6500.0) / 1500.0).exp());
            noise_psd[m] *= air_tame;
        }

        let c_start = (k_cycles / 2) * l_c;
        let center_cycle = &seg[c_start..c_start + l_c];
        center_rms = (center_cycle.iter().map(|&v| v * v).sum::<f64>() / l_c as f64 + 1e-12).sqrt();
        let c_spec = rfft_f64(center_cycle);
        let mut t_spec = vec![Complex::new(0.0, 0.0); n_harm];
        for m in 1..n_harm {
            let ph = c_spec[m].im.atan2(c_spec[m].re);
            t_spec[m] = Complex::new(tonal_mag[m] * ph.cos(), tonal_mag[m] * ph.sin());
        }
        tonal_cycle = irfft_f64(&t_spec, l_c);

        // Separate low/mid (<2.5 kHz) and HF (>=2.5 kHz) firing-stroke noise envelopes
        let mut low_sq = vec![0.0; l_c];
        let mut hf_sq = vec![0.0; l_c];
        for k in 0..k_cycles {
            let res_c: Vec<f64> = (0..l_c).map(|i| seg[k * l_c + i] - tonal_cycle[i]).collect();
            let rk = rfft_f64(&res_c);
            let mut r_lo = vec![Complex::new(0.0, 0.0); n_harm];
            let mut r_hi = vec![Complex::new(0.0, 0.0); n_harm];
            for m in 0..n_harm {
                let f_hz = (m as f64 * sample_rate as f64) / l_c as f64;
                let xover = 1.0 / (1.0 + (-(f_hz - 2500.0) / 400.0).exp());
                r_lo[m] = rk[m] * (1.0 - xover);
                r_hi[m] = rk[m] * xover;
            }
            let lo_t = irfft_f64(&r_lo, l_c);
            let hi_t = irfft_f64(&r_hi, l_c);
            for i in 0..l_c {
                low_sq[i] += lo_t[i] * lo_t[i];
                hf_sq[i] += hi_t[i] * hi_t[i];
            }
        }
        for i in 0..l_c {
            low_env[i] = (low_sq[i] / k_cycles as f64 + 1e-12).sqrt();
            hf_env[i] = (hf_sq[i] / k_cycles as f64 + 1e-12).sqrt();
        }
        has_noise_est = true;
    } else if n_src >= l_c {
        let s0 = (n_src - l_c) / 2;
        let mean: f64 = mono[s0..s0 + l_c].iter().sum::<f64>() / l_c as f64;
        for i in 0..l_c {
            tonal_cycle[i] = mono[s0 + i] - mean;
        }
        center_rms = (tonal_cycle.iter().map(|&v| v * v).sum::<f64>() / l_c as f64 + 1e-12).sqrt();
    }

    let target_period = if period_rescued {
        (measured_period * (analysis_rpm / target_rpm.max(1.0))).max(32.0)
    } else {
        full_engine_cycle_samples(target_rpm, sample_rate, strokes)
    };
    let target_samples = ((target_duration_seconds * sample_rate as f64).round() as usize)
        .max((target_period * 2.0).round() as usize);
    let num_cycles = ((target_samples as f64 / target_period.max(16.0)).round() as usize).max(2);
    let n_loop = ((num_cycles as f64 * target_period).round() as usize).max(64);

    // Tile tonal cycle and resample to exact n_loop
    let mut tiled = Vec::with_capacity(num_cycles * l_c);
    for _ in 0..num_cycles {
        for &v in &tonal_cycle {
            tiled.push(v as f32);
        }
    }
    let mut tonal_loop: Vec<f64> = resample_periodic(&tiled, n_loop).into_iter().map(|v| v as f64).collect();

    let seed = ((target_rpm * 13.7).round() as u64) ^ 0x51A7F00D;
    let mut rng = FastRng::new(seed);

    // Subtle organic harmonic skirt (zero clinical synth feel)
    if include_noise && n_loop >= 256 {
        let mut w1 = Vec::with_capacity(n_loop);
        let mut w2 = Vec::with_capacity(n_loop);
        for _ in 0..n_loop {
            w1.push(rng.next_normal());
            w2.push(rng.next_normal());
        }
        let mut s1 = rfft_f64(&w1);
        let mut s2 = rfft_f64(&w2);
        for (k, (c1, c2)) in s1.iter_mut().zip(s2.iter_mut()).enumerate() {
            let f_hz = (k as f64 * sample_rate as f64) / n_loop as f64;
            if !(2.5..=11.5).contains(&f_hz) {
                *c1 = Complex::new(0.0, 0.0);
                *c2 = Complex::new(0.0, 0.0);
            }
        }
        let am = irfft_f64(&s1, n_loop);
        let pm = irfft_f64(&s2, n_loop);
        let am_std = (am.iter().map(|&v| v * v).sum::<f64>() / n_loop as f64 + 1e-12).sqrt();
        let pm_std = (pm.iter().map(|&v| v * v).sum::<f64>() / n_loop as f64 + 1e-12).sqrt();
        let max_shift = 0.000016 * sample_rate as f64;
        let base_copy = tonal_loop.clone();
        for i in 0..n_loop {
            let pos = i as f64 + max_shift * (pm[i] / pm_std);
            let env = (1.0 + 0.013 * (am[i] / am_std)).clamp(0.93, 1.07);
            tonal_loop[i] = sample_periodic_cubic(&base_copy, pos) * env;
        }
    }

    // Optional circular growl / exhaust bite
    let g_amt = growl_amount.clamp(0.0, 1.0);
    if g_amt > 1e-3 && n_loop >= 256 {
        let mut gr_n = Vec::with_capacity(n_loop);
        for _ in 0..n_loop {
            gr_n.push(rng.next_normal());
        }
        let mut gs = rfft_f64(&gr_n);
        for (k, c) in gs.iter_mut().enumerate() {
            let f_hz = (k as f64 * sample_rate as f64) / n_loop as f64;
            if !(10.0..=52.0).contains(&f_hz) {
                *c = Complex::new(0.0, 0.0);
            }
        }
        let mod_g = irfft_f64(&gs, n_loop);
        let g_std = (mod_g.iter().map(|&v| v * v).sum::<f64>() / n_loop as f64 + 1e-12).sqrt();
        for i in 0..n_loop {
            let m = 1.0 + (0.22 * g_amt) * (mod_g[i] / g_std).clamp(-2.0, 2.0);
            let x = tonal_loop[i] * m;
            tonal_loop[i] = x + (0.14 * g_amt) * (x * x * 1.4).clamp(-0.35, 0.35);
        }
    }

    // Optional circular natural drift
    let d_amt = natural_drift.clamp(0.0, 1.0);
    if d_amt > 1e-3 && n_loop >= 128 {
        let p1 = rng.next_u01() * 2.0 * PI;
        let p2 = rng.next_u01() * 2.0 * PI;
        let p3 = rng.next_u01() * 2.0 * PI;
        let base_copy = tonal_loop.clone();
        let max_sh = (0.0020 * d_amt) * sample_rate as f64 * 0.08;
        for i in 0..n_loop {
            let u = i as f64 / n_loop as f64;
            let lfo = 0.55 * (2.0 * PI * u + p1).sin()
                + 0.30 * (4.0 * PI * u + p2).sin()
                + 0.15 * (6.0 * PI * u + p3).sin();
            tonal_loop[i] = sample_periodic_cubic(&base_copy, i as f64 + max_sh * lfo)
                * (1.0 + 0.035 * d_amt * lfo);
        }
    }

    // Synthesize fresh circular two-band firing-modulated noise
    if include_noise && has_noise_est {
        let mut white = Vec::with_capacity(n_loop);
        for _ in 0..n_loop {
            white.push(rng.next_normal());
        }
        let w_spec = rfft_f64(&white);
        let scale = (n_loop as f64 / l_c as f64).sqrt();
        let n_loop_bins = w_spec.len();
        let mut lo_spec = vec![Complex::new(0.0, 0.0); n_loop_bins];
        let mut hi_spec = vec![Complex::new(0.0, 0.0); n_loop_bins];
        for k in 1..n_loop_bins {
            let frac_idx = (k as f64 / (n_loop_bins - 1).max(1) as f64) * (n_harm - 1) as f64;
            let i0 = (frac_idx.floor() as usize).min(n_harm - 1);
            let i1 = (i0 + 1).min(n_harm - 1);
            let fr = frac_idx - i0 as f64;
            let mag = (noise_psd[i0] * (1.0 - fr) + noise_psd[i1] * fr) * scale;
            let ph = w_spec[k].im.atan2(w_spec[k].re);
            let val = Complex::new(mag * ph.cos(), mag * ph.sin());
            let f_hz = (k as f64 * sample_rate as f64) / n_loop as f64;
            let xover = 1.0 / (1.0 + (-(f_hz - 2500.0) / 400.0).exp());
            lo_spec[k] = val * (1.0 - xover);
            hi_spec[k] = val * xover;
        }
        let noise_lo = irfft_f64(&lo_spec, n_loop);
        let noise_hi = irfft_f64(&hi_spec, n_loop);

        let tile_mod = |env: &[f64], depth: f64, sigma_div: f64| -> Vec<f64> {
            let mean: f64 = env.iter().sum::<f64>() / env.len().max(1) as f64;
            if mean <= 1e-8 {
                return vec![1.0; n_loop];
            }
            let norm: Vec<f64> = env.iter().map(|&v| v / mean).collect();
            let sm = gaussian_smooth_1d(&norm, (l_c as f64 / sigma_div).max(1.0), true);
            let mut m_out = Vec::with_capacity(n_loop);
            let mut sq_s = 1e-12;
            for i in 0..n_loop {
                let cyc_pos = ((i as f64 / n_loop as f64) * num_cycles as f64 * l_c as f64).rem_euclid(l_c as f64);
                let i0 = cyc_pos.floor() as usize % l_c;
                let i1 = (i0 + 1) % l_c;
                let fr = cyc_pos - cyc_pos.floor();
                let v = sm[i0] * (1.0 - fr) + sm[i1] * fr;
                let mv = (1.0 + depth * (v - 1.0)).clamp(0.12, 2.8);
                sq_s += mv * mv;
                m_out.push(mv);
            }
            let rms_m = (sq_s / n_loop as f64).sqrt().max(1e-6);
            for v in &mut m_out {
                *v /= rms_m;
            }
            m_out
        };

        let tex = noise_texture.clamp(0.0, 1.0);
        let mod_lo = tile_mod(&low_env, 0.95 + 0.35 * tex, 64.0);
        let mod_hi = tile_mod(&hf_env, 1.28 + 0.35 * tex, 115.0);
        let n_gain = 0.88 + 0.55 * tex;
        for i in 0..n_loop {
            tonal_loop[i] += n_gain * (noise_lo[i] * mod_lo[i] + noise_hi[i] * mod_hi[i]);
        }
    }

    soft_limit_preserve_loudness(&mut tonal_loop, center_rms, 0.985);
    let out_f32: Vec<f32> = tonal_loop
        .into_iter()
        .map(|v| if v.is_finite() { v as f32 } else { 0.0 })
        .collect();
    let metrics = compute_seam_metrics(&out_f32, sample_rate, target_period);

    ResynthesisResult {
        mono: out_f32,
        sample_rate,
        cycle_period_samples: target_period,
        num_cycles,
        metrics,
        method: if include_noise { "resynthesis" } else { "harmonic" }.to_string(),
    }
}

/// Standard cycle-locked circular crossfade loop (for "standard" / "granular" / "concatenative" modes).
pub fn standard_circular_loop(
    flat_mono: &[f32],
    sample_rate: u32,
    target_rpm: f64,
    target_duration_seconds: f64,
    strokes: u32,
) -> ResynthesisResult {
    let n_src = flat_mono.len();
    let theo_p = full_engine_cycle_samples(target_rpm, sample_rate, strokes);
    let mono64: Vec<f64> = flat_mono.iter().map(|&v| v as f64).collect();
    let period = refine_cycle_period_autocorr(&mono64, theo_p, 0.06);

    let xf = ((period * 1.5).round() as usize).clamp(64, (n_src / 4).max(64));
    let usable = n_src.saturating_sub(xf);
    let avail_cyc = ((usable as f64 / period.max(16.0)).floor() as usize).max(1);
    let core_len = ((avail_cyc as f64 * period).round() as usize).clamp(64, usable.max(64));

    let s0 = (n_src.saturating_sub(core_len + xf)) / 2;
    let mut base = vec![0.0f32; core_len];
    for i in 0..core_len {
        base[i] = flat_mono[(s0 + i).min(n_src - 1)];
    }
    let xf_eff = xf.min(core_len / 2).min(n_src.saturating_sub(s0 + core_len));
    for i in 0..xf_eff {
        let u = i as f64 / xf_eff.max(1) as f64;
        let w_in = (0.5 * (1.0 - (PI * u).cos())) as f32;
        let w_out = 1.0 - w_in;
        let tail = flat_mono[(s0 + core_len + i).min(n_src - 1)];
        base[i] = tail * w_out + base[i] * w_in;
    }

    let target_len = ((target_duration_seconds * sample_rate as f64).round() as usize).max(core_len);
    let reps = (target_len as f64 / core_len as f64).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(reps * core_len);
    for _ in 0..reps {
        out.extend_from_slice(&base);
    }
    let metrics = compute_seam_metrics(&out, sample_rate, period);
    ResynthesisResult {
        mono: out,
        sample_rate,
        cycle_period_samples: period,
        num_cycles: avail_cyc * reps,
        metrics,
        method: "standard".to_string(),
    }
}
