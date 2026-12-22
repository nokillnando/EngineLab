//! Unified RPM tracker combining harmonic Viterbi, 2-pass subharmonic escape,
//! autocorrelation cross-check, smoothing, manual ridge locking, and curve merging.

use crate::analysis::autocorrelation::estimate_autocorrelation_track;
use crate::analysis::harmonic_tracker::track_harmonic_fundamental;
use crate::analysis::stft::{adaptive_hop_size, compute_stft, StftResult};
use crate::project::{EngineConfig, RpmAnalysisSettings, RpmCurve, RpmPoint};

#[derive(Debug, Clone)]
pub struct RpmAnalysisOutput {
    pub curve: RpmCurve,
    pub stft: StftResult,
}

fn percentile_f64(data: &[f64], pct: f64) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut v = data.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pos = (pct / 100.0 * (v.len() - 1) as f64).clamp(0.0, (v.len() - 1) as f64);
    let i0 = pos.floor() as usize;
    let i1 = (i0 + 1).min(v.len() - 1);
    let frac = pos - i0 as f64;
    v[i0] * (1.0 - frac) + v[i1] * frac
}

fn smooth_rpm_series(rpms: &[f64], strength: f64) -> Vec<f64> {
    let n = rpms.len();
    if n < 5 || strength <= 0.01 {
        return rpms.to_vec();
    }
    // 1. Light median filter to kill single-frame glitches
    let med_k = if strength < 0.5 { 3 } else { 5 }.min(if n % 2 == 1 { n } else { n - 1 });
    let half_m = med_k / 2;
    let mut med = vec![0.0; n];
    let mut win = Vec::with_capacity(med_k);
    for i in 0..n {
        win.clear();
        for d in -(half_m as isize)..=(half_m as isize) {
            let idx = (i as isize + d).clamp(0, n as isize - 1) as usize;
            win.push(rpms[idx]);
        }
        win.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        med[i] = win[win.len() / 2];
    }

    // 2. Triangular moving average (endpoint-preserving linear ramp smoothing)
    let mut w = (5.0 + strength * 16.0).round() as usize;
    if w % 2 == 0 {
        w += 1;
    }
    w = w.min(if n % 2 == 1 { n } else { n - 1 });
    if w < 3 {
        return med;
    }
    let half = w / 2;
    let mut out = vec![0.0; n];
    for i in 0..n {
        let mut s = 0.0;
        let mut wsum = 0.0;
        for d in -(half as isize)..=(half as isize) {
            let idx = (i as isize + d).clamp(0, n as isize - 1) as usize;
            let wt = (half as f64 + 1.0 - d.abs() as f64).max(1.0);
            s += med[idx] * wt;
            wsum += wt;
        }
        out[i] = s / wsum;
    }
    out
}

pub fn analyze_rpm(
    mono: &[f32],
    sample_rate: u32,
    eng: &EngineConfig,
    settings: &RpmAnalysisSettings,
    cached_stft: Option<StftResult>,
) -> RpmAnalysisOutput {
    let stft = match cached_stft {
        Some(s) if s.fft_size == settings.fft_size && s.sample_rate == sample_rate && s.n_frames > 0 => s,
        _ => {
            let eff_hop = adaptive_hop_size(mono.len(), sample_rate, settings.hop_size);
            compute_stft(mono, sample_rate, settings.fft_size, eff_hop)
        }
    };

    let n_frames = stft.n_frames;
    if n_frames == 0 {
        return RpmAnalysisOutput {
            curve: RpmCurve::default(),
            stft,
        };
    }

    let f_idle = eng.firing_freq_from_rpm(eng.idle_rpm.max(250.0)) * 0.72;
    let f_red = eng.firing_freq_from_rpm(eng.redline_rpm.max(eng.idle_rpm + 500.0)) * 1.15;
    let f_min = settings.min_freq_hz.max(5.0).max(f_idle * 0.5).min(f_idle);
    let f_max = settings
        .max_freq_hz
        .max(f_red)
        .min(sample_rate as f64 * 0.42)
        .max(f_min + 20.0);
    let max_freq_rate = eng.firing_freq_from_rpm(settings.max_rpm_rate.max(1000.0));

    let mut harm = track_harmonic_fundamental(
        &stft,
        f_min,
        f_max,
        max_freq_rate,
        &settings.tracking_direction,
        360,
    );

    // 2-pass multi-hypothesis subharmonic escape (prevents basement lock on cross-plane V8s / I6s)
    if harm.freqs_hz.len() >= 16 {
        let p05 = percentile_f64(&harm.freqs_hz, 5.0);
        let p95 = percentile_f64(&harm.freqs_hz, 95.0);
        let span_oct = (p95.max(5.0) / p05.max(5.0)).log2();
        let r1_min = eng.rpm_from_firing_freq(p05);
        let r1_max = eng.rpm_from_firing_freq(p95);

        if span_oct >= 0.25 && r1_max < eng.redline_rpm * 0.55 {
            let df = stft.freqs[1] - stft.freqs[0];
            let eval_core = |f_arr: &[f64]| -> (f64, f64, f64) {
                let step_t = (f_arr.len() / 90).max(1);
                let mut h1_s = 0.0;
                let mut h2_s = 0.0;
                let mut h3_s = 0.0;
                let mut oct_s = 0.0;
                let mut cnt = 0.0f64;
                for ti in (0..f_arr.len()).step_by(step_t) {
                    let mut fpeak = 1e-8f32;
                    for fi in 0..stft.n_freqs {
                        fpeak = fpeak.max(stft.magnitude[fi * n_frames + ti]);
                    }
                    let pr = |fc: f64| -> f64 {
                        if fc <= 0.0 || fc >= stft.freqs[stft.n_freqs - 1] - df {
                            return 0.0;
                        }
                        let k = (fc / df).round() as usize;
                        let lo = k.saturating_sub(1);
                        let hi = (k + 2).min(stft.n_freqs);
                        let mut m = 0.0f32;
                        for b in lo..hi {
                            m = m.max(stft.magnitude[b * n_frames + ti]);
                        }
                        (m / fpeak) as f64
                    };
                    let f0 = f_arr[ti];
                    let h1 = pr(f0);
                    let h2 = pr(2.0 * f0);
                    let h3 = pr(3.0 * f0);
                    let oct2 = pr(1.5 * f0).min(pr(2.5 * f0));
                    let oct3 = pr((2.0 / 3.0) * f0).min(pr((4.0 / 3.0) * f0));
                    h1_s += h1;
                    h2_s += h2;
                    h3_s += h3;
                    oct_s += oct2.max(0.52 * oct3);
                    cnt += 1.0;
                }
                let inv = 1.0 / cnt.max(1.0);
                let c_h1 = h1_s * inv;
                let core = c_h1 + 0.70 * (h2_s * inv) + 0.40 * (h3_s * inv);
                (c_h1, core, oct_s * inv)
            };

            let (_, core1, _) = eval_core(&harm.freqs_hz);
            let s1_m = harm.scores.iter().sum::<f64>() / harm.scores.len().max(1) as f64;
            let deep = r1_min < eng.idle_rpm * 1.25 && r1_max < eng.redline_rpm * 0.35;
            let oct_thresh = if deep { 0.38 } else { 0.28 };
            let core_thresh = if deep { 0.65 } else { 0.80 };

            for &mul in &[2.15f64, 2.75] {
                let f_lo2 = f_min.max(p05 * mul);
                if f_max <= f_lo2 * 1.8 {
                    continue;
                }
                let harm2 = track_harmonic_fundamental(
                    &stft,
                    f_lo2,
                    f_max,
                    max_freq_rate,
                    &settings.tracking_direction,
                    360,
                );
                let r2_min = eng.rpm_from_firing_freq(percentile_f64(&harm2.freqs_hz, 5.0));
                let r2_max = eng.rpm_from_firing_freq(percentile_f64(&harm2.freqs_hz, 95.0));
                if r2_max < r1_max * 1.55 {
                    continue;
                }
                let (h1_2, core2, oct2) = eval_core(&harm2.freqs_hz);
                let s2_m = harm2.scores.iter().sum::<f64>() / harm2.scores.len().max(1) as f64;
                if oct2 < oct_thresh * h1_2.max(0.15)
                    && core2 >= core1 * core_thresh
                    && s2_m >= s1_m * 0.50
                    && r2_min >= eng.idle_rpm * 0.90
                    && r2_max <= eng.redline_rpm * 1.15
                {
                    harm = harm2;
                    break;
                }
            }
        }
    }

    let ac = estimate_autocorrelation_track(
        mono,
        sample_rate,
        &stft.times,
        f_min,
        f_max,
        settings.fft_size,
    );

    let max_rms = stft.frame_rms.iter().fold(1e-6f32, |m, &v| m.max(v));
    let mut raw_rpms = Vec::with_capacity(n_frames);
    let mut confs = Vec::with_capacity(n_frames);

    for t in 0..n_frames {
        let mut f_best = harm.freqs_hz[t];
        let af = ac.freqs_hz[t];
        let astr = ac.strength[t];
        if af > f_min && f_best > 0.0 {
            let rel_diff = (af - f_best).abs() / f_best.max(1.0);
            if rel_diff < 0.20 && astr > 0.65 {
                f_best = 0.72 * f_best + 0.28 * af;
            }
        }
        let rms_gate = (stft.frame_rms[t] / (max_rms * 0.12)).clamp(0.0, 1.0) as f64;
        let conf = (0.55 * harm.scores[t] + 0.30 * harm.consistency[t] + 0.15 * astr) * rms_gate;
        raw_rpms.push(eng.rpm_from_firing_freq(f_best).max(50.0));
        confs.push(conf.clamp(0.0, 1.0));
    }

    let sm_rpms = smooth_rpm_series(&raw_rpms, settings.smoothing_strength);
    let points = stft
        .times
        .iter()
        .enumerate()
        .map(|(i, &ti)| RpmPoint {
            time_seconds: ti,
            rpm: sm_rpms[i].max(50.0),
            confidence: confs[i],
            source: "auto".to_string(),
        })
        .collect();

    RpmAnalysisOutput {
        curve: RpmCurve {
            points,
            locked_regions: Vec::new(),
        },
        stft,
    }
}

/// Merge manually edited or track-stitched points into an existing curve across `[t_start, t_end]`.
pub fn merge_curve_points(existing: &RpmCurve, new_pts: &[RpmPoint], t_start: f64, t_end: f64) -> RpmCurve {
    let lo = t_start.min(t_end);
    let hi = t_start.max(t_end);
    let mut pts: Vec<RpmPoint> = existing
        .points
        .iter()
        .filter(|p| p.time_seconds < lo - 1e-4 || p.time_seconds > hi + 1e-4)
        .cloned()
        .collect();
    pts.extend_from_slice(new_pts);
    pts.sort_by(|a, b| a.time_seconds.partial_cmp(&b.time_seconds).unwrap_or(std::cmp::Ordering::Equal));
    RpmCurve {
        points: pts,
        locked_regions: existing.locked_regions.clone(),
    }
}

/// Smoothly bend a curve in log-ratio space so it passes through `(anchor_t, target_val)`
/// while staying pinned at `left_t` / `right_t` (or scaling proportionally to edges).
pub fn bend_curve_values(
    times: &[f64],
    values: &[f64],
    anchor_t: f64,
    target_val: f64,
    left_t: f64,
    right_t: f64,
    extend_left: bool,
    extend_right: bool,
    min_val: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = times.len().min(values.len());
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let val_at_anchor = {
        if n == 1 || anchor_t <= times[0] {
            values[0]
        } else if anchor_t >= times[n - 1] {
            values[n - 1]
        } else {
            let idx = times.partition_point(|&t| t < anchor_t).clamp(1, n - 1);
            let span = (times[idx] - times[idx - 1]).max(1e-9);
            let frac = ((anchor_t - times[idx - 1]) / span).clamp(0.0, 1.0);
            values[idx - 1] + frac * (values[idx] - values[idx - 1])
        }
    }
    .max(min_val);

    let log_ratio = (target_val.max(min_val) / val_at_anchor).ln();
    let span_l = (anchor_t - left_t).max(1e-4);
    let span_r = (right_t - anchor_t).max(1e-4);

    let mut out = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    for i in 0..n {
        let t = times[i];
        let w = if t <= anchor_t {
            if extend_left {
                1.0
            } else if t >= left_t {
                let u = ((anchor_t - t) / span_l).clamp(0.0, 1.0);
                0.5 * (1.0 + (std::f64::consts::PI * u).cos())
            } else {
                0.0
            }
        } else if extend_right {
            1.0
        } else if t <= right_t {
            let u = ((t - anchor_t) / span_r).clamp(0.0, 1.0);
            0.5 * (1.0 + (std::f64::consts::PI * u).cos())
        } else {
            0.0
        };
        let v = (values[i].max(min_val) * (w * log_ratio).exp()).max(min_val);
        out.push(v);
        weights.push(w);
    }
    (out, weights)
}
