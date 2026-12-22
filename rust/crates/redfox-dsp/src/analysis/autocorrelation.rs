//! Parallel FFT-accelerated normalized autocorrelation periodicity estimator.

use rayon::prelude::*;
use realfft::RealFftPlanner;
use std::f32::consts::PI;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct AutocorrelationResult {
    pub freqs_hz: Vec<f64>,
    pub strength: Vec<f64>,
}

pub fn estimate_autocorrelation_track(
    mono: &[f32],
    sample_rate: u32,
    times: &[f64],
    min_freq_hz: f64,
    max_freq_hz: f64,
    window_samples: usize,
) -> AutocorrelationResult {
    let n_frames = times.len();
    let n = mono.len();
    if n_frames == 0 || n < 64 || sample_rate == 0 {
        return AutocorrelationResult {
            freqs_hz: Vec::new(),
            strength: Vec::new(),
        };
    }

    let win_len = window_samples.clamp(512, n);
    let half = win_len / 2;
    let nfft = (2 * win_len).next_power_of_two();
    let min_lag = ((sample_rate as f64 / max_freq_hz.max(1.0)).floor() as usize).max(2);
    let max_lag = ((sample_rate as f64 / min_freq_hz.max(1.0)).ceil() as usize).min(win_len.saturating_sub(2));
    if max_lag <= min_lag + 2 {
        return AutocorrelationResult {
            freqs_hz: vec![0.0; n_frames],
            strength: vec![0.0; n_frames],
        };
    }

    let window: Vec<f32> = (0..win_len)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / win_len as f32).cos()))
        .collect();
    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = Arc::new(planner.plan_fft_forward(nfft));
    let c2r = Arc::new(planner.plan_fft_inverse(nfft));

    let pairs: Vec<(f64, f64)> = times
        .par_iter()
        .map(|&t| {
            let center = (t * sample_rate as f64).round() as isize;
            let i0 = (center - half as isize).clamp(0, (n - win_len) as isize) as usize;
            let slice = &mono[i0..i0 + win_len];
            let mean: f32 = slice.iter().sum::<f32>() / win_len as f32;

            let mut buf = vec![0.0f32; nfft];
            let mut w_energy = 0.0f32;
            for i in 0..win_len {
                let v = (slice[i] - mean) * window[i];
                buf[i] = v;
                w_energy += v * v;
            }
            if w_energy < 1e-9 {
                return (0.0, 0.0);
            }

            let mut spec = r2c.make_output_vec();
            let mut scratch_f = r2c.make_scratch_vec();
            let _ = r2c.process_with_scratch(&mut buf, &mut spec, &mut scratch_f);
            for c in &mut spec {
                let p = c.re * c.re + c.im * c.im;
                c.re = p;
                c.im = 0.0;
            }
            let mut ac = c2r.make_output_vec();
            let mut scratch_i = c2r.make_scratch_vec();
            let _ = c2r.process_with_scratch(&mut spec, &mut ac, &mut scratch_i);
            let ac0 = ac[0];
            if ac0 <= 1e-12 {
                return (0.0, 0.0);
            }
            let inv_ac0 = 1.0 / ac0;

            let mut peaks: Vec<(usize, f32)> = Vec::new();
            let mut max_pk = -1.0f32;
            for lag in (min_lag + 1)..max_lag {
                let v = ac[lag] * inv_ac0;
                if v > ac[lag - 1] * inv_ac0 && v >= ac[lag + 1] * inv_ac0 {
                    peaks.push((lag, v));
                    if v > max_pk {
                        max_pk = v;
                    }
                }
            }
            let best_lag = if peaks.is_empty() {
                (min_lag..=max_lag)
                    .max_by(|&a, &b| ac[a].partial_cmp(&ac[b]).unwrap_or(std::cmp::Ordering::Equal))
                    .unwrap_or(min_lag)
            } else {
                peaks
                    .iter()
                    .find(|&&(_, v)| v >= max_pk * 0.85)
                    .map(|&(l, _)| l)
                    .unwrap_or_else(|| {
                        peaks
                            .iter()
                            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                            .map(|&(l, _)| l)
                            .unwrap_or(min_lag)
                    })
            };

            let refined = if best_lag > 0 && best_lag + 1 < win_len {
                let y0 = (ac[best_lag - 1] * inv_ac0) as f64;
                let y1 = (ac[best_lag] * inv_ac0) as f64;
                let y2 = (ac[best_lag + 1] * inv_ac0) as f64;
                let denom = y0 - 2.0 * y1 + y2;
                let delta = if denom.abs() > 1e-9 {
                    (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5)
                } else {
                    0.0
                };
                best_lag as f64 + delta
            } else {
                best_lag as f64
            };

            let freq = if refined > 0.0 {
                sample_rate as f64 / refined
            } else {
                0.0
            };
            let strength = ((ac[best_lag] * inv_ac0) as f64).clamp(0.0, 1.0);
            (freq, strength)
        })
        .collect();

    let (freqs_hz, strength) = pairs.into_iter().unzip();
    AutocorrelationResult { freqs_hz, strength }
}
