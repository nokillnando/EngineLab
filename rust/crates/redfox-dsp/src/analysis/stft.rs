//! Multi-threaded STFT and dB spectrogram computation via realfft + rayon.

use rayon::prelude::*;
use realfft::RealFftPlanner;
use std::f32::consts::PI;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct StftResult {
    pub times: Vec<f64>,      // (T,) seconds
    pub freqs: Vec<f64>,      // (F,) Hz
    /// Row-major (F * T): index = f * n_frames + t
    pub magnitude: Vec<f32>,
    /// Row-major (F * T) dB relative to full-scale peak (<= 0 dB)
    pub db: Vec<f32>,
    pub frame_rms: Vec<f32>,  // (T,)
    pub n_freqs: usize,
    pub n_frames: usize,
    pub sample_rate: u32,
    pub fft_size: usize,
    pub hop_size: usize,
}

impl StftResult {
    #[inline]
    pub fn mag(&self, f: usize, t: usize) -> f32 {
        self.magnitude[f * self.n_frames + t]
    }

    #[inline]
    pub fn db_at(&self, f: usize, t: usize) -> f32 {
        self.db[f * self.n_frames + t]
    }
}

pub fn adaptive_hop_size(num_samples: usize, sample_rate: u32, requested_hop: usize) -> usize {
    let dur = num_samples as f64 / sample_rate.max(1) as f64;
    let mut hop = requested_hop.max(64);
    if dur > 45.0 {
        hop = hop.max(2048);
    } else if dur > 24.0 {
        hop = hop.max(2048);
    } else if dur > 10.0 {
        hop = hop.max(1024);
    }
    hop
}

pub fn compute_stft(mono: &[f32], sample_rate: u32, fft_size: usize, hop_size: usize) -> StftResult {
    let n = mono.len();
    if n < 64 || sample_rate == 0 {
        return StftResult {
            times: Vec::new(),
            freqs: Vec::new(),
            magnitude: Vec::new(),
            db: Vec::new(),
            frame_rms: Vec::new(),
            n_freqs: 0,
            n_frames: 0,
            sample_rate,
            fft_size,
            hop_size,
        };
    }

    let nfft = fft_size.next_power_of_two().max(256);
    let hop = hop_size.clamp(16, nfft / 2);
    let half = nfft / 2;
    let n_freqs = half + 1;

    let n_frames = (n / hop) + 1;
    let times: Vec<f64> = (0..n_frames)
        .map(|i| (i * hop) as f64 / sample_rate as f64)
        .collect();
    let freqs: Vec<f64> = (0..n_freqs)
        .map(|k| (k as f64 * sample_rate as f64) / nfft as f64)
        .collect();

    let window: Vec<f32> = (0..nfft)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / nfft as f32).cos()))
        .collect();
    let win_scale = 2.0 / window.iter().sum::<f32>().max(1.0);

    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = Arc::new(planner.plan_fft_forward(nfft));

    // Compute per-frame magnitude and RMS in parallel across all CPU cores
    let per_frame: Vec<(Vec<f32>, f32)> = (0..n_frames)
        .into_par_iter()
        .map(|frame_idx| {
            let center = (frame_idx * hop) as isize;
            let start = center - half as isize;
            let mut buf = vec![0.0f32; nfft];
            let mut sum_sq = 0.0f64;
            let mut cnt = 0usize;
            for j in 0..nfft {
                let s_idx = start + j as isize;
                if s_idx >= 0 && (s_idx as usize) < n {
                    let v = mono[s_idx as usize];
                    buf[j] = v * window[j];
                    sum_sq += (v as f64) * (v as f64);
                    cnt += 1;
                }
            }
            let rms = if cnt > 0 {
                (sum_sq / cnt as f64).sqrt() as f32
            } else {
                0.0
            };
            let mut spec = r2c.make_output_vec();
            let mut scratch = r2c.make_scratch_vec();
            let _ = r2c.process_with_scratch(&mut buf, &mut spec, &mut scratch);
            let mags: Vec<f32> = spec
                .iter()
                .map(|c| (c.re * c.re + c.im * c.im).sqrt() * win_scale)
                .collect();
            (mags, rms)
        })
        .collect();

    let mut magnitude = vec![0.0f32; n_freqs * n_frames];
    let mut frame_rms = vec![0.0f32; n_frames];
    let mut global_max = 1e-10f32;
    for (t, (mags, rms)) in per_frame.into_iter().enumerate() {
        frame_rms[t] = rms;
        for f in 0..n_freqs {
            let m = mags[f];
            magnitude[f * n_frames + t] = m;
            if m > global_max {
                global_max = m;
            }
        }
    }

    let inv_ref = 1.0 / global_max.max(1e-10);
    let db: Vec<f32> = magnitude
        .par_iter()
        .map(|&m| 20.0 * (m * inv_ref).max(1e-10).log10())
        .collect();

    StftResult {
        times,
        freqs,
        magnitude,
        db,
        frame_rms,
        n_freqs,
        n_frames,
        sample_rate,
        fft_size: nfft,
        hop_size: hop,
    }
}
