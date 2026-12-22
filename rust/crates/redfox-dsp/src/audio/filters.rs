//! Zero-phase, circularly-seamless audio conditioning filters
//! (High-Pass, Low-Pass, Crispness/Presence High-Shelf, Mid Clarity Bell, Air Exciter).

use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioFilterSettings {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_hpf")]
    pub highpass_hz: f64,
    #[serde(default = "default_lpf")]
    pub lowpass_hz: f64,
    #[serde(default)]
    pub presence_db: f64,
    #[serde(default)]
    pub clarity_db: f64,
    #[serde(default)]
    pub air_exciter: f64,
}

fn default_hpf() -> f64 { 20.0 }
fn default_lpf() -> f64 { 20000.0 }

impl Default for AudioFilterSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            highpass_hz: 20.0,
            lowpass_hz: 20000.0,
            presence_db: 0.0,
            clarity_db: 0.0,
            air_exciter: 0.0,
        }
    }
}

impl AudioFilterSettings {
    pub fn is_active(&self) -> bool {
        if !self.enabled {
            return false;
        }
        self.highpass_hz > 22.0
            || self.lowpass_hz < 19500.0
            || self.presence_db.abs() > 0.15
            || self.clarity_db.abs() > 0.15
            || self.air_exciter > 0.01
    }

    pub fn preset(key: &str) -> Self {
        match key {
            "demuffle" => Self {
                enabled: true,
                highpass_hz: 45.0,
                lowpass_hz: 16500.0,
                presence_db: 5.5,
                clarity_db: 2.0,
                air_exciter: 0.35,
            },
            "crisp_exhaust" => Self {
                enabled: true,
                highpass_hz: 35.0,
                lowpass_hz: 14500.0,
                presence_db: 3.5,
                clarity_db: 3.0,
                air_exciter: 0.20,
            },
            "clean_hiss_rumble" => Self {
                enabled: true,
                highpass_hz: 65.0,
                lowpass_hz: 9500.0,
                presence_db: 1.5,
                clarity_db: 0.0,
                air_exciter: 0.0,
            },
            _ => Self::default(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl Biquad {
    fn highpass(fc: f64, sr: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * fc.clamp(10.0, sr * 0.45) / sr;
        let cos_w = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.2));
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 + cos_w) * 0.5) / a0,
            b1: -(1.0 + cos_w) / a0,
            b2: ((1.0 + cos_w) * 0.5) / a0,
            a1: (-2.0 * cos_w) / a0,
            a2: (1.0 - alpha) / a0,
        }
    }

    fn lowpass(fc: f64, sr: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * fc.clamp(20.0, sr * 0.48) / sr;
        let cos_w = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.2));
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 - cos_w) * 0.5) / a0,
            b1: (1.0 - cos_w) / a0,
            b2: ((1.0 - cos_w) * 0.5) / a0,
            a1: (-2.0 * cos_w) / a0,
            a2: (1.0 - alpha) / a0,
        }
    }

    fn high_shelf(fc: f64, gain_db: f64, sr: f64, q: f64) -> Self {
        let a = 10.0f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc.clamp(20.0, sr * 0.45) / sr;
        let cos_w = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.2));
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) - (a - 1.0) * cos_w + two_sqrt_a_alpha;
        Self {
            b0: (a * ((a + 1.0) + (a - 1.0) * cos_w + two_sqrt_a_alpha)) / a0,
            b1: (-2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w)) / a0,
            b2: (a * ((a + 1.0) + (a - 1.0) * cos_w - two_sqrt_a_alpha)) / a0,
            a1: (2.0 * ((a - 1.0) - (a + 1.0) * cos_w)) / a0,
            a2: ((a + 1.0) - (a - 1.0) * cos_w - two_sqrt_a_alpha) / a0,
        }
    }

    fn peaking(fc: f64, gain_db: f64, sr: f64, q: f64) -> Self {
        let a = 10.0f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc.clamp(20.0, sr * 0.45) / sr;
        let cos_w = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.2));
        let a0 = 1.0 + alpha / a;
        Self {
            b0: (1.0 + alpha * a) / a0,
            b1: (-2.0 * cos_w) / a0,
            b2: (1.0 - alpha * a) / a0,
            a1: (-2.0 * cos_w) / a0,
            a2: (1.0 - alpha / a) / a0,
        }
    }

    fn process_in_place(&self, buf: &mut [f64]) {
        let mut z1 = 0.0;
        let mut z2 = 0.0;
        for x in buf.iter_mut() {
            let inp = *x;
            let y = self.b0 * inp + z1;
            z1 = self.b1 * inp - self.a1 * y + z2;
            z2 = self.b2 * inp - self.a2 * y;
            *x = y;
        }
    }

    /// Zero-phase forward-backward filter (matches scipy sosfiltfilt).
    fn filtfilt(&self, buf: &mut [f64]) {
        self.process_in_place(buf);
        buf.reverse();
        self.process_in_place(buf);
        buf.reverse();
    }
}

fn filter_mono_channel(x: &[f32], sample_rate: u32, cfg: &AudioFilterSettings, circular: bool) -> Vec<f32> {
    let n = x.len();
    if n < 32 || sample_rate == 0 {
        return x.to_vec();
    }
    let sr = sample_rate as f64;
    let nyq = 0.5 * sr;
    let in_rms = (x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / n as f64 + 1e-12).sqrt();

    let pad = if circular {
        (n / 2).clamp(32, 2048)
    } else {
        (n / 4).min(512)
    };

    let mut work = Vec::with_capacity(n + if circular { 2 * pad } else { 0 });
    if circular {
        for &v in &x[n - pad..] {
            work.push(v as f64);
        }
        for &v in x {
            work.push(v as f64);
        }
        for &v in &x[..pad] {
            work.push(v as f64);
        }
    } else {
        work.extend(x.iter().map(|&v| v as f64));
    }

    if cfg.highpass_hz > 22.0 && cfg.highpass_hz < nyq * 0.85 {
        Biquad::highpass(cfg.highpass_hz, sr, 0.70710678).filtfilt(&mut work);
    }
    if cfg.lowpass_hz < (19500.0f64).min(nyq * 0.96) && cfg.lowpass_hz > (cfg.highpass_hz * 1.4).max(120.0) {
        Biquad::lowpass(cfg.lowpass_hz, sr, 0.70710678).filtfilt(&mut work);
    }
    if cfg.clarity_db.abs() > 0.15 && 1400.0 < nyq * 0.85 {
        Biquad::peaking(1400.0, cfg.clarity_db * 0.5, sr, 1.05).filtfilt(&mut work);
    }
    if cfg.presence_db.abs() > 0.15 && 2800.0 < nyq * 0.85 {
        Biquad::high_shelf(2800.0, cfg.presence_db * 0.5, sr, 0.72).filtfilt(&mut work);
    }

    let mut y: Vec<f64> = if circular {
        work[pad..pad + n].to_vec()
    } else {
        work
    };

    let exc = cfg.air_exciter.clamp(0.0, 1.0);
    if exc > 0.01 && nyq > 3200.0 {
        let mut w_exc = if circular {
            let mut v = Vec::with_capacity(n + 2 * pad);
            v.extend_from_slice(&y[n - pad..]);
            v.extend_from_slice(&y);
            v.extend_from_slice(&y[..pad]);
            v
        } else {
            y.clone()
        };
        Biquad::highpass(1200.0f64.min(nyq * 0.4), sr, 0.70710678).filtfilt(&mut w_exc);
        Biquad::lowpass(5500.0f64.min(nyq * 0.85), sr, 0.70710678).filtfilt(&mut w_exc);
        let norm = (w_exc.iter().map(|&v| v * v).sum::<f64>() / w_exc.len() as f64 + 1e-12).sqrt();
        if norm > 1e-6 {
            for v in &mut w_exc {
                let d = *v / norm;
                *v = ((1.65 * d + 0.25 * d * d).tanh() - d) * norm;
            }
            Biquad::highpass(2600.0f64.min(nyq * 0.65), sr, 0.70710678).filtfilt(&mut w_exc);
            let sheen = if circular { &w_exc[pad..pad + n] } else { &w_exc[..] };
            let gain = 0.28 * exc;
            for i in 0..n {
                y[i] += gain * sheen[i];
            }
        }
    }

    let out_rms = (y.iter().map(|&v| v * v).sum::<f64>() / n as f64 + 1e-12).sqrt();
    if out_rms > 1e-6 && in_rms > 1e-6 {
        let gain = (in_rms / out_rms).clamp(0.65, 1.35);
        for v in &mut y {
            *v *= gain;
        }
    }

    let peak = y.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
    if peak > 0.98 {
        let knee = 0.90;
        let head = 0.085;
        for v in &mut y {
            let m = v.abs();
            if m > knee {
                *v = v.signum() * (knee + head * ((m - knee) / head).tanh());
            }
        }
    }

    y.into_iter()
        .map(|v| if v.is_finite() { v as f32 } else { 0.0 })
        .collect()
}

pub fn apply_audio_filters(
    samples: &[f32],
    channels: u16,
    sample_rate: u32,
    cfg: &AudioFilterSettings,
    circular: bool,
) -> Vec<f32> {
    if !cfg.is_active() || samples.len() < 32 || sample_rate == 0 {
        return samples.to_vec();
    }
    let ch = channels.max(1) as usize;
    if ch == 1 {
        return filter_mono_channel(samples, sample_rate, cfg, circular);
    }
    let frames = samples.len() / ch;
    let mut out = vec![0.0f32; frames * ch];
    for c in 0..ch {
        let mono_c: Vec<f32> = (0..frames).map(|f| samples[f * ch + c]).collect();
        let filt_c = filter_mono_channel(&mono_c, sample_rate, cfg, circular);
        for f in 0..frames {
            out[f * ch + c] = filt_c[f];
        }
    }
    out
}
