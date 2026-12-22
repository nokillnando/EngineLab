//! RMS-I / Peak loudness measurement, normalization, gain trim, and stereo pan.

pub fn measure_rms_dbfs(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return -120.0;
    }
    let mean_sq = samples.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / samples.len() as f64;
    if mean_sq <= 1e-12 {
        -120.0
    } else {
        10.0 * mean_sq.log10()
    }
}

pub fn measure_peak_dbfs(samples: &[f32]) -> f64 {
    let peak = samples.iter().fold(0.0f64, |m, &s| m.max((s as f64).abs()));
    if peak <= 1e-6 {
        -120.0
    } else {
        20.0 * peak.log10()
    }
}

pub fn compute_loudness_gain_db(samples: &[f32], mode: &str, target_dbfs: f64) -> f64 {
    let measured = if mode == "peak" {
        measure_peak_dbfs(samples)
    } else {
        measure_rms_dbfs(samples)
    };
    if measured <= -100.0 {
        0.0
    } else {
        (target_dbfs - measured).clamp(-24.0, 24.0)
    }
}

pub fn apply_gain_and_pan(samples: &[f32], channels: u16, gain_db: f64, pan: f64) -> Vec<f32> {
    let g = 10.0f64.powf(gain_db / 20.0) as f32;
    let ch = channels.max(1) as usize;
    if ch == 1 || pan.abs() < 1e-4 {
        return samples.iter().map(|&s| (s * g).clamp(-0.999, 0.999)).collect();
    }
    let p = pan.clamp(-1.0, 1.0);
    let angle = (p + 1.0) * std::f64::consts::FRAC_PI_4;
    let gl = (angle.cos() * std::f64::consts::SQRT_2) as f32 * g;
    let gr = (angle.sin() * std::f64::consts::SQRT_2) as f32 * g;
    let frames = samples.len() / ch;
    let mut out = vec![0.0f32; frames * ch];
    for f in 0..frames {
        out[f * ch] = (samples[f * ch] * gl).clamp(-0.999, 0.999);
        if ch >= 2 {
            out[f * ch + 1] = (samples[f * ch + 1] * gr).clamp(-0.999, 0.999);
        }
    }
    out
}
