//! Seam quality metrics (cross-seam correlation, amplitude step, click warning).

#[derive(Debug, Clone, Default)]
pub struct SeamMetrics {
    pub amplitude_step: f64,
    pub cross_seam_correlation: f64,
    pub click_warning: bool,
}

pub fn compute_seam_metrics(mono: &[f32], sample_rate: u32, period_samples: f64) -> SeamMetrics {
    let n = mono.len();
    if n < 32 || sample_rate == 0 {
        return SeamMetrics::default();
    }
    let rms = (mono.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / n as f64 + 1e-12).sqrt();
    let step = (mono[0] as f64 - mono[n - 1] as f64).abs() / rms.max(1e-6);

    let win = (period_samples.round() as usize).clamp(32, (n / 3).max(32)).min(n / 2);
    let head = &mono[..win];
    let tail = &mono[n - win..];
    let mh: f64 = head.iter().map(|&v| v as f64).sum::<f64>() / win as f64;
    let mt: f64 = tail.iter().map(|&v| v as f64).sum::<f64>() / win as f64;
    let mut num = 0.0;
    let mut dh = 1e-12;
    let mut dt = 1e-12;
    for i in 0..win {
        let a = head[i] as f64 - mh;
        let b = tail[i] as f64 - mt;
        num += a * b;
        dh += a * a;
        dt += b * b;
    }
    let corr = (num / (dh * dt).sqrt()).clamp(-1.0, 1.0);
    let click_warning = step > 0.65 && corr < 0.70;
    SeamMetrics {
        amplitude_step: step,
        cross_seam_correlation: corr,
        click_warning,
    }
}
