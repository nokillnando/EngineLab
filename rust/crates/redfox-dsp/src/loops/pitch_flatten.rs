//! RPM-locked time-varying pitch flattening, control-rate envelope leveling,
//! steady-pocket crossing finder, and automatic target picking.

use crate::audio::resampler::catmull_rom;
use crate::project::{EngineConfig, RpmCurve, SweepTargetItem};

#[derive(Debug, Clone)]
pub struct FlattenedSlice {
    pub mono: Vec<f32>,
    pub sample_rate: u32,
    pub target_rpm: f64,
    pub max_warp_percent: f64,
    pub was_flattened: bool,
}

fn fast_gaussian_smooth_1d(arr: &[f64], sigma_samples: f64) -> Vec<f64> {
    let n = arr.len();
    if n < 16 || sigma_samples <= 1.0 {
        return arr.to_vec();
    }
    // Control-rate decimation so sigma ~ 6..8 blocks (instant & smooth)
    let step = ((sigma_samples / 6.0).round() as usize).max(1);
    let n_blk = (n / step).max(1);
    let mut blk = vec![0.0; n_blk];
    for b in 0..n_blk {
        let s0 = b * step;
        let s1 = ((b + 1) * step).min(n);
        let sum: f64 = arr[s0..s1].iter().sum();
        blk[b] = sum / (s1 - s0).max(1) as f64;
    }
    let sig_b = (sigma_samples / step as f64).max(0.8);
    let rad = ((sig_b * 3.0).ceil() as usize).clamp(1, 32);
    let mut ker = vec![0.0; 2 * rad + 1];
    let mut ksum = 0.0;
    for k in 0..ker.len() {
        let x = k as f64 - rad as f64;
        let v = (-0.5 * (x / sig_b).powi(2)).exp();
        ker[k] = v;
        ksum += v;
    }
    for v in &mut ker {
        *v /= ksum;
    }

    let mut sm = vec![0.0; n_blk];
    for b in 0..n_blk {
        let mut acc = 0.0;
        for (k, &kw) in ker.iter().enumerate() {
            let idx = (b as isize + k as isize - rad as isize).clamp(0, n_blk as isize - 1) as usize;
            acc += blk[idx] * kw;
        }
        sm[b] = acc;
    }

    if step == 1 {
        return sm;
    }
    let mut out = vec![0.0; n];
    for i in 0..n {
        let pos = (i as f64 / step as f64) - 0.5;
        if pos <= 0.0 {
            out[i] = sm[0];
        } else if pos >= (n_blk - 1) as f64 {
            out[i] = sm[n_blk - 1];
        } else {
            let i0 = pos.floor() as usize;
            let frac = pos - i0 as f64;
            out[i] = sm[i0] * (1.0 - frac) + sm[i0 + 1] * frac;
        }
    }
    out
}

pub fn level_rms_envelope(mono: &[f32], sample_rate: u32, window_ms: f64) -> Vec<f32> {
    let n = mono.len();
    if n < 64 || sample_rate == 0 {
        return mono.to_vec();
    }
    let sq: Vec<f64> = mono.iter().map(|&s| (s as f64) * (s as f64)).collect();
    let sigma = ((window_ms / 1000.0) * sample_rate as f64 * 0.5).max(16.0);
    let sm_sq = fast_gaussian_smooth_1d(&sq, sigma);
    let env: Vec<f64> = sm_sq.into_iter().map(|v| v.max(1e-12).sqrt()).collect();
    let mut sorted = env.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = sorted[sorted.len() / 2];
    if med < 1e-5 {
        return mono.to_vec();
    }
    let mut out = Vec::with_capacity(n);
    for (i, &s) in mono.iter().enumerate() {
        let g = (med / env[i].max(1e-8)).clamp(0.35, 2.8) as f32;
        out.push(s * g);
    }
    let _ = env.len();
    out
}

pub fn select_sweep_source_window(
    curve: &RpmCurve,
    target_rpm: f64,
    center_seconds: f64,
    duration_seconds: f64,
    target_loop_duration: f64,
) -> (f64, f64) {
    let lo_b = 0.0f64;
    let hi_b = duration_seconds.max(0.2);
    let half_w = (target_loop_duration * 0.5).clamp(0.22, 0.70);
    let mut s = (center_seconds - half_w).max(lo_b);
    let mut e = (center_seconds + half_w).min(hi_b);

    if !curve.is_empty() && target_rpm > 50.0 {
        let max_dev = target_rpm * 0.14;
        // Shrink inward if RPM drifts > 14% from target inside the window
        let mut cur_s = center_seconds;
        while cur_s > s {
            let nxt = (cur_s - 0.04).max(s);
            if (curve.rpm_at(nxt) - target_rpm).abs() > max_dev {
                break;
            }
            cur_s = nxt;
        }
        let mut cur_e = center_seconds;
        while cur_e < e {
            let nxt = (cur_e + 0.04).min(e);
            if (curve.rpm_at(nxt) - target_rpm).abs() > max_dev {
                break;
            }
            cur_e = nxt;
        }
        s = cur_s;
        e = cur_e;
    }

    let min_w = 0.28f64.min(hi_b - lo_b);
    if e - s < min_w {
        let need = min_w - (e - s);
        s = (s - 0.5 * need).max(lo_b);
        e = (e + 0.5 * need).min(hi_b);
        if e - s < min_w {
            if s <= lo_b + 1e-4 {
                e = (s + min_w).min(hi_b);
            } else {
                s = (e - min_w).max(lo_b);
            }
        }
    }
    (s, e)
}

pub fn find_best_crossing_time(curve: &RpmCurve, target_rpm: f64, trim_start: f64, trim_end: f64) -> f64 {
    let n = curve.points.len();
    if n == 0 {
        return trim_start;
    }
    let mut best_t = curve.points[0].time_seconds;
    let mut best_score = f64::INFINITY;

    for i in 0..n {
        let p = &curve.points[i];
        if p.time_seconds < trim_start || p.time_seconds > trim_end {
            continue;
        }
        let err = (p.rpm - target_rpm).abs();
        let slope = if i > 0 && i + 1 < n {
            let dt = (curve.points[i + 1].time_seconds - curve.points[i - 1].time_seconds).max(1e-3);
            ((curve.points[i + 1].rpm - curve.points[i - 1].rpm) / dt).abs()
        } else {
            0.0
        };
        let score = err + (1.0 - p.confidence.clamp(0.0, 1.0)) * 400.0 + slope.min(4000.0) * 0.045;
        if score < best_score {
            best_score = score;
            best_t = p.time_seconds;
        }
    }
    best_t
}

pub fn auto_pick_sweep_targets(
    curve: &RpmCurve,
    eng: &EngineConfig,
    duration_seconds: f64,
    count: usize,
    loop_duration_ms: u32,
) -> Vec<SweepTargetItem> {
    if curve.is_empty() || duration_seconds <= 0.1 || count == 0 {
        return Vec::new();
    }
    let lo_t = 0.08f64.min(duration_seconds * 0.1);
    let hi_t = (duration_seconds - 0.08).max(lo_t + 0.05);
    let mut valid_rpms: Vec<f64> = curve
        .points
        .iter()
        .filter(|p| p.time_seconds >= lo_t && p.time_seconds <= hi_t && p.confidence >= 0.30 && p.rpm > 100.0)
        .map(|p| p.rpm)
        .collect();
    if valid_rpms.is_empty() {
        valid_rpms = curve.points.iter().filter(|p| p.rpm > 100.0).map(|p| p.rpm).collect();
    }
    if valid_rpms.is_empty() {
        return Vec::new();
    }
    valid_rpms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p05 = valid_rpms[(0.05 * (valid_rpms.len() - 1) as f64).round() as usize];
    let p95 = valid_rpms[(0.95 * (valid_rpms.len() - 1) as f64).round() as usize];
    let (r_min, r_max) = if p95 >= p05 + 100.0 {
        (p05, p95)
    } else {
        (valid_rpms[0], *valid_rpms.last().unwrap())
    };

    let mut targets = Vec::with_capacity(count);
    for i in 0..count {
        let r_raw = if count == 1 {
            0.5 * (r_min + r_max)
        } else {
            r_min + (i as f64 / (count - 1) as f64) * (r_max - r_min)
        };
        let rpm_clean = ((r_raw / 50.0).round() * 50.0).max(100.0);
        let center_t = find_best_crossing_time(curve, rpm_clean, 0.0, duration_seconds);
        let (s_t, e_t) = select_sweep_source_window(
            curve,
            rpm_clean,
            center_t,
            duration_seconds,
            loop_duration_ms as f64 / 1000.0,
        );
        let cat = if i == 0 && rpm_clean <= eng.idle_rpm + 350.0 {
            "Idle"
        } else {
            "On-load"
        };
        targets.push(SweepTargetItem {
            target_rpm: rpm_clean,
            center_seconds: center_t,
            start_seconds: s_t,
            end_seconds: e_t,
            duration_ms: loop_duration_ms,
            category: cat.to_string(),
        });
    }
    targets
}

pub fn flatten_sweep_pitch(
    mono: &[f32],
    sample_rate: u32,
    start_seconds: f64,
    end_seconds: f64,
    curve: &RpmCurve,
    target_rpm: f64,
    level_env: bool,
) -> FlattenedSlice {
    let n_total = mono.len();
    if n_total < 64 || sample_rate == 0 {
        return FlattenedSlice {
            mono: mono.to_vec(),
            sample_rate,
            target_rpm,
            max_warp_percent: 0.0,
            was_flattened: false,
        };
    }
    let i0 = ((start_seconds * sample_rate as f64).round() as usize).min(n_total - 32);
    let i1 = ((end_seconds * sample_rate as f64).round() as usize).clamp(i0 + 32, n_total);
    let raw = &mono[i0..i1];
    let n_in = raw.len();

    if curve.is_empty() || target_rpm <= 50.0 {
        let out = if level_env { level_rms_envelope(raw, sample_rate, 90.0) } else { raw.to_vec() };
        return FlattenedSlice {
            mono: out,
            sample_rate,
            target_rpm,
            max_warp_percent: 0.0,
            was_flattened: false,
        };
    }

    let rpm_in: Vec<f64> = (0..n_in)
        .map(|k| curve.rpm_at((i0 + k) as f64 / sample_rate as f64))
        .collect();
    let rpm_sm = fast_gaussian_smooth_1d(&rpm_in, (0.04 * sample_rate as f64).max(4.0));

    let max_warp_ratio = 1.6;
    let min_ratio = 1.0 / max_warp_ratio;
    let mut ratio = Vec::with_capacity(n_in);
    let mut max_warp_pct = 0.0f64;
    for &r in &rpm_sm {
        let rt = (r.max(50.0) / target_rpm).clamp(min_ratio, max_warp_ratio);
        max_warp_pct = max_warp_pct.max((rt - 1.0).abs() * 100.0);
        ratio.push(rt);
    }

    if max_warp_pct < 0.3 {
        let out = if level_env { level_rms_envelope(raw, sample_rate, 90.0) } else { raw.to_vec() };
        return FlattenedSlice {
            mono: out,
            sample_rate,
            target_rpm,
            max_warp_percent: max_warp_pct,
            was_flattened: false,
        };
    }

    let mut du = vec![0.0f64; n_in];
    for k in 1..n_in {
        du[k] = du[k - 1] + 0.5 * (ratio[k - 1] + ratio[k]);
    }
    let n_out = (du[n_in - 1].floor() as usize + 1).max(32);
    let mut warped = Vec::with_capacity(n_out);
    let mut src_k = 0usize;
    for u in 0..n_out {
        let uf = u as f64;
        while src_k + 1 < n_in && du[src_k + 1] < uf {
            src_k += 1;
        }
        let pos = if src_k + 1 < n_in {
            let span = (du[src_k + 1] - du[src_k]).max(1e-9);
            src_k as f64 + ((uf - du[src_k]) / span).clamp(0.0, 1.0)
        } else {
            (n_in - 1) as f64
        };
        let idx = pos.floor() as isize;
        let frac = pos - idx as f64;
        let k0 = (idx - 1).clamp(0, n_in as isize - 1) as usize;
        let k1 = idx.clamp(0, n_in as isize - 1) as usize;
        let k2 = (idx + 1).clamp(0, n_in as isize - 1) as usize;
        let k3 = (idx + 2).clamp(0, n_in as isize - 1) as usize;
        let v = catmull_rom(raw[k0] as f64, raw[k1] as f64, raw[k2] as f64, raw[k3] as f64, frac);
        warped.push(if v.is_finite() { v as f32 } else { 0.0 });
    }

    let final_mono = if level_env {
        level_rms_envelope(&warped, sample_rate, 90.0)
    } else {
        warped
    };

    FlattenedSlice {
        mono: final_mono,
        sample_rate,
        target_rpm,
        max_warp_percent: max_warp_pct,
        was_flattened: true,
    }
}
