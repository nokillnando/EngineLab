//! Fast Catmull-Rom cubic Hermite resampler for sample-rate conversion & periodic loop resampling.

#[inline]
pub fn catmull_rom(y0: f64, y1: f64, y2: f64, y3: f64, t: f64) -> f64 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * y1)
        + (-y0 + y2) * t
        + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * t2
        + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * t3)
}

pub fn resample_periodic(mono: &[f32], target_len: usize) -> Vec<f32> {
    let n = mono.len();
    if n == 0 || target_len == 0 {
        return Vec::new();
    }
    if n == target_len {
        return mono.to_vec();
    }
    let mut out = Vec::with_capacity(target_len);
    let scale = n as f64 / target_len as f64;
    for i in 0..target_len {
        let pos = i as f64 * scale;
        let idx = pos.floor() as isize;
        let frac = pos - idx as f64;
        let i0 = (idx - 1).rem_euclid(n as isize) as usize;
        let i1 = idx.rem_euclid(n as isize) as usize;
        let i2 = (idx + 1).rem_euclid(n as isize) as usize;
        let i3 = (idx + 2).rem_euclid(n as isize) as usize;
        let v = catmull_rom(
            mono[i0] as f64,
            mono[i1] as f64,
            mono[i2] as f64,
            mono[i3] as f64,
            frac,
        );
        out.push(v as f32);
    }
    out
}

pub fn resample_interleaved(samples: &[f32], channels: u16, src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if src_sr == dst_sr || src_sr == 0 || dst_sr == 0 || samples.is_empty() {
        return samples.to_vec();
    }
    let ch = channels.max(1) as usize;
    let n_in = samples.len() / ch;
    let n_out = ((n_in as f64 * dst_sr as f64) / src_sr as f64).round().max(1.0) as usize;
    let ratio = src_sr as f64 / dst_sr as f64;
    let mut out = vec![0.0f32; n_out * ch];
    for i in 0..n_out {
        let pos = i as f64 * ratio;
        let idx = pos.floor() as isize;
        let frac = pos - idx as f64;
        let i0 = (idx - 1).clamp(0, n_in as isize - 1) as usize;
        let i1 = idx.clamp(0, n_in as isize - 1) as usize;
        let i2 = (idx + 1).clamp(0, n_in as isize - 1) as usize;
        let i3 = (idx + 2).clamp(0, n_in as isize - 1) as usize;
        for c in 0..ch {
            let v = catmull_rom(
                samples[i0 * ch + c] as f64,
                samples[i1 * ch + c] as f64,
                samples[i2 * ch + c] as f64,
                samples[i3 * ch + c] as f64,
                frac,
            );
            out[i * ch + c] = v as f32;
        }
    }
    out
}
