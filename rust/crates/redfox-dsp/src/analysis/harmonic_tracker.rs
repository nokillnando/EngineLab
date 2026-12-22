//! Linear-amplitude harmonic summation + velocity-ratchet banded Viterbi fundamental tracker.

use rayon::prelude::*;

use crate::analysis::stft::StftResult;

#[derive(Debug, Clone)]
pub struct HarmonicTrackResult {
    pub freqs_hz: Vec<f64>,
    pub scores: Vec<f64>,
    pub consistency: Vec<f64>,
    pub prominence_db: Vec<f64>,
}

fn median_1d_slice(buf: &[f32], scratch: &mut Vec<f32>) -> f32 {
    scratch.clear();
    scratch.extend_from_slice(buf);
    let mid = scratch.len() / 2;
    scratch.select_nth_unstable_by(mid, |a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    scratch[mid]
}

fn median_filter_1d_f64(data: &[f64], k: usize) -> Vec<f64> {
    let n = data.len();
    if n < 3 || k < 3 {
        return data.to_vec();
    }
    let half = k / 2;
    let mut out = vec![0.0; n];
    let mut win = Vec::with_capacity(k);
    for i in 0..n {
        win.clear();
        for d in -(half as isize)..=(half as isize) {
            let idx = (i as isize + d).clamp(0, n as isize - 1) as usize;
            win.push(data[idx]);
        }
        let mid = win.len() / 2;
        win.select_nth_unstable_by(mid, |a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        out[i] = win[mid];
    }
    out
}

fn uniform_filter_1d_f64(data: &[f64], k: usize) -> Vec<f64> {
    let n = data.len();
    if n == 0 || k <= 1 {
        return data.to_vec();
    }
    let half = k / 2;
    let mut out = vec![0.0; n];
    for i in 0..n {
        let mut s = 0.0;
        for d in -(half as isize)..=(half as isize) {
            let idx = (i as isize + d).clamp(0, n as isize - 1) as usize;
            s += data[idx];
        }
        out[i] = s / (2 * half + 1) as f64;
    }
    out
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

#[inline]
fn sample_narrow(mat: &[f32], n_bins: usize, n_frames: usize, t: usize, df: f64, target_f: f64, half_w: f64, max_f: f64) -> f32 {
    let mut best = 0.0f32;
    for &mul in &[-1.0f64, 0.0, 1.0] {
        let pf = target_f + mul * half_w;
        if pf < 0.0 || pf > max_f {
            continue;
        }
        let fi = (pf / df).clamp(0.0, (n_bins - 1) as f64 - 1e-5);
        let i0 = fi.floor() as usize;
        let frac = (fi - i0 as f64) as f32;
        let v = mat[i0 * n_frames + t] * (1.0 - frac) + mat[(i0 + 1) * n_frames + t] * frac;
        if v > best {
            best = v;
        }
    }
    best
}

fn compute_harmonic_score_matrix(
    stft: &StftResult,
    f0_grid: &[f64],
    num_harmonics: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n_frames = stft.n_frames;
    let n_grid = f0_grid.len();
    if stft.n_freqs < 2 || n_frames == 0 || n_grid == 0 {
        return (
            vec![0.0; n_grid * n_frames],
            vec![0.0; n_grid * n_frames],
            vec![0.0; n_grid * n_frames],
        );
    }

    let df = stft.freqs[1] - stft.freqs[0];
    let max_eval_f = (stft.freqs[stft.n_freqs - 1] - df * 2.0).min(2800.0);
    let max_bin = (((max_eval_f + 200.0) / df.max(1e-6)).ceil() as usize + 16).min(stft.n_freqs);
    let max_sub_f = stft.freqs[max_bin - 1] - df;

    // Build frequency-sliced amplitude salience & dB salience in parallel per frame
    let mut amp_sal = vec![0.0f32; max_bin * n_frames];
    let mut db_sal = vec![0.0f32; max_bin * n_frames];

    let cols: Vec<(Vec<f32>, Vec<f32>)> = (0..n_frames)
        .into_par_iter()
        .map(|t| {
            let mut peak = 1e-8f32;
            for f in 0..stft.n_freqs {
                let m = stft.magnitude[f * n_frames + t];
                if m > peak {
                    peak = m;
                }
            }
            let inv_p = 1.0 / peak;
            let norm_col: Vec<f32> = (0..max_bin)
                .map(|f| stft.magnitude[f * n_frames + t] * inv_p)
                .collect();
            let db_col: Vec<f32> = (0..max_bin).map(|f| stft.db[f * n_frames + t]).collect();

            let mut a_out = vec![0.0f32; max_bin];
            let mut d_out = vec![0.0f32; max_bin];
            let mut scratch = Vec::with_capacity(15);
            let half = 7isize;
            for f in 0..max_bin {
                let lo = (f as isize - half).max(0) as usize;
                let hi = (f as isize + half + 1).min(max_bin as isize) as usize;
                let med_a = median_1d_slice(&norm_col[lo..hi], &mut scratch);
                let med_d = median_1d_slice(&db_col[lo..hi], &mut scratch);
                a_out[f] = (norm_col[f] - med_a).max(0.0).powf(0.75);
                d_out[f] = (db_col[f] - med_d).max(0.0);
            }
            (a_out, d_out)
        })
        .collect();

    for (t, (a_col, d_col)) in cols.into_iter().enumerate() {
        for f in 0..max_bin {
            amp_sal[f * n_frames + t] = a_col[f];
            db_sal[f * n_frames + t] = d_col[f];
        }
    }

    let base_w: [f32; 8] = [1.05, 1.00, 0.85, 0.70, 0.55, 0.42, 0.32, 0.24];
    let h_count = num_harmonics.min(base_w.len());

    // Score each grid candidate across all frames in parallel
    let rows: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = f0_grid
        .par_iter()
        .map(|&f0| {
            let mut sc = vec![0.0f32; n_frames];
            let mut co = vec![0.0f32; n_frames];
            let mut pr = vec![0.0f32; n_frames];
            let f15 = f0 * 1.5;
            let f25 = f0 * 2.5;
            let hw15 = (0.14 * f0).min((df * 0.4).max(f15 * 0.010));
            let hw25 = (0.14 * f0).min((df * 0.4).max(f25 * 0.010));
            let check_oct = f25 < max_eval_f;

            for t in 0..n_frames {
                let mut pos_s = 0.0f32;
                let mut active = 0.0f32;
                let mut possible = 0.0f32;
                let mut odd_a = 0.0f32;
                let mut even_a = 0.0f32;
                let mut h1 = 0.0f32;
                let mut h2 = 0.0f32;
                let mut h3 = 0.0f32;
                let mut prom_s = 0.0f32;

                for h in 1..=h_count {
                    let tf = f0 * h as f64;
                    if tf >= max_eval_f {
                        break;
                    }
                    let hw = (0.20 * f0).min((df * 0.55).max(tf * 0.012));
                    let ha = sample_narrow(&amp_sal, max_bin, n_frames, t, df, tf, hw, max_sub_f);
                    let hd = sample_narrow(&db_sal, max_bin, n_frames, t, df, tf, hw, max_sub_f);
                    pos_s += base_w[h - 1] * ha;
                    possible += 1.0;
                    if hd >= 5.5 {
                        active += 1.0;
                    }
                    prom_s += hd;
                    if h == 1 { h1 = ha; }
                    else if h == 2 { h2 = ha; }
                    else if h == 3 { h3 = ha; }
                    if h % 2 == 1 { odd_a += ha; } else { even_a += ha; }
                }

                let oct_pen = if check_oct {
                    let s15 = sample_narrow(&amp_sal, max_bin, n_frames, t, df, f15, hw15, max_sub_f);
                    let s25 = sample_narrow(&amp_sal, max_bin, n_frames, t, df, f25, hw25, max_sub_f);
                    s15.min(s25)
                } else {
                    0.0
                };

                let denom = possible.max(1.0);
                let cons = active / denom;
                let odd_ratio = odd_a / (odd_a + even_a).max(1e-6);
                let sub2 = (0.20 + 1.55 * odd_ratio).clamp(0.20, 1.10);
                let sub3_ratio = (h1 + h2) / (h1 + h2 + h3).max(1e-6);
                let sub3 = (0.18 + 1.65 * sub3_ratio).clamp(0.18, 1.05);

                let comb = (pos_s - 0.55 * oct_pen).max(0.0);
                sc[t] = comb * sub2 * sub3 * (0.50 + 0.50 * cons);
                co[t] = cons;
                pr[t] = prom_s / denom;
            }
            (sc, co, pr)
        })
        .collect();

    let mut score_mat = vec![0.0f32; n_grid * n_frames];
    let mut cons_mat = vec![0.0f32; n_grid * n_frames];
    let mut prom_mat = vec![0.0f32; n_grid * n_frames];
    for (g, (s, c, p)) in rows.into_iter().enumerate() {
        let base = g * n_frames;
        score_mat[base..base + n_frames].copy_from_slice(&s);
        cons_mat[base..base + n_frames].copy_from_slice(&c);
        prom_mat[base..base + n_frames].copy_from_slice(&p);
    }
    (score_mat, cons_mat, prom_mat)
}

fn estimate_logf_velocity(stft: &StftResult) -> (Vec<f64>, Vec<f64>) {
    let n_f = stft.n_freqs;
    let n_t = stft.n_frames;
    if n_f < 8 || n_t < 6 {
        return (vec![0.0; n_t], vec![0.0; n_t]);
    }
    let f_lo = 45.0f64;
    let f_hi = (stft.freqs[n_f - 1] * 0.90).min(2600.0);
    if f_hi <= f_lo * 1.5 {
        return (vec![0.0; n_t], vec![0.0; n_t]);
    }
    let bins_per_oct = 60.0;
    let n_bins = ((f_hi / f_lo).log2() * bins_per_oct).round().max(32.0) as usize;
    let df = stft.freqs[1] - stft.freqs[0];

    let f_grid: Vec<f64> = (0..n_bins)
        .map(|i| {
            let u = i as f64 / (n_bins - 1) as f64;
            2.0f64.powf(f_lo.log2() + u * (f_hi.log2() - f_lo.log2()))
        })
        .collect();

    // Unit-normalized log-spectrum per frame
    let frame_cols: Vec<(Vec<f64>, f32)> = (0..n_t)
        .into_par_iter()
        .map(|t| {
            let mut max_m = 1e-8f32;
            for f in 0..n_f {
                let m = stft.magnitude[f * n_t + t];
                if m > max_m {
                    max_m = m;
                }
            }
            let mut l_norm = vec![0.0f32; n_bins];
            for b in 0..n_bins {
                let fi = (f_grid[b] / df).clamp(0.0, (n_f - 1) as f64 - 1e-4);
                let i0 = fi.floor() as usize;
                let frac = (fi - i0 as f64) as f32;
                let v = stft.magnitude[i0 * n_t + t] * (1.0 - frac)
                    + stft.magnitude[(i0 + 1) * n_t + t] * frac;
                l_norm[b] = v / max_m;
            }
            let mut scratch = Vec::with_capacity(11);
            let mut sal = vec![0.0f64; n_bins];
            let mut mean = 0.0;
            for b in 0..n_bins {
                let lo = b.saturating_sub(5);
                let hi = (b + 6).min(n_bins);
                let med = median_1d_slice(&l_norm[lo..hi], &mut scratch);
                let s = ((l_norm[b] - med).max(0.0) as f64).powf(0.70);
                sal[b] = s;
                mean += s;
            }
            mean /= n_bins as f64;
            let mut norm_sq = 1e-12;
            for s in &mut sal {
                *s -= mean;
                norm_sq += *s * *s;
            }
            let inv_norm = 1.0 / norm_sq.sqrt();
            for s in &mut sal {
                *s *= inv_norm;
            }
            (sal, max_m)
        })
        .collect();

    let energies: Vec<f64> = frame_cols.iter().map(|(_, e)| *e as f64).collect();
    let energy_floor = (percentile_f64(&energies, 90.0) * 0.03).max(1e-6);

    let step = (n_t / 10).clamp(1, 4);
    let max_shift: isize = 10;
    let n_shifts = (2 * max_shift + 1) as usize;
    let mut vel = vec![0.0f64; n_t];
    let mut conf = vec![0.0f64; n_t];

    let n_pairs = n_t.saturating_sub(step);
    let pair_res: Vec<(f64, f64)> = (0..n_pairs)
        .into_par_iter()
        .map(|t| {
            if energies[t] < energy_floor || energies[t + step] < energy_floor {
                return (0.0, 0.0);
            }
            let a = &frame_cols[t].0;
            let b = &frame_cols[t + step].0;
            let mut corrs = vec![0.0f64; n_shifts];
            let mut bi = 0usize;
            let mut best_c = f64::NEG_INFINITY;
            for (k, sh) in (-max_shift..=max_shift).enumerate() {
                let c: f64 = if sh == 0 {
                    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
                } else if sh > 0 {
                    let s = sh as usize;
                    a[..n_bins - s].iter().zip(&b[s..]).map(|(&x, &y)| x * y).sum()
                } else {
                    let s = (-sh) as usize;
                    a[s..].iter().zip(&b[..n_bins - s]).map(|(&x, &y)| x * y).sum()
                };
                corrs[k] = c;
                if c > best_c {
                    best_c = c;
                    bi = k;
                }
            }
            let c_best = best_c.max(0.0);
            if c_best < 0.20 {
                return (0.0, 0.0);
            }
            let mut sh_best = (bi as isize - max_shift) as f64;
            if bi > 0 && bi + 1 < n_shifts {
                let (y0, y1, y2) = (corrs[bi - 1], corrs[bi], corrs[bi + 1]);
                let denom = y0 - 2.0 * y1 + y2;
                if denom.abs() > 1e-9 {
                    sh_best += (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5);
                }
            }
            ((sh_best / bins_per_oct) / step as f64, c_best)
        })
        .collect();

    let half_s = step / 2;
    for (t, (v, c)) in pair_res.into_iter().enumerate() {
        vel[t + half_s] = v;
        conf[t + half_s] = c;
    }
    if n_t > step {
        for i in 0..half_s {
            vel[i] = vel[half_s];
        }
        let tail = n_t - step + half_s;
        let fill = vel[tail.saturating_sub(1)];
        for i in tail..n_t {
            vel[i] = fill;
        }
    }
    let med_k = if n_t >= 7 { 7 } else if n_t % 2 == 1 { n_t } else { n_t.saturating_sub(1) };
    if med_k >= 3 {
        vel = median_filter_1d_f64(&vel, med_k);
    }
    (vel, conf)
}

fn maybe_promote_octave_up(freqs_hz: &mut [f64], rel_mat: &[f64], n_grid: usize, n_frames: usize, log_grid: &[f64]) {
    if n_frames < 12 || n_grid < 10 {
        return;
    }
    let log_cur: Vec<f64> = freqs_hz.iter().map(|&f| f.max(5.0).log2()).collect();
    let in_b = log_cur
        .iter()
        .filter(|&&l| l + 1.0 >= log_grid[0] - 0.08 && l + 1.0 <= log_grid[n_grid - 1] + 0.08)
        .count() as f64
        / n_frames as f64;
    if in_b < 0.85 {
        return;
    }
    let dlog = (log_grid[1] - log_grid[0]).max(1e-4);
    let rad = ((0.06 / dlog).round() as usize).max(2);
    let step = (n_frames / 120).max(1);
    let sample_t: Vec<usize> = (0..n_frames).step_by(step).collect();
    let mut order_low = sample_t.clone();
    order_low.sort_by(|&a, &b| log_cur[a].partial_cmp(&log_cur[b]).unwrap_or(std::cmp::Ordering::Equal));
    let low_t = &order_low[..(sample_t.len() / 3).max(3).min(order_low.len())];

    let eval = |shift: f64, ts: &[usize]| -> f64 {
        let mut vals = Vec::with_capacity(ts.len());
        for &ti in ts {
            let gi = (((log_cur[ti] + shift - log_grid[0]) / dlog).round() as isize)
                .clamp(0, n_grid as isize - 1) as usize;
            let lo = gi.saturating_sub(rad);
            let hi = (gi + rad + 1).min(n_grid);
            let mut m = 0.0f64;
            for g in lo..hi {
                m = m.max(rel_mat[g * n_frames + ti]);
            }
            vals.push(m);
        }
        let mean_sq = vals.iter().map(|&v| v.max(0.0).sqrt()).sum::<f64>() / vals.len().max(1) as f64;
        mean_sq + 0.35 * percentile_f64(&vals, 25.0)
    };

    let sc_cur_all = eval(0.0, &sample_t);
    let sc_up_all = eval(1.0, &sample_t);
    let sc_cur_low = eval(0.0, low_t);
    let sc_up_low = eval(1.0, low_t);
    if sc_up_low > sc_cur_low * 1.30 && sc_up_all > sc_cur_all * 0.60 {
        for f in freqs_hz.iter_mut() {
            *f *= 2.0;
        }
    }
}

pub fn track_harmonic_fundamental(
    stft: &StftResult,
    min_freq_hz: f64,
    max_freq_hz: f64,
    max_freq_rate_hz_per_s: f64,
    direction: &str,
    num_grid_points: usize,
) -> HarmonicTrackResult {
    let n_frames = stft.n_frames;
    if n_frames == 0 {
        return HarmonicTrackResult {
            freqs_hz: Vec::new(),
            scores: Vec::new(),
            consistency: Vec::new(),
            prominence_db: Vec::new(),
        };
    }

    let n_grid = num_grid_points.max(32);
    let lo_f = min_freq_hz.max(5.0);
    let hi_f = max_freq_hz.max(lo_f + 5.0);
    let log_lo = lo_f.log2();
    let log_hi = hi_f.log2();
    let log_grid: Vec<f64> = (0..n_grid)
        .map(|i| log_lo + (i as f64 / (n_grid - 1) as f64) * (log_hi - log_lo))
        .collect();
    let f0_grid: Vec<f64> = log_grid.iter().map(|&l| 2.0f64.powf(l)).collect();

    let (score_mat, cons_mat, prom_mat) = compute_harmonic_score_matrix(stft, &f0_grid, 6);

    let mut frame_max = vec![1e-4f64; n_frames];
    for t in 0..n_frames {
        let mut m = 1e-4f64;
        for g in 0..n_grid {
            let v = score_mat[g * n_frames + t] as f64;
            if v > m {
                m = v;
            }
        }
        frame_max[t] = m;
    }
    let global_ref = percentile_f64(&frame_max, 90.0).max(1e-4);

    let mut rel_mat = vec![0.0f64; n_grid * n_frames];
    let mut emit_mat = vec![0.0f64; n_grid * n_frames];
    for t in 0..n_frames {
        let eg = (frame_max[t] / (0.20 * global_ref)).clamp(0.15, 1.0);
        let inv_fm = 1.0 / frame_max[t];
        for g in 0..n_grid {
            let r = (score_mat[g * n_frames + t] as f64 * inv_fm) * eg;
            rel_mat[g * n_frames + t] = r;
            emit_mat[g * n_frames + t] = if r >= 0.18 {
                r
            } else {
                r - 2.0 * (0.18 - r) / 0.18
            };
        }
    }

    let (vel, vconf) = estimate_logf_velocity(stft);
    let sm_k = n_frames.min(15);
    let vel_sm = if sm_k >= 3 { uniform_filter_1d_f64(&vel, sm_k) } else { vel };
    let conf_sm = if sm_k >= 3 { uniform_filter_1d_f64(&vconf, sm_k) } else { vconf };

    let dt = if n_frames > 1 {
        let mut diffs: Vec<f64> = stft.times.windows(2).map(|w| w[1] - w[0]).collect();
        diffs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        diffs[diffs.len() / 2].max(1e-4)
    } else {
        0.01
    };
    let max_df = (max_freq_rate_hz_per_s * dt).max(2.2);

    let (order, vel_dir): (Vec<usize>, f64) = if direction == "backward" {
        ((0..n_frames).rev().collect(), -1.0)
    } else {
        ((0..n_frames).collect(), 1.0)
    };

    // Exact banded Viterbi DP
    let dlog_step = (log_grid[1] - log_grid[0]).max(1e-4);
    let band_r = (((0.085 / dlog_step).ceil() as usize) + 1).clamp(4, n_grid - 1);

    let mut dp = vec![-1e12f64; n_grid * n_frames];
    let mut backptr = vec![0u32; n_grid * n_frames];
    for g in 0..n_grid {
        dp[g * n_frames] = emit_mat[g * n_frames + order[0]];
    }

    for step in 1..n_frames {
        let t_cur = order[step];
        let v = vel_dir * vel_sm[t_cur];
        let c = conf_sm[t_cur];
        let use_vel = c >= 0.35 && v.abs() >= 0.0012;
        let w = if use_vel { ((c - 0.30) / 0.35).clamp(0.0, 1.0) } else { 0.0 };
        let forbid_neg = use_vel && v > 0.0 && c >= 0.48 && v >= 0.0015;
        let forbid_pos = use_vel && v < 0.0 && c >= 0.48 && v <= -0.0015;

        for curr in 0..n_grid {
            let p_lo = curr.saturating_sub(band_r);
            let p_hi = (curr + band_r).min(n_grid - 1);
            let mut best_val = -1e18f64;
            let mut best_p = curr;

            for prev in p_lo..=p_hi {
                let sdlog = log_grid[curr] - log_grid[prev];
                let adlog = sdlog.abs();
                let max_lstep = (1.6 * (max_df / (f0_grid[prev].max(15.0) * std::f64::consts::LN_2)))
                    .clamp(0.025, 0.08);
                let mut tcost = if adlog > max_lstep
                    || (forbid_neg && sdlog < -0.0005)
                    || (forbid_pos && sdlog > 0.0005)
                {
                    1e6
                } else {
                    let df_v = (f0_grid[curr] - f0_grid[prev]).abs();
                    let mut cost = 0.25 * (df_v / max_df).powi(2) + 1.80 * (adlog / 0.035).powi(2);
                    if use_vel {
                        let wrong = if v > 0.0 {
                            (0.22 * v - sdlog).max(0.0)
                        } else {
                            (sdlog - 0.22 * v).max(0.0)
                        };
                        cost += (18.0 * w) * (wrong / 0.015).powi(2)
                            + (0.8 * w) * ((sdlog - v) / 0.030).powi(2);
                    }
                    cost
                };
                if !tcost.is_finite() {
                    tcost = 1e6;
                }
                let cand = dp[prev * n_frames + (step - 1)] - tcost;
                if cand > best_val {
                    best_val = cand;
                    best_p = prev;
                }
            }
            dp[curr * n_frames + step] = emit_mat[curr * n_frames + t_cur] + best_val;
            backptr[curr * n_frames + step] = best_p as u32;
        }
    }

    let mut path_ord = vec![0usize; n_frames];
    let mut best_end = 0usize;
    let mut best_end_v = f64::NEG_INFINITY;
    for g in 0..n_grid {
        let v = dp[g * n_frames + (n_frames - 1)];
        if v > best_end_v {
            best_end_v = v;
            best_end = g;
        }
    }
    path_ord[n_frames - 1] = best_end;
    for step in (0..n_frames - 1).rev() {
        path_ord[step] = backptr[path_ord[step + 1] * n_frames + (step + 1)] as usize;
    }

    let mut path = vec![0usize; n_frames];
    for (step, &orig_t) in order.iter().enumerate() {
        path[orig_t] = path_ord[step];
    }

    let mut freqs_out = vec![0.0f64; n_frames];
    let mut scores_out = vec![0.0f64; n_frames];
    let mut cons_out = vec![0.0f64; n_frames];
    let mut prom_out = vec![0.0f64; n_frames];

    for t in 0..n_frames {
        let g = path[t];
        let f_est = if g > 0 && g + 1 < n_grid {
            let y0 = score_mat[(g - 1) * n_frames + t] as f64;
            let y1 = score_mat[g * n_frames + t] as f64;
            let y2 = score_mat[(g + 1) * n_frames + t] as f64;
            let denom = y0 - 2.0 * y1 + y2;
            if denom.abs() > 1e-9 && y1 >= y0 && y1 >= y2 {
                let delta = (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5);
                2.0f64.powf(log_grid[g] + delta * (log_grid[g + 1] - log_grid[g]))
            } else {
                f0_grid[g]
            }
        } else {
            f0_grid[g]
        };
        freqs_out[t] = f_est;
        scores_out[t] = (score_mat[g * n_frames + t] as f64 / global_ref).clamp(0.0, 1.0);
        cons_out[t] = cons_mat[g * n_frames + t] as f64;
        prom_out[t] = prom_mat[g * n_frames + t] as f64;
    }

    maybe_promote_octave_up(&mut freqs_out, &rel_mat, n_grid, n_frames, &log_grid);

    HarmonicTrackResult {
        freqs_hz: freqs_out,
        scores: scores_out,
        consistency: cons_out,
        prominence_db: prom_out,
    }
}
