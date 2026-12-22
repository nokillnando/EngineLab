//! Spectrogram harmonic track extraction for interactive TRACKS mode (click to lock, Shift+Click to stitch).

use crate::analysis::stft::StftResult;

#[derive(Debug, Clone)]
pub struct HarmonicTrackLine {
    pub id: usize,
    pub times: Vec<f64>,
    pub freqs_hz: Vec<f64>,
    pub mean_db: f64,
}

fn find_frame_peaks(
    freqs: &[f64],
    db_col: &[f32],
    min_hz: f64,
    max_hz: f64,
    thresh_db: f32,
    max_peaks: usize,
) -> Vec<(f64, f32)> {
    let n = freqs.len();
    if n < 5 {
        return Vec::new();
    }
    let mut peaks = Vec::new();
    for k in 2..(n - 2) {
        let f = freqs[k];
        if f < min_hz || f > max_hz {
            continue;
        }
        let v = db_col[k];
        if v < thresh_db {
            continue;
        }
        if v >= db_col[k - 1] && v >= db_col[k + 1] && v >= db_col[k - 2] && v >= db_col[k + 2] {
            // Parabolic frequency refinement
            let y0 = db_col[k - 1] as f64;
            let y1 = v as f64;
            let y2 = db_col[k + 1] as f64;
            let denom = y0 - 2.0 * y1 + y2;
            let delta = if denom.abs() > 1e-9 {
                (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5)
            } else {
                0.0
            };
            let df = freqs[1] - freqs[0];
            peaks.push((f + delta * df, v));
        }
    }
    peaks.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    peaks.truncate(max_peaks);
    peaks
}

struct ActiveTrack {
    times: Vec<f64>,
    freqs: Vec<f64>,
    dbs: Vec<f32>,
    missed: usize,
}

pub fn extract_harmonic_tracks(
    stft: &StftResult,
    min_freq_hz: f64,
    max_freq_hz: f64,
    threshold_db: f32,
    max_tracks: usize,
    min_track_frames: usize,
) -> Vec<HarmonicTrackLine> {
    let n_frames = stft.n_frames;
    if n_frames < min_track_frames || stft.n_freqs < 5 {
        return Vec::new();
    }

    let dt = if n_frames > 1 {
        (stft.times[1] - stft.times[0]).max(1e-4)
    } else {
        0.01
    };
    let max_jump_frac = 0.075;
    let max_jump_abs = (220.0 * dt).max(12.0);

    let mut active: Vec<ActiveTrack> = Vec::new();
    let mut finished: Vec<ActiveTrack> = Vec::new();
    let mut db_col = vec![0.0f32; stft.n_freqs];

    for t in 0..n_frames {
        let t_val = stft.times[t];
        for f in 0..stft.n_freqs {
            db_col[f] = stft.db[f * n_frames + t];
        }
        let peaks = find_frame_peaks(&stft.freqs, &db_col, min_freq_hz, max_freq_hz, threshold_db, 14);
        let mut used = vec![false; peaks.len()];
        let mut next_active = Vec::with_capacity(active.len() + peaks.len());

        for mut tr in active.drain(..) {
            let last_f = *tr.freqs.last().unwrap_or(&0.0);
            let vel = if tr.freqs.len() >= 2 {
                tr.freqs[tr.freqs.len() - 1] - tr.freqs[tr.freqs.len() - 2]
            } else {
                0.0
            };
            let pred_f = last_f + 0.6 * vel;
            let tol = max_jump_abs.max(pred_f * max_jump_frac);

            let mut best_k: Option<usize> = None;
            let mut best_d = tol;
            for (k, &(pf, _)) in peaks.iter().enumerate() {
                if used[k] {
                    continue;
                }
                let d = (pf - pred_f).abs();
                if d < best_d {
                    best_d = d;
                    best_k = Some(k);
                }
            }
            if let Some(k) = best_k {
                used[k] = true;
                tr.times.push(t_val);
                tr.freqs.push(peaks[k].0);
                tr.dbs.push(peaks[k].1);
                tr.missed = 0;
                next_active.push(tr);
            } else {
                tr.missed += 1;
                if tr.missed <= 3 {
                    next_active.push(tr);
                } else if tr.times.len() >= min_track_frames {
                    finished.push(tr);
                }
            }
        }

        for (k, &(pf, pdb)) in peaks.iter().enumerate() {
            if !used[k] {
                next_active.push(ActiveTrack {
                    times: vec![t_val],
                    freqs: vec![pf],
                    dbs: vec![pdb],
                    missed: 0,
                });
            }
        }
        active = next_active;
    }

    for tr in active {
        if tr.times.len() >= min_track_frames {
            finished.push(tr);
        }
    }

    let mut scored: Vec<(f64, ActiveTrack, f64)> = finished
        .into_iter()
        .map(|tr| {
            let len_frac = tr.times.len() as f64 / n_frames.max(1) as f64;
            let mean_db = tr.dbs.iter().map(|&d| d as f64).sum::<f64>() / tr.dbs.len().max(1) as f64;
            let strength = len_frac * (mean_db + 60.0).max(1.0);
            (strength, tr, mean_db)
        })
        .collect();
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    scored
        .into_iter()
        .take(max_tracks)
        .enumerate()
        .map(|(i, (_, tr, mean_db))| HarmonicTrackLine {
            id: i + 1,
            times: tr.times,
            freqs_hz: tr.freqs,
            mean_db,
        })
        .collect()
}
