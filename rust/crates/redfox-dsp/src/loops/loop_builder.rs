//! High-level loop builder with decoupled natural-pitch extraction, loudness, EQ, and rayon parallelism.

use rayon::prelude::*;

use crate::audio::filters::{apply_audio_filters, AudioFilterSettings};
use crate::audio::loudness::{apply_gain_and_pan, compute_loudness_gain_db};
use crate::loops::pitch_flatten::{flatten_sweep_pitch, select_sweep_source_window};
use crate::loops::resynthesis::{resynthesize_engine_loop, standard_circular_loop};
use crate::loops::seam_metrics::SeamMetrics;
use crate::project::{
    CrossfadeSettings, EngineConfig, LoopDefinition, LoudnessSettings, RpmCurve, SweepTargetItem, new_id,
};

#[derive(Debug, Clone)]
pub struct BuiltLoop {
    /// Interleaved float32 audio (mono or stereo).
    pub samples: Vec<f32>,
    pub channels: u16,
    pub sample_rate: u32,
    pub metrics: SeamMetrics,
    pub cycle_period_samples: f64,
    pub synthesis_method: String,
    pub max_warp_percent: f64,
}

impl BuiltLoop {
    pub fn num_frames(&self) -> usize {
        if self.channels == 0 {
            0
        } else {
            self.samples.len() / self.channels as usize
        }
    }
}

pub fn create_sweep_loop_definition(
    recording_id: &str,
    recording_stem: &str,
    tgt: &SweepTargetItem,
    refine_mode: &str,
    natural_drift: f64,
    noise_texture: f64,
    growl_amount: f64,
) -> LoopDefinition {
    LoopDefinition {
        id: new_id("loop"),
        name: format!("{}_{}rpm", recording_stem, tgt.target_rpm.round() as i64),
        segment_id: String::new(),
        recording_id: recording_id.to_string(),
        target_rpm: tgt.target_rpm,
        measured_rpm: tgt.target_rpm,
        source_center_seconds: tgt.center_seconds,
        source_start_seconds: tgt.start_seconds,
        source_end_seconds: tgt.end_seconds,
        loop_start_sample: 0,
        loop_end_sample: 0,
        crossfade: CrossfadeSettings::default(),
        target_duration_seconds: (tgt.duration_ms as f64 / 1000.0).max(0.25),
        pitch_flatten: true,
        level_envelope: true,
        is_imported_steady: false,
        imported_file_path: String::new(),
        mode: refine_mode.to_string(),
        natural_drift,
        noise_texture,
        growl_amount,
        gain_db: 0.0,
        pan: 0.0,
        category: tgt.category.clone(),
        loudness: LoudnessSettings::default(),
    }
}

pub fn build_sweep_seamless_loop(
    full_mono: &[f32],
    sample_rate: u32,
    curve: &RpmCurve,
    lp: &LoopDefinition,
    eng: &EngineConfig,
    filter_cfg: Option<&AudioFilterSettings>,
) -> BuiltLoop {
    let dur = full_mono.len() as f64 / sample_rate.max(1) as f64;
    let (s_sec, e_sec) = if lp.source_end_seconds > lp.source_start_seconds + 0.05 {
        (lp.source_start_seconds, lp.source_end_seconds)
    } else {
        let c = if lp.source_center_seconds > 0.0 {
            lp.source_center_seconds
        } else {
            dur * 0.5
        };
        select_sweep_source_window(curve, lp.target_rpm, c, dur, lp.target_duration_seconds)
    };

    let center_t = 0.5 * (s_sec + e_sec);
    let mut slice_rpm = if !curve.is_empty() {
        curve.rpm_at(center_t)
    } else {
        lp.target_rpm
    };
    if slice_rpm <= 50.0 {
        slice_rpm = lp.target_rpm;
    }

    // Decoupled user-assigned RPM label preserves natural slice pitch; synthetic Idle transposes cleanly.
    let rel_diff = (slice_rpm - lp.target_rpm).abs() / lp.target_rpm.max(1.0);
    let is_synth_idle = lp.category.to_lowercase().contains("idle") && lp.target_rpm < slice_rpm * 0.85;
    let (flatten_rpm, synth_rpm) = if is_synth_idle {
        (slice_rpm, lp.target_rpm)
    } else if rel_diff > 0.12 {
        (slice_rpm, slice_rpm)
    } else {
        (lp.target_rpm, lp.target_rpm)
    };

    let (src_mono, max_warp) = if lp.pitch_flatten && !curve.is_empty() {
        let fl = flatten_sweep_pitch(full_mono, sample_rate, s_sec, e_sec, curve, flatten_rpm, lp.level_envelope);
        (fl.mono, fl.max_warp_percent)
    } else {
        let i0 = ((s_sec * sample_rate as f64).round() as usize).min(full_mono.len().saturating_sub(64));
        let i1 = ((e_sec * sample_rate as f64).round() as usize).clamp(i0 + 64, full_mono.len());
        (full_mono[i0..i1].to_vec(), 0.0)
    };

    let res = match lp.mode.as_str() {
        "standard" | "granular" | "concatenative" => standard_circular_loop(
            &src_mono,
            sample_rate,
            synth_rpm,
            lp.target_duration_seconds.max(0.25),
            eng.strokes,
        ),
        "harmonic" => resynthesize_engine_loop(
            &src_mono,
            sample_rate,
            synth_rpm,
            lp.target_duration_seconds.max(0.25),
            eng.cylinders,
            eng.strokes,
            false,
            lp.natural_drift,
            lp.noise_texture,
            lp.growl_amount,
            Some(flatten_rpm),
        ),
        _ => resynthesize_engine_loop(
            &src_mono,
            sample_rate,
            synth_rpm,
            lp.target_duration_seconds.max(0.25),
            eng.cylinders,
            eng.strokes,
            true,
            lp.natural_drift,
            lp.noise_texture,
            lp.growl_amount,
            Some(flatten_rpm),
        ),
    };

    let mut audio = res.mono;
    if let Some(fcfg) = filter_cfg {
        if fcfg.is_active() {
            audio = apply_audio_filters(&audio, 1, sample_rate, fcfg, true);
        }
    }

    let mut total_gain_db = lp.gain_db;
    if lp.loudness.applied {
        total_gain_db += compute_loudness_gain_db(&audio, &lp.loudness.mode, lp.loudness.target_dbfs);
    }
    if total_gain_db.abs() > 0.01 {
        audio = apply_gain_and_pan(&audio, 1, total_gain_db, lp.pan);
    }

    BuiltLoop {
        samples: audio,
        channels: 1,
        sample_rate,
        metrics: res.metrics,
        cycle_period_samples: res.cycle_period_samples,
        synthesis_method: res.method,
        max_warp_percent: max_warp,
    }
}

/// Extract all targets in parallel using rayon while preserving exact target order (`01..N`).
pub fn extract_all_loops_parallel(
    full_mono: &[f32],
    sample_rate: u32,
    curve: &RpmCurve,
    recording_id: &str,
    recording_stem: &str,
    targets: &[SweepTargetItem],
    eng: &EngineConfig,
    refine_mode: &str,
    natural_drift: f64,
    noise_texture: f64,
    growl_amount: f64,
    filter_cfg: Option<&AudioFilterSettings>,
) -> Vec<(LoopDefinition, BuiltLoop, BuiltLoop)> {
    targets
        .par_iter()
        .map(|tgt| {
            let mut lp = create_sweep_loop_definition(
                recording_id,
                recording_stem,
                tgt,
                refine_mode,
                natural_drift,
                noise_texture,
                growl_amount,
            );
            let raw = build_sweep_seamless_loop(full_mono, sample_rate, curve, &lp, eng, None);
            let active = match filter_cfg {
                Some(fc) if fc.is_active() => {
                    let mut c = raw.clone();
                    c.samples = apply_audio_filters(&raw.samples, raw.channels, raw.sample_rate, fc, true);
                    c
                }
                _ => raw.clone(),
            };
            lp.loop_start_sample = 0;
            lp.loop_end_sample = active.num_frames();
            (lp, raw, active)
        })
        .collect()
}
