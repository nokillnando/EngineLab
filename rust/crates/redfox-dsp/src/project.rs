//! Project data model 100% schema-compatible with `.rfel.json` files.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::audio::filters::AudioFilterSettings;
use crate::Result;

pub const SCHEMA_VERSION: u32 = 1;
pub const PROJECT_EXTENSION: &str = ".rfel.json";

static ID_COUNTER: AtomicU64 = AtomicU64::new(1);

pub fn new_id(prefix: &str) -> String {
    let n = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    format!("{prefix}_{:x}_{:x}", ts & 0xFFFF_FFFF, n)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineConfig {
    #[serde(default = "default_cylinders")]
    pub cylinders: u32,
    #[serde(default = "default_strokes")]
    pub strokes: u32,
    #[serde(default = "default_idle_rpm")]
    pub idle_rpm: f64,
    #[serde(default = "default_redline_rpm")]
    pub redline_rpm: f64,
    #[serde(default = "default_one_f64")]
    pub harmonic_multiplier: f64,
}

fn default_cylinders() -> u32 { 4 }
fn default_strokes() -> u32 { 4 }
fn default_idle_rpm() -> f64 { 600.0 }
fn default_redline_rpm() -> f64 { 8000.0 }
fn default_one_f64() -> f64 { 1.0 }

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            cylinders: 4,
            strokes: 4,
            idle_rpm: 600.0,
            redline_rpm: 8000.0,
            harmonic_multiplier: 1.0,
        }
    }
}

impl EngineConfig {
    pub fn rpm_per_hz(&self) -> f64 {
        (30.0 * self.strokes.max(2) as f64) / (self.cylinders.max(1) as f64)
    }

    pub fn firing_freq_from_rpm(&self, rpm: f64) -> f64 {
        (rpm * self.cylinders.max(1) as f64) / (30.0 * self.strokes.max(2) as f64)
    }

    pub fn rpm_from_firing_freq(&self, hz: f64) -> f64 {
        hz * self.rpm_per_hz()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpectrogramSettings {
    #[serde(default = "default_fft")]
    pub fft_size: usize,
    #[serde(default = "default_hop")]
    pub hop_size: usize,
    #[serde(default = "default_dyn_db")]
    pub dynamic_range_db: f64,
}

fn default_fft() -> usize { 4096 }
fn default_hop() -> usize { 512 }
fn default_dyn_db() -> f64 { 56.0 }

impl Default for SpectrogramSettings {
    fn default() -> Self {
        Self {
            fft_size: 4096,
            hop_size: 512,
            dynamic_range_db: 56.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RpmAnalysisSettings {
    #[serde(default = "default_fft")]
    pub fft_size: usize,
    #[serde(default = "default_hop")]
    pub hop_size: usize,
    #[serde(default = "default_min_hz")]
    pub min_freq_hz: f64,
    #[serde(default = "default_max_hz")]
    pub max_freq_hz: f64,
    #[serde(default = "default_smooth")]
    pub smoothing_strength: f64,
    #[serde(default = "default_thresh_db")]
    pub peak_threshold_db: f64,
    #[serde(default = "default_max_rate")]
    pub max_rpm_rate: f64,
    #[serde(default = "default_estimator_mode")]
    pub estimator_mode: String,
    #[serde(default = "default_direction")]
    pub tracking_direction: String,
}

fn default_min_hz() -> f64 { 10.0 }
fn default_max_hz() -> f64 { 900.0 }
fn default_smooth() -> f64 { 0.4 }
fn default_thresh_db() -> f64 { -38.0 }
fn default_max_rate() -> f64 { 5500.0 }
fn default_estimator_mode() -> String { "combined".to_string() }
fn default_direction() -> String { "bidirectional".to_string() }

impl Default for RpmAnalysisSettings {
    fn default() -> Self {
        Self {
            fft_size: 4096,
            hop_size: 512,
            min_freq_hz: 10.0,
            max_freq_hz: 900.0,
            smoothing_strength: 0.4,
            peak_threshold_db: -38.0,
            max_rpm_rate: 5500.0,
            estimator_mode: "combined".to_string(),
            tracking_direction: "bidirectional".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RpmPoint {
    pub time_seconds: f64,
    pub rpm: f64,
    #[serde(default = "default_one_f64")]
    pub confidence: f64,
    #[serde(default = "default_auto_str")]
    pub source: String,
}

fn default_auto_str() -> String { "auto".to_string() }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LockedRegion {
    pub start_seconds: f64,
    pub end_seconds: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RpmCurve {
    #[serde(default)]
    pub points: Vec<RpmPoint>,
    #[serde(default)]
    pub locked_regions: Vec<LockedRegion>,
}

impl RpmCurve {
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    pub fn rpm_at(&self, t: f64) -> f64 {
        let n = self.points.len();
        if n == 0 {
            return 0.0;
        }
        if n == 1 || t <= self.points[0].time_seconds {
            return self.points[0].rpm;
        }
        if t >= self.points[n - 1].time_seconds {
            return self.points[n - 1].rpm;
        }
        let idx = self
            .points
            .partition_point(|p| p.time_seconds < t)
            .clamp(1, n - 1);
        let p0 = &self.points[idx - 1];
        let p1 = &self.points[idx];
        let span = (p1.time_seconds - p0.time_seconds).max(1e-9);
        let frac = ((t - p0.time_seconds) / span).clamp(0.0, 1.0);
        p0.rpm + frac * (p1.rpm - p0.rpm)
    }

    pub fn confidence_at(&self, t: f64) -> f64 {
        let n = self.points.len();
        if n == 0 {
            return 0.0;
        }
        if n == 1 || t <= self.points[0].time_seconds {
            return self.points[0].confidence;
        }
        if t >= self.points[n - 1].time_seconds {
            return self.points[n - 1].confidence;
        }
        let idx = self
            .points
            .partition_point(|p| p.time_seconds < t)
            .clamp(1, n - 1);
        let p0 = &self.points[idx - 1];
        let p1 = &self.points[idx];
        let span = (p1.time_seconds - p0.time_seconds).max(1e-9);
        let frac = ((t - p0.time_seconds) / span).clamp(0.0, 1.0);
        p0.confidence + frac * (p1.confidence - p0.confidence)
    }

    pub fn rpm_range(&self, min_conf: f64) -> (f64, f64) {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for p in &self.points {
            if p.confidence >= min_conf && p.rpm > 0.0 {
                lo = lo.min(p.rpm);
                hi = hi.max(p.rpm);
            }
        }
        if !lo.is_finite() {
            for p in &self.points {
                if p.rpm > 0.0 {
                    lo = lo.min(p.rpm);
                    hi = hi.max(p.rpm);
                }
            }
        }
        if lo.is_finite() && hi.is_finite() {
            (lo, hi)
        } else {
            (0.0, 0.0)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceRecording {
    pub id: String,
    pub name: String,
    pub file_path: String,
    #[serde(default)]
    pub file_hash: String,
    #[serde(default = "default_sr")]
    pub sample_rate: u32,
    #[serde(default = "default_ch")]
    pub channels: u16,
    #[serde(default)]
    pub duration_seconds: f64,
    #[serde(default = "default_subtype")]
    pub subtype: String,
    #[serde(default)]
    pub peak_linear: f64,
    #[serde(default)]
    pub rms_linear: f64,
    #[serde(default)]
    pub dc_offset: f64,
    #[serde(default)]
    pub has_clipping: bool,
    #[serde(default)]
    pub has_dc_offset: bool,
    #[serde(default = "default_channel_mode")]
    pub channel_mode: String,
    #[serde(default)]
    pub trim_start_seconds: f64,
    #[serde(default)]
    pub trim_end_seconds: Option<f64>,
    #[serde(default)]
    pub engine_config: EngineConfig,
    #[serde(default)]
    pub spectrogram_settings: SpectrogramSettings,
    #[serde(default)]
    pub rpm_settings: RpmAnalysisSettings,
    #[serde(default)]
    pub rpm_curve: RpmCurve,
}

fn default_sr() -> u32 { 44100 }
fn default_ch() -> u16 { 1 }
fn default_subtype() -> String { "PCM_16".to_string() }
fn default_channel_mode() -> String { "mono".to_string() }

impl SourceRecording {
    pub fn effective_trim_end(&self) -> f64 {
        match self.trim_end_seconds {
            Some(e) if e > self.trim_start_seconds => e.min(self.duration_seconds),
            _ => self.duration_seconds,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SweepTargetItem {
    pub target_rpm: f64,
    pub center_seconds: f64,
    pub start_seconds: f64,
    pub end_seconds: f64,
    #[serde(default = "default_dur_ms")]
    pub duration_ms: u32,
    #[serde(default = "default_onload")]
    pub category: String,
}

fn default_dur_ms() -> u32 { 1000 }
fn default_onload() -> String { "On-load".to_string() }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossfadeSettings {
    #[serde(default)]
    pub length_ms: f64,
    #[serde(default = "default_xf_curve")]
    pub curve: String,
}

fn default_xf_curve() -> String { "auto_seamless".to_string() }

impl Default for CrossfadeSettings {
    fn default() -> Self {
        Self {
            length_ms: 0.0,
            curve: "auto_seamless".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoudnessSettings {
    #[serde(default = "default_loud_mode")]
    pub mode: String, // "rms" | "peak"
    #[serde(default = "default_target_db")]
    pub target_dbfs: f64,
    #[serde(default)]
    pub applied: bool,
}

fn default_loud_mode() -> String { "rms".to_string() }
fn default_target_db() -> f64 { -18.0 }

impl Default for LoudnessSettings {
    fn default() -> Self {
        Self {
            mode: "rms".to_string(),
            target_dbfs: -18.0,
            applied: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopDefinition {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub segment_id: String,
    #[serde(default)]
    pub recording_id: String,
    #[serde(default = "default_target_rpm")]
    pub target_rpm: f64,
    #[serde(default)]
    pub measured_rpm: f64,
    #[serde(default)]
    pub source_center_seconds: f64,
    #[serde(default)]
    pub source_start_seconds: f64,
    #[serde(default)]
    pub source_end_seconds: f64,
    #[serde(default)]
    pub loop_start_sample: usize,
    #[serde(default)]
    pub loop_end_sample: usize,
    #[serde(default)]
    pub crossfade: CrossfadeSettings,
    #[serde(default = "default_one_f64")]
    pub target_duration_seconds: f64,
    #[serde(default = "default_true")]
    pub pitch_flatten: bool,
    #[serde(default = "default_true")]
    pub level_envelope: bool,
    #[serde(default)]
    pub is_imported_steady: bool,
    #[serde(default)]
    pub imported_file_path: String,
    #[serde(default = "default_resynth")]
    pub mode: String,
    #[serde(default)]
    pub natural_drift: f64,
    #[serde(default)]
    pub noise_texture: f64,
    #[serde(default)]
    pub growl_amount: f64,
    #[serde(default)]
    pub gain_db: f64,
    #[serde(default)]
    pub pan: f64,
    #[serde(default = "default_onload")]
    pub category: String,
    #[serde(default)]
    pub loudness: LoudnessSettings,
}

fn default_target_rpm() -> f64 { 2000.0 }
fn default_true() -> bool { true }
fn default_resynth() -> String { "resynthesis".to_string() }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportPreset {
    #[serde(default = "default_exp_name")]
    pub name: String,
    #[serde(default = "default_wav16")]
    pub audio_format: String, // wav_16, wav_24, wav_float, ogg
    #[serde(default = "default_sr")]
    pub sample_rate: u32, // 0 = match source
    #[serde(default = "default_ch")]
    pub channels: u16,
    #[serde(default = "default_tpl")]
    pub filename_template: String,
    #[serde(default = "default_ogg_q")]
    pub ogg_quality: f32,
    #[serde(default = "default_true")]
    pub write_manifest: bool,
    #[serde(default = "default_true")]
    pub embed_loop_cues: bool,
    #[serde(default = "default_one_f32")]
    pub export_volume: f32,
    #[serde(default)]
    pub overwrite_existing: bool,
    #[serde(default)]
    pub output_directory: String,
}

fn default_exp_name() -> String { "Default WAV".to_string() }
fn default_wav16() -> String { "wav_16".to_string() }
fn default_tpl() -> String { "{engine}_{rpm}rpm_{type}.wav".to_string() }
fn default_ogg_q() -> f32 { 0.7 }
fn default_one_f32() -> f32 { 1.0 }

impl Default for ExportPreset {
    fn default() -> Self {
        Self {
            name: default_exp_name(),
            audio_format: default_wav16(),
            sample_rate: 0,
            channels: 1,
            filename_template: default_tpl(),
            ogg_quality: 0.7,
            write_manifest: true,
            embed_loop_cues: true,
            export_volume: 1.0,
            overwrite_existing: false,
            output_directory: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Project {
    #[serde(default = "default_schema")]
    pub schema_version: u32,
    #[serde(default = "default_proj_name")]
    pub name: String,
    #[serde(default = "default_eng_name")]
    pub engine_name: String,
    #[serde(skip)]
    pub project_path: Option<String>,
    #[serde(default)]
    pub recordings: Vec<SourceRecording>,
    #[serde(default)]
    pub active_recording_id: Option<String>,
    #[serde(default)]
    pub loops: Vec<LoopDefinition>,
    #[serde(default)]
    pub sweep_targets: Vec<SweepTargetItem>,
    #[serde(default)]
    pub loop_filters: HashMap<String, AudioFilterSettings>,
    #[serde(default)]
    pub export_presets: Vec<ExportPreset>,
}

fn default_schema() -> u32 { SCHEMA_VERSION }
fn default_proj_name() -> String { "Untitled Engine Project".to_string() }
fn default_eng_name() -> String { "RedFox_Engine".to_string() }

impl Default for Project {
    fn default() -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            name: default_proj_name(),
            engine_name: default_eng_name(),
            project_path: None,
            recordings: Vec::new(),
            active_recording_id: None,
            loops: Vec::new(),
            sweep_targets: Vec::new(),
            loop_filters: HashMap::new(),
            export_presets: vec![ExportPreset::default()],
        }
    }
}

impl Project {
    pub fn active_recording(&self) -> Option<&SourceRecording> {
        if let Some(ref id) = self.active_recording_id {
            if let Some(r) = self.recordings.iter().find(|r| &r.id == id) {
                return Some(r);
            }
        }
        self.recordings.first()
    }

    pub fn active_recording_mut(&mut self) -> Option<&mut SourceRecording> {
        if let Some(ref id) = self.active_recording_id {
            if let Some(pos) = self.recordings.iter().position(|r| &r.id == id) {
                return self.recordings.get_mut(pos);
            }
        }
        self.recordings.first_mut()
    }

    /// Reconstruct sweep targets from saved loops if `sweep_targets` is empty (legacy `.rfel.json` support).
    pub fn resolved_sweep_targets(&self) -> Vec<SweepTargetItem> {
        if !self.sweep_targets.is_empty() {
            return self.sweep_targets.clone();
        }
        let Some(rec) = self.active_recording() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for lp in &self.loops {
            if lp.is_imported_steady || (!lp.recording_id.is_empty() && lp.recording_id != rec.id) {
                continue;
            }
            let mut s_t = lp.source_start_seconds;
            let mut e_t = lp.source_end_seconds;
            let mut c_t = lp.source_center_seconds;
            if c_t <= 0.0 && e_t > s_t {
                c_t = 0.5 * (s_t + e_t);
            }
            if e_t <= s_t + 0.02 {
                s_t = (c_t - 0.5).max(0.0);
                e_t = (c_t + 0.5).min(rec.duration_seconds.max(c_t + 0.5));
            }
            out.push(SweepTargetItem {
                target_rpm: lp.target_rpm,
                center_seconds: c_t,
                start_seconds: s_t,
                end_seconds: e_t,
                duration_ms: (lp.target_duration_seconds * 1000.0).round().max(250.0) as u32,
                category: if lp.category.is_empty() {
                    "On-load".to_string()
                } else {
                    lp.category.clone()
                },
            });
        }
        out
    }

    pub fn save_to_path(&mut self, path: &Path, update_path: bool) -> Result<()> {
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(path, json)?;
        if update_path {
            self.project_path = Some(path.to_string_lossy().into_owned());
        }
        Ok(())
    }

    pub fn load_from_path(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        let mut proj: Project = serde_json::from_str(&raw)?;
        proj.project_path = Some(path.to_string_lossy().into_owned());
        if proj.export_presets.is_empty() {
            proj.export_presets.push(ExportPreset::default());
        }
        Ok(proj)
    }
}
