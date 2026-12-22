//! Main Red Fox Engine Lab Studio Application (`eframe::App`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use eframe::egui::{self, Color32, CornerRadius, Key, Sense, Stroke, TextureHandle, TextureOptions, Vec2};
use redfox_dsp::analysis::harmonic_tracks::{extract_harmonic_tracks, HarmonicTrackLine};
use redfox_dsp::analysis::rpm_tracker::{analyze_rpm, bend_curve_values, merge_curve_points};
use redfox_dsp::analysis::stft::{adaptive_hop_size, compute_stft, StftResult};
use redfox_dsp::audio::filters::{apply_audio_filters, AudioFilterSettings};
use redfox_dsp::audio::loader::{load_audio, AudioBuffer};
use redfox_dsp::audio::loudness::{apply_gain_and_pan, compute_loudness_gain_db, measure_peak_dbfs, measure_rms_dbfs};
use redfox_dsp::export::wav_export::{format_export_filename, write_audio_loop};
use redfox_dsp::loops::loop_builder::{build_sweep_seamless_loop, extract_all_loops_parallel, BuiltLoop};
use redfox_dsp::loops::pitch_flatten::select_sweep_source_window;
use redfox_dsp::project::{
    new_id, EngineConfig, LoopDefinition, Project, RpmAnalysisSettings, RpmCurve, RpmPoint, SourceRecording,
    SweepTargetItem,
};
use redfox_dsp::simulator::engine_audio::SimSampleSlot;

use crate::audio_io::{AudioCommand, AudioEngine};
use crate::ui::export_view::{draw_export_view, ExportUiState};
use crate::ui::loop_editor::{draw_loop_editor, LoopEditorAction, LoopEditorState};
use crate::ui::simulator_view::{draw_simulator_view, SimulatorUiState};
use crate::ui::sweep_canvas::{draw_sweep_canvas, ContourMode, SweepCanvasAction, SweepCanvasState};
use crate::ui::theme::{
    apply_studio_theme, build_spectrogram_image, centered_button, font_bold, qt_combobox, qt_dashed_dropzone,
    qt_spinbox_f64, qt_spinbox_u32, studio_group, studio_readonly_box, studio_slider_f32, studio_slider_f64,
    studio_tab_button, ACCENT_GOLD, ACCENT_GREEN, ACCENT_ORANGE, ACCENT_ORANGE_BDR, ACCENT_ORANGE_BTN, ACCENT_RED,
    BG_CARD, BG_DARK, BG_LIST, BG_PANEL, BG_TOOLBAR, BG_WINDOW, BORDER_BTN, BORDER_SUBTLE, ROW_SELECTED, TEXT_DARK,
    TEXT_MUTED, TEXT_PRIMARY,
};

struct LoadedAudio {
    mono: Vec<f32>,
    sample_rate: u32,
    channels: u16,
}

impl LoadedAudio {
    fn from_buffer(buf: AudioBuffer) -> Self {
        let mono = if buf.channels <= 1 {
            buf.samples
        } else {
            let ch = buf.channels as usize;
            buf.samples
                .chunks_exact(ch)
                .map(|c| c.iter().copied().sum::<f32>() / ch as f32)
                .collect()
        };
        Self {
            mono,
            sample_rate: buf.sample_rate,
            channels: buf.channels,
        }
    }

    fn num_frames(&self) -> usize {
        self.mono.len()
    }

    fn duration_seconds(&self) -> f64 {
        self.mono.len() as f64 / self.sample_rate.max(1) as f64
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveTab {
    SweepExtractor,
    LoopEditor,
    CarSimulator,
    Export,
}

pub struct RedFoxApp {
    pub project: Project,
    audio: AudioEngine,
    active_tab: ActiveTab,

    // Loaded recording data (in-memory)
    active_recording_id: Option<String>,
    decoded_audio: HashMap<String, LoadedAudio>,
    waveform_minmax: Vec<(f32, f32)>,
    cached_stft: Option<StftResult>,
    spec_texture: Option<TextureHandle>,
    spec_dirty: bool,
    harmonic_tracks: Vec<HarmonicTrackLine>,
    global_eq: AudioFilterSettings,

    // Extracted loops audio (raw unfiltered + active EQ-processed)
    raw_loops: HashMap<String, BuiltLoop>,
    built_loops: HashMap<String, BuiltLoop>,
    selected_loop_id: Option<String>,
    playing_recording: bool,

    // Extractor UI state
    canvas: SweepCanvasState,
    contour_mode: ContourMode,
    selected_target: Option<usize>,
    lock_rpm_labels: bool,
    target_count: usize,
    target_dur_ms: u32,
    clicked_track_order: f64,
    custom_shift_mult: f64,
    refine_mode: String,
    natural_drift: f64,
    noise_texture: f64,
    growl_amount: f64,
    eq_ui: AudioFilterSettings,
    eq_preset_key: String,
    default_engine_cfg: EngineConfig,
    default_rpm_settings: RpmAnalysisSettings,

    // Curve Undo/Redo stack
    curve_undo: Vec<RpmCurve>,
    curve_redo: Vec<RpmCurve>,

    // Transport controls
    loop_playback: bool,
    playback_speed: f64,
    master_volume: f32,
    apply_vol_on_export: bool,

    // Sub-views
    loop_editor: LoopEditorState,
    simulator: SimulatorUiState,
    export_ui: ExportUiState,

    status_msg: String,
    last_window_title: String,
}

impl RedFoxApp {
    pub fn new(cc: &eframe::CreationContext<'_>, headless: bool) -> Self {
        apply_studio_theme(&cc.egui_ctx);
        let app = Self {
            project: Project::default(),
            audio: AudioEngine::new(headless),
            active_tab: ActiveTab::SweepExtractor,
            active_recording_id: None,
            decoded_audio: HashMap::new(),
            waveform_minmax: Vec::new(),
            cached_stft: None,
            spec_texture: None,
            spec_dirty: false,
            harmonic_tracks: Vec::new(),
            global_eq: AudioFilterSettings::default(),
            raw_loops: HashMap::new(),
            built_loops: HashMap::new(),
            selected_loop_id: None,
            playing_recording: false,
            canvas: SweepCanvasState::default(),
            contour_mode: ContourMode::View,
            selected_target: None,
            lock_rpm_labels: true,
            target_count: 5,
            target_dur_ms: 1000,
            clicked_track_order: 1.0,
            custom_shift_mult: 1.5,
            refine_mode: "resynthesis".into(),
            natural_drift: 0.0,
            noise_texture: 0.0,
            growl_amount: 0.0,
            eq_ui: AudioFilterSettings::default(),
            eq_preset_key: "bypass".into(),
            default_engine_cfg: EngineConfig::default(),
            default_rpm_settings: RpmAnalysisSettings::default(),
            curve_undo: Vec::new(),
            curve_redo: Vec::new(),
            loop_playback: true,
            playback_speed: 1.0,
            master_volume: 0.85,
            apply_vol_on_export: true,
            loop_editor: LoopEditorState::default(),
            simulator: SimulatorUiState::default(),
            export_ui: ExportUiState::default(),
            status_msg: "Ready — Import or drop an engine sweep recording (WAV / MP3 / FLAC / OGG).".into(),
            last_window_title: String::new(),
        };
        app.audio.send(AudioCommand::SetMasterVolume(app.master_volume));
        app
    }

    fn active_recording(&self) -> Option<&SourceRecording> {
        let id = self.active_recording_id.as_deref()?;
        self.project.recordings.iter().find(|r| r.id == id)
    }

    fn active_recording_mut(&mut self) -> Option<&mut SourceRecording> {
        let id = self.active_recording_id.clone()?;
        self.project.recordings.iter_mut().find(|r| r.id == id)
    }

    fn push_curve_undo(&mut self) {
        if let Some(rec) = self.active_recording() {
            self.curve_undo.push(rec.rpm_curve.clone());
            if self.curve_undo.len() > 30 {
                self.curve_undo.remove(0);
            }
            self.curve_redo.clear();
        }
    }

    fn undo_curve(&mut self) {
        if let Some(prev) = self.curve_undo.pop() {
            let cur = self.active_recording().map(|r| r.rpm_curve.clone());
            if let Some(c) = cur {
                self.curve_redo.push(c);
            }
            if let Some(rec) = self.active_recording_mut() {
                rec.rpm_curve = prev;
                self.status_msg = "Undid RPM curve edit.".into();
            }
        }
    }

    fn redo_curve(&mut self) {
        if let Some(next) = self.curve_redo.pop() {
            let cur = self.active_recording().map(|r| r.rpm_curve.clone());
            if let Some(c) = cur {
                self.curve_undo.push(c);
            }
            if let Some(rec) = self.active_recording_mut() {
                rec.rpm_curve = next;
                self.status_msg = "Redid RPM curve edit.".into();
            }
        }
    }

    fn compute_waveform_minmax(mono: &[f32], bins: usize) -> Vec<(f32, f32)> {
        if mono.is_empty() || bins == 0 {
            return Vec::new();
        }
        let n = mono.len();
        let mut out = Vec::with_capacity(bins);
        for b in 0..bins {
            let i0 = (b * n) / bins;
            let i1 = (((b + 1) * n) / bins).max(i0 + 1).min(n);
            let mut mn = 1.0f32;
            let mut mx = -1.0f32;
            for &s in &mono[i0..i1] {
                if s < mn { mn = s; }
                if s > mx { mx = s; }
            }
            out.push((mn, mx));
        }
        out
    }

    /// Import a sweep recording WITHOUT auto-analyzing (instant spectrogram preview!).
    pub fn import_sweep_path(&mut self, path: &Path) {
        match load_audio(path) {
            Ok(raw_buf) => {
                let decoded = LoadedAudio::from_buffer(raw_buf);
                let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("engine").to_string();
                let id = new_id("rec");
                let dur = decoded.duration_seconds();
                let sr = decoded.sample_rate;
                let ch = decoded.channels;
                let peak_db = measure_peak_dbfs(&decoded.mono);
                let peak_lin = 10.0f64.powf(peak_db / 20.0);
                let rms_db = measure_rms_dbfs(&decoded.mono);
                let rms_lin = 10.0f64.powf(rms_db / 20.0);

                // Reset previous sweep state cleanly
                self.audio.send(AudioCommand::Stop);
                self.project.recordings.clear();
                self.project.loops.clear();
                self.project.sweep_targets.clear();
                self.project.loop_filters.clear();
                self.project.engine_name = stem.clone();
                self.project.name = stem.clone();
                self.decoded_audio.clear();
                self.raw_loops.clear();
                self.built_loops.clear();
                self.selected_loop_id = None;
                self.selected_target = None;
                self.harmonic_tracks.clear();
                self.curve_undo.clear();
                self.curve_redo.clear();
                self.canvas.draw_waypoints.clear();

                let rec = SourceRecording {
                    id: id.clone(),
                    name: path.file_name().and_then(|s| s.to_str()).unwrap_or(&stem).to_string(),
                    file_path: path.to_string_lossy().into_owned(),
                    sample_rate: sr,
                    channels: ch,
                    duration_seconds: dur,
                    subtype: "PCM_16".into(),
                    file_hash: String::new(),
                    peak_linear: peak_lin,
                    rms_linear: rms_lin,
                    dc_offset: 0.0,
                    has_clipping: peak_db > -0.1,
                    has_dc_offset: false,
                    channel_mode: "mono".into(),
                    trim_start_seconds: 0.0,
                    trim_end_seconds: None,
                    engine_config: self.default_engine_cfg.clone(),
                    spectrogram_settings: Default::default(),
                    rpm_settings: self.default_rpm_settings.clone(),
                    rpm_curve: RpmCurve::default(),
                };

                let eff_hop = adaptive_hop_size(decoded.mono.len(), sr, rec.rpm_settings.hop_size);
                let stft = compute_stft(&decoded.mono, sr, rec.rpm_settings.fft_size, eff_hop);
                self.waveform_minmax = Self::compute_waveform_minmax(&decoded.mono, 1200);
                self.canvas.set_duration(dur, self.canvas.display_max_hz);
                self.cached_stft = Some(stft);
                self.spec_dirty = true;

                self.decoded_audio.insert(id.clone(), decoded);
                self.project.recordings.push(rec);
                self.active_recording_id = Some(id);
                self.sync_simulator_slots();
                self.status_msg = format!(
                    "Loaded {} ({:.2}s, {} Hz) — Set Engine Cylinders/Strokes & click ANALYZE SWEEP.",
                    stem, dur, sr
                );
            }
            Err(e) => {
                self.status_msg = format!("Failed to load audio: {e}");
            }
        }
    }

    pub fn import_steady_loops(&mut self, paths: &[PathBuf]) {
        let mut added = 0usize;
        for path in paths {
            if let Ok(raw_buf) = load_audio(path) {
                let dec = LoadedAudio::from_buffer(raw_buf);
                let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("loop").to_string();
                let rpm = extract_rpm_from_name(&stem).unwrap_or(2000.0);
                let id = new_id("loop");
                let nf = dec.num_frames();
                let sr = dec.sample_rate;
                let lp = LoopDefinition {
                    id: id.clone(),
                    name: stem,
                    segment_id: String::new(),
                    recording_id: String::new(),
                    target_rpm: rpm,
                    measured_rpm: rpm,
                    source_center_seconds: 0.0,
                    source_start_seconds: 0.0,
                    source_end_seconds: dec.duration_seconds(),
                    loop_start_sample: 0,
                    loop_end_sample: nf,
                    crossfade: Default::default(),
                    target_duration_seconds: dec.duration_seconds(),
                    pitch_flatten: false,
                    level_envelope: false,
                    is_imported_steady: true,
                    imported_file_path: path.to_string_lossy().into_owned(),
                    mode: "imported".into(),
                    natural_drift: 0.0,
                    noise_texture: 0.0,
                    growl_amount: 0.0,
                    gain_db: 0.0,
                    pan: 0.0,
                    category: if rpm < 1100.0 { "Idle".into() } else { "On-load".into() },
                    loudness: Default::default(),
                };
                let built = BuiltLoop {
                    samples: dec.mono,
                    channels: 1,
                    sample_rate: sr,
                    metrics: Default::default(),
                    cycle_period_samples: 0.0,
                    synthesis_method: "imported".into(),
                    max_warp_percent: 0.0,
                };
                self.raw_loops.insert(id.clone(), built.clone());
                self.built_loops.insert(id.clone(), built);
                self.project.loops.push(lp);
                added += 1;
            }
        }
        if added > 0 {
            self.sync_simulator_slots();
            self.status_msg = format!("Imported {added} steady loop(s) into Samples & Car Simulator.");
        }
    }

    pub fn run_analyze_sweep(&mut self) {
        let Some(rec_id) = self.active_recording_id.clone() else { return };
        let Some(dec) = self.decoded_audio.get(&rec_id) else { return };
        let Some(rec) = self.project.recordings.iter().find(|r| r.id == rec_id) else { return };

        let eng = rec.engine_config.clone();
        let settings = rec.rpm_settings.clone();
        let sr = dec.sample_rate;
        let t0 = std::time::Instant::now();
        let res = analyze_rpm(&dec.mono, sr, &eng, &settings, self.cached_stft.clone());
        let tracks = extract_harmonic_tracks(
            &res.stft,
            settings.min_freq_hz.max(8.0),
            settings.max_freq_hz.max(400.0),
            -42.0,
            24,
            4,
        );
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        self.push_curve_undo();
        if let Some(rec_mut) = self.project.recordings.iter_mut().find(|r| r.id == rec_id) {
            rec_mut.rpm_curve = res.curve;
        }
        self.cached_stft = Some(res.stft);
        self.harmonic_tracks = tracks;
        self.spec_dirty = true;
        self.auto_pick_targets();
        self.status_msg = format!(
            "Analyzed sweep in {:.0} ms — {} harmonic tracks & {} targets ready.",
            elapsed_ms,
            self.harmonic_tracks.len(),
            self.project.sweep_targets.len()
        );
    }

    fn auto_pick_targets(&mut self) {
        let Some(rec) = self.active_recording() else { return };
        let curve = &rec.rpm_curve;
        if curve.is_empty() {
            return;
        }
        let dur = rec.duration_seconds;
        let count = self.target_count.clamp(1, 24);
        let win_s = (self.target_dur_ms as f64 / 1000.0).max(0.25);

        let (rmin, rmax) = curve.rpm_range(0.0);
        let mut new_targets = Vec::with_capacity(count);
        for i in 0..count {
            let frac = if count == 1 {
                0.5
            } else {
                0.08 + 0.84 * (i as f64 / (count - 1) as f64)
            };
            let target_rpm = ((rmin + frac * (rmax - rmin)) / 25.0).round() * 25.0;
            // Find closest curve point to target_rpm
            let best_pt = curve
                .points
                .iter()
                .min_by(|a, b| {
                    (a.rpm - target_rpm)
                        .abs()
                        .partial_cmp(&(b.rpm - target_rpm).abs())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap();
            let (s0, s1) = select_sweep_source_window(curve, target_rpm, best_pt.time_seconds, dur, win_s);
            let cat = if i == 0 && target_rpm <= rec.engine_config.idle_rpm * 1.15 {
                "Idle".to_string()
            } else {
                "On-load".to_string()
            };
            new_targets.push(SweepTargetItem {
                target_rpm,
                center_seconds: 0.5 * (s0 + s1),
                start_seconds: s0,
                end_seconds: s1,
                duration_ms: self.target_dur_ms,
                category: cat,
            });
        }
        self.project.sweep_targets = new_targets;
        self.selected_target = None;
    }

    fn add_idle_target(&mut self) {
        let Some(rec) = self.active_recording() else { return };
        let dur = rec.duration_seconds;
        let idle_rpm = rec.engine_config.idle_rpm;
        let best_t = rec
            .rpm_curve
            .points
            .iter()
            .min_by(|a, b| a.rpm.partial_cmp(&b.rpm).unwrap_or(std::cmp::Ordering::Equal))
            .map(|p| p.time_seconds)
            .unwrap_or(0.5);
        let win_s = (self.target_dur_ms as f64 / 1000.0).max(0.25);
        let (s0, s1) = select_sweep_source_window(&rec.rpm_curve, idle_rpm, best_t, dur, win_s);
        self.project.sweep_targets.insert(
            0,
            SweepTargetItem {
                target_rpm: idle_rpm,
                center_seconds: 0.5 * (s0 + s1),
                start_seconds: s0,
                end_seconds: s1,
                duration_ms: self.target_dur_ms,
                category: "Idle".into(),
            },
        );
    }

    fn sync_targets_to_curve(&mut self) {
        let Some(rec) = self.active_recording() else { return };
        let curve = rec.rpm_curve.clone();
        if curve.is_empty() {
            return;
        }
        for t in &mut self.project.sweep_targets {
            t.target_rpm = (curve.rpm_at(t.center_seconds) / 25.0).round() * 25.0;
        }
    }

    pub fn extract_all_loops(&mut self) {
        let Some(rec_id) = self.active_recording_id.clone() else { return };
        if self.project.sweep_targets.is_empty() {
            self.auto_pick_targets();
        }
        if self.project.sweep_targets.is_empty() {
            return;
        }
        let Some(dec) = self.decoded_audio.get(&rec_id) else { return };
        let Some(rec) = self.project.recordings.iter().find(|r| r.id == rec_id) else { return };

        let stem = Path::new(&rec.file_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("engine")
            .to_string();
        let eng = rec.engine_config.clone();
        let curve = rec.rpm_curve.clone();
        let filter_opt = if self.global_eq.is_active() {
            Some(&self.global_eq)
        } else {
            None
        };

        let t0 = std::time::Instant::now();
        let results = extract_all_loops_parallel(
            &dec.mono,
            dec.sample_rate,
            &curve,
            &rec_id,
            &stem,
            &self.project.sweep_targets,
            &eng,
            &self.refine_mode,
            self.natural_drift,
            self.noise_texture,
            self.growl_amount,
            filter_opt,
        );
        let ms = t0.elapsed().as_secs_f64() * 1000.0;

        // Keep imported steady loops, replace sweep loops in exact target order
        self.project.loops.retain(|l| l.is_imported_steady);
        self.raw_loops.retain(|id, _| self.project.loops.iter().any(|l| &l.id == id));
        self.built_loops.retain(|id, _| self.project.loops.iter().any(|l| &l.id == id));

        let n_new = results.len();
        for (lp, raw, active) in results {
            let id = lp.id.clone();
            self.raw_loops.insert(id.clone(), raw);
            self.built_loops.insert(id.clone(), active);
            self.project.loops.push(lp);
        }
        if self.selected_loop_id.is_none() {
            self.selected_loop_id = self.project.loops.first().map(|l| l.id.clone());
        }
        self.sync_simulator_slots();
        self.status_msg = format!("Extracted {n_new} seamless loops in {:.0} ms (parallel Rust).", ms);
    }

    fn apply_eq_to_loop(&mut self, loop_id: &str, cfg: &AudioFilterSettings) {
        if let Some(raw) = self.raw_loops.get(loop_id) {
            let mut out = raw.clone();
            if cfg.is_active() {
                out.samples = apply_audio_filters(&raw.samples, raw.channels, raw.sample_rate, cfg, true);
            }
            self.built_loops.insert(loop_id.to_string(), out);
            self.project.loop_filters.insert(loop_id.to_string(), cfg.clone());
        }
    }

    fn apply_eq_to_all(&mut self, cfg: &AudioFilterSettings) {
        self.global_eq = cfg.clone();
        let ids: Vec<String> = self.project.loops.iter().map(|l| l.id.clone()).collect();
        for id in ids {
            self.apply_eq_to_loop(&id, cfg);
        }
        self.sync_simulator_slots();
    }

    fn apply_loudness_and_gain_to_loop(&mut self, loop_id: &str) {
        let Some(lp) = self.project.loops.iter().find(|l| l.id == loop_id).cloned() else { return };
        let Some(raw) = self.raw_loops.get(loop_id) else { return };
        let fcfg = self
            .project
            .loop_filters
            .get(loop_id)
            .unwrap_or(&self.global_eq);
        let mut samples = if fcfg.is_active() {
            apply_audio_filters(&raw.samples, raw.channels, raw.sample_rate, fcfg, true)
        } else {
            raw.samples.clone()
        };
        let mut total_gain = lp.gain_db;
        if lp.loudness.applied {
            total_gain += compute_loudness_gain_db(&samples, &lp.loudness.mode, lp.loudness.target_dbfs);
        }
        if total_gain.abs() > 0.01 || lp.pan.abs() > 0.01 {
            samples = apply_gain_and_pan(&samples, raw.channels, total_gain, lp.pan);
        }
        let mut built = raw.clone();
        built.samples = samples;
        self.built_loops.insert(loop_id.to_string(), built);
    }

    fn play_loop(&mut self, loop_id: &str) {
        if let Some(built) = self.built_loops.get(loop_id) {
            self.selected_loop_id = Some(loop_id.to_string());
            self.playing_recording = false;
            self.simulator.active = false;
            self.audio.send(AudioCommand::LoadTransport {
                samples: built.samples.clone(),
                channels: built.channels,
                sample_rate: built.sample_rate,
                looping: true,
                autoplay: true,
            });
        }
    }

    fn play_recording(&mut self) {
        if let Some(rec_id) = &self.active_recording_id {
            if let Some(dec) = self.decoded_audio.get(rec_id) {
                self.playing_recording = true;
                self.simulator.active = false;
                self.audio.send(AudioCommand::LoadTransport {
                    samples: dec.mono.clone(),
                    channels: 1,
                    sample_rate: dec.sample_rate,
                    looping: self.loop_playback,
                    autoplay: true,
                });
            }
        }
    }

    fn sync_simulator_slots(&mut self) {
        let mut slots = Vec::new();
        let mut names = Vec::new();
        let mut rpms = Vec::new();
        let mut cats = Vec::new();
        let mut sr = 44100u32;
        for lp in &self.project.loops {
            if let Some(b) = self.built_loops.get(&lp.id) {
                sr = b.sample_rate;
                let mono = if b.channels == 1 {
                    b.samples.clone()
                } else {
                    b.samples.chunks(b.channels as usize).map(|c| c[0]).collect()
                };
                slots.push(SimSampleSlot {
                    loop_id: lp.id.clone(),
                    name: lp.name.clone(),
                    rpm: lp.target_rpm,
                    mono,
                    sample_rate: b.sample_rate,
                    category: lp.category.clone(),
                    muted: false,
                    solo: false,
                });
            }
        }
        slots.sort_by(|a, b| a.rpm.partial_cmp(&b.rpm).unwrap_or(std::cmp::Ordering::Equal));
        for s in &slots {
            names.push(s.name.clone());
            rpms.push(s.rpm);
            cats.push(s.category.clone());
        }
        self.simulator.loop_names = names;
        self.simulator.loop_rpms = rpms;
        self.simulator.loop_cats = cats;
        self.simulator.slot_muted = vec![false; slots.len()];
        self.simulator.slot_solo = vec![false; slots.len()];

        let (idle, red) = if !slots.is_empty() {
            let min_lp = slots.first().unwrap().rpm;
            let max_lp = slots.last().unwrap().rpm;
            let lo = (min_lp * 0.85).clamp(450.0, 1200.0).round();
            let hi = (max_lp * 1.08).max(lo + 900.0).round();
            self.simulator.spec.idle_rpm = lo;
            self.simulator.spec.redline_rpm = hi;
            self.simulator.spec.shift_rpm_auto = lo + 0.945 * (hi - lo);
            self.simulator.spec.downshift_rpm_auto = lo + 0.28 * (hi - lo);
            self.simulator.manual_rpm = min_lp.clamp(lo, hi);
            self.simulator.ramp_start = min_lp;
            self.simulator.ramp_end = max_lp.max(min_lp + 400.0);
            (Some(lo), Some(hi))
        } else {
            self.active_recording()
                .map(|r| (Some(r.engine_config.idle_rpm), Some(r.engine_config.redline_rpm)))
                .unwrap_or((None, None))
        };
        self.audio.send(AudioCommand::SimLoadSlots {
            slots,
            sample_rate: sr,
            idle_rpm: idle,
            redline_rpm: red,
        });
        self.audio.send(AudioCommand::SimSetSynthParams {
            pitch_enabled: self.simulator.pitch_enabled,
            crossfade_enabled: self.simulator.crossfade_enabled,
            blend_curve: self.simulator.blend_curve.clone(),
            idle_gain_db: self.simulator.idle_gain_db,
            redline_gain_db: self.simulator.redline_gain_db,
            load_dynamics: self.simulator.load_dynamics,
            exhaust_pops: self.simulator.exhaust_pops,
        });
    }

    pub fn save_project(&mut self) {
        if let Some(existing) = self.project.project_path.clone() {
            match self.project.save_to_path(Path::new(&existing), true) {
                Ok(_) => self.status_msg = format!("Saved project to {existing}"),
                Err(e) => self.status_msg = format!("Save failed: {e}"),
            }
        } else {
            self.save_project_dialog();
        }
    }

    pub fn quick_export_dialog(&mut self) {
        if self.project.loops.is_empty() {
            self.status_msg = "Extract or import loops first before exporting.".into();
            return;
        }
        let mut dialog = rfd::FileDialog::new();
        if !self.export_ui.output_dir.trim().is_empty() {
            let p = Path::new(self.export_ui.output_dir.trim());
            if p.exists() {
                dialog = dialog.set_directory(p);
            }
        }
        let Some(dir) = dialog.pick_folder() else {
            return;
        };
        self.export_ui.output_dir = dir.to_string_lossy().into_owned();
        let _ = std::fs::create_dir_all(&dir);

        let engine_name = if !self.export_ui.engine_name.trim().is_empty() && self.export_ui.engine_name != "untitled" {
            self.export_ui.engine_name.trim().to_string()
        } else if !self.project.engine_name.trim().is_empty() {
            self.project.engine_name.trim().to_string()
        } else {
            "engine".to_string()
        };
        let is_ogg = self.export_ui.preset.audio_format == "ogg";
        let ext = if is_ogg { "ogg" } else { "wav" };
        let export_vol = (self.export_ui.export_volume_pct / 100.0)
            * if self.apply_vol_on_export { self.master_volume } else { 1.0 };

        let mut ok = 0usize;
        let total = self.project.loops.len();
        for lp in &self.project.loops {
            if let Some(built) = self.built_loops.get(&lp.id) {
                let fname = format_export_filename(
                    &self.export_ui.preset.filename_template,
                    &engine_name,
                    lp.target_rpm,
                    &lp.category,
                    ext,
                );
                let out_path = dir.join(&fname);
                if write_audio_loop(
                    &out_path,
                    &built.samples,
                    built.channels,
                    built.sample_rate,
                    self.export_ui.preset.sample_rate,
                    &self.export_ui.preset.audio_format,
                    self.export_ui.preset.embed_loop_cues,
                    export_vol,
                )
                .is_ok()
                {
                    ok += 1;
                }
            }
        }
        let fmt_lbl = if is_ogg { "OGG" } else { "WAV" };
        self.status_msg = format!("Quick-exported {ok}/{total} loop-ready {fmt_lbl} files to {}", dir.display());
        self.export_ui.last_status = self.status_msg.clone();
    }

    pub fn save_project_dialog(&mut self) {
        let default_name = if self.project.name.ends_with(".rfel.json") {
            self.project.name.clone()
        } else {
            format!("{}.rfel.json", self.project.name)
        };
        let mut dialog = rfd::FileDialog::new()
            .set_file_name(&default_name)
            .add_filter("Red Fox Project", &["json"]);
        if let Some(existing) = self.project.project_path.as_deref() {
            if let Some(parent) = Path::new(existing).parent() {
                if parent.exists() {
                    dialog = dialog.set_directory(parent);
                }
            }
        }
        if let Some(mut path) = dialog.save_file() {
            if path.extension().and_then(|e| e.to_str()).map(|e| e.to_lowercase()).as_deref() != Some("json") {
                let mut s = path.to_string_lossy().into_owned();
                s.push_str(".rfel.json");
                path = PathBuf::from(s);
            }
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                let clean = stem.strip_suffix(".rfel").unwrap_or(stem);
                if !clean.is_empty() {
                    self.project.name = clean.to_string();
                }
            }
            match self.project.save_to_path(&path, true) {
                Ok(_) => self.status_msg = format!("Saved project to {}", path.display()),
                Err(e) => self.status_msg = format!("Save failed: {e}"),
            }
        }
    }

    pub fn open_project_path(&mut self, path: &Path) {
        match Project::load_from_path(path) {
            Ok(mut proj) => {
                // Reconstruct legacy targets from saved loops if sweep_targets is empty
                if proj.sweep_targets.is_empty() && !proj.loops.is_empty() {
                    let rec_dur = proj.recordings.first().map(|r| r.duration_seconds).unwrap_or(10.0);
                    let curve = proj.recordings.first().map(|r| r.rpm_curve.clone()).unwrap_or_default();
                    for lp in &proj.loops {
                        if lp.is_imported_steady {
                            continue;
                        }
                        let mut c = lp.source_center_seconds;
                        let mut s0 = lp.source_start_seconds;
                        let mut s1 = lp.source_end_seconds;
                        if s1 <= s0 + 0.05 {
                            if c <= 0.0 && !curve.is_empty() {
                                c = curve
                                    .points
                                    .iter()
                                    .min_by(|a, b| {
                                        (a.rpm - lp.target_rpm)
                                            .abs()
                                            .partial_cmp(&(b.rpm - lp.target_rpm).abs())
                                            .unwrap_or(std::cmp::Ordering::Equal)
                                    })
                                    .map(|p| p.time_seconds)
                                    .unwrap_or(rec_dur * 0.5);
                            }
                            let (a, b) = select_sweep_source_window(&curve, lp.target_rpm, c, rec_dur, lp.target_duration_seconds);
                            s0 = a;
                            s1 = b;
                            c = 0.5 * (a + b);
                        }
                        proj.sweep_targets.push(SweepTargetItem {
                            target_rpm: lp.target_rpm,
                            center_seconds: c,
                            start_seconds: s0,
                            end_seconds: s1,
                            duration_ms: (lp.target_duration_seconds * 1000.0).round() as u32,
                            category: lp.category.clone(),
                        });
                    }
                }

                self.audio.send(AudioCommand::Stop);
                self.decoded_audio.clear();
                self.raw_loops.clear();
                self.built_loops.clear();
                self.cached_stft = None;
                self.harmonic_tracks.clear();
                self.global_eq = proj.loop_filters.values().next().cloned().unwrap_or_default();
                self.eq_ui = self.global_eq.clone();

                // Load primary recording audio + STFT + tracks WITHOUT overwriting saved rpm_curve!
                if let Some(rec) = proj.recordings.first() {
                    let p = Path::new(&rec.file_path);
                    if p.exists() {
                        if let Ok(raw_buf) = load_audio(p) {
                            let dec = LoadedAudio::from_buffer(raw_buf);
                            let eff_hop = adaptive_hop_size(dec.mono.len(), dec.sample_rate, rec.rpm_settings.hop_size);
                            let stft = compute_stft(&dec.mono, dec.sample_rate, rec.rpm_settings.fft_size, eff_hop);
                            let tracks = extract_harmonic_tracks(
                                &stft,
                                rec.rpm_settings.min_freq_hz.max(8.0),
                                rec.rpm_settings.max_freq_hz.max(400.0),
                                -42.0,
                                24,
                                4,
                            );
                            self.waveform_minmax = Self::compute_waveform_minmax(&dec.mono, 1200);
                            self.canvas.set_duration(dec.duration_seconds(), self.canvas.display_max_hz);
                            self.cached_stft = Some(stft);
                            self.harmonic_tracks = tracks;
                            self.spec_dirty = true;

                            // Rebuild saved loops from saved curve & filters
                            for lp in &proj.loops {
                                if !lp.is_imported_steady {
                                    let raw = build_sweep_seamless_loop(&dec.mono, dec.sample_rate, &rec.rpm_curve, lp, &rec.engine_config, None);
                                    let fcfg = proj.loop_filters.get(&lp.id).unwrap_or(&self.global_eq);
                                    let active = if fcfg.is_active() {
                                        let mut c = raw.clone();
                                        c.samples = apply_audio_filters(&raw.samples, raw.channels, raw.sample_rate, fcfg, true);
                                        c
                                    } else {
                                        raw.clone()
                                    };
                                    self.raw_loops.insert(lp.id.clone(), raw);
                                    self.built_loops.insert(lp.id.clone(), active);
                                }
                            }
                            self.decoded_audio.insert(rec.id.clone(), dec);
                        }
                    }
                    self.active_recording_id = Some(rec.id.clone());
                } else {
                    self.active_recording_id = None;
                }

                self.selected_loop_id = proj.loops.first().map(|l| l.id.clone());
                self.project = proj;
                self.sync_simulator_slots();
                self.status_msg = format!(
                    "Opened {} — restored saved RPM curve, {} targets & {} loops.",
                    path.file_name().and_then(|s| s.to_str()).unwrap_or("project"),
                    self.project.sweep_targets.len(),
                    self.project.loops.len()
                );
            }
            Err(e) => {
                self.status_msg = format!("Failed to open project: {e}");
            }
        }
    }

    fn handle_canvas_actions(&mut self, actions: Vec<SweepCanvasAction>) {
        for act in actions {
            match act {
                SweepCanvasAction::SelectTarget(sel) => {
                    self.selected_target = sel;
                }
                SweepCanvasAction::SlideTarget { index, new_center_s, finished } => {
                    let Some(rec) = self.active_recording() else { continue };
                    let dur = rec.duration_seconds;
                    let curve = rec.rpm_curve.clone();
                    if let Some(t) = self.project.sweep_targets.get_mut(index) {
                        let half = (t.duration_ms as f64 / 2000.0).max(0.12);
                        t.center_seconds = new_center_s.clamp(half, (dur - half).max(half));
                        t.start_seconds = (t.center_seconds - half).max(0.0);
                        t.end_seconds = (t.center_seconds + half).min(dur);
                        if !self.lock_rpm_labels && !curve.is_empty() {
                            t.target_rpm = (curve.rpm_at(t.center_seconds) / 25.0).round() * 25.0;
                        }
                        if finished {
                            self.status_msg = format!(
                                "Moved target #{:02} to {:.2}s ({:.0} RPM).",
                                index + 1,
                                t.center_seconds,
                                t.target_rpm
                            );
                        }
                    }
                }
                SweepCanvasAction::BendCurve { index, new_hz, finished } => {
                    if finished {
                        self.push_curve_undo();
                    }
                    let Some(tgt) = self.project.sweep_targets.get(index).cloned() else { continue };
                    let left_t = if index > 0 {
                        self.project.sweep_targets[index - 1].center_seconds
                    } else {
                        0.0
                    };
                    let right_t = self
                        .project
                        .sweep_targets
                        .get(index + 1)
                        .map(|t| t.center_seconds)
                        .unwrap_or(self.canvas.duration_s);
                    let ext_l = index == 0;
                    let ext_r = index + 1 >= self.project.sweep_targets.len();
                    if let Some(rec) = self.active_recording_mut() {
                        let new_rpm = rec.engine_config.rpm_from_firing_freq(new_hz).clamp(250.0, 20000.0);
                        let times: Vec<f64> = rec.rpm_curve.points.iter().map(|p| p.time_seconds).collect();
                        let vals: Vec<f64> = rec.rpm_curve.points.iter().map(|p| p.rpm).collect();
                        let (bent, _) = bend_curve_values(&times, &vals, tgt.center_seconds, new_rpm, left_t, right_t, ext_l, ext_r, 100.0);
                        for (pt, nr) in rec.rpm_curve.points.iter_mut().zip(bent.into_iter()) {
                            pt.rpm = nr;
                            pt.source = "manual".into();
                        }
                        if !self.lock_rpm_labels {
                            if let Some(t) = self.project.sweep_targets.get_mut(index) {
                                t.target_rpm = (new_rpm / 25.0).round() * 25.0;
                            }
                        }
                    }
                }
                SweepCanvasAction::LockTrack { track_idx, stitch } => {
                    let Some(tr) = self.harmonic_tracks.get(track_idx).cloned() else { continue };
                    self.push_curve_undo();
                    let order = self.clicked_track_order.max(0.25);
                    if let Some(rec) = self.active_recording_mut() {
                        let mult = rec.engine_config.rpm_per_hz() / order;
                        let new_pts: Vec<RpmPoint> = tr
                            .times
                            .iter()
                            .zip(tr.freqs_hz.iter())
                            .map(|(&t, &f)| RpmPoint {
                                time_seconds: t,
                                rpm: (f * mult).clamp(250.0, 20000.0),
                                confidence: 1.0,
                                source: "manual".into(),
                            })
                            .collect();
                        if stitch && !rec.rpm_curve.is_empty() && !new_pts.is_empty() {
                            let t0 = new_pts.first().unwrap().time_seconds;
                            let t1 = new_pts.last().unwrap().time_seconds;
                            rec.rpm_curve = merge_curve_points(&rec.rpm_curve, &new_pts, t0, t1);
                            self.status_msg = format!("Stitched track #{track_idx} ({order:.1}x) into RPM curve.");
                        } else {
                            rec.rpm_curve = RpmCurve {
                                points: new_pts,
                                locked_regions: Vec::new(),
                            };
                            self.status_msg = format!("Locked contour to track #{track_idx} ({order:.1}x).");
                        }
                    }
                    if !self.lock_rpm_labels {
                        self.sync_targets_to_curve();
                    }
                }
                SweepCanvasAction::AddDrawWaypoint { time_s, hz } => {
                    self.canvas.draw_waypoints.push((time_s, hz));
                    self.canvas.draw_waypoints.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                }
                SweepCanvasAction::MoveDrawWaypoint { index, time_s, hz } => {
                    if let Some(wp) = self.canvas.draw_waypoints.get_mut(index) {
                        *wp = (time_s, hz);
                    }
                }
                SweepCanvasAction::UpdateRangeBand { start_s, end_s } => {
                    self.canvas.range_start_s = start_s;
                    self.canvas.range_end_s = end_s;
                }
                SweepCanvasAction::SeekCursor(t) => {
                    if self.playing_recording {
                        self.audio.send(AudioCommand::SeekSeconds(t));
                    }
                }
            }
        }
    }

    fn apply_octave_shift(&mut self, mult: f64) {
        self.push_curve_undo();
        let range = if self.canvas.range_only {
            Some((self.canvas.range_start_s, self.canvas.range_end_s))
        } else {
            None
        };
        if let Some(rec) = self.active_recording_mut() {
            for pt in &mut rec.rpm_curve.points {
                let in_range = match range {
                    Some((a, b)) => pt.time_seconds >= a.min(b) && pt.time_seconds <= a.max(b),
                    None => true,
                };
                if in_range {
                    pt.rpm = (pt.rpm * mult).clamp(150.0, 24000.0);
                    pt.source = "manual".into();
                }
            }
        }
        if !self.lock_rpm_labels {
            self.sync_targets_to_curve();
        }
        self.status_msg = format!(
            "Applied {:.3}x harmonic shift ({}).",
            mult,
            if range.is_some() { "Range Only" } else { "Full curve" }
        );
    }
}

fn extract_rpm_from_name(name: &str) -> Option<f64> {
    let lower = name.to_lowercase();
    if let Some(idx) = lower.find("rpm") {
        let prefix = &lower[..idx];
        let digits: String = prefix.chars().rev().take_while(|c| c.is_ascii_digit()).collect();
        let rev: String = digits.chars().rev().collect();
        if let Ok(v) = rev.parse::<f64>() {
            if (300.0..=20000.0).contains(&v) {
                return Some(v);
            }
        }
    }
    None
}

impl eframe::App for RedFoxApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Handle native Drag & Drop of audio or .rfel.json files
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        for p in dropped {
            if p.extension().and_then(|e| e.to_str()).map(|s| s.eq_ignore_ascii_case("json")).unwrap_or(false) {
                self.open_project_path(&p);
            } else {
                self.import_sweep_path(&p);
            }
        }

        // Keep OS window title synced with active project name & exact location
        let title = if let Some(ref p) = self.project.project_path {
            format!("{} ({}) — Red Fox Engine Lab", self.project.name, p)
        } else {
            format!("{} (Unsaved) — Red Fox Engine Lab", self.project.name)
        };
        if title != self.last_window_title {
            self.last_window_title = title.clone();
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title));
        }

        // Global Undo / Redo / File hotkeys
        if !ctx.wants_keyboard_input() {
            let (undo, redo, save_as, save, open) = ctx.input(|i| {
                (
                    i.modifiers.ctrl && i.key_pressed(Key::Z),
                    i.modifiers.ctrl && i.key_pressed(Key::Y),
                    i.modifiers.ctrl && i.modifiers.shift && i.key_pressed(Key::S),
                    i.modifiers.ctrl && !i.modifiers.shift && i.key_pressed(Key::S),
                    i.modifiers.ctrl && i.key_pressed(Key::O),
                )
            });
            if undo { self.undo_curve(); }
            if redo { self.redo_curve(); }
            if save_as {
                self.save_project_dialog();
            } else if save {
                self.save_project();
            } else if open {
                if let Some(p) = rfd::FileDialog::new().add_filter("Red Fox Project", &["json"]).pick_file() {
                    self.open_project_path(&p);
                }
            }
        }

        // Rebuild GPU spectrogram texture when dirty
        if self.spec_dirty {
            self.spec_dirty = false;
            if let Some(stft) = &self.cached_stft {
                let max_hz = self.canvas.display_max_hz;
                let img = build_spectrogram_image(stft, max_hz, -56.0);
                self.spec_texture = Some(ctx.load_texture("spectrogram", img, TextureOptions::LINEAR));
            }
        }

        let snap = self.audio.snapshot();
        if snap.is_playing || snap.sim_active {
            ctx.request_repaint();
        }

        // ── MENU BAR (File   Edit   Transport) ───────────────────────────────
        egui::TopBottomPanel::top("menu_bar")
            .frame(egui::Frame::NONE.fill(BG_TOOLBAR).inner_margin(egui::Margin::symmetric(12, 4)))
            .exact_height(28.0)
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing.x = 16.0;
                egui::menu::bar(ui, |ui| {
                    ui.menu_button("File", |ui| {
                        if ui.button("New Project").clicked() {
                            self.audio.send(AudioCommand::Stop);
                            self.project = Project::default();
                            self.active_recording_id = None;
                            self.decoded_audio.clear();
                            self.raw_loops.clear();
                            self.built_loops.clear();
                            self.cached_stft = None;
                            self.spec_texture = None;
                            self.harmonic_tracks.clear();
                            self.waveform_minmax.clear();
                            self.status_msg = "Started new project.".into();
                            ui.close_menu();
                        }
                        if ui.button("Open Project...  (Ctrl+O)").clicked() {
                            if let Some(p) = rfd::FileDialog::new().add_filter("Red Fox Project", &["json"]).pick_file() {
                                self.open_project_path(&p);
                            }
                            ui.close_menu();
                        }
                        if ui.button("Save Project  (Ctrl+S)").clicked() {
                            self.save_project();
                            ui.close_menu();
                        }
                        if ui.button("Save Project As...  (Ctrl+Shift+S)").clicked() {
                            self.save_project_dialog();
                            ui.close_menu();
                        }
                        ui.separator();
                        if ui.button("Import Sweep...").clicked() {
                            if let Some(p) = rfd::FileDialog::new().add_filter("Audio Files", &["wav", "mp3", "flac", "ogg"]).pick_file() {
                                self.import_sweep_path(&p);
                            }
                            ui.close_menu();
                        }
                    });
                    ui.menu_button("Edit", |ui| {
                        if ui.button("Undo Curve (Ctrl+Z)").clicked() {
                            self.undo_curve();
                            ui.close_menu();
                        }
                        if ui.button("Redo Curve (Ctrl+Y)").clicked() {
                            self.redo_curve();
                            ui.close_menu();
                        }
                    });
                    ui.menu_button("Transport", |ui| {
                        if ui.button("Play / Pause").clicked() {
                            if snap.is_playing {
                                self.audio.send(AudioCommand::Pause);
                            } else if let Some(lid) = self.selected_loop_id.clone() {
                                self.play_loop(&lid);
                            } else {
                                self.play_recording();
                            }
                            ui.close_menu();
                        }
                        if ui.button("Stop").clicked() {
                            self.audio.send(AudioCommand::Stop);
                            self.simulator.active = false;
                            ui.close_menu();
                        }
                    });

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let (proj_text, proj_color, copy_path) = if let Some(ref p) = self.project.project_path {
                            (format!("Project: {p}"), Color32::from_rgb(176, 188, 208), Some(p.clone()))
                        } else {
                            (format!("Project: {} (unsaved)", self.project.name), TEXT_MUTED, None)
                        };
                        let resp = ui.add(
                            egui::Label::new(egui::RichText::new(proj_text).monospace().size(10.5).color(proj_color))
                                .truncate()
                                .sense(Sense::click()),
                        );
                        if let Some(p) = copy_path {
                            let resp = resp.on_hover_text(format!("{p}\n(Click to copy full path)"));
                            if resp.clicked() {
                                ui.ctx().copy_text(p.clone());
                                self.status_msg = format!("Copied project path: {p}");
                            }
                        } else {
                            resp.on_hover_text("Project has not been saved yet — use Save or Save As...");
                        }
                    });
                });
            });

        // ── TOP TOOLBAR ──────────────────────────────────────────────────────
        egui::TopBottomPanel::top("top_bar")
            .frame(egui::Frame::NONE.fill(BG_TOOLBAR).inner_margin(egui::Margin::symmetric(10, 7)))
            .exact_height(46.0)
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.label(egui::RichText::new("RED FOX ENGINE LAB").font(font_bold(14.0)).color(ACCENT_ORANGE));
                    ui.add_space(10.0);

                    if centered_button(ui, "NEW", Vec2::new(58.0, 30.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                        self.audio.send(AudioCommand::Stop);
                        self.project = Project::default();
                        self.active_recording_id = None;
                        self.decoded_audio.clear();
                        self.raw_loops.clear();
                        self.built_loops.clear();
                        self.cached_stft = None;
                        self.spec_texture = None;
                        self.harmonic_tracks.clear();
                        self.waveform_minmax.clear();
                        self.status_msg = "Started new project.".into();
                    }
                    if centered_button(ui, "OPEN...", Vec2::new(76.0, 30.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                        if let Some(p) = rfd::FileDialog::new().add_filter("Red Fox Project", &["json"]).pick_file() {
                            self.open_project_path(&p);
                        }
                    }
                    if centered_button(ui, "SAVE", Vec2::new(62.0, 30.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                        self.save_project();
                    }
                    if centered_button(ui, "SAVE AS...", Vec2::new(82.0, 30.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                        self.save_project_dialog();
                    }
                    if centered_button(
                        ui,
                        "↓ IMPORT SWEEP",
                        Vec2::new(140.0, 30.0),
                        Color32::from_rgb(245, 247, 250),
                        Color32::from_rgb(200, 206, 216),
                        TEXT_DARK,
                        true,
                    )
                    .clicked()
                    {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("Audio Files", &["wav", "mp3", "flac", "ogg"])
                            .pick_file()
                        {
                            self.import_sweep_path(&p);
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if centered_button(ui, "↑ EXPORT", Vec2::new(92.0, 30.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, true).clicked() {
                            self.quick_export_dialog();
                        }
                        if qt_combobox(
                            ui,
                            "top_fmt_qt",
                            &mut self.export_ui.preset.audio_format,
                            &[
                                ("wav_16".to_string(), "WAV"),
                                ("wav_24".to_string(), "WAV 24"),
                                ("wav_float".to_string(), "WAV 32f"),
                                ("ogg".to_string(), "OGG"),
                            ],
                            76.0,
                        ) {
                            let is_ogg = self.export_ui.preset.audio_format == "ogg";
                            let tpl = &mut self.export_ui.preset.filename_template;
                            if is_ogg && tpl.to_lowercase().ends_with(".wav") {
                                let len = tpl.len();
                                tpl.replace_range(len - 4..len, ".ogg");
                            } else if !is_ogg && tpl.to_lowercase().ends_with(".ogg") {
                                let len = tpl.len();
                                tpl.replace_range(len - 4..len, ".wav");
                            }
                        }
                        qt_combobox(
                            ui,
                            "top_sr_qt",
                            &mut self.export_ui.preset.sample_rate,
                            &[
                                (0u32, "Match source"),
                                (44100u32, "44100 Hz"),
                                (48000u32, "48000 Hz"),
                                (22050u32, "22050 Hz"),
                            ],
                            126.0,
                        );
                        ui.add_sized(
                            [215.0, 25.0],
                            egui::TextEdit::singleline(&mut self.export_ui.preset.filename_template),
                        );
                    });
                });
            });

        // ── BOTTOM TRANSPORT BAR ─────────────────────────────────────────────
        egui::TopBottomPanel::bottom("transport_bar")
            .frame(egui::Frame::NONE.fill(BG_TOOLBAR).inner_margin(egui::Margin::symmetric(10, 6)))
            .exact_height(44.0)
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    let play_lbl = if snap.is_playing { "Pause" } else { "Play" };
                    if centered_button(ui, play_lbl, Vec2::new(64.0, 28.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                        if snap.is_playing {
                            self.audio.send(AudioCommand::Pause);
                        } else if let Some(lid) = self.selected_loop_id.clone() {
                            self.play_loop(&lid);
                        } else {
                            self.play_recording();
                        }
                    }
                    if centered_button(ui, "Stop", Vec2::new(60.0, 28.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                        self.audio.send(AudioCommand::Stop);
                        self.simulator.active = false;
                    }
                    if centered_button(
                        ui,
                        "Loop",
                        Vec2::new(60.0, 28.0),
                        if self.loop_playback { Color32::from_rgb(38, 43, 53) } else { BG_CARD },
                        if self.loop_playback { ACCENT_ORANGE } else { BORDER_BTN },
                        if self.loop_playback { Color32::WHITE } else { TEXT_MUTED },
                        self.loop_playback,
                    )
                    .clicked()
                    {
                        self.loop_playback = !self.loop_playback;
                        self.audio.send(AudioCommand::SetLooping(self.loop_playback));
                    }

                    ui.label(
                        egui::RichText::new(format!(
                            "{:02}:{:06.3} / {:02}:{:06.3}",
                            (snap.position_seconds / 60.0).floor() as u32,
                            snap.position_seconds % 60.0,
                            (snap.duration_seconds / 60.0).floor() as u32,
                            snap.duration_seconds % 60.0,
                        ))
                        .monospace()
                        .size(11.5),
                    );

                    ui.label(egui::RichText::new("Speed:").color(TEXT_MUTED));
                    if qt_combobox(
                        ui,
                        "tr_speed_qt",
                        &mut self.playback_speed,
                        &[(0.5, "0.5x"), (0.75, "0.75x"), (1.0, "1x"), (1.25, "1.25x"), (1.5, "1.5x")],
                        54.0,
                    ) {
                        self.audio.send(AudioCommand::SetSpeed(self.playback_speed));
                    }

                    ui.label(egui::RichText::new("OUT:").color(TEXT_MUTED));
                    if studio_slider_f32(ui, &mut self.master_volume, 0.0..=1.5, 92.0).changed() {
                        self.audio.send(AudioCommand::SetMasterVolume(self.master_volume));
                    }
                    ui.label(egui::RichText::new(format!("{:.0}%", self.master_volume * 100.0)).monospace().size(11.0));
                    ui.checkbox(&mut self.apply_vol_on_export, "Apply on export");

                    // Crisp bordered level meter matching Screenshot 1
                    let (mrect, _) = ui.allocate_exact_size(Vec2::new(105.0, 14.0), Sense::hover());
                    let mp = ui.painter_at(mrect);
                    mp.rect_filled(mrect, CornerRadius::same(2), BG_DARK);
                    mp.rect_stroke(mrect, CornerRadius::same(2), Stroke::new(1.0, BORDER_SUBTLE), egui::StrokeKind::Inside);
                    let lvl = snap.peak_l.max(snap.peak_r).clamp(0.0, 1.0);
                    let col = if lvl > 0.92 { ACCENT_RED } else if lvl > 0.75 { ACCENT_GOLD } else { Color32::from_rgb(34, 197, 94) };
                    if lvl > 0.01 {
                        mp.rect_filled(
                            egui::Rect::from_min_size(egui::pos2(mrect.left() + 1.0, mrect.top() + 1.0), Vec2::new((mrect.width() - 2.0) * lvl, mrect.height() - 2.0)),
                            CornerRadius::same(1),
                            col,
                        );
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(egui::RichText::new(&self.status_msg).size(11.5).color(TEXT_MUTED));
                    });
                });
            });

        // ── LEFT SAMPLES SIDEBAR ─────────────────────────────────────────────
        egui::SidePanel::left("samples_sidebar")
            .frame(egui::Frame::NONE.fill(BG_WINDOW).inner_margin(egui::Margin { left: 4, right: 3, top: 4, bottom: 4 }))
            .exact_width(248.0)
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(BG_DARK)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(egui::Margin::symmetric(8, 7))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("SAMPLES").font(font_bold(11.0)).color(TEXT_MUTED));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if centered_button(ui, "Clear All", Vec2::new(66.0, 22.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                                    self.audio.send(AudioCommand::Stop);
                                    self.project.recordings.clear();
                                    self.project.loops.clear();
                                    self.project.sweep_targets.clear();
                                    self.decoded_audio.clear();
                                    self.raw_loops.clear();
                                    self.built_loops.clear();
                                    self.cached_stft = None;
                                    self.spec_texture = None;
                                    self.active_recording_id = None;
                                    self.selected_loop_id = None;
                                }
                            });
                        });
                        ui.add_space(5.0);

                        if qt_dashed_dropzone(ui, "IMPORT SWEEP RECORDING", "rev-up / rev-down · drop or click", 52.0).clicked() {
                            if let Some(p) = rfd::FileDialog::new()
                                .add_filter("Audio Files", &["wav", "mp3", "flac", "ogg"])
                                .pick_file()
                            {
                                self.import_sweep_path(&p);
                            }
                        }
                        ui.add_space(6.0);

                        // Bordered QListWidget area filling the space down to IMPORT STABLE LOOPS
                        let list_h = (ui.available_height() - 86.0).max(100.0);
                        egui::Frame::NONE
                            .fill(Color32::from_rgb(18, 21, 27))
                            .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                            .corner_radius(CornerRadius::same(4))
                            .inner_margin(4.0)
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                egui::ScrollArea::vertical()
                                    .id_salt("samples_list_scroll")
                                    .min_scrolled_height(list_h - 10.0)
                                    .max_height(list_h - 10.0)
                                    .show(ui, |ui| {
                                        ui.set_min_height(list_h - 12.0);
                                        let mut remove_rec = false;
                                        let mut play_rec = false;
                                        if let Some(rec) = self.active_recording() {
                                            let row_bg = if self.playing_recording { ROW_SELECTED } else { Color32::TRANSPARENT };
                                            egui::Frame::NONE
                                                .fill(row_bg)
                                                .corner_radius(CornerRadius::same(3))
                                                .inner_margin(egui::Margin::symmetric(5, 4))
                                                .show(ui, |ui| {
                                                    ui.horizontal(|ui| {
                                                        ui.vertical(|ui| {
                                                            ui.set_max_width(114.0);
                                                            if ui
                                                                .add(egui::Label::new(egui::RichText::new(&rec.name).font(font_bold(11.0)).color(Color32::from_rgb(243, 244, 246))).sense(Sense::click()))
                                                                .clicked()
                                                            {
                                                                play_rec = true;
                                                            }
                                                            ui.label(
                                                                egui::RichText::new(format!("{:.3}s · {}kHz", rec.duration_seconds, rec.sample_rate / 1000))
                                                                    .monospace()
                                                                    .size(10.0)
                                                                    .color(TEXT_MUTED),
                                                            );
                                                        });
                                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                            if ui.add(egui::Button::new(egui::RichText::new("×").color(TEXT_MUTED)).frame(false)).clicked() {
                                                                remove_rec = true;
                                                            }
                                                            egui::Frame::NONE
                                                                .fill(Color32::from_rgb(42, 29, 23))
                                                                .stroke(Stroke::new(1.0, Color32::from_rgb(124, 45, 18)))
                                                                .corner_radius(CornerRadius::same(3))
                                                                .inner_margin(egui::Margin::symmetric(5, 2))
                                                                .show(ui, |ui| {
                                                                    ui.label(egui::RichText::new("SOURCE").font(font_bold(9.5)).color(Color32::from_rgb(249, 115, 22)));
                                                                });
                                                        });
                                                    });
                                                });
                                            ui.add_space(2.0);
                                        }
                                        if play_rec {
                                            self.play_recording();
                                        }
                                        if remove_rec {
                                            self.audio.send(AudioCommand::Stop);
                                            self.project.recordings.clear();
                                            self.active_recording_id = None;
                                            self.decoded_audio.clear();
                                            self.cached_stft = None;
                                            self.spec_texture = None;
                                            self.waveform_minmax.clear();
                                        }

                                        let mut click_loop: Option<String> = None;
                                        let mut delete_loop: Option<String> = None;
                                        for lp in &self.project.loops {
                                            let is_sel = self.selected_loop_id.as_deref() == Some(lp.id.as_str());
                                            let row_bg = if is_sel { ROW_SELECTED } else { Color32::TRANSPARENT };
                                            egui::Frame::NONE
                                                .fill(row_bg)
                                                .corner_radius(CornerRadius::same(3))
                                                .inner_margin(egui::Margin::symmetric(5, 4))
                                                .show(ui, |ui| {
                                                    ui.horizontal(|ui| {
                                                        ui.vertical(|ui| {
                                                            ui.set_max_width(112.0);
                                                            if ui
                                                                .add(egui::Label::new(egui::RichText::new(&lp.name).font(font_bold(11.0)).color(TEXT_PRIMARY)).sense(Sense::click()))
                                                                .clicked()
                                                            {
                                                                click_loop = Some(lp.id.clone());
                                                            }
                                                            let dur = self
                                                                .built_loops
                                                                .get(&lp.id)
                                                                .map(|b| b.num_frames() as f64 / b.sample_rate.max(1) as f64)
                                                                .unwrap_or(lp.target_duration_seconds);
                                                            ui.label(egui::RichText::new(format!("{:.3}s · {}", dur, lp.mode)).monospace().size(10.0).color(TEXT_MUTED));
                                                        });
                                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                            if ui.add(egui::Button::new(egui::RichText::new("×").color(TEXT_MUTED)).frame(false)).clicked() {
                                                                delete_loop = Some(lp.id.clone());
                                                            }
                                                            egui::Frame::NONE
                                                                .fill(Color32::from_rgb(35, 30, 51))
                                                                .stroke(Stroke::new(1.0, Color32::from_rgb(76, 29, 149)))
                                                                .corner_radius(CornerRadius::same(3))
                                                                .inner_margin(egui::Margin::symmetric(5, 2))
                                                                .show(ui, |ui| {
                                                                    ui.label(
                                                                        egui::RichText::new(format!("{:.0} rpm", lp.target_rpm))
                                                                            .font(font_bold(9.5))
                                                                            .color(Color32::from_rgb(196, 181, 253)),
                                                                    );
                                                                });
                                                        });
                                                    });
                                                });
                                            ui.add_space(2.0);
                                        }

                                        if let Some(lid) = click_loop {
                                            self.play_loop(&lid);
                                        }
                                        if let Some(lid) = delete_loop {
                                            self.project.loops.retain(|l| l.id != lid);
                                            self.raw_loops.remove(&lid);
                                            self.built_loops.remove(&lid);
                                            if self.selected_loop_id.as_deref() == Some(lid.as_str()) {
                                                self.selected_loop_id = self.project.loops.first().map(|l| l.id.clone());
                                            }
                                            self.sync_simulator_slots();
                                        }
                                    });
                            });

                        ui.add_space(6.0);
                        if qt_dashed_dropzone(ui, "IMPORT STABLE LOOPS", "Loop Bank · drop or click", 48.0).clicked() {
                            if let Some(files) = rfd::FileDialog::new()
                                .add_filter("Audio Files", &["wav", "mp3", "flac", "ogg"])
                                .pick_files()
                            {
                                self.import_steady_loops(&files);
                            }
                        }
                        ui.add_space(4.0);
                        let total_s: f64 = (self.project.recordings.iter().map(|r| r.duration_seconds).sum::<f64>()
                            + self
                                .project
                                .loops
                                .iter()
                                .map(|l| {
                                    self.built_loops
                                        .get(&l.id)
                                        .map(|b| b.num_frames() as f64 / b.sample_rate.max(1) as f64)
                                        .unwrap_or(0.0)
                                })
                                .sum::<f64>())
                        .max(0.0);
                        let n_samples = self.project.recordings.len() + self.project.loops.len();
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new(format!("Samples: {n_samples}")).size(10.5).color(TEXT_MUTED));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.label(
                                    egui::RichText::new(format!("Total: 0:{total_s:06.3}"))
                                        .monospace()
                                        .size(10.5)
                                        .color(TEXT_MUTED),
                                );
                            });
                        });
                    });
            });

        // ── RIGHT INSPECTOR SIDEBAR (Always renders all 4 SAMPLE/LOOP/LOUDNESS/BLEND DATA cards!) ───
        egui::SidePanel::right("inspector_sidebar")
            .frame(egui::Frame::NONE.fill(BG_WINDOW).inner_margin(egui::Margin { left: 3, right: 4, top: 4, bottom: 4 }))
            .exact_width(304.0)
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(egui::Margin::symmetric(8, 8))
                    .show(ui, |ui| {
                        ui.label(egui::RichText::new("INSPECTOR").font(font_bold(11.0)).color(TEXT_MUTED));
                        ui.add_space(6.0);

                        let sel_idx = self
                            .selected_loop_id
                            .as_deref()
                            .and_then(|id| self.project.loops.iter().position(|l| l.id == id));

                        let mut dummy_lp = LoopDefinition {
                            id: String::new(),
                            name: String::new(),
                            segment_id: String::new(),
                            recording_id: String::new(),
                            target_rpm: 1000.0,
                            measured_rpm: 1000.0,
                            source_center_seconds: 0.0,
                            source_start_seconds: 0.0,
                            source_end_seconds: 0.0,
                            loop_start_sample: 0,
                            loop_end_sample: 0,
                            crossfade: Default::default(),
                            target_duration_seconds: 1.0,
                            pitch_flatten: true,
                            level_envelope: true,
                            is_imported_steady: false,
                            imported_file_path: String::new(),
                            mode: "resynthesis".into(),
                            natural_drift: 0.0,
                            noise_texture: 0.0,
                            growl_amount: 0.0,
                            gain_db: 0.0,
                            pan: 0.0,
                            category: "On-load".into(),
                            loudness: Default::default(),
                        };

                        let has_sel = sel_idx.is_some();
                        let sel_id = self.selected_loop_id.clone().unwrap_or_default();
                        let mut changed_gain = false;
                        let mut apply_loudness_all = false;
                        let mut reset_loudness_all = false;

                        let sorted_rpms: Vec<f64> = {
                            let mut v: Vec<f64> = self.project.loops.iter().map(|l| l.target_rpm).collect();
                            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                            v
                        };

                        egui::ScrollArea::vertical().id_salt("inspector_scroll").show(ui, |ui| {
                            ui.add_enabled_ui(has_sel, |ui| {
                                let lp: &mut LoopDefinition = match sel_idx {
                                    Some(idx) => &mut self.project.loops[idx],
                                    None => &mut dummy_lp,
                                };

                                studio_group(ui, "SAMPLE", |ui| {
                                    egui::Grid::new("insp_sample_grid").num_columns(2).spacing([8.0, 5.0]).show(ui, |ui| {
                                        ui.label("Name");
                                        ui.add_sized([180.0, 27.0], egui::TextEdit::singleline(&mut lp.name));
                                        ui.end_row();

                                        ui.label("RPM");
                                        ui.horizontal(|ui| {
                                            qt_spinbox_f64(ui, "insp_rpm", &mut lp.target_rpm, 100.0..=25000.0, 25.0, 0, "", 114.0);
                                            if centered_button(ui, "÷2", Vec2::new(29.0, 27.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                                                lp.target_rpm = (lp.target_rpm * 0.5).max(100.0);
                                            }
                                            if centered_button(ui, "×2", Vec2::new(29.0, 27.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                                                lp.target_rpm = (lp.target_rpm * 2.0).min(25000.0);
                                            }
                                        });
                                        ui.end_row();

                                        ui.label("Gain (dB)");
                                        changed_gain |= qt_spinbox_f64(ui, "insp_gain", &mut lp.gain_db, -24.0..=24.0, 0.5, 1, " dB", 180.0).changed();
                                        ui.end_row();

                                        ui.label("Pan");
                                        changed_gain |= studio_slider_f64(ui, &mut lp.pan, -1.0..=1.0, 180.0).changed();
                                        ui.end_row();

                                        ui.label("Category");
                                        qt_combobox(
                                            ui,
                                            "insp_cat_qt",
                                            &mut lp.category,
                                            &[
                                                ("On-load".into(), "On-load"),
                                                ("Off-load".into(), "Off-load"),
                                                ("Idle".into(), "Idle"),
                                                ("Steady".into(), "Steady"),
                                                ("Exhaust".into(), "Exhaust"),
                                                ("Intake".into(), "Intake"),
                                                ("Mechanical".into(), "Mechanical"),
                                                ("Limiter".into(), "Limiter"),
                                            ],
                                            180.0,
                                        );
                                        ui.end_row();
                                    });
                                });

                                ui.add_space(6.0);

                                studio_group(ui, "LOOP", |ui| {
                                    let nf = self.built_loops.get(&sel_id).map(|b| b.num_frames()).unwrap_or(lp.loop_end_sample);
                                    egui::Grid::new("insp_loop_grid").num_columns(2).spacing([8.0, 5.0]).show(ui, |ui| {
                                        ui.label("Start (samples)");
                                        studio_readonly_box(ui, &format!("{}", lp.loop_start_sample), 144.0);
                                        ui.end_row();
                                        ui.label("End (samples)");
                                        studio_readonly_box(ui, &format!("{nf}"), 144.0);
                                        ui.end_row();
                                        ui.label("Crossfade (ms)");
                                        studio_readonly_box(ui, &format!("{:.1} ms", lp.crossfade.length_ms), 144.0);
                                        ui.end_row();
                                        ui.label("Fade curve");
                                        studio_readonly_box(ui, "Auto (seamless)", 144.0);
                                        ui.end_row();
                                    });
                                    ui.checkbox(&mut lp.pitch_flatten, "RPM Pitch Flatten (remove sweep glide)");
                                    ui.checkbox(&mut lp.level_envelope, "Flatten Amplitude Slope");
                                });

                                ui.add_space(6.0);

                                studio_group(ui, "LOUDNESS", |ui| {
                                    egui::Grid::new("insp_loud_grid").num_columns(2).spacing([8.0, 5.0]).show(ui, |ui| {
                                        ui.label("Mode");
                                        qt_combobox(
                                            ui,
                                            "insp_lmode_qt",
                                            &mut lp.loudness.mode,
                                            &[
                                                ("rms".to_string(), "RMS-I (dBFS)"),
                                                ("peak".to_string(), "Peak (dBFS)"),
                                            ],
                                            154.0,
                                        );
                                        ui.end_row();

                                        ui.label("Target");
                                        qt_spinbox_f64(ui, "insp_ltgt", &mut lp.loudness.target_dbfs, -36.0..=-0.5, 0.5, 2, " dBFS", 154.0);
                                        ui.end_row();

                                        let (rms_txt, pk_txt) = if let Some(b) = self.built_loops.get(&sel_id) {
                                            (
                                                format!("{:.1} dBFS", measure_rms_dbfs(&b.samples)),
                                                format!("{:.1} dBFS", measure_peak_dbfs(&b.samples)),
                                            )
                                        } else {
                                            ("—".into(), "—".into())
                                        };
                                        ui.label("Measured");
                                        ui.label(&rms_txt);
                                        ui.end_row();
                                        ui.label("Normalization");
                                        ui.label(egui::RichText::new(if has_sel && lp.loudness.applied { "applied" } else { "not applied" }).color(TEXT_MUTED));
                                        ui.end_row();
                                        ui.label("Result RMS");
                                        ui.label(&rms_txt);
                                        ui.end_row();
                                        ui.label("Peak");
                                        ui.label(egui::RichText::new(pk_txt).color(ACCENT_GREEN));
                                        ui.end_row();
                                    });

                                    ui.add_space(4.0);
                                    let bw = (ui.available_width() - 6.0) * 0.5;
                                    ui.horizontal(|ui| {
                                        if centered_button(ui, "APPLY", Vec2::new(bw, 24.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, true).clicked() {
                                            lp.loudness.applied = true;
                                            changed_gain = true;
                                        }
                                        if centered_button(ui, "APPLY ALL", Vec2::new(bw, 24.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, true).clicked() {
                                            apply_loudness_all = true;
                                        }
                                    });
                                    ui.horizontal(|ui| {
                                        if centered_button(ui, "REVERT", Vec2::new(bw, 24.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                                            lp.loudness.applied = false;
                                            lp.gain_db = 0.0;
                                            changed_gain = true;
                                        }
                                        if centered_button(ui, "RESET ALL", Vec2::new(bw, 24.0), BG_CARD, BORDER_BTN, ACCENT_RED, false).clicked() {
                                            reset_loudness_all = true;
                                        }
                                    });
                                });

                                ui.add_space(6.0);

                                let cur_rpm = lp.target_rpm;
                                studio_group(ui, "BLEND DATA", |ui| {
                                    let prev = sorted_rpms.iter().copied().filter(|&r| r < cur_rpm - 1.0).last();
                                    let next = sorted_rpms.iter().copied().find(|&r| r > cur_rpm + 1.0);
                                    egui::Grid::new("insp_blend_grid").num_columns(2).spacing([8.0, 3.0]).show(ui, |ui| {
                                        ui.label("Prev RPM");
                                        ui.label(if has_sel { prev.map(|r| format!("{r:.0} rpm")).unwrap_or_else(|| "None (lowest loop)".into()) } else { "—".into() });
                                        ui.end_row();
                                        ui.label("This RPM (peak)");
                                        ui.label(if has_sel { format!("{cur_rpm:.0} rpm") } else { "—".into() });
                                        ui.end_row();
                                        ui.label("Next RPM");
                                        ui.label(if has_sel { next.map(|r| format!("{r:.0} rpm")).unwrap_or_else(|| "None (highest loop)".into()) } else { "—".into() });
                                        ui.end_row();
                                        ui.label("Cents → prev");
                                        ui.label(if has_sel { prev.map(|p| format!("{:+.0} ¢", 1200.0 * (p / cur_rpm.max(1.0)).log2())).unwrap_or_else(|| "—".into()) } else { "—".into() });
                                        ui.end_row();
                                        ui.label("Cents → next");
                                        ui.label(if has_sel { next.map(|n| format!("{:+.0} ¢", 1200.0 * (n / cur_rpm.max(1.0)).log2())).unwrap_or_else(|| "—".into()) } else { "—".into() });
                                        ui.end_row();
                                    });
                                });
                            });
                        });

                        if has_sel {
                            if changed_gain {
                                self.apply_loudness_and_gain_to_loop(&sel_id);
                                self.sync_simulator_slots();
                            }
                            if let Some(idx) = sel_idx {
                                if apply_loudness_all {
                                    let mode = self.project.loops[idx].loudness.mode.clone();
                                    let tgt = self.project.loops[idx].loudness.target_dbfs;
                                    let ids: Vec<String> = self.project.loops.iter().map(|l| l.id.clone()).collect();
                                    for l in &mut self.project.loops {
                                        l.loudness.mode = mode.clone();
                                        l.loudness.target_dbfs = tgt;
                                        l.loudness.applied = true;
                                    }
                                    for id in ids {
                                        self.apply_loudness_and_gain_to_loop(&id);
                                    }
                                    self.sync_simulator_slots();
                                }
                            }
                            if reset_loudness_all {
                                let ids: Vec<String> = self.project.loops.iter().map(|l| l.id.clone()).collect();
                                for l in &mut self.project.loops {
                                    l.loudness.applied = false;
                                    l.gain_db = 0.0;
                                }
                                for id in ids {
                                    self.apply_loudness_and_gain_to_loop(&id);
                                }
                                self.sync_simulator_slots();
                            }
                        }
                    });
            });

        // ── CENTRAL WORKSPACE (4 TABS + QTabWidget::pane border) ─────────────
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(BG_WINDOW).inner_margin(egui::Margin::symmetric(3, 4)))
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    for (tab, label) in [
                        (ActiveTab::SweepExtractor, "SWEEP EXTRACTOR"),
                        (ActiveTab::LoopEditor, "LOOP EDITOR"),
                        (ActiveTab::CarSimulator, "CAR SIMULATOR"),
                        (ActiveTab::Export, "EXPORT"),
                    ] {
                        if studio_tab_button(ui, label, self.active_tab == tab).clicked() {
                            self.active_tab = tab;
                        }
                    }
                });

                egui::Frame::NONE
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .corner_radius(CornerRadius { nw: 0, ne: 4, sw: 4, se: 4 })
                    .inner_margin(egui::Margin::symmetric(8, 8))
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 5.0;
                        ui.set_min_height(ui.available_height());
                        match self.active_tab {
                ActiveTab::SweepExtractor => {
                    self.draw_sweep_extractor_tab(ui, &snap);
                }
                ActiveTab::LoopEditor => {
                    let all_loops_snapshot = self.project.loops.clone();
                    let sel_id = self.selected_loop_id.clone();
                    let built_snap = sel_id.as_deref().and_then(|id| self.built_loops.get(id)).cloned();
                    let ph = if snap.is_playing && !self.playing_recording {
                        Some(snap.position_seconds)
                    } else {
                        None
                    };
                    let lp_mut = sel_id
                        .as_deref()
                        .and_then(|id| self.project.loops.iter_mut().find(|l| l.id == id));
                    let le_actions = draw_loop_editor(
                        ui,
                        &mut self.loop_editor,
                        &all_loops_snapshot,
                        sel_id.as_deref(),
                        lp_mut,
                        built_snap.as_ref(),
                        ph,
                    );
                    for act in le_actions {
                        match act {
                            LoopEditorAction::SelectLoop(id) => {
                                self.selected_loop_id = Some(id);
                            }
                            LoopEditorAction::AuditionLoop => {
                                if let Some(id) = self.selected_loop_id.clone() {
                                    self.play_loop(&id);
                                }
                            }
                            LoopEditorAction::PreviewSeam => {
                                if let Some(id) = self.selected_loop_id.clone() {
                                    if let Some(b) = self.built_loops.get(&id) {
                                        let nf = b.num_frames();
                                        let dur_s = nf as f64 / b.sample_rate.max(1) as f64;
                                        self.play_loop(&id);
                                        self.audio.send(AudioCommand::SeekSeconds((dur_s - 0.35).max(0.0)));
                                    }
                                }
                            }
                            LoopEditorAction::StopAudio => {
                                self.audio.send(AudioCommand::Stop);
                            }
                            LoopEditorAction::SwapHalves => {
                                if let Some(id) = self.selected_loop_id.clone() {
                                    for map in [&mut self.raw_loops, &mut self.built_loops] {
                                        if let Some(b) = map.get_mut(&id) {
                                            let half = b.samples.len() / 2;
                                            b.samples.rotate_left(half);
                                        }
                                    }
                                    self.sync_simulator_slots();
                                    self.status_msg = "Swapped loop halves to relocate seam.".into();
                                }
                            }
                            LoopEditorAction::RebuildLoop => {
                                if let (Some(id), Some(rec_id)) = (self.selected_loop_id.clone(), self.active_recording_id.clone()) {
                                    if let (Some(dec), Some(rec), Some(lp)) = (
                                        self.decoded_audio.get(&rec_id),
                                        self.project.recordings.iter().find(|r| r.id == rec_id),
                                        self.project.loops.iter().find(|l| l.id == id),
                                    ) {
                                        if !lp.is_imported_steady {
                                            let raw = build_sweep_seamless_loop(&dec.mono, dec.sample_rate, &rec.rpm_curve, lp, &rec.engine_config, None);
                                            self.raw_loops.insert(id.clone(), raw);
                                            self.apply_loudness_and_gain_to_loop(&id);
                                            self.sync_simulator_slots();
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                ActiveTab::CarSimulator => {
                    draw_simulator_view(ui, &mut self.simulator, &self.audio, &snap.telemetry);
                }
                ActiveTab::Export => {
                    draw_export_view(
                        ui,
                        &mut self.export_ui,
                        &self.project,
                        &self.built_loops,
                        self.master_volume,
                        self.apply_vol_on_export,
                    );
                }
            }
                    });
        });
    }
}

impl RedFoxApp {
    fn draw_sweep_extractor_tab(&mut self, ui: &mut egui::Ui, snap: &crate::audio_io::AudioSnapshot) {
        let total_w = ui.available_width();
        let ctrl_w = 314.0_f32.min(total_w * 0.35);
        let canvas_w = (total_w - ctrl_w - 10.0).max(260.0);

        ui.horizontal_top(|ui| {
            // LEFT: Spectrogram Canvas + Exact 172x98 Vertical Loop Card Strip
            ui.vertical(|ui| {
                ui.set_width(canvas_w);
                let strip_h = 104.0;
                let canvas_h = (ui.available_height() - strip_h - 8.0).max(240.0);

                ui.allocate_ui(Vec2::new(canvas_w, canvas_h), |ui| {
                    let (curve, eng) = self
                        .active_recording()
                        .map(|r| (r.rpm_curve.clone(), r.engine_config.clone()))
                        .unwrap_or_default();
                    let ph = if snap.is_playing && self.playing_recording {
                        Some(snap.position_seconds)
                    } else {
                        None
                    };
                    let actions = draw_sweep_canvas(
                        ui,
                        &mut self.canvas,
                        self.spec_texture.as_ref(),
                        &self.waveform_minmax,
                        &curve,
                        &self.harmonic_tracks,
                        &self.project.sweep_targets,
                        self.selected_target,
                        &eng,
                        self.contour_mode,
                        ph,
                    );
                    self.handle_canvas_actions(actions);
                });

                ui.add_space(4.0);
                // Bottom Extracted Loop Card Strip (exact 172x96 vertical cards matching loop_card_strip.py)
                egui::ScrollArea::horizontal()
                    .id_salt("bottom_loop_strip")
                    .max_height(strip_h)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let mut play_id = None;
                            let mut del_id = None;
                            for (i, lp) in self.project.loops.iter().enumerate() {
                                let is_sel = self.selected_loop_id.as_deref() == Some(lp.id.as_str());
                                let card_bg = if is_sel { Color32::from_rgb(32, 36, 46) } else { Color32::from_rgb(23, 26, 33) };
                                let card_bdr = if is_sel { ACCENT_ORANGE } else { Color32::from_rgb(46, 51, 64) };
                                egui::Frame::NONE
                                    .fill(card_bg)
                                    .corner_radius(CornerRadius::same(6))
                                    .stroke(Stroke::new(1.0, card_bdr))
                                    .inner_margin(egui::Margin::symmetric(7, 5))
                                    .show(ui, |ui| {
                                        // VERTICAL layout inside each card (fixes horizontal overlap!)
                                        ui.vertical(|ui| {
                                            ui.set_width(158.0);
                                            ui.horizontal(|ui| {
                                                ui.label(egui::RichText::new(format!("{}", i + 1)).strong().size(11.0).color(TEXT_MUTED));
                                                if ui
                                                    .add(egui::Label::new(egui::RichText::new(format!("{:.0} rpm", lp.target_rpm)).strong().size(12.0).color(Color32::WHITE)).sense(Sense::click()))
                                                    .clicked()
                                                {
                                                    play_id = Some(lp.id.clone());
                                                }
                                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                    if ui.small_button("×").clicked() {
                                                        del_id = Some(lp.id.clone());
                                                    }
                                                    if ui.small_button("▶").clicked() {
                                                        play_id = Some(lp.id.clone());
                                                    }
                                                });
                                            });
                                            if let Some(b) = self.built_loops.get(&lp.id) {
                                                let (wrect, wresp) = ui.allocate_exact_size(Vec2::new(158.0, 40.0), Sense::click());
                                                if wresp.clicked() {
                                                    play_id = Some(lp.id.clone());
                                                }
                                                let wp = ui.painter_at(wrect);
                                                wp.rect_filled(wrect, CornerRadius::same(2), Color32::from_rgb(17, 19, 24));
                                                let nf = b.num_frames();
                                                let ch = b.channels.max(1) as usize;
                                                let mid = wrect.center().y;
                                                let hh = wrect.height() * 0.44;
                                                let cols = 88usize;
                                                if nf > 4 {
                                                    let mut pk = 1e-4f32;
                                                    for k in (0..nf).step_by((nf / 256).max(1)) {
                                                        pk = pk.max(b.samples[k * ch].abs());
                                                    }
                                                    for c in 0..cols {
                                                        let a = (c * nf) / cols;
                                                        let e = (((c + 1) * nf) / cols).max(a + 1).min(nf);
                                                        let mut mn = 1.0f32;
                                                        let mut mx = -1.0f32;
                                                        let step = ((e - a) / 8).max(1);
                                                        for k in (a..e).step_by(step) {
                                                            let s = b.samples[k * ch] / pk;
                                                            if s < mn { mn = s; }
                                                            if s > mx { mx = s; }
                                                        }
                                                        let x = wrect.left() + (c as f32 / (cols - 1) as f32) * wrect.width();
                                                        wp.line_segment(
                                                            [
                                                                egui::pos2(x, mid - mx.clamp(-1.0, 1.0) * hh),
                                                                egui::pos2(x, mid - mn.clamp(-1.0, 1.0) * hh),
                                                            ],
                                                            Stroke::new(1.0, Color32::from_rgb(212, 216, 227)),
                                                        );
                                                    }
                                                }
                                                let dur = nf as f64 / b.sample_rate.max(1) as f64;
                                                ui.label(
                                                    egui::RichText::new(format!("0:{dur:06.3}   loop {nf} smp"))
                                                        .monospace()
                                                        .size(9.5)
                                                        .color(TEXT_MUTED),
                                                );
                                            }
                                        });
                                    });
                            }
                            if let Some(id) = play_id {
                                self.play_loop(&id);
                            }
                            if let Some(id) = del_id {
                                self.project.loops.retain(|l| l.id != id);
                                self.raw_loops.remove(&id);
                                self.built_loops.remove(&id);
                                self.sync_simulator_slots();
                            }
                        });
                    });
            });

            // RIGHT: 5-Section Extractor Controls Panel (exact QGroupBox layout)
            ui.vertical(|ui| {
                ui.set_width(ctrl_w);
                egui::ScrollArea::vertical().id_salt("extractor_ctrl_scroll").show(ui, |ui| {
                    ui.add_space(4.0);
                    // ── 01 ENGINE & RPM RANGE (Always shows full controls, even before import!) ─
                    studio_group(ui, "01 ENGINE & RPM RANGE", |ui| {
                        let mut rebuild_spec = false;
                        let mut wave_mix = self.canvas.wave_mix;
                        let mut disp_hz = self.canvas.display_max_hz;
                        {
                            let (eng, rpm_set) = if let Some(rec) = self.active_recording_mut() {
                                (&mut rec.engine_config, &mut rec.rpm_settings)
                            } else {
                                (&mut self.default_engine_cfg, &mut self.default_rpm_settings)
                            };
                            ui.horizontal(|ui| {
                                ui.label("Engine");
                                qt_spinbox_u32(ui, "ext_cyl", &mut eng.cylinders, 1..=16, 1, " cyl", 84.0);
                                qt_combobox(
                                    ui,
                                    "ext_str_qt",
                                    &mut eng.strokes,
                                    &[(4u32, "4-Stroke"), (2u32, "2-Stroke")],
                                    ui.available_width() - 2.0,
                                );
                            });
                            ui.label(
                                egui::RichText::new(format!(
                                    "RPM / Hz   {:.2} RPM/Hz  ({} cyl · {}-Stroke)",
                                    eng.rpm_per_hz(),
                                    eng.cylinders,
                                    eng.strokes
                                ))
                                .size(11.5)
                                .color(ACCENT_ORANGE),
                            );
                            ui.horizontal(|ui| {
                                ui.label("RPM Range");
                                qt_spinbox_f64(ui, "ext_idle", &mut eng.idle_rpm, 300.0..=3000.0, 25.0, 0, "", 90.0);
                                ui.label("–");
                                qt_spinbox_f64(ui, "ext_red", &mut eng.redline_rpm, 1200.0..=18000.0, 50.0, 0, "", 90.0);
                            });
                            ui.horizontal(|ui| {
                                ui.label("Smooth");
                                studio_slider_f64(ui, &mut rpm_set.smoothing_strength, 0.0..=1.0, 155.0);
                                ui.label(format!("{:.0}", rpm_set.smoothing_strength * 10.0));
                            });
                            ui.horizontal(|ui| {
                                ui.label("Search Hz");
                                qt_spinbox_f64(ui, "ext_f0", &mut rpm_set.min_freq_hz, 5.0..=500.0, 2.0, 0, " Hz", 96.0);
                                qt_spinbox_f64(ui, "ext_f1", &mut rpm_set.max_freq_hz, 100.0..=4000.0, 10.0, 0, " Hz", 96.0);
                            });
                            ui.horizontal(|ui| {
                                ui.label("Wave ⇄ Spec");
                                studio_slider_f32(ui, &mut wave_mix, 0.0..=1.0, 130.0);
                                ui.label(format!("{:.0}%", wave_mix * 100.0));
                            });
                            ui.horizontal(|ui| {
                                ui.label("Display Hz");
                                if studio_slider_f64(ui, &mut disp_hz, 600.0..=8000.0, 130.0).changed() {
                                    rebuild_spec = true;
                                }
                                ui.label(format!("{:.0} Hz", disp_hz));
                            });
                        }
                        self.canvas.wave_mix = wave_mix;
                        if rebuild_spec {
                            self.canvas.display_max_hz = disp_hz;
                            self.canvas.view_f1 = self.canvas.view_f1.min(disp_hz);
                            self.spec_dirty = true;
                        }
                        ui.add_space(4.0);
                        let clicked = ui
                            .add_enabled_ui(self.active_recording_id.is_some(), |ui| {
                                centered_button(
                                    ui,
                                    "ANALYZE SWEEP",
                                    Vec2::new(ui.available_width(), 32.0),
                                    ACCENT_ORANGE_BTN,
                                    ACCENT_ORANGE_BDR,
                                    Color32::WHITE,
                                    true,
                                )
                            })
                            .inner
                            .clicked();
                        if clicked {
                            self.run_analyze_sweep();
                        }
                    });

                    ui.add_space(6.0);

                    // ── 02 CONTOUR MODE ──────────────────────────────────────
                    studio_group(ui, "02 CONTOUR MODE", |ui| {
                        let tab_w = (ui.available_width() - 18.0) * 0.25;
                        ui.horizontal(|ui| {
                            for (m, lbl) in [
                                (ContourMode::View, "VIEW"),
                                (ContourMode::Bend, "BEND"),
                                (ContourMode::Tracks, "TRACKS"),
                                (ContourMode::Draw, "DRAW"),
                            ] {
                                let sel = self.contour_mode == m;
                                if centered_button(
                                    ui,
                                    lbl,
                                    Vec2::new(tab_w, 24.0),
                                    if sel { Color32::from_rgb(46, 30, 18) } else { BG_CARD },
                                    if sel { ACCENT_ORANGE } else { BORDER_BTN },
                                    if sel { Color32::WHITE } else { TEXT_PRIMARY },
                                    sel,
                                )
                                .clicked()
                                {
                                    self.contour_mode = m;
                                }
                            }
                        });
                        let tip = match self.contour_mode {
                            ContourMode::View => "VIEW: Drag dots ↔ along the curve (curve locked). Switch to BEND to move the curve ↕ up/down.",
                            ContourMode::Bend => "BEND: Drag yellow handles ↕ up/down onto bright glow lines (Ctrl+Z undoes).",
                            ContourMode::Tracks => "TRACKS: Click a harmonic line to lock. Shift+Click to stitch a piece.",
                            ContourMode::Draw => "DRAW: Click waypoints on spectrogram, then click Apply Drawn Contour.",
                        };
                        ui.label(egui::RichText::new(tip).size(10.0).color(TEXT_MUTED));

                        ui.horizontal(|ui| {
                            ui.label("Clicked Track Order:");
                            qt_combobox(
                                ui,
                                "ext_tord_qt",
                                &mut self.clicked_track_order,
                                &[
                                    (0.5, "0.5x"),
                                    (1.0, "1x"),
                                    (1.5, "1.5x"),
                                    (2.0, "2x"),
                                    (2.5, "2.5x"),
                                    (3.0, "3x"),
                                    (4.0, "4x"),
                                    (5.0, "5x"),
                                    (6.0, "6x"),
                                ],
                                126.0,
                            );
                        });
                        ui.horizontal(|ui| {
                            let w_apply = (ui.available_width() - 56.0).max(120.0);
                            if centered_button(ui, "Apply Drawn Contour", Vec2::new(w_apply, 22.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked()
                                && self.canvas.draw_waypoints.len() >= 2
                            {
                                self.push_curve_undo();
                                let wps = self.canvas.draw_waypoints.clone();
                                if let Some(rec) = self.active_recording_mut() {
                                    let rpms: Vec<(f64, f64)> = wps
                                        .iter()
                                        .map(|&(t, f)| (t, rec.engine_config.rpm_from_firing_freq(f)))
                                        .collect();
                                    let n_pts = ((rec.duration_seconds * 40.0) as usize).clamp(40, 1200);
                                    let mut pts = Vec::with_capacity(n_pts);
                                    for i in 0..n_pts {
                                        let t = (i as f64 / (n_pts - 1).max(1) as f64) * rec.duration_seconds;
                                        let rpm = if t <= rpms[0].0 {
                                            rpms[0].1
                                        } else if t >= rpms[rpms.len() - 1].0 {
                                            rpms[rpms.len() - 1].1
                                        } else {
                                            let mut val = rpms[0].1;
                                            for w in rpms.windows(2) {
                                                if t >= w[0].0 && t <= w[1].0 {
                                                    let frac = ((t - w[0].0) / (w[1].0 - w[0].0).max(1e-6)).clamp(0.0, 1.0);
                                                    val = w[0].1 + frac * (w[1].1 - w[0].1);
                                                    break;
                                                }
                                            }
                                            val
                                        };
                                        pts.push(RpmPoint {
                                            time_seconds: t,
                                            rpm: rpm.clamp(200.0, 20000.0),
                                            confidence: 1.0,
                                            source: "manual".into(),
                                        });
                                    }
                                    rec.rpm_curve = RpmCurve { points: pts, locked_regions: Vec::new() };
                                }
                                if !self.lock_rpm_labels {
                                    self.sync_targets_to_curve();
                                }
                                self.status_msg = "Applied drawn RPM contour.".into();
                            }
                            if centered_button(ui, "Clear", Vec2::new(48.0, 22.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                                self.canvas.draw_waypoints.clear();
                            }
                        });

                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Octave / Harmonic Shift:").size(10.5).color(TEXT_MUTED));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.checkbox(&mut self.canvas.range_only, "Range Only");
                            });
                        });
                        ui.label(
                            egui::RichText::new(if self.canvas.range_only {
                                format!("Scope: {:.2}s – {:.2}s", self.canvas.range_start_s, self.canvas.range_end_s)
                            } else {
                                "Scope: Full curve".into()
                            })
                            .size(10.0)
                            .color(ACCENT_ORANGE),
                        );
                        ui.horizontal(|ui| {
                            let bw = (ui.available_width() - 30.0) / 6.0;
                            for (lbl, m) in [("÷4", 0.25), ("÷3", 1.0 / 3.0), ("÷2", 0.5), ("×2", 2.0), ("×3", 3.0), ("×4", 4.0)] {
                                if centered_button(ui, lbl, Vec2::new(bw, 22.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                                    self.apply_octave_shift(m);
                                }
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.label("Custom:");
                            qt_spinbox_f64(ui, "ext_cshift", &mut self.custom_shift_mult, 0.1..=10.0, 0.1, 3, " ×", 150.0);
                            if centered_button(ui, "Apply", Vec2::new(56.0, 23.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                                let m = self.custom_shift_mult;
                                self.apply_octave_shift(m);
                            }
                        });
                    });

                    ui.add_space(6.0);

                    // ── 03 TARGETS (Always 96px tall dark list box, even when empty!) ─
                    studio_group(ui, "03 TARGETS (Click to isolate · Edit RPM)", |ui| {
                        egui::Frame::NONE
                            .fill(BG_LIST)
                            .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                            .corner_radius(CornerRadius::same(4))
                            .inner_margin(4.0)
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.set_min_height(92.0);
                                egui::ScrollArea::vertical()
                                    .id_salt("targets_list_box")
                                    .min_scrolled_height(92.0)
                                    .max_height(110.0)
                                    .show(ui, |ui| {
                                        ui.set_min_height(90.0);
                                        let mut sel_click = None;
                                        for (i, t) in self.project.sweep_targets.iter().enumerate() {
                                            let is_sel = self.selected_target == Some(i);
                                            let row_txt = format!(
                                                "{:02}  {:<7}  {:>4.0} rpm  {:>4} ms",
                                                i + 1,
                                                t.category.to_uppercase(),
                                                t.target_rpm,
                                                t.duration_ms
                                            );
                                            let (rrect, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 20.0), Sense::click());
                                            let rp = ui.painter_at(rrect);
                                            if is_sel {
                                                rp.rect_filled(rrect, CornerRadius::same(2), ROW_SELECTED);
                                            } else if resp.hovered() {
                                                rp.rect_filled(rrect, CornerRadius::same(2), Color32::from_rgb(32, 36, 46));
                                            }
                                            rp.text(
                                                egui::pos2(rrect.left() + 5.0, rrect.center().y),
                                                egui::Align2::LEFT_CENTER,
                                                row_txt,
                                                egui::FontId::monospace(11.5),
                                                if is_sel { Color32::WHITE } else { TEXT_PRIMARY },
                                            );
                                            if resp.clicked() {
                                                sel_click = Some(if is_sel { None } else { Some(i) });
                                            }
                                        }
                                        if let Some(s) = sel_click {
                                            self.selected_target = s;
                                        }
                                    });
                            });

                        if let Some(sel) = self.selected_target {
                            if let Some(t) = self.project.sweep_targets.get_mut(sel) {
                                ui.horizontal(|ui| {
                                    ui.label(egui::RichText::new(format!("Target #{:02} RPM:", sel + 1)).size(11.0).color(ACCENT_ORANGE));
                                    qt_spinbox_f64(ui, "sel_tgt_rpm", &mut t.target_rpm, 250.0..=20000.0, 25.0, 0, " rpm", 120.0);
                                });
                            }
                        }

                        ui.horizontal(|ui| {
                            ui.checkbox(&mut self.lock_rpm_labels, "Lock RPM Labels");
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.small_button("Sort").clicked() {
                                    self.project
                                        .sweep_targets
                                        .sort_by(|a, b| a.target_rpm.partial_cmp(&b.target_rpm).unwrap_or(std::cmp::Ordering::Equal));
                                }
                                if ui.small_button("Sync").clicked() {
                                    self.sync_targets_to_curve();
                                }
                            });
                        });
                        ui.horizontal(|ui| {
                            ui.label("Count");
                            let mut cnt = self.target_count as u32;
                            if qt_spinbox_u32(ui, "ext_cnt", &mut cnt, 1..=20, 1, "", 102.0).changed() {
                                self.target_count = cnt as usize;
                            }
                            qt_spinbox_u32(ui, "ext_tdur", &mut self.target_dur_ms, 250..=4000, 50, " ms", 102.0);
                        });
                        let w2 = (ui.available_width() - 6.0) * 0.5;
                        ui.horizontal(|ui| {
                            if centered_button(ui, "AUTO-PICK", Vec2::new(w2, 24.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                                self.auto_pick_targets();
                            }
                            if centered_button(ui, "+ ADD IDLE", Vec2::new(w2, 24.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                                self.add_idle_target();
                            }
                        });
                        let row_w = ui.available_width() - 12.0;
                        let w_cursor = (row_w * 0.44).round();
                        let w_rem = (row_w * 0.28).round();
                        let w_clr = (row_w - w_cursor - w_rem).max(50.0);
                        ui.horizontal(|ui| {
                            if centered_button(ui, "ADD AT CURSOR", Vec2::new(w_cursor, 25.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                                if let Some(rec) = self.active_recording() {
                                    let t = self.canvas.cursor_t.clamp(0.05, rec.duration_seconds - 0.05);
                                    let rpm = if !rec.rpm_curve.is_empty() {
                                        (rec.rpm_curve.rpm_at(t) / 25.0).round() * 25.0
                                    } else {
                                        rec.engine_config.rpm_from_firing_freq(self.canvas.cursor_hz).clamp(300.0, 18000.0)
                                    };
                                    let half = (self.target_dur_ms as f64 / 2000.0).max(0.12);
                                    self.project.sweep_targets.push(SweepTargetItem {
                                        target_rpm: rpm,
                                        center_seconds: t,
                                        start_seconds: (t - half).max(0.0),
                                        end_seconds: (t + half).min(rec.duration_seconds),
                                        duration_ms: self.target_dur_ms,
                                        category: "On-load".into(),
                                    });
                                }
                            }
                            if centered_button(ui, "REMOVE", Vec2::new(w_rem, 25.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                                if let Some(sel) = self.selected_target.take() {
                                    if sel < self.project.sweep_targets.len() {
                                        self.project.sweep_targets.remove(sel);
                                    }
                                }
                            }
                            if centered_button(ui, "CLEAR", Vec2::new(w_clr, 25.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                                self.project.sweep_targets.clear();
                                self.selected_target = None;
                            }
                        });
                    });

                    ui.add_space(6.0);

                    // ── 04 REFINE & SYNTHESIS MODE ───────────────────────────
                    studio_group(ui, "04 REFINE & SYNTHESIS MODE", |ui| {
                        ui.horizontal(|ui| {
                            ui.label("Mode");
                            qt_combobox(
                                ui,
                                "ext_rmode_qt",
                                &mut self.refine_mode,
                                &[
                                    ("resynthesis".to_string(), "Resynthesis (default)"),
                                    ("harmonic".to_string(), "Harmonic Only"),
                                    ("standard".to_string(), "Standard Circular"),
                                ],
                                ui.available_width() - 4.0,
                            );
                        });
                        ui.horizontal(|ui| {
                            ui.label("Growl / Bite");
                            studio_slider_f64(ui, &mut self.growl_amount, 0.0..=1.0, 128.0);
                            ui.label(format!("{:.0}%", self.growl_amount * 100.0));
                        });
                        ui.horizontal(|ui| {
                            ui.label("Natural drift");
                            studio_slider_f64(ui, &mut self.natural_drift, 0.0..=1.0, 128.0);
                            ui.label(format!("{:.0}%", self.natural_drift * 100.0));
                        });
                        ui.horizontal(|ui| {
                            ui.label("Noise texture");
                            studio_slider_f64(ui, &mut self.noise_texture, 0.0..=1.0, 122.0);
                            ui.label(format!("{:.0}%", self.noise_texture * 100.0));
                        });
                        ui.label(
                            egui::RichText::new("Resynthesis measures the engine at each target RPM and rebuilds its exact harmonics + fresh shaped noise. Zero splices, seamless at any length.")
                                .size(10.0)
                                .color(TEXT_MUTED),
                        );
                        ui.add_space(4.0);
                        let clicked = ui
                            .add_enabled_ui(self.active_recording_id.is_some(), |ui| {
                                centered_button(
                                    ui,
                                    "EXTRACT LOOPS   →",
                                    Vec2::new(ui.available_width(), 38.0),
                                    Color32::from_rgb(248, 250, 252),
                                    Color32::from_rgb(203, 213, 225),
                                    TEXT_DARK,
                                    true,
                                )
                            })
                            .inner
                            .clicked();
                        if clicked {
                            self.extract_all_loops();
                        }
                    });

                    ui.add_space(6.0);

                    // ── 05 AUDIO EQ & FILTERS (DE-MUFFLE) ────────────────────
                    studio_group(ui, "05 AUDIO EQ & FILTERS (DE-MUFFLE)", |ui| {
                        let sel_eq_txt = if let Some(lid) = &self.selected_loop_id {
                            let lname = self.project.loops.iter().find(|l| &l.id == lid).map(|l| l.name.as_str()).unwrap_or("loop");
                            let active = self.project.loop_filters.get(lid).map(|f| f.is_active()).unwrap_or(false);
                            format!("Selected: {} ({})", lname, if active { "EQ Active" } else { "Raw" })
                        } else {
                            "Selected: (none)".into()
                        };
                        ui.label(egui::RichText::new(sel_eq_txt).monospace().size(10.5).color(ACCENT_ORANGE));
                        ui.horizontal(|ui| {
                            if ui.checkbox(&mut self.eq_ui.enabled, "Enable EQ").changed() {
                                // Toggling Enable EQ immediately applies/bypasses on selected loop if present
                                if let Some(lid) = self.selected_loop_id.clone() {
                                    let cfg = self.eq_ui.clone();
                                    self.apply_eq_to_loop(&lid, &cfg);
                                    self.sync_simulator_slots();
                                }
                            }
                            if qt_combobox(
                                ui,
                                "ext_eq_qt",
                                &mut self.eq_preset_key,
                                &[
                                    ("bypass".to_string(), "Preset: Off (Raw)"),
                                    ("demuffle".to_string(), "Preset: De-Muffle"),
                                    ("crisp_exhaust".to_string(), "Preset: Crisp Exhaust"),
                                    ("warm_low".to_string(), "Preset: Warm Low-End"),
                                    ("clean_highs".to_string(), "Preset: Clean Highs"),
                                ],
                                ui.available_width() - 4.0,
                            ) {
                                self.eq_ui = AudioFilterSettings::preset(&self.eq_preset_key);
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.label("High-Pass");
                            if studio_slider_f64(ui, &mut self.eq_ui.highpass_hz, 20.0..=400.0, 128.0).changed() {
                                self.eq_ui.enabled = true;
                            }
                            ui.label(if self.eq_ui.highpass_hz <= 22.0 { "Off".into() } else { format!("{:.0} Hz", self.eq_ui.highpass_hz) });
                        });
                        ui.horizontal(|ui| {
                            ui.label("Low-Pass");
                            if studio_slider_f64(ui, &mut self.eq_ui.lowpass_hz, 1500.0..=20000.0, 130.0).changed() {
                                self.eq_ui.enabled = true;
                            }
                            ui.label(if self.eq_ui.lowpass_hz >= 19500.0 { "Off".into() } else { format!("{:.1}k", self.eq_ui.lowpass_hz / 1000.0) });
                        });
                        ui.horizontal(|ui| {
                            ui.label("Crispness");
                            if studio_slider_f64(ui, &mut self.eq_ui.presence_db, -6.0..=12.0, 126.0).changed() {
                                self.eq_ui.enabled = true;
                            }
                            ui.label(format!("{:+.1} dB", self.eq_ui.presence_db));
                        });
                        ui.horizontal(|ui| {
                            ui.label("Mid Clarity");
                            if studio_slider_f64(ui, &mut self.eq_ui.clarity_db, -6.0..=9.0, 120.0).changed() {
                                self.eq_ui.enabled = true;
                            }
                            ui.label(format!("{:+.1} dB", self.eq_ui.clarity_db));
                        });
                        ui.horizontal(|ui| {
                            ui.label("Air Exciter");
                            if studio_slider_f64(ui, &mut self.eq_ui.air_exciter, 0.0..=1.0, 124.0).changed() {
                                self.eq_ui.enabled = true;
                            }
                            ui.label(format!("{:.0}%", self.eq_ui.air_exciter * 100.0));
                        });

                        let bw = (ui.available_width() - 6.0) * 0.5;
                        ui.horizontal(|ui| {
                            if centered_button(ui, "Apply Selected", Vec2::new(bw, 25.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                                self.eq_ui.enabled = true;
                                if let Some(lid) = self.selected_loop_id.clone() {
                                    let cfg = self.eq_ui.clone();
                                    self.apply_eq_to_loop(&lid, &cfg);
                                    self.sync_simulator_slots();
                                    self.status_msg = "Applied EQ to selected loop.".into();
                                }
                            }
                            if centered_button(ui, "Apply All", Vec2::new(bw, 25.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                                self.eq_ui.enabled = true;
                                let cfg = self.eq_ui.clone();
                                self.apply_eq_to_all(&cfg);
                                self.status_msg = "Applied EQ to all loops.".into();
                            }
                        });
                        ui.horizontal(|ui| {
                            if centered_button(ui, "Reset Selected", Vec2::new(bw, 24.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                                self.eq_ui = AudioFilterSettings::default();
                                self.eq_preset_key = "bypass".into();
                                if let Some(lid) = self.selected_loop_id.clone() {
                                    let cfg = self.eq_ui.clone();
                                    self.apply_eq_to_loop(&lid, &cfg);
                                    self.sync_simulator_slots();
                                }
                                self.status_msg = "Reset EQ on selected loop.".into();
                            }
                            if centered_button(ui, "Reset All", Vec2::new(bw, 24.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                                self.eq_ui = AudioFilterSettings::default();
                                self.eq_preset_key = "bypass".into();
                                let cfg = self.eq_ui.clone();
                                self.apply_eq_to_all(&cfg);
                                self.status_msg = "Reset EQ on all loops.".into();
                            }
                        });
                    });
                });
            });
        });
    }
}
