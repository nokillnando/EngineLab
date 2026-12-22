//! Exact 1:1 Batch Export tab matching the PySide6 `export_view.py`:
//! Left = QGroupBox settings + bordered Items to Export checklist + centered orange Batch Export button;
//! Right = full-height bordered Manifest Preview (manifest.json) monospace pane.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use eframe::egui::{self, Color32, CornerRadius, Stroke, Vec2};
use redfox_dsp::export::wav_export::{format_export_filename, write_audio_loop};
use redfox_dsp::loops::loop_builder::BuiltLoop;
use redfox_dsp::project::{ExportPreset, Project};

use crate::ui::theme::{
    centered_button, qt_combobox, qt_spinbox_f64, studio_group, studio_readonly_box, ACCENT_GREEN, ACCENT_ORANGE_BDR,
    ACCENT_ORANGE_BTN, BG_LIST, BORDER_SUBTLE, TEXT_MUTED,
};

pub struct ExportUiState {
    pub output_dir: String,
    pub engine_name: String,
    pub bank_name: String,
    pub preset: ExportPreset,
    pub export_volume_pct: f32,
    pub overwrite: bool,
    pub unchecked_ids: HashSet<String>,
    pub last_status: String,
}

impl Default for ExportUiState {
    fn default() -> Self {
        Self {
            output_dir: String::new(),
            engine_name: "untitled".into(),
            bank_name: "Base".into(),
            preset: ExportPreset::default(),
            export_volume_pct: 100.0,
            overwrite: true,
            unchecked_ids: HashSet::new(),
            last_status: String::new(),
        }
    }
}

pub fn draw_export_view(
    ui: &mut egui::Ui,
    state: &mut ExportUiState,
    project: &Project,
    built_loops: &HashMap<String, BuiltLoop>,
    master_volume: f32,
    apply_volume_on_export: bool,
) {
    if state.engine_name == "untitled" && !project.engine_name.is_empty() && project.engine_name != "untitled" {
        state.engine_name = project.engine_name.clone();
    }

    let total_w = ui.available_width();
    let left_w = (total_w * 0.49).max(360.0);
    let right_w = (total_w - left_w - 12.0).max(260.0);

    let engine_name = if state.engine_name.trim().is_empty() {
        "engine".to_string()
    } else {
        state.engine_name.trim().to_string()
    };
    let sample_rate_preview = if state.preset.sample_rate > 0 {
        state.preset.sample_rate
    } else {
        built_loops.values().next().map(|b| b.sample_rate).unwrap_or(44100)
    };
    let selected_loops: Vec<_> = project
        .loops
        .iter()
        .filter(|l| !state.unchecked_ids.contains(&l.id))
        .collect();

    let is_ogg = state.preset.audio_format == "ogg";
    let ext = if is_ogg { "ogg" } else { "wav" };

    let manifest_samples: Vec<serde_json::Value> = selected_loops
        .iter()
        .map(|lp| {
            let nf = built_loops.get(&lp.id).map(|b| b.num_frames()).unwrap_or(lp.loop_end_sample);
            let fname = format_export_filename(
                &state.preset.filename_template,
                &engine_name,
                lp.target_rpm,
                &lp.category,
                ext,
            );
            serde_json::json!({
                "id": lp.id,
                "file": fname,
                "rpm": lp.target_rpm.round() as i64,
                "measured_rpm": lp.measured_rpm,
                "gain_db": lp.gain_db,
                "pitch_cents": 0.0,
                "loop_start": 0,
                "loop_end": nf,
                "tags": [lp.category.to_lowercase()],
            })
        })
        .collect();
    let manifest_obj = serde_json::json!({
        "format_version": 1,
        "loop_position_units": "samples",
        "engine": engine_name,
        "bank": state.bank_name,
        "sample_rate": sample_rate_preview,
        "channels": 1,
        "samples": manifest_samples,
    });
    let manifest_text = serde_json::to_string_pretty(&manifest_obj).unwrap_or_default();

    ui.horizontal_top(|ui| {
        // LEFT COLUMN
        ui.vertical(|ui| {
            ui.set_width(left_w);

            studio_group(ui, "Batch WAV & Manifest Export Settings", |ui| {
                let fw = (left_w - 150.0).max(160.0);
                egui::Grid::new("export_settings_grid").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
                    ui.label("Engine Name:");
                    ui.add(egui::TextEdit::singleline(&mut state.engine_name).desired_width(fw));
                    ui.end_row();

                    ui.label("Bank Name:");
                    ui.add(egui::TextEdit::singleline(&mut state.bank_name).desired_width(fw));
                    ui.end_row();

                    ui.label("Export Source:");
                    studio_readonly_box(ui, "Authored Loops (Recommended)", fw);
                    ui.end_row();

                    ui.label("Audio Format:");
                    qt_combobox(
                        ui,
                        "exp_fmt_qt",
                        &mut state.preset.audio_format,
                        &[
                            ("wav_16".to_string(), "WAV PCM 16-bit (.wav)"),
                            ("wav_24".to_string(), "WAV PCM 24-bit (.wav)"),
                            ("wav_float".to_string(), "WAV 32-bit Float (.wav)"),
                            ("ogg".to_string(), "OGG Vorbis (.ogg)"),
                        ],
                        fw,
                    );
                    ui.end_row();

                    ui.label("Sample Rate:");
                    qt_combobox(
                        ui,
                        "exp_sr_qt",
                        &mut state.preset.sample_rate,
                        &[
                            (0u32, "Match source"),
                            (44100u32, "44,100 Hz"),
                            (48000u32, "48,000 Hz"),
                            (22050u32, "22,050 Hz"),
                        ],
                        fw,
                    );
                    ui.end_row();

                    ui.label("Channels:");
                    studio_readonly_box(ui, "Mono (1 ch)", fw);
                    ui.end_row();

                    ui.label("Export Volume:");
                    let mut ev = state.export_volume_pct as f64;
                    if qt_spinbox_f64(ui, "exp_vol_qt", &mut ev, 10.0..=200.0, 5.0, 0, " %", fw).changed() {
                        state.export_volume_pct = ev as f32;
                    }
                    ui.end_row();

                    ui.label("Filename Template:");
                    ui.add(egui::TextEdit::singleline(&mut state.preset.filename_template).desired_width(fw));
                    ui.end_row();

                    ui.label("Output Folder:");
                    ui.horizontal(|ui| {
                        ui.add(egui::TextEdit::singleline(&mut state.output_dir).desired_width((fw - 78.0).max(110.0)));
                        if ui.button("Browse...").clicked() {
                            if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                state.output_dir = dir.to_string_lossy().into_owned();
                            }
                        }
                    });
                    ui.end_row();
                });

                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.checkbox(&mut state.preset.write_manifest, "Write manifest.json");
                    ui.checkbox(&mut state.preset.embed_loop_cues, "Embed GMod/Source Loop Cues");
                    ui.checkbox(&mut state.overwrite, "Overwrite");
                });
            });

            ui.add_space(6.0);

            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Items to Export:").strong());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("None").clicked() {
                        for l in &project.loops {
                            state.unchecked_ids.insert(l.id.clone());
                        }
                    }
                    if ui.small_button("All").clicked() {
                        state.unchecked_ids.clear();
                    }
                });
            });

            let list_h = (ui.available_height() - 56.0).max(150.0);
            egui::Frame::NONE
                .fill(BG_LIST)
                .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(4))
                .inner_margin(6.0)
                .show(ui, |ui| {
                    ui.set_width(left_w - 14.0);
                    egui::ScrollArea::vertical().id_salt("export_items_scroll").min_scrolled_height(list_h).max_height(list_h).show(ui, |ui| {
                        for lp in &project.loops {
                            let mut checked = !state.unchecked_ids.contains(&lp.id);
                            if ui
                                .checkbox(
                                    &mut checked,
                                    format!("{} — {:.0} RPM (measured {:.0})", lp.name, lp.target_rpm, lp.measured_rpm),
                                )
                                .changed()
                            {
                                if checked {
                                    state.unchecked_ids.remove(&lp.id);
                                } else {
                                    state.unchecked_ids.insert(lp.id.clone());
                                }
                            }
                        }
                    });
                });

            ui.add_space(6.0);

            let export_vol = (state.export_volume_pct / 100.0) * if apply_volume_on_export { master_volume } else { 1.0 };
            let btn_lbl = if is_ogg { "Batch Export OGG Files" } else { "Batch Export WAV Files" };
            let clicked = ui
                .add_enabled_ui(!selected_loops.is_empty(), |ui| {
                    centered_button(
                        ui,
                        btn_lbl,
                        Vec2::new(left_w, 36.0),
                        ACCENT_ORANGE_BTN,
                        ACCENT_ORANGE_BDR,
                        Color32::WHITE,
                        true,
                    )
                })
                .inner
                .clicked();

            if clicked {
                let dir = if state.output_dir.trim().is_empty() {
                    rfd::FileDialog::new().pick_folder()
                } else {
                    Some(PathBuf::from(state.output_dir.trim()))
                };
                if let Some(dir) = dir {
                    state.output_dir = dir.to_string_lossy().into_owned();
                    let _ = std::fs::create_dir_all(&dir);
                    let mut ok = 0usize;
                    for lp in &selected_loops {
                        if let Some(built) = built_loops.get(&lp.id) {
                            let fname = format_export_filename(
                                &state.preset.filename_template,
                                &engine_name,
                                lp.target_rpm,
                                &lp.category,
                                ext,
                            );
                            let out_path = dir.join(&fname);
                            if !state.overwrite && out_path.exists() {
                                continue;
                            }
                            if write_audio_loop(
                                &out_path,
                                &built.samples,
                                built.channels,
                                built.sample_rate,
                                state.preset.sample_rate,
                                &state.preset.audio_format,
                                state.preset.embed_loop_cues,
                                export_vol,
                            )
                            .is_ok()
                            {
                                ok += 1;
                            }
                        }
                    }
                    if state.preset.write_manifest {
                        let _ = std::fs::write(dir.join("manifest.json"), &manifest_text);
                    }
                    let fmt_lbl = if is_ogg { "OGG" } else { "WAV" };
                    state.last_status = format!("Exported {ok}/{} {fmt_lbl} loops to {}", selected_loops.len(), dir.display());
                }
            }

            if !state.last_status.is_empty() {
                ui.label(egui::RichText::new(&state.last_status).color(ACCENT_GREEN).size(11.0));
            }
        });

        // RIGHT COLUMN: Live Manifest Preview (manifest.json)
        ui.vertical(|ui| {
            ui.set_width(right_w);
            ui.label(egui::RichText::new("Manifest Preview (manifest.json):").color(TEXT_MUTED));
            let avail_h = ui.available_height().max(260.0);
            egui::Frame::NONE
                .fill(BG_LIST)
                .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(4))
                .inner_margin(8.0)
                .show(ui, |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("manifest_preview_scroll")
                        .min_scrolled_height((avail_h - 24.0).max(200.0))
                        .max_height((avail_h - 24.0).max(200.0))
                        .show(ui, |ui| {
                            let mut ro = manifest_text.as_str();
                            ui.add(
                                egui::TextEdit::multiline(&mut ro)
                                    .font(egui::TextStyle::Monospace)
                                    .frame(false)
                                    .desired_width(right_w - 22.0)
                                    .desired_rows(36),
                            );
                        });
                });
        });
    });
}
