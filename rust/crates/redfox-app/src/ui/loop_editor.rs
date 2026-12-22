//! Exact 1:1 Loop Editor matching the original PySide6 `loop_editor.py`:
//! Top cyan waveform (Sample Index), bottom orange ±25ms seam close-up (Relative Time to Seam (ms)),
//! right Synthesis & Pitch Flattening + Seam Quality Metrics (Advisory) cards.

use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};
use redfox_dsp::loops::loop_builder::BuiltLoop;
use redfox_dsp::project::LoopDefinition;

use crate::ui::theme::{
    centered_button, font_regular, qt_combobox, qt_spinbox_f64, studio_group, studio_readonly_box, ACCENT_CYAN,
    ACCENT_GREEN, ACCENT_ORANGE, ACCENT_ORANGE_BDR, ACCENT_ORANGE_BTN, ACCENT_RED, BG_CARD, BG_DARK, BORDER_BTN,
    BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY,
};

pub struct LoopEditorState {
    pub zoom: f32,
    pub offset: f32,
}

impl Default for LoopEditorState {
    fn default() -> Self {
        Self { zoom: 1.0, offset: 0.0 }
    }
}

pub enum LoopEditorAction {
    SelectLoop(String),
    AuditionLoop,
    PreviewSeam,
    StopAudio,
    SwapHalves,
    RebuildLoop,
}

pub fn draw_loop_editor(
    ui: &mut egui::Ui,
    state: &mut LoopEditorState,
    all_loops: &[LoopDefinition],
    selected_id: Option<&str>,
    lp_mut: Option<&mut LoopDefinition>,
    built: Option<&BuiltLoop>,
    playhead_s: Option<f64>,
) -> Vec<LoopEditorAction> {
    let mut actions = Vec::new();

    // Top bar: Active Loop dropdown + info + Reset View
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new("Active Loop:").color(TEXT_MUTED));
        let cur_label = lp_mut
            .as_ref()
            .map(|l| format!("{} ({:.0} rpm)", l.name, l.target_rpm))
            .unwrap_or_else(|| "(none)".into());
        egui::ComboBox::from_id_salt("loop_editor_active_combo")
            .selected_text(cur_label)
            .width(235.0)
            .show_ui(ui, |ui| {
                for l in all_loops {
                    let is_sel = selected_id == Some(l.id.as_str());
                    if ui
                        .selectable_label(is_sel, format!("{} ({:.0} rpm)", l.name, l.target_rpm))
                        .clicked()
                    {
                        actions.push(LoopEditorAction::SelectLoop(l.id.clone()));
                    }
                }
            });

        if let (Some(lp), Some(b)) = (lp_mut.as_ref(), built) {
            let nf = b.num_frames();
            let ms = nf as f64 / b.sample_rate.max(1) as f64 * 1000.0;
            ui.label(
                egui::RichText::new(format!("[{}]  {} smp ({:.1} ms)", lp.mode, nf, ms))
                    .monospace()
                    .color(TEXT_MUTED),
            );
        }

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button("Reset View").clicked() {
                state.zoom = 1.0;
                state.offset = 0.0;
            }
        });
    });

    ui.add_space(4.0);

    let (Some(lp), Some(built)) = (lp_mut, built) else {
        ui.centered_and_justified(|ui| {
            ui.label(
                egui::RichText::new("Select an extracted loop in Samples or the bottom strip to inspect its waveform & seam.")
                    .color(TEXT_MUTED)
                    .size(13.0),
            );
        });
        return actions;
    };

    let nf = built.num_frames();
    let dur_s = nf as f64 / built.sample_rate.max(1) as f64;
    let total_w = ui.available_width();
    let right_w = 278.0_f32.min(total_w * 0.34);
    let left_w = (total_w - right_w - 10.0).max(260.0);

    ui.horizontal_top(|ui| {
        // LEFT: Two stacked plots + bottom audition buttons
        ui.vertical(|ui| {
            ui.set_width(left_w);
            let avail_h = ui.available_height();
            let plot_h = ((avail_h - 86.0) * 0.5).max(150.0);

            // 1. Main Synthesized Waveform Plot (FIX: never use centered_and_justified which consumes full height!)
            let (t1_rect, _) = ui.allocate_exact_size(Vec2::new(left_w, 20.0), Sense::hover());
            ui.painter_at(t1_rect).text(
                t1_rect.center(),
                Align2::CENTER_CENTER,
                "Synthesized Seamless Loop Waveform (0 .. loop_end)",
                font_regular(12.5),
                TEXT_PRIMARY,
            );
            let (outer1, resp1) = ui.allocate_exact_size(Vec2::new(left_w, plot_h), Sense::drag());
            let plot1 = Rect::from_min_max(
                Pos2::new(outer1.left() + 48.0, outer1.top() + 4.0),
                Pos2::new(outer1.right() - 20.0, outer1.bottom() - 32.0),
            );
            let p1 = ui.painter_at(outer1);
            p1.rect_filled(outer1, CornerRadius::same(4), BG_DARK);
            draw_amp_grid(&p1, plot1);

            if resp1.hovered() {
                let sc = ui.input(|i| i.raw_scroll_delta.y);
                if sc.abs() > 0.5 {
                    state.zoom = (state.zoom * if sc > 0.0 { 1.25 } else { 0.8 }).clamp(1.0, 32.0);
                }
            }
            if resp1.dragged() {
                let dx = resp1.drag_delta().x / plot1.width().max(1.0);
                let vis = 1.0 / state.zoom;
                state.offset = (state.offset - dx * vis).clamp(0.0, (1.0 - vis).max(0.0));
            }

            let vis = 1.0 / state.zoom;
            state.offset = state.offset.clamp(0.0, (1.0 - vis).max(0.0));
            let i0 = (state.offset * nf as f32) as usize;
            let i1 = (((state.offset + vis) * nf as f32) as usize).clamp(i0 + 1, nf);
            draw_waveform_slice(&ui.painter_at(plot1), plot1, &built.samples, built.channels as usize, i0, i1, Color32::from_rgb(14, 165, 233));

            for k in 0..=8 {
                let frac = k as f32 / 8.0;
                let x = plot1.left() + frac * plot1.width();
                let smp = i0 + ((i1 - i0) as f32 * frac) as usize;
                p1.text(Pos2::new(x, plot1.bottom() + 4.0), Align2::CENTER_TOP, format!("{smp}"), font_regular(10.5), TEXT_MUTED);
            }
            p1.text(Pos2::new(plot1.center().x, outer1.bottom() - 10.0), Align2::CENTER_CENTER, "Sample Index", font_regular(11.0), TEXT_MUTED);

            if let Some(ph) = playhead_s {
                let frac = (ph / dur_s.max(1e-6)) as f32;
                if frac >= state.offset && frac <= state.offset + vis {
                    let x = plot1.left() + ((frac - state.offset) / vis) * plot1.width();
                    ui.painter_at(plot1).line_segment([Pos2::new(x, plot1.top()), Pos2::new(x, plot1.bottom())], Stroke::new(1.8, ACCENT_GREEN));
                }
            }

            ui.add_space(4.0);

            // 2. Loop Seam Close-Up (-25ms .. 0 .. +25ms)
            let (t2_rect, _) = ui.allocate_exact_size(Vec2::new(left_w, 20.0), Sense::hover());
            ui.painter_at(t2_rect).text(
                t2_rect.center(),
                Align2::CENTER_CENTER,
                "Loop Seam Close-Up (End -> Wraparound at 0 ms -> Start)",
                font_regular(12.5),
                TEXT_PRIMARY,
            );
            let (outer2, _) = ui.allocate_exact_size(Vec2::new(left_w, plot_h), Sense::hover());
            let plot2 = Rect::from_min_max(
                Pos2::new(outer2.left() + 48.0, outer2.top() + 4.0),
                Pos2::new(outer2.right() - 20.0, outer2.bottom() - 32.0),
            );
            let p2 = ui.painter_at(outer2);
            p2.rect_filled(outer2, CornerRadius::same(4), BG_DARK);
            draw_amp_grid(&p2, plot2);

            let win = ((built.sample_rate as f64 * 0.025) as usize).clamp(64, nf / 2);
            let mut seam_buf = Vec::with_capacity(win * 2);
            let ch = built.channels.max(1) as usize;
            for i in (nf - win)..nf {
                seam_buf.push(built.samples[i * ch]);
            }
            for i in 0..win {
                seam_buf.push(built.samples[i * ch]);
            }
            draw_waveform_slice(&ui.painter_at(plot2), plot2, &seam_buf, 1, 0, seam_buf.len(), Color32::from_rgb(249, 115, 22));

            let cx = plot2.center().x;
            let mut y = plot2.top();
            while y < plot2.bottom() {
                let y2 = (y + 6.0).min(plot2.bottom());
                p2.line_segment([Pos2::new(cx, y), Pos2::new(cx, y2)], Stroke::new(1.5, ACCENT_RED));
                y += 10.0;
            }
            for ms_val in [-25, -20, -15, -10, -5, 0, 5, 10, 15, 20, 25] {
                let frac = (ms_val + 25) as f32 / 50.0;
                let x = plot2.left() + frac * plot2.width();
                p2.text(Pos2::new(x, plot2.bottom() + 4.0), Align2::CENTER_TOP, format!("{ms_val}"), font_regular(10.5), TEXT_MUTED);
            }
            p2.text(Pos2::new(plot2.center().x, outer2.bottom() - 10.0), Align2::CENTER_CENTER, "Relative Time to Seam (ms)", font_regular(11.0), TEXT_MUTED);

            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if centered_button(ui, "▶ Audition Loop", Vec2::new(112.0, 26.0), ACCENT_ORANGE_BTN, ACCENT_ORANGE_BDR, Color32::WHITE, true).clicked() {
                    actions.push(LoopEditorAction::AuditionLoop);
                }
                if ui.button("Preview Seam (±350 ms)").clicked() {
                    actions.push(LoopEditorAction::PreviewSeam);
                }
                if ui.button("Stop").clicked() {
                    actions.push(LoopEditorAction::StopAudio);
                }
            });
        });

        // RIGHT: Synthesis & Pitch Flattening + Seam Quality Metrics
        ui.vertical(|ui| {
            ui.set_width(right_w);
            studio_group(ui, "Synthesis & Pitch Flattening", |ui| {
                let mut changed = false;
                changed |= ui.checkbox(&mut lp.pitch_flatten, "RPM Pitch Flatten (time-warp sweep)").changed();
                changed |= ui.checkbox(&mut lp.level_envelope, "Flatten Sweep Loudness Slope").changed();
                egui::Grid::new("le_synth_grid").num_columns(2).spacing([8.0, 5.0]).show(ui, |ui| {
                    ui.label("Target Duration:");
                    changed |= qt_spinbox_f64(ui, "le_dur", &mut lp.target_duration_seconds, 0.25..=4.0, 0.05, 2, " s", 142.0).changed();
                    ui.end_row();

                    ui.label("Refine Mode:");
                    changed |= qt_combobox(
                        ui,
                        "le_ref_qt",
                        &mut lp.mode,
                        &[
                            ("resynthesis".to_string(), "Resynthesis (Zero-Splice)"),
                            ("harmonic".to_string(), "Harmonic Only"),
                            ("standard".to_string(), "Standard Circular"),
                        ],
                        142.0,
                    );
                    ui.end_row();

                    ui.label("Growl / Bite:");
                    let mut gp = (lp.growl_amount * 100.0).round();
                    if qt_spinbox_f64(ui, "le_gr", &mut gp, 0.0..=100.0, 1.0, 0, " %", 142.0).changed() {
                        lp.growl_amount = gp / 100.0;
                        changed = true;
                    }
                    ui.end_row();

                    ui.label("Noise Texture:");
                    let mut np = (lp.noise_texture * 100.0).round();
                    if qt_spinbox_f64(ui, "le_nt", &mut np, 0.0..=100.0, 1.0, 0, " %", 142.0).changed() {
                        lp.noise_texture = np / 100.0;
                        changed = true;
                    }
                    ui.end_row();

                    ui.label("Natural Drift:");
                    let mut dp = (lp.natural_drift * 100.0).round();
                    if qt_spinbox_f64(ui, "le_nd", &mut dp, 0.0..=100.0, 1.0, 0, " %", 142.0).changed() {
                        lp.natural_drift = dp / 100.0;
                        changed = true;
                    }
                    ui.end_row();

                    ui.label("Crossfade Length:");
                    studio_readonly_box(ui, &format!("{:.2} ms", lp.crossfade.length_ms), 142.0);
                    ui.end_row();
                });
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    let w1 = (ui.available_width() - 56.0).max(120.0);
                    if centered_button(ui, "Swap Halves (Relocate Seam)", Vec2::new(w1, 24.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                        actions.push(LoopEditorAction::SwapHalves);
                    }
                    if centered_button(ui, "Reset", Vec2::new(50.0, 24.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                        lp.growl_amount = 0.0;
                        lp.noise_texture = 0.0;
                        lp.natural_drift = 0.0;
                        changed = true;
                    }
                });
                ui.add_space(2.0);
                let _ = centered_button(
                    ui,
                    "Snap Sub-Bounds to Zero Crossings",
                    Vec2::new(ui.available_width(), 24.0),
                    BG_CARD,
                    BORDER_BTN,
                    TEXT_PRIMARY,
                    false,
                );
                if changed {
                    actions.push(LoopEditorAction::RebuildLoop);
                }
            });

            ui.add_space(8.0);

            studio_group(ui, "Seam Quality Metrics (Advisory)", |ui| {
                let ms = nf as f64 / built.sample_rate.max(1) as f64 * 1000.0;
                egui::Grid::new("le_metrics_grid").num_columns(2).spacing([10.0, 3.0]).show(ui, |ui| {
                    ui.label(egui::RichText::new("Exact Length:").color(TEXT_MUTED));
                    ui.label(format!("{nf} smp ({ms:.1} ms)"));
                    ui.end_row();

                    ui.label(egui::RichText::new("Pitch Warp Used:").color(TEXT_MUTED));
                    ui.label(format!("±{:.1}%", built.max_warp_percent));
                    ui.end_row();

                    ui.label(egui::RichText::new("Sample Jump:").color(TEXT_MUTED));
                    ui.label(format!("{:.4}", built.metrics.amplitude_step));
                    ui.end_row();

                    ui.label(egui::RichText::new("Seam Correlation:").color(TEXT_MUTED));
                    ui.label(format!("{:+.3}", built.metrics.cross_seam_correlation));
                    ui.end_row();
                });

                ui.add_space(6.0);
                let smooth = !built.metrics.click_warning && built.metrics.cross_seam_correlation >= 0.70;
                let (bg, border, txt_col, msg) = if smooth {
                    (
                        Color32::from_rgb(22, 58, 36),
                        Color32::from_rgb(21, 128, 61),
                        ACCENT_GREEN,
                        "Seam looks smooth numerically. Audition to confirm natural sound.",
                    )
                } else {
                    (
                        Color32::from_rgb(74, 53, 20),
                        Color32::from_rgb(180, 83, 9),
                        Color32::from_rgb(251, 191, 36),
                        "Noticeable seam step detected. Try Resynthesis or Swap Halves.",
                    )
                };
                egui::Frame::NONE
                    .fill(bg)
                    .stroke(Stroke::new(1.0, border))
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(6.0)
                    .show(ui, |ui| {
                        ui.label(egui::RichText::new(msg).size(11.0).color(txt_col));
                    });
            });
        });
    });

    let _ = (ACCENT_CYAN, ACCENT_ORANGE);
    actions
}

fn draw_amp_grid(p: &egui::Painter, rect: Rect) {
    p.rect_stroke(rect, CornerRadius::ZERO, Stroke::new(1.0, BORDER_SUBTLE), StrokeKind::Outside);
    for (amp, lbl) in [(1.0, "1.0"), (0.5, "0.5"), (0.0, "0.0"), (-0.5, "-0.5"), (-1.0, "-1.0")] {
        let y = rect.center().y - amp * (rect.height() * 0.45);
        p.line_segment(
            [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
            Stroke::new(0.5, Color32::from_rgba_unmultiplied(255, 255, 255, if amp == 0.0 { 42 } else { 18 })),
        );
        p.text(Pos2::new(rect.left() - 6.0, y), Align2::RIGHT_CENTER, lbl, font_regular(10.5), TEXT_MUTED);
    }
    for k in 1..8 {
        let x = rect.left() + (k as f32 / 8.0) * rect.width();
        p.line_segment(
            [Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())],
            Stroke::new(0.5, Color32::from_rgba_unmultiplied(255, 255, 255, 16)),
        );
    }
}

fn draw_waveform_slice(
    painter: &egui::Painter,
    rect: Rect,
    samples: &[f32],
    channels: usize,
    i0: usize,
    i1: usize,
    color: Color32,
) {
    let ch = channels.max(1);
    let total = samples.len() / ch;
    if total == 0 || i1 <= i0 {
        return;
    }
    let mid_y = rect.center().y;
    let half_h = rect.height() * 0.45;
    let span = i1 - i0;
    let n_px = (rect.width() as usize).clamp(32, 1600);
    if span <= n_px * 2 {
        let pts: Vec<Pos2> = (i0..i1)
            .map(|i| {
                let x = rect.left() + ((i - i0) as f32 / (span - 1).max(1) as f32) * rect.width();
                let s = samples[i * ch].clamp(-1.0, 1.0);
                Pos2::new(x, mid_y - s * half_h)
            })
            .collect();
        painter.add(egui::Shape::line(pts, Stroke::new(1.3, color)));
    } else {
        for px in 0..n_px {
            let a = i0 + (px * span) / n_px;
            let b = (i0 + ((px + 1) * span) / n_px).max(a + 1).min(total);
            let mut mn = 1.0f32;
            let mut mx = -1.0f32;
            for i in a..b {
                let s = samples[i * ch];
                if s < mn { mn = s; }
                if s > mx { mx = s; }
            }
            let x = rect.left() + (px as f32 / (n_px - 1) as f32) * rect.width();
            painter.line_segment(
                [Pos2::new(x, mid_y - mx.clamp(-1.0, 1.0) * half_h), Pos2::new(x, mid_y - mn.clamp(-1.0, 1.0) * half_h)],
                Stroke::new(1.0, color),
            );
        }
    }
}
