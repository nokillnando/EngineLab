//! Interactive GPU-accelerated Sweep Spectrogram + Waveform Canvas
//! supporting VIEW (lateral slide + click-to-isolate), BEND (vertical curve handles),
//! TRACKS (hover-highlighted harmonic ridges, click to lock / Shift+Click to stitch),
//! DRAW (draggable waypoints), Range-Only octave band, and Zoom/Pan/Reset View.

use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, TextureHandle, Vec2};
use redfox_dsp::analysis::harmonic_tracks::HarmonicTrackLine;
use redfox_dsp::project::{EngineConfig, RpmCurve, SweepTargetItem};

use crate::ui::theme::{
    centered_button, font_mono, font_regular, font_semibold, ACCENT_CYAN, ACCENT_GOLD, ACCENT_ORANGE, ACCENT_PURPLE,
    BG_CARD, BORDER_BTN, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContourMode {
    View,
    Bend,
    Tracks,
    Draw,
}

#[derive(Debug, Clone)]
pub enum SweepCanvasAction {
    SelectTarget(Option<usize>),
    SlideTarget { index: usize, new_center_s: f64, finished: bool },
    BendCurve { index: usize, new_hz: f64, finished: bool },
    LockTrack { track_idx: usize, stitch: bool },
    AddDrawWaypoint { time_s: f64, hz: f64 },
    MoveDrawWaypoint { index: usize, time_s: f64, hz: f64 },
    UpdateRangeBand { start_s: f64, end_s: f64 },
    SeekCursor(f64),
}

pub struct SweepCanvasState {
    pub view_t0: f64,
    pub view_t1: f64,
    pub view_f0: f64,
    pub view_f1: f64,
    pub duration_s: f64,
    pub display_max_hz: f64,
    pub show_slices: bool,
    pub wave_mix: f32,
    pub range_only: bool,
    pub range_start_s: f64,
    pub range_end_s: f64,
    pub draw_waypoints: Vec<(f64, f64)>, // (time_s, hz)
    pub cursor_t: f64,
    pub cursor_hz: f64,
    pub hovered_track: Option<usize>,
    dragging: Option<DragKind>,
}

#[derive(Debug, Clone, Copy)]
enum DragKind {
    TargetSlide(usize),
    CurveBend(usize),
    DrawWaypoint(usize),
    RangeLeft,
    RangeRight,
    Pan { start_pos: Pos2, orig_t0: f64, orig_t1: f64, orig_f0: f64, orig_f1: f64 },
}

impl Default for SweepCanvasState {
    fn default() -> Self {
        Self {
            view_t0: 0.0,
            view_t1: 10.0,
            view_f0: 0.0,
            view_f1: 4000.0,
            duration_s: 10.0,
            display_max_hz: 4000.0,
            show_slices: true,
            wave_mix: 0.40,
            range_only: false,
            range_start_s: 1.0,
            range_end_s: 4.0,
            draw_waypoints: Vec::new(),
            cursor_t: 0.0,
            cursor_hz: 0.0,
            hovered_track: None,
            dragging: None,
        }
    }
}

impl SweepCanvasState {
    pub fn reset_view(&mut self) {
        self.view_t0 = 0.0;
        self.view_t1 = self.duration_s.max(0.5);
        self.view_f0 = 0.0;
        self.view_f1 = self.display_max_hz.max(500.0);
    }

    pub fn set_duration(&mut self, dur_s: f64, max_hz: f64) {
        self.duration_s = dur_s.max(0.1);
        self.display_max_hz = max_hz.max(500.0);
        self.range_start_s = self.duration_s * 0.25;
        self.range_end_s = self.duration_s * 0.75;
        self.reset_view();
    }

    pub fn zoom_by(&mut self, factor: f64) {
        let tc = 0.5 * (self.view_t0 + self.view_t1);
        let half_t = (0.5 * (self.view_t1 - self.view_t0) * factor).clamp(0.15, self.duration_s * 0.5);
        self.view_t0 = (tc - half_t).max(0.0);
        self.view_t1 = (tc + half_t).min(self.duration_s);

        let fc = 0.5 * (self.view_f0 + self.view_f1);
        let half_f = (0.5 * (self.view_f1 - self.view_f0) * factor).clamp(80.0, self.display_max_hz * 0.5);
        self.view_f0 = (fc - half_f).max(0.0);
        self.view_f1 = (fc + half_f).min(self.display_max_hz);
    }
}

pub fn draw_sweep_canvas(
    ui: &mut egui::Ui,
    state: &mut SweepCanvasState,
    texture: Option<&TextureHandle>,
    waveform_minmax: &[(f32, f32)],
    curve: &RpmCurve,
    tracks: &[HarmonicTrackLine],
    targets: &[SweepTargetItem],
    selected_target: Option<usize>,
    engine_cfg: &EngineConfig,
    mode: ContourMode,
    playhead_s: Option<f64>,
) -> Vec<SweepCanvasAction> {
    let mut actions = Vec::new();

    // Top mini-toolbar for canvas info & view controls
    ui.horizontal(|ui| {
        let rpm_here = engine_cfg.rpm_from_firing_freq(state.cursor_hz);
        let mode_str = match mode {
            ContourMode::View => "VIEW",
            ContourMode::Bend => "BEND",
            ContourMode::Tracks => "TRACKS",
            ContourMode::Draw => "DRAW",
        };
        ui.label(
            egui::RichText::new(format!(
                "Time: {:.3} s   |   Freq: {:.1} Hz   |   RPM: {:.0}   |   Mode: {}",
                state.cursor_t, state.cursor_hz, rpm_here, mode_str
            ))
            .font(font_mono(11.0))
            .color(TEXT_MUTED),
        );

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if centered_button(ui, "Reset View", Vec2::new(76.0, 22.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                state.reset_view();
            }
            if centered_button(ui, "−", Vec2::new(24.0, 22.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, true).clicked() {
                state.zoom_by(1.35);
            }
            if centered_button(ui, "+", Vec2::new(24.0, 22.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, true).clicked() {
                state.zoom_by(0.74);
            }
            let (sl_fill, sl_bdr, sl_fg) = if state.show_slices {
                (Color32::from_rgb(59, 45, 99), ACCENT_PURPLE, Color32::from_rgb(237, 233, 254))
            } else {
                (BG_CARD, BORDER_BTN, TEXT_MUTED)
            };
            if centered_button(ui, "Slices", Vec2::new(50.0, 22.0), sl_fill, sl_bdr, sl_fg, true).clicked() {
                state.show_slices = !state.show_slices;
            }
            if selected_target.is_some()
                && centered_button(ui, "Show All", Vec2::new(66.0, 22.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked()
            {
                actions.push(SweepCanvasAction::SelectTarget(None));
            }
            if let Some(sel) = selected_target {
                if let Some(t) = targets.get(sel) {
                    let badge = match mode {
                        ContourMode::Bend => format!("BEND ↕ #{:02} ({:.0} RPM)", sel + 1, t.target_rpm),
                        _ => format!("Editing #{:02} ({:.0} RPM)", sel + 1, t.target_rpm),
                    };
                    ui.label(egui::RichText::new(badge).font(font_mono(11.0)).color(ACCENT_GOLD));
                }
            }
        });
    });

    // Allocate plot area with margins for Left Hz axis, Right RPM axis, Bottom Time axis
    let avail = ui.available_size();
    let total_h = avail.y.max(260.0);
    let (outer_rect, response) = ui.allocate_exact_size(Vec2::new(avail.x, total_h), Sense::click_and_drag());

    let left_m = 62.0;
    let right_m = 62.0;
    let top_m = 6.0;
    let bot_m = 36.0;
    let plot_rect = Rect::from_min_max(
        Pos2::new(outer_rect.left() + left_m, outer_rect.top() + top_m),
        Pos2::new(outer_rect.right() - right_m, outer_rect.bottom() - bot_m),
    );

    let painter = ui.painter_at(outer_rect);
    painter.rect_filled(outer_rect, CornerRadius::same(4), Color32::from_rgb(13, 15, 19));
    painter.rect_stroke(plot_rect, CornerRadius::ZERO, Stroke::new(1.0, BORDER_SUBTLE), StrokeKind::Outside);
    painter.text(
        Pos2::new(plot_rect.center().x, outer_rect.bottom() - 9.0),
        Align2::CENTER_CENTER,
        "Time (s)",
        font_regular(11.0),
        TEXT_MUTED,
    );
    painter.text(
        Pos2::new(outer_rect.left() + 11.0, plot_rect.center().y),
        Align2::CENTER_CENTER,
        "Hz",
        font_regular(11.0),
        TEXT_MUTED,
    );
    painter.text(
        Pos2::new(outer_rect.right() - 14.0, plot_rect.center().y),
        Align2::CENTER_CENTER,
        "RPM",
        font_regular(11.0),
        TEXT_MUTED,
    );

    let view_t0 = state.view_t0;
    let view_f0 = state.view_f0;
    let t_span = (state.view_t1 - view_t0).max(0.05);
    let f_span = (state.view_f1 - view_f0).max(20.0);

    let t_to_x = |t: f64| -> f32 {
        plot_rect.left() + ((t - view_t0) / t_span) as f32 * plot_rect.width()
    };
    let x_to_t = |x: f32| -> f64 {
        view_t0 + ((x - plot_rect.left()) / plot_rect.width().max(1.0)) as f64 * t_span
    };
    let f_to_y = |f: f64| -> f32 {
        plot_rect.bottom() - ((f - view_f0) / f_span) as f32 * plot_rect.height()
    };
    let y_to_f = |y: f32| -> f64 {
        view_f0 + ((plot_rect.bottom() - y) / plot_rect.height().max(1.0)) as f64 * f_span
    };

    // Draw GPU Spectrogram Texture clipped to plot_rect
    let plot_painter = ui.painter_at(plot_rect);
    if let Some(tex) = texture {
        let u0 = (state.view_t0 / state.duration_s.max(0.01)).clamp(0.0, 1.0) as f32;
        let u1 = (state.view_t1 / state.duration_s.max(0.01)).clamp(0.0, 1.0) as f32;
        let v0 = (1.0 - (state.view_f1 / state.display_max_hz.max(1.0)).clamp(0.0, 1.0)) as f32;
        let v1 = (1.0 - (state.view_f0 / state.display_max_hz.max(1.0)).clamp(0.0, 1.0)) as f32;
        let uv = Rect::from_min_max(Pos2::new(u0, v0), Pos2::new(u1, v1));
        plot_painter.image(tex.id(), plot_rect, uv, Color32::WHITE);
    } else {
        plot_painter.text(
            plot_rect.center(),
            Align2::CENTER_CENTER,
            "Import an engine sweep recording (WAV / MP3 / FLAC / OGG) or drag & drop here",
            font_regular(13.0),
            TEXT_MUTED,
        );
    }

    // Blended waveform overlay mapped to upper 62% +/- 34% (exact match to blended_sweep_canvas.py)
    if !waveform_minmax.is_empty() && state.wave_mix > 0.02 {
        let n_bins = waveform_minmax.len();
        let alpha = (state.wave_mix.clamp(0.0, 1.0) * 160.0).min(175.0) as u8;
        let col = Color32::from_rgba_unmultiplied(150, 162, 184, alpha);
        let center_hz = state.display_max_hz * 0.62;
        let amp_hz = state.display_max_hz * 0.34;
        let n_px = (plot_rect.width() as usize).clamp(16, 1200);
        for i in 0..n_px {
            let frac = i as f64 / (n_px - 1).max(1) as f64;
            let t = state.view_t0 + frac * t_span;
            if t < 0.0 || t > state.duration_s {
                continue;
            }
            let bi = ((t / state.duration_s.max(1e-6)) * (n_bins - 1) as f64).round() as usize;
            let (lo, hi) = waveform_minmax[bi.min(n_bins - 1)];
            if (hi - lo) < 0.004 {
                continue;
            }
            let x = plot_rect.left() + frac as f32 * plot_rect.width();
            let y_top = f_to_y(center_hz + hi as f64 * amp_hz);
            let y_bot = f_to_y(center_hz + lo as f64 * amp_hz);
            plot_painter.line_segment([Pos2::new(x, y_top), Pos2::new(x, y_bot)], Stroke::new(1.0, col));
        }
    }

    // Clean round Grid lines + Left Hz / Right RPM / Bottom Time axes
    let y_step = nice_step(f_span, 7);
    let first_y = (state.view_f0 / y_step).ceil() * y_step;
    let mut f = first_y;
    while f <= state.view_f1 + 1e-6 {
        let y = f_to_y(f);
        plot_painter.line_segment(
            [Pos2::new(plot_rect.left(), y), Pos2::new(plot_rect.right(), y)],
            Stroke::new(0.5, Color32::from_rgba_unmultiplied(255, 255, 255, 24)),
        );
        painter.text(
            Pos2::new(plot_rect.left() - 6.0, y),
            Align2::RIGHT_CENTER,
            format!("{:.0}", f),
            font_regular(11.0),
            TEXT_MUTED,
        );
        let rpm = engine_cfg.rpm_from_firing_freq(f);
        painter.text(
            Pos2::new(plot_rect.right() + 6.0, y),
            Align2::LEFT_CENTER,
            format!("{:.0}", rpm),
            font_regular(11.0),
            TEXT_MUTED,
        );
        f += y_step;
    }

    let x_step = nice_step(t_span, 10);
    let first_x = (state.view_t0 / x_step).ceil() * x_step;
    let mut t = first_x;
    while t <= state.view_t1 + 1e-6 {
        let x = t_to_x(t);
        plot_painter.line_segment(
            [Pos2::new(x, plot_rect.top()), Pos2::new(x, plot_rect.bottom())],
            Stroke::new(0.5, Color32::from_rgba_unmultiplied(255, 255, 255, 24)),
        );
        let lbl = if x_step >= 1.0 { format!("{:.0}", t) } else { format!("{:.1}", t) };
        painter.text(
            Pos2::new(x, plot_rect.bottom() + 4.0),
            Align2::CENTER_TOP,
            lbl,
            font_regular(11.0),
            TEXT_MUTED,
        );
        t += x_step;
    }

    // Draggable Range-Only octave shift band
    if state.range_only {
        let x0 = t_to_x(state.range_start_s).clamp(plot_rect.left(), plot_rect.right());
        let x1 = t_to_x(state.range_end_s).clamp(plot_rect.left(), plot_rect.right());
        let band = Rect::from_min_max(Pos2::new(x0.min(x1), plot_rect.top()), Pos2::new(x0.max(x1), plot_rect.bottom()));
        plot_painter.rect_filled(band, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(249, 115, 22, 38));
        plot_painter.line_segment([Pos2::new(x0, plot_rect.top()), Pos2::new(x0, plot_rect.bottom())], Stroke::new(2.0, ACCENT_ORANGE));
        plot_painter.line_segment([Pos2::new(x1, plot_rect.top()), Pos2::new(x1, plot_rect.bottom())], Stroke::new(2.0, ACCENT_ORANGE));
    }

    // Harmonic Tracks overlay (TRACKS mode)
    if mode == ContourMode::Tracks && !tracks.is_empty() {
        for (ti, tr) in tracks.iter().enumerate() {
            let is_hov = state.hovered_track == Some(ti);
            let col = if is_hov {
                Color32::from_rgb(255, 240, 120)
            } else {
                Color32::from_rgba_unmultiplied(168, 85, 247, 185)
            };
            let width = if is_hov { 3.0 } else { 1.4 };
            let pts: Vec<Pos2> = tr
                .times
                .iter()
                .zip(tr.freqs_hz.iter())
                .map(|(&t, &f)| Pos2::new(t_to_x(t), f_to_y(f)))
                .collect();
            if pts.len() >= 2 {
                plot_painter.add(egui::Shape::line(pts, Stroke::new(width, col)));
            }
        }
    }

    // Tracked RPM Contour curve (exact #d9f99d lime-yellow from blended_sweep_canvas.py)
    if curve.points.len() >= 2 {
        let pts: Vec<Pos2> = curve
            .points
            .iter()
            .map(|p| {
                let f = engine_cfg.firing_freq_from_rpm(p.rpm);
                Pos2::new(t_to_x(p.time_seconds), f_to_y(f))
            })
            .collect();
        plot_painter.add(egui::Shape::line(pts, Stroke::new(2.2, Color32::from_rgb(217, 249, 157))));
    }

    // DRAW mode waypoints
    if mode == ContourMode::Draw && !state.draw_waypoints.is_empty() {
        let pts: Vec<Pos2> = state
            .draw_waypoints
            .iter()
            .map(|&(t, f)| Pos2::new(t_to_x(t), f_to_y(f)))
            .collect();
        if pts.len() >= 2 {
            plot_painter.add(egui::Shape::line(pts.clone(), Stroke::new(2.0, ACCENT_CYAN)));
        }
        for &p in &pts {
            plot_painter.circle_filled(p, 5.5, ACCENT_CYAN);
            plot_painter.circle_stroke(p, 5.5, Stroke::new(1.5, Color32::WHITE));
        }
    }

    // Sweep Target Slices, Dots, Horizontal RPM Guides & Left-Axis Pills
    let mut dot_positions: Vec<(usize, Pos2)> = Vec::new();
    for (idx, tgt) in targets.iter().enumerate() {
        let is_sel = selected_target == Some(idx);
        let is_dimmed = selected_target.is_some() && !is_sel;

        let x_c = t_to_x(tgt.center_seconds);
        let curve_rpm = if !curve.is_empty() {
            curve.rpm_at(tgt.center_seconds)
        } else {
            tgt.target_rpm
        };
        let f_c = engine_cfg.firing_freq_from_rpm(curve_rpm);
        let y_c = f_to_y(f_c);
        dot_positions.push((idx, Pos2::new(x_c, y_c)));

        // Slice band + dashed center vertical line
        if state.show_slices && !is_dimmed {
            let x0 = t_to_x(tgt.start_seconds);
            let x1 = t_to_x(tgt.end_seconds);
            let band = Rect::from_min_max(Pos2::new(x0, plot_rect.top()), Pos2::new(x1, plot_rect.bottom()));
            let fill = if is_sel {
                Color32::from_rgba_unmultiplied(250, 204, 21, 20)
            } else {
                Color32::from_rgba_unmultiplied(139, 92, 246, 15)
            };
            let edge = if is_sel { ACCENT_GOLD } else { Color32::from_rgba_unmultiplied(139, 92, 246, 130) };
            plot_painter.rect_filled(band, CornerRadius::ZERO, fill);
            plot_painter.line_segment([Pos2::new(x0, plot_rect.top()), Pos2::new(x0, plot_rect.bottom())], Stroke::new(1.0, edge));
            plot_painter.line_segment([Pos2::new(x1, plot_rect.top()), Pos2::new(x1, plot_rect.bottom())], Stroke::new(1.0, edge));
            // Subtle dashed vertical centerline
            let mut yy = plot_rect.top();
            while yy < plot_rect.bottom() {
                plot_painter.line_segment(
                    [Pos2::new(x_c, yy), Pos2::new(x_c, (yy + 5.0).min(plot_rect.bottom()))],
                    Stroke::new(0.8, Color32::from_rgba_unmultiplied(226, 232, 240, 70)),
                );
                yy += 10.0;
            }
        }

        // Horizontal guide line + Left-axis RPM pill (cleanly shows frequency alignment)
        if !is_dimmed {
            let guide_col = if is_sel {
                Color32::from_rgba_unmultiplied(250, 204, 21, 120)
            } else {
                Color32::from_rgba_unmultiplied(168, 85, 247, 70)
            };
            plot_painter.line_segment(
                [Pos2::new(plot_rect.left(), y_c), Pos2::new(x_c, y_c)],
                Stroke::new(1.0, guide_col),
            );
            // Left-axis RPM pill
            let pill_rect = Rect::from_center_size(Pos2::new(plot_rect.left() - 28.0, y_c), Vec2::new(48.0, 16.0));
            let pill_bg = if is_sel { ACCENT_ORANGE } else { ACCENT_PURPLE };
            painter.rect_filled(pill_rect, CornerRadius::same(3), pill_bg);
            painter.text(
                pill_rect.center(),
                Align2::CENTER_CENTER,
                format!("{:.0}", tgt.target_rpm),
                font_semibold(10.5),
                Color32::WHITE,
            );
        }

        // Top badge pill (01 (1800 RPM))
        if !is_dimmed {
            let badge_y = plot_rect.top() + 15.0 + (idx % 2) as f32 * 25.0;
            let badge_bg = if is_sel { ACCENT_ORANGE } else { Color32::from_rgba_unmultiplied(109, 40, 217, 215) };
            let txt = format!("{:02} ({:.0} RPM)", idx + 1, tgt.target_rpm);
            let badge_rect = Rect::from_center_size(Pos2::new(x_c, badge_y), Vec2::new(94.0, 20.0));
            plot_painter.rect_filled(badge_rect, CornerRadius::same(4), badge_bg);
            plot_painter.text(badge_rect.center(), Align2::CENTER_CENTER, txt, font_semibold(10.5), Color32::WHITE);
        }

        // Handle dot (Gold in BEND or selected, Purple in VIEW)
        let dot_col = if mode == ContourMode::Bend || is_sel {
            ACCENT_GOLD
        } else if is_dimmed {
            Color32::from_rgba_unmultiplied(168, 85, 247, 70)
        } else {
            ACCENT_PURPLE
        };
        let r = if is_sel || mode == ContourMode::Bend { 7.5 } else { 6.0 };
        plot_painter.circle_filled(Pos2::new(x_c, y_c), r, dot_col);
        plot_painter.circle_stroke(Pos2::new(x_c, y_c), r, Stroke::new(1.6, Color32::WHITE));
        plot_painter.text(
            Pos2::new(x_c, y_c - r - 8.0),
            Align2::CENTER_CENTER,
            format!("{:02}", idx + 1),
            FontId::monospace(9.5),
            Color32::WHITE,
        );
    }

    // Live audio playhead
    if let Some(ph) = playhead_s {
        if ph >= state.view_t0 && ph <= state.view_t1 {
            let x = t_to_x(ph);
            plot_painter.line_segment(
                [Pos2::new(x, plot_rect.top()), Pos2::new(x, plot_rect.bottom())],
                Stroke::new(1.8, Color32::from_rgb(34, 197, 94)),
            );
        }
    }

    // Handle Mouse Interactions
    if let Some(hover_pos) = response.hover_pos() {
        if plot_rect.contains(hover_pos) {
            state.cursor_t = x_to_t(hover_pos.x).clamp(0.0, state.duration_s);
            state.cursor_hz = y_to_f(hover_pos.y).clamp(0.0, state.display_max_hz);

            // Scroll wheel zoom
            let scroll = ui.input(|i| i.raw_scroll_delta.y);
            if scroll.abs() > 0.5 {
                let factor = if scroll > 0.0 { 0.85 } else { 1.18 };
                state.zoom_by(factor);
            }

            // Hover track hit-test in TRACKS mode
            if mode == ContourMode::Tracks && !tracks.is_empty() {
                let mut best: Option<(usize, f32)> = None;
                for (ti, tr) in tracks.iter().enumerate() {
                    for (&t, &f) in tr.times.iter().zip(tr.freqs_hz.iter()) {
                        let d = Pos2::new(t_to_x(t), f_to_y(f)).distance(hover_pos);
                        if d < 14.0 && best.map_or(true, |(_, bd)| d < bd) {
                            best = Some((ti, d));
                        }
                    }
                }
                state.hovered_track = best.map(|(ti, _)| ti);
            } else {
                state.hovered_track = None;
            }
        }
    }

    // Click & Drag start
    if response.drag_started() {
        if let Some(pos) = response.interact_pointer_pos() {
            if plot_rect.contains(pos) {
                let right_or_mid = ui.input(|i| i.pointer.secondary_down() || i.pointer.middle_down());
                if right_or_mid {
                    state.dragging = Some(DragKind::Pan {
                        start_pos: pos,
                        orig_t0: state.view_t0,
                        orig_t1: state.view_t1,
                        orig_f0: state.view_f0,
                        orig_f1: state.view_f1,
                    });
                } else if state.range_only
                    && (pos.x - t_to_x(state.range_start_s)).abs() < 10.0
                {
                    state.dragging = Some(DragKind::RangeLeft);
                } else if state.range_only
                    && (pos.x - t_to_x(state.range_end_s)).abs() < 10.0
                {
                    state.dragging = Some(DragKind::RangeRight);
                } else if mode == ContourMode::Draw {
                    if let Some((wi, _)) = state
                        .draw_waypoints
                        .iter()
                        .enumerate()
                        .find(|(_, &(t, f))| Pos2::new(t_to_x(t), f_to_y(f)).distance(pos) < 12.0)
                    {
                        state.dragging = Some(DragKind::DrawWaypoint(wi));
                    }
                } else if matches!(mode, ContourMode::View | ContourMode::Bend) {
                    if let Some(&(idx, _)) = dot_positions.iter().find(|(_, dp)| dp.distance(pos) < 14.0) {
                        actions.push(SweepCanvasAction::SelectTarget(Some(idx)));
                        state.dragging = Some(if mode == ContourMode::Bend {
                            DragKind::CurveBend(idx)
                        } else {
                            DragKind::TargetSlide(idx)
                        });
                    } else {
                        state.dragging = Some(DragKind::Pan {
                            start_pos: pos,
                            orig_t0: state.view_t0,
                            orig_t1: state.view_t1,
                            orig_f0: state.view_f0,
                            orig_f1: state.view_f1,
                        });
                    }
                }
            }
        }
    }

    // Active Drag update
    if response.dragged() {
        if let (Some(kind), Some(pos)) = (state.dragging, response.interact_pointer_pos()) {
            match kind {
                DragKind::TargetSlide(idx) => {
                    let t = x_to_t(pos.x).clamp(0.05, state.duration_s - 0.05);
                    actions.push(SweepCanvasAction::SlideTarget {
                        index: idx,
                        new_center_s: t,
                        finished: false,
                    });
                }
                DragKind::CurveBend(idx) => {
                    let f = y_to_f(pos.y).clamp(8.0, state.display_max_hz);
                    actions.push(SweepCanvasAction::BendCurve {
                        index: idx,
                        new_hz: f,
                        finished: false,
                    });
                }
                DragKind::DrawWaypoint(wi) => {
                    let t = x_to_t(pos.x).clamp(0.0, state.duration_s);
                    let f = y_to_f(pos.y).clamp(8.0, state.display_max_hz);
                    actions.push(SweepCanvasAction::MoveDrawWaypoint {
                        index: wi,
                        time_s: t,
                        hz: f,
                    });
                }
                DragKind::RangeLeft => {
                    let t = x_to_t(pos.x).clamp(0.0, (state.range_end_s - 0.05).max(0.0));
                    state.range_start_s = t;
                    actions.push(SweepCanvasAction::UpdateRangeBand {
                        start_s: state.range_start_s,
                        end_s: state.range_end_s,
                    });
                }
                DragKind::RangeRight => {
                    let t = x_to_t(pos.x).clamp((state.range_start_s + 0.05).min(state.duration_s), state.duration_s);
                    state.range_end_s = t;
                    actions.push(SweepCanvasAction::UpdateRangeBand {
                        start_s: state.range_start_s,
                        end_s: state.range_end_s,
                    });
                }
                DragKind::Pan {
                    start_pos,
                    orig_t0,
                    orig_t1,
                    orig_f0,
                    orig_f1,
                } => {
                    let dt = -((pos.x - start_pos.x) / plot_rect.width().max(1.0)) as f64 * (orig_t1 - orig_t0);
                    let df = ((pos.y - start_pos.y) / plot_rect.height().max(1.0)) as f64 * (orig_f1 - orig_f0);
                    let w_t = orig_t1 - orig_t0;
                    let w_f = orig_f1 - orig_f0;
                    state.view_t0 = (orig_t0 + dt).clamp(0.0, (state.duration_s - w_t).max(0.0));
                    state.view_t1 = (state.view_t0 + w_t).min(state.duration_s);
                    state.view_f0 = (orig_f0 + df).clamp(0.0, (state.display_max_hz - w_f).max(0.0));
                    state.view_f1 = (state.view_f0 + w_f).min(state.display_max_hz);
                }
            }
        }
    }

    if response.drag_stopped() {
        if let (Some(kind), Some(pos)) = (state.dragging.take(), response.interact_pointer_pos()) {
            match kind {
                DragKind::TargetSlide(idx) => {
                    let t = x_to_t(pos.x).clamp(0.05, state.duration_s - 0.05);
                    actions.push(SweepCanvasAction::SlideTarget {
                        index: idx,
                        new_center_s: t,
                        finished: true,
                    });
                }
                DragKind::CurveBend(idx) => {
                    let f = y_to_f(pos.y).clamp(8.0, state.display_max_hz);
                    actions.push(SweepCanvasAction::BendCurve {
                        index: idx,
                        new_hz: f,
                        finished: true,
                    });
                }
                _ => {}
            }
        }
    }

    // Simple click handling (without drag)
    if response.clicked() {
        if let Some(pos) = response.interact_pointer_pos() {
            if plot_rect.contains(pos) {
                match mode {
                    ContourMode::Tracks => {
                        if let Some(ti) = state.hovered_track {
                            let shift = ui.input(|i| i.modifiers.shift || i.modifiers.ctrl);
                            actions.push(SweepCanvasAction::LockTrack {
                                track_idx: ti,
                                stitch: shift,
                            });
                        }
                    }
                    ContourMode::Draw => {
                        let t = x_to_t(pos.x).clamp(0.0, state.duration_s);
                        let f = y_to_f(pos.y).clamp(8.0, state.display_max_hz);
                        actions.push(SweepCanvasAction::AddDrawWaypoint { time_s: t, hz: f });
                    }
                    ContourMode::View | ContourMode::Bend => {
                        if let Some(&(idx, _)) = dot_positions.iter().find(|(_, dp)| dp.distance(pos) < 14.0) {
                            actions.push(SweepCanvasAction::SelectTarget(Some(idx)));
                        } else {
                            actions.push(SweepCanvasAction::SeekCursor(x_to_t(pos.x).clamp(0.0, state.duration_s)));
                        }
                    }
                }
            }
        }
    }

    actions
}

fn nice_step(span: f64, target_ticks: usize) -> f64 {
    let raw = (span / target_ticks.max(1) as f64).max(1e-6);
    let mag = 10.0_f64.powf(raw.log10().floor());
    let norm = raw / mag;
    let step = if norm < 1.5 {
        1.0
    } else if norm < 3.0 {
        2.0
    } else if norm < 7.0 {
        5.0
    } else {
        10.0
    };
    step * mag
}
