//! Exact 1:1 port of `engine_lab/gui/simulator_view.py`:
//! - `TachometerGauge.paintEvent` ported coordinate-for-coordinate (10 rounded LED pills, 11px dark ring + inset 7px active arc,
//!   -10px needle counterweight tail, `#151922` `74x84` GEAR & Speed boxes, `11px` `#1c222e` telemetry bars)
//! - Bordered `#1b1e25` top simulator toolbar
//! - Full-width stretched pedal row flush with the right edge of the gauge card
//! - `qt_spinbox_f64` & `qt_combobox` everywhere (left-aligned values, micro steppers, zero giant white triangles)
//! - L-shaped white/slate axis lines + `Blend Gain` Y-label on the Crossfade Curve plot.

use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Key, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};
use redfox_dsp::simulator::car_physics::{car_presets, CarSpec, CarTelemetry};
use redfox_dsp::simulator::engine_audio::blend_weights;

use crate::audio_io::{AudioCommand, AudioEngine};
use crate::ui::theme::{
    centered_button, font_bold, font_mono_bold, font_regular, font_semibold, qt_combobox, qt_spinbox_f64, studio_group,
    studio_slider_f64, ACCENT_CYAN, ACCENT_GOLD, ACCENT_ORANGE, ACCENT_ORANGE_BDR, ACCENT_ORANGE_BTN, ACCENT_PURPLE,
    ACCENT_RED, BG_CARD, BG_LIST, BG_TOOLBAR, BORDER_BTN, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY,
};

pub struct SimulatorUiState {
    pub active: bool,
    pub mode_car: bool,
    pub preset_index: usize,
    pub spec: CarSpec,
    pub gear_ratios_text: String,
    pub auto_shift: bool,
    pub rev_limiter: bool,
    pub manual_rpm: f64,
    pub partial_throttle: f64,
    pub pitch_enabled: bool,
    pub crossfade_enabled: bool,
    pub blend_curve: String,
    pub idle_gain_db: f64,
    pub redline_gain_db: f64,
    pub load_dynamics: f64,
    pub exhaust_pops: f64,
    pub ramp_start: f64,
    pub ramp_end: f64,
    pub ramp_dur: f64,
    pub mouse_throttle: bool,
    pub mouse_brake: bool,
    pub mouse_clutch: bool,
    pub loop_names: Vec<String>,
    pub loop_rpms: Vec<f64>,
    pub loop_cats: Vec<String>,
    pub slot_muted: Vec<bool>,
    pub slot_solo: Vec<bool>,
}

impl Default for SimulatorUiState {
    fn default() -> Self {
        let presets = car_presets();
        let spec = presets[0].clone();
        let gear_ratios_text = format_ratios(&spec.gear_ratios);
        Self {
            active: false,
            mode_car: true,
            preset_index: 0,
            spec,
            gear_ratios_text,
            auto_shift: true,
            rev_limiter: true,
            manual_rpm: 1500.0,
            partial_throttle: 0.0,
            pitch_enabled: true,
            crossfade_enabled: true,
            blend_curve: "equal_power".into(),
            idle_gain_db: -1.5,
            redline_gain_db: 0.0,
            load_dynamics: 0.80,
            exhaust_pops: 0.45,
            ramp_start: 1000.0,
            ramp_end: 6500.0,
            ramp_dur: 5.0,
            mouse_throttle: false,
            mouse_brake: false,
            mouse_clutch: false,
            loop_names: Vec::new(),
            loop_rpms: Vec::new(),
            loop_cats: Vec::new(),
            slot_muted: Vec::new(),
            slot_solo: Vec::new(),
        }
    }
}

fn format_ratios(r: &[f64]) -> String {
    r.iter().map(|v| format!("{v:.2}")).collect::<Vec<_>>().join(", ")
}

fn parse_ratios(s: &str) -> Option<Vec<f64>> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let t = part.trim();
        if t.is_empty() {
            continue;
        }
        let v: f64 = t.parse().ok()?;
        if v > 0.1 && v < 30.0 {
            out.push(v);
        }
    }
    if !out.is_empty() && out.len() <= 18 {
        Some(out)
    } else {
        None
    }
}

pub fn draw_simulator_view(
    ui: &mut egui::Ui,
    state: &mut SimulatorUiState,
    audio: &AudioEngine,
    telemetry: &CarTelemetry,
) {
    if state.active {
        ui.ctx().request_repaint();
    }

    if state.active && state.mode_car && !ui.ctx().wants_keyboard_input() {
        let (k_gas, k_brk, k_cl, up, dn, neu, rst) = ui.input(|i| {
            (
                i.key_down(Key::W) || i.key_down(Key::Space),
                i.key_down(Key::S),
                i.key_down(Key::C) || i.modifiers.shift,
                i.key_pressed(Key::E) || i.key_pressed(Key::ArrowUp),
                i.key_pressed(Key::Q) || i.key_pressed(Key::ArrowDown),
                i.key_pressed(Key::N),
                i.key_pressed(Key::R),
            )
        });
        let gas = if k_gas || state.mouse_throttle { 1.0 } else { state.partial_throttle };
        let brk = if k_brk || state.mouse_brake { 1.0 } else { 0.0 };
        let cl = k_cl || state.mouse_clutch;
        audio.send(AudioCommand::SimSetInputs { throttle: gas, brake: brk, clutch: cl });
        if up { audio.send(AudioCommand::SimShiftUp); }
        if dn { audio.send(AudioCommand::SimShiftDown); }
        if neu { audio.send(AudioCommand::SimSetNeutral); }
        if rst { audio.send(AudioCommand::SimReset(1)); }
    }

    // Bordered Top Simulator Bar (exact match to Image 1)
    egui::Frame::NONE
        .fill(BG_TOOLBAR)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(egui::Margin::symmetric(8, 5))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                if centered_button(
                    ui,
                    "CAR DRIVE",
                    Vec2::new(94.0, 30.0),
                    if state.mode_car { ACCENT_ORANGE_BTN } else { BG_CARD },
                    if state.mode_car { ACCENT_ORANGE_BDR } else { BORDER_BTN },
                    Color32::WHITE,
                    true,
                )
                .clicked()
                {
                    state.mode_car = true;
                    audio.send(AudioCommand::SimSetModeCar(true));
                }
                if centered_button(
                    ui,
                    "DYNO SLIDER",
                    Vec2::new(104.0, 30.0),
                    if !state.mode_car { ACCENT_ORANGE_BTN } else { BG_CARD },
                    if !state.mode_car { ACCENT_ORANGE_BDR } else { BORDER_BTN },
                    Color32::WHITE,
                    true,
                )
                .clicked()
                {
                    state.mode_car = false;
                    audio.send(AudioCommand::SimSetModeCar(false));
                }

                ui.label(egui::RichText::new("Vehicle:").color(TEXT_MUTED));
                let presets = car_presets();
                let preset_opts: Vec<(usize, &str)> = presets.iter().enumerate().map(|(i, p)| (i, p.name.as_str())).collect();
                if qt_combobox(ui, "sim_preset_qt", &mut state.preset_index, &preset_opts, 215.0) {
                    if let Some(p) = presets.get(state.preset_index) {
                        let keep_rpm = !state.loop_rpms.is_empty();
                        let prev_idle = state.spec.idle_rpm;
                        let prev_red = state.spec.redline_rpm;
                        state.spec = p.clone();
                        if keep_rpm {
                            state.spec.idle_rpm = prev_idle;
                            state.spec.redline_rpm = prev_red;
                            state.spec.shift_rpm_auto = prev_idle + 0.945 * (prev_red - prev_idle);
                            state.spec.downshift_rpm_auto = prev_idle + 0.28 * (prev_red - prev_idle);
                        }
                        state.gear_ratios_text = format_ratios(&state.spec.gear_ratios);
                        state.exhaust_pops = if state.spec.soft_governor { 0.0 } else { 0.45 };
                        audio.send(AudioCommand::SimSetCarSpec { spec: state.spec.clone(), keep_rpm_range: keep_rpm });
                        audio.send(AudioCommand::SimSetSynthParams {
                            pitch_enabled: state.pitch_enabled,
                            crossfade_enabled: state.crossfade_enabled,
                            blend_curve: state.blend_curve.clone(),
                            idle_gain_db: state.idle_gain_db,
                            redline_gain_db: state.redline_gain_db,
                            load_dynamics: state.load_dynamics,
                            exhaust_pops: state.exhaust_pops,
                        });
                    }
                }

                if centered_button(
                    ui,
                    if state.auto_shift { "Auto Gearbox" } else { "Manual Gearbox" },
                    Vec2::new(112.0, 28.0),
                    BG_CARD,
                    BORDER_BTN,
                    TEXT_PRIMARY,
                    false,
                )
                .clicked()
                {
                    state.auto_shift = !state.auto_shift;
                    audio.send(AudioCommand::SimSetAutoShift(state.auto_shift));
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let lbl = if state.active { "■ STOP ENGINE" } else { "▶ START ENGINE" };
                    let fill = if state.active { Color32::from_rgb(180, 36, 36) } else { Color32::from_rgb(249, 115, 22) };
                    let bdr = if state.active { ACCENT_RED } else { Color32::from_rgb(251, 146, 60) };
                    if centered_button(ui, lbl, Vec2::new(146.0, 31.0), fill, bdr, Color32::WHITE, true).clicked() {
                        state.active = !state.active;
                        if state.active {
                            audio.send(AudioCommand::SimStart);
                        } else {
                            audio.send(AudioCommand::SimStop);
                        }
                    }
                    if centered_button(ui, "Reset (0 km/h)", Vec2::new(108.0, 30.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                        audio.send(AudioCommand::SimReset(1));
                    }
                });
            });
        });

    ui.add_space(6.0);

    let total_w = ui.available_width();
    let right_w = 368.0_f32.min(total_w * 0.39);
    let left_w = (total_w - right_w - 10.0).max(340.0);

    ui.horizontal_top(|ui| {
        // LEFT: Tachometer HUD + Full-Width Pedals + Partial Throttle + Crossfade Curve Plot
        ui.vertical(|ui| {
            ui.set_width(left_w);

            let (hud_rect, _) = ui.allocate_exact_size(Vec2::new(left_w, 206.0), Sense::hover());
            draw_dashboard_hud(&ui.painter_at(hud_rect), hud_rect, telemetry, &state.spec, state.active, state.mode_car);

            ui.add_space(6.0);

            if state.mode_car {
                // Full-width stretched pedal row (5 gaps * 6px = 30px)
                let avail_p = (left_w - 30.0).max(300.0);
                let w_gas = (avail_p * 0.28).round();
                let w_brk = (avail_p * 0.145).round();
                let w_cl = (avail_p * 0.185).round();
                let w_sh = (avail_p * 0.165).round();
                let w_n = (avail_p - w_gas - w_brk - w_cl - w_sh * 2.0).max(28.0);

                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    if centered_button(ui, "GAS  [W / Space]", Vec2::new(w_gas, 36.0), Color32::from_rgb(22, 83, 46), Color32::from_rgb(34, 197, 94), Color32::WHITE, true)
                        .is_pointer_button_down_on()
                    {
                        state.mouse_throttle = true;
                    } else {
                        state.mouse_throttle = false;
                    }

                    state.mouse_brake = centered_button(
                        ui,
                        "BRAKE [S]",
                        Vec2::new(w_brk, 36.0),
                        Color32::from_rgb(76, 22, 26),
                        Color32::from_rgb(239, 68, 68),
                        Color32::WHITE,
                        true,
                    )
                    .is_pointer_button_down_on();

                    state.mouse_clutch = centered_button(
                        ui,
                        "CLUTCH / REV [C]",
                        Vec2::new(w_cl, 36.0),
                        Color32::from_rgb(21, 53, 84),
                        Color32::from_rgb(56, 189, 248),
                        Color32::WHITE,
                        true,
                    )
                    .is_pointer_button_down_on();

                    if centered_button(ui, "SHIFT − [Q]", Vec2::new(w_sh, 36.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                        audio.send(AudioCommand::SimShiftDown);
                    }
                    if centered_button(ui, "N", Vec2::new(w_n, 36.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                        audio.send(AudioCommand::SimSetNeutral);
                    }
                    if centered_button(ui, "SHIFT + [E]", Vec2::new(w_sh, 36.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                        audio.send(AudioCommand::SimShiftUp);
                    }
                });

                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Partial Throttle:").font(font_regular(11.5)));
                    let sl_w = (left_w - 495.0).clamp(95.0, 180.0);
                    studio_slider_f64(ui, &mut state.partial_throttle, 0.0..=1.0, sl_w);
                    ui.label(egui::RichText::new(format!("{:.0}%", state.partial_throttle * 100.0)).font(font_regular(11.5)));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new("Keys: W/Space=Gas · S=Brake · E/Q=Shift · C=Clutch · N=Neutral · R=Reset")
                                .font(font_regular(10.5))
                                .color(Color32::from_rgb(122, 134, 156)),
                        );
                    });
                });
            } else {
                studio_group(ui, "DYNO RPM SLIDER", |ui| {
                    let lo = state.spec.idle_rpm.max(300.0);
                    let hi = state.spec.redline_rpm.max(lo + 500.0);
                    ui.horizontal(|ui| {
                        ui.label("Target RPM:");
                        if studio_slider_f64(ui, &mut state.manual_rpm, lo..=hi, (left_w - 190.0).max(160.0)).changed() {
                            audio.send(AudioCommand::SimSetManualRpm(state.manual_rpm));
                        }
                        ui.label(format!("{:.0} RPM", state.manual_rpm));
                    });
                    ui.horizontal(|ui| {
                        ui.label("Auto Ramp:");
                        qt_spinbox_f64(ui, "dyno_r0", &mut state.ramp_start, 300.0..=12000.0, 50.0, 0, " rpm", 86.0);
                        ui.label("→");
                        qt_spinbox_f64(ui, "dyno_r1", &mut state.ramp_end, 500.0..=18000.0, 50.0, 0, " rpm", 86.0);
                        qt_spinbox_f64(ui, "dyno_rd", &mut state.ramp_dur, 1.0..=20.0, 0.5, 1, " s", 64.0);
                        if ui.button("▶ Ramp").clicked() {
                            if !state.active {
                                state.active = true;
                                audio.send(AudioCommand::SimStart);
                            }
                            audio.send(AudioCommand::SimStartRamp {
                                start_rpm: state.ramp_start,
                                end_rpm: state.ramp_end,
                                dur_s: state.ramp_dur,
                            });
                        }
                        if ui.button("Stop").clicked() {
                            audio.send(AudioCommand::SimStopRamp);
                        }
                    });
                });
            }

            ui.add_space(4.0);

            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("RPM CROSSFADE CURVE  (purple = On-load · cyan = Off-load)")
                        .font(font_bold(11.0))
                        .color(Color32::from_rgb(167, 139, 250)),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let _ = centered_button(ui, "Reset View", Vec2::new(72.0, 20.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false);
                });
            });

            let curve_h = (ui.available_height() - 22.0).max(175.0);
            let (crect, _) = ui.allocate_exact_size(Vec2::new(left_w, curve_h), Sense::hover());
            draw_crossfade_curve_plot(
                &ui.painter_at(crect),
                crect,
                &state.loop_rpms,
                &state.loop_cats,
                &state.blend_curve,
                state.idle_gain_db,
                state.redline_gain_db,
                telemetry.rpm,
                state.spec.idle_rpm,
                state.spec.redline_rpm,
            );

            let foot = if state.loop_rpms.is_empty() {
                "No loops loaded yet — extract loops in Sweep Extractor or import steady loops.".into()
            } else {
                format!(
                    "{} loops loaded ({:.0} – {:.0} RPM) (dynamic off-throttle simulation). Click START ENGINE and hold GAS (W / Space) to drive!",
                    state.loop_rpms.len(),
                    state.loop_rpms[0],
                    *state.loop_rpms.last().unwrap()
                )
            };
            ui.label(egui::RichText::new(foot).size(11.0).color(TEXT_MUTED));
        });

        // RIGHT: Vehicle Physics, Drivetrain Tuning, Volume Curve, Loops in the Mix
        ui.vertical(|ui| {
            ui.set_width(right_w);
            egui::ScrollArea::vertical().id_salt("sim_tuning_scroll").show(ui, |ui| {
                ui.add_space(4.0);
                let mut spec_changed = false;
                let mut synth_changed = false;
                let col_w = (right_w - 154.0).max(150.0);

                studio_group(ui, "VEHICLE PHYSICS & ACOUSTIC REALISM", |ui| {
                    egui::Grid::new("sim_phys_grid").num_columns(2).spacing([8.0, 5.0]).show(ui, |ui| {
                        ui.label("Idle / Redline:");
                        ui.horizontal(|ui| {
                            let hw = (col_w - 20.0) * 0.5;
                            spec_changed |= qt_spinbox_f64(ui, "sim_idle", &mut state.spec.idle_rpm, 350.0..=3000.0, 25.0, 0, " rpm", hw).changed();
                            ui.label("–");
                            spec_changed |= qt_spinbox_f64(ui, "sim_red", &mut state.spec.redline_rpm, 1200.0..=18000.0, 50.0, 0, " rpm", hw).changed();
                        });
                        ui.end_row();

                        ui.label("");
                        ui.horizontal(|ui| {
                            let hw = (col_w - 6.0) * 0.5;
                            if centered_button(ui, "Fit to Loops", Vec2::new(hw, 24.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked()
                                && !state.loop_rpms.is_empty()
                            {
                                let lo = (state.loop_rpms[0] * 0.85).clamp(450.0, 1200.0);
                                let hi = (state.loop_rpms.last().copied().unwrap_or(6000.0) * 1.08).max(lo + 900.0);
                                state.spec.idle_rpm = lo.round();
                                state.spec.redline_rpm = hi.round();
                                spec_changed = true;
                            }
                            if centered_button(ui, "Use Preset RPM", Vec2::new(hw, 24.0), BG_CARD, BORDER_BTN, TEXT_PRIMARY, false).clicked() {
                                let p = car_presets();
                                if let Some(pr) = p.get(state.preset_index) {
                                    state.spec.idle_rpm = pr.idle_rpm;
                                    state.spec.redline_rpm = pr.redline_rpm;
                                    spec_changed = true;
                                }
                            }
                        });
                        ui.end_row();

                        ui.label("Limiter Style:");
                        spec_changed |= qt_combobox(
                            ui,
                            "sim_lim_qt",
                            &mut state.spec.soft_governor,
                            &[
                                (false, "Hard Ignition Cut (BAP-BAP)"),
                                (true, "Soft Diesel Governor"),
                            ],
                            col_w,
                        );
                        ui.end_row();
                    });

                    if ui.checkbox(&mut state.rev_limiter, "Enable Redline Limiter / Governor").changed() {
                        audio.send(AudioCommand::SimSetRevLimiter(state.rev_limiter));
                    }
                    egui::Grid::new("sim_phys_sl_grid").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
                        ui.label("Load Dynamics:");
                        ui.horizontal(|ui| {
                            synth_changed |= studio_slider_f64(ui, &mut state.load_dynamics, 0.0..=1.0, (col_w - 44.0).max(80.0)).changed();
                            ui.label(format!("{:.0}%", state.load_dynamics * 100.0));
                        });
                        ui.end_row();

                        ui.label("Shift / Overrun Pops:");
                        ui.horizontal(|ui| {
                            synth_changed |= studio_slider_f64(ui, &mut state.exhaust_pops, 0.0..=1.0, (col_w - 44.0).max(80.0)).changed();
                            ui.label(format!("{:.0}%", state.exhaust_pops * 100.0));
                        });
                        ui.end_row();
                    });
                });

                ui.add_space(6.0);

                studio_group(ui, "DRIVETRAIN & HEAVY-DUTY TUNING", |ui| {
                    egui::Grid::new("sim_drive_grid").num_columns(2).spacing([8.0, 5.0]).show(ui, |ui| {
                        ui.label("Gear Ratios:");
                        ui.horizontal(|ui| {
                            let r = ui.add_sized([(col_w - 44.0).max(90.0), 25.0], egui::TextEdit::singleline(&mut state.gear_ratios_text));
                            if r.lost_focus() {
                                if let Some(parsed) = parse_ratios(&state.gear_ratios_text) {
                                    state.spec.gear_ratios = parsed;
                                    spec_changed = true;
                                }
                            }
                            ui.label(egui::RichText::new(format!("{} spd", state.spec.gear_ratios.len())).color(ACCENT_ORANGE).font(font_bold(11.0)));
                        });
                        ui.end_row();

                        ui.label("Final Drive:");
                        ui.horizontal(|ui| {
                            let hw = (col_w - 42.0) * 0.5;
                            spec_changed |= qt_spinbox_f64(ui, "sim_fd", &mut state.spec.final_drive, 1.5..=8.0, 0.05, 2, "", hw).changed();
                            ui.label("Tire:");
                            spec_changed |= qt_spinbox_f64(ui, "sim_tr", &mut state.spec.tire_radius_m, 0.20..=0.70, 0.01, 2, " m", hw).changed();
                        });
                        ui.end_row();

                        ui.label("Mass / Torque:");
                        ui.horizontal(|ui| {
                            let hw = (col_w - 6.0) * 0.5;
                            spec_changed |= qt_spinbox_f64(ui, "sim_ms", &mut state.spec.mass_kg, 500.0..=45000.0, 50.0, 0, " kg", hw).changed();
                            spec_changed |= qt_spinbox_f64(ui, "sim_tq", &mut state.spec.peak_torque_nm, 80.0..=4500.0, 15.0, 0, " Nm", hw).changed();
                        });
                        ui.end_row();

                        ui.label("Flywheel:");
                        ui.horizontal(|ui| {
                            let hw = (col_w - 46.0) * 0.5;
                            spec_changed |= qt_spinbox_f64(ui, "sim_fw", &mut state.spec.flywheel_inertia, 0.06..=2.5, 0.02, 2, "", hw).changed();
                            ui.label("Shift:");
                            let mut ms = (state.spec.shift_cut_s * 1000.0).round();
                            if qt_spinbox_f64(ui, "sim_sc", &mut ms, 30.0..=600.0, 5.0, 0, " ms", hw).changed() {
                                state.spec.shift_cut_s = ms / 1000.0;
                                spec_changed = true;
                            }
                        });
                        ui.end_row();

                        ui.label("Engine / Jake Brake:");
                        spec_changed |= qt_spinbox_f64(ui, "sim_jb", &mut state.spec.engine_braking_nm, 20.0..=1500.0, 10.0, 0, " Nm", col_w).changed();
                        ui.end_row();
                    });
                });

                ui.add_space(6.0);

                studio_group(ui, "VOLUME CURVE & BLENDING", |ui| {
                    egui::Grid::new("sim_vol_grid").num_columns(2).spacing([8.0, 5.0]).show(ui, |ui| {
                        ui.label("Idle gain:");
                        synth_changed |= qt_spinbox_f64(ui, "sim_ig", &mut state.idle_gain_db, -12.0..=6.0, 0.25, 2, " dB", col_w).changed();
                        ui.end_row();
                        ui.label("Redline gain:");
                        synth_changed |= qt_spinbox_f64(ui, "sim_rg", &mut state.redline_gain_db, -6.0..=6.0, 0.25, 2, " dB", col_w).changed();
                        ui.end_row();
                    });
                    ui.horizontal(|ui| {
                        synth_changed |= ui.checkbox(&mut state.pitch_enabled, "Pitch Correction").changed();
                        ui.add_space(16.0);
                        synth_changed |= ui.checkbox(&mut state.crossfade_enabled, "Crossfade Blending").changed();
                    });
                    egui::Grid::new("sim_vol_grid2").num_columns(2).spacing([8.0, 5.0]).show(ui, |ui| {
                        ui.label("Blend curve:");
                        synth_changed |= qt_combobox(
                            ui,
                            "sim_bc_qt",
                            &mut state.blend_curve,
                            &[
                                ("equal_power".to_string(), "Equal-Power"),
                                ("cosine".to_string(), "Cosine S-Curve"),
                                ("linear".to_string(), "Linear"),
                            ],
                            col_w,
                        );
                        ui.end_row();
                    });
                });

                ui.add_space(6.0);

                studio_group(ui, "LOOPS IN THE MIX", |ui| {
                    egui::Frame::NONE
                        .fill(BG_LIST)
                        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                        .corner_radius(CornerRadius::same(4))
                        .inner_margin(0.0)
                        .show(ui, |ui| {
                            let tw = ui.available_width();
                            let (hrect, _) = ui.allocate_exact_size(Vec2::new(tw, 22.0), Sense::hover());
                            let hp = ui.painter_at(hrect);
                            hp.rect_filled(hrect, CornerRadius { nw: 4, ne: 4, sw: 0, se: 0 }, Color32::from_rgb(34, 38, 48));
                            hp.line_segment(
                                [Pos2::new(hrect.left(), hrect.bottom()), Pos2::new(hrect.right(), hrect.bottom())],
                                Stroke::new(1.0, Color32::from_rgb(47, 53, 66)),
                            );
                            for (dx, lbl) in [(10.0, "Use"), (44.0, "Loop"), (170.0, "RPM"), (216.0, "Cat"), (254.0, "Solo")] {
                                hp.text(Pos2::new(hrect.left() + dx, hrect.center().y), Align2::LEFT_CENTER, lbl, font_semibold(10.5), Color32::from_rgb(197, 205, 219));
                            }

                            egui::Frame::NONE.inner_margin(egui::Margin::symmetric(6, 4)).show(ui, |ui| {
                                ui.set_min_height(64.0);
                                egui::Grid::new("sim_mix_table")
                                    .num_columns(5)
                                    .spacing([8.0, 4.0])
                                    .striped(true)
                                    .show(ui, |ui| {
                                        for i in 0..state.loop_rpms.len() {
                                            let name = state.loop_names.get(i).map(|s| s.as_str()).unwrap_or("loop");
                                            let rpm = state.loop_rpms[i];
                                            let cat = state.loop_cats.get(i).map(|s| if s.len() >= 2 { &s[..2] } else { s.as_str() }).unwrap_or("On");
                                            let muted = state.slot_muted.get_mut(i);
                                            let solo = state.slot_solo.get_mut(i);
                                            if let (Some(m), Some(s)) = (muted, solo) {
                                                let mut active = !*m;
                                                if ui.checkbox(&mut active, "").changed() {
                                                    *m = !active;
                                                    audio.send(AudioCommand::SimSetSlotFlags { index: i, muted: *m, solo: *s });
                                                }
                                                ui.label(egui::RichText::new(name).size(11.0));
                                                ui.label(egui::RichText::new(format!("{rpm:.0}")).size(11.0));
                                                ui.label(egui::RichText::new(cat).size(11.0).color(TEXT_MUTED));
                                                if centered_button(
                                                    ui,
                                                    "SOLO",
                                                    Vec2::new(40.0, 19.0),
                                                    if *s { ACCENT_ORANGE_BTN } else { BG_CARD },
                                                    if *s { ACCENT_ORANGE_BDR } else { BORDER_BTN },
                                                    Color32::WHITE,
                                                    false,
                                                )
                                                .clicked()
                                                {
                                                    *s = !*s;
                                                    audio.send(AudioCommand::SimSetSlotFlags { index: i, muted: *m, solo: *s });
                                                }
                                                ui.end_row();
                                            }
                                        }
                                    });
                            });
                        });
                });

                if spec_changed {
                    state.spec.shift_rpm_auto = state.spec.idle_rpm + 0.945 * (state.spec.redline_rpm - state.spec.idle_rpm);
                    state.spec.downshift_rpm_auto = state.spec.idle_rpm + 0.28 * (state.spec.redline_rpm - state.spec.idle_rpm);
                    audio.send(AudioCommand::SimSetCarSpec { spec: state.spec.clone(), keep_rpm_range: false });
                }
                if synth_changed {
                    audio.send(AudioCommand::SimSetSynthParams {
                        pitch_enabled: state.pitch_enabled,
                        crossfade_enabled: state.crossfade_enabled,
                        blend_curve: state.blend_curve.clone(),
                        idle_gain_db: state.idle_gain_db,
                        redline_gain_db: state.redline_gain_db,
                        load_dynamics: state.load_dynamics,
                        exhaust_pops: state.exhaust_pops,
                    });
                }
            });
        });
    });
}

/// Exact coordinate-for-coordinate port of `TachometerGauge.paintEvent` from `simulator_view.py`!
fn draw_dashboard_hud(painter: &egui::Painter, rect: Rect, tel: &CarTelemetry, spec: &CarSpec, active: bool, mode_car: bool) {
    painter.rect_filled(rect, CornerRadius::same(6), Color32::from_rgb(13, 15, 19)); // #0d0f13
    painter.rect_stroke(rect, CornerRadius::same(6), Stroke::new(1.0, BORDER_SUBTLE), StrokeKind::Inside);

    let w = rect.width();
    let h = rect.height();
    let dial_size = (h - 24.0).min(w * 0.48);
    let dial_r = (dial_size * 0.5).max(62.0);
    let center = Pos2::new(rect.left() + dial_r + 18.0, rect.top() + h * 0.54);

    let redline = spec.redline_rpm.max(1200.0);
    let step_scale = if redline <= 3800.0 { 500.0 } else { 1000.0 };
    let max_scale = (((redline * 1.14) / step_scale).ceil() * step_scale).max(2000.0);

    // 1. Shift Light LEDs (10 rounded pills 10x6 above dial)
    let n_leds = 10usize;
    let rpm_frac_red = (tel.rpm / redline).clamp(0.0, 1.05);
    let led_w = 10.0f32;
    let led_gap = 4.0f32;
    let total_led_w = n_leds as f32 * led_w + (n_leds - 1) as f32 * led_gap;
    let led_x0 = center.x - total_led_w * 0.5;
    let led_y = (center.y - dial_r - 13.0).max(rect.top() + 6.0);
    for i in 0..n_leds {
        let thresh = 0.55 + (i as f64 / (n_leds - 1) as f64) * 0.43;
        let lit = active && rpm_frac_red >= thresh;
        let col = if i < 4 {
            if lit { Color32::from_rgb(34, 197, 94) } else { Color32::from_rgb(27, 34, 44) }
        } else if i < 7 {
            if lit { Color32::from_rgb(245, 158, 11) } else { Color32::from_rgb(27, 34, 44) }
        } else if lit {
            Color32::from_rgb(239, 68, 68)
        } else {
            Color32::from_rgb(27, 34, 44)
        };
        let lr = Rect::from_min_size(Pos2::new(led_x0 + i as f32 * (led_w + led_gap), led_y), Vec2::new(led_w, 6.0));
        painter.rect_filled(lr, CornerRadius::same(2), col);
    }

    // 2. Dial Background Ring (11px #1e2430) + Redline Ring (11px #dc2626) + Inset Active Ring (7px)
    let start_ang = 135.0_f32.to_radians();
    let sweep_ang = 270.0_f32.to_radians();
    let red_start_frac = (redline / max_scale).min(0.95) as f32;
    let val_frac = (tel.rpm / max_scale).clamp(0.0, 1.0) as f32;

    let segs = 64usize;
    for s in 0..segs {
        let f0 = s as f32 / segs as f32;
        let f1 = (s + 1) as f32 / segs as f32;
        let a0 = start_ang + f0 * sweep_ang;
        let a1 = start_ang + f1 * sweep_ang;
        let p0 = Pos2::new(center.x + a0.cos() * dial_r, center.y + a0.sin() * dial_r);
        let p1 = Pos2::new(center.x + a1.cos() * dial_r, center.y + a1.sin() * dial_r);
        let col = if f0 >= red_start_frac {
            Color32::from_rgb(220, 38, 38)
        } else {
            Color32::from_rgb(30, 36, 48)
        };
        painter.line_segment([p0, p1], Stroke::new(11.0, col));
    }

    let active_col = if tel.rpm >= redline * 0.94 {
        Color32::from_rgb(239, 68, 68)
    } else if tel.rpm >= redline * 0.72 {
        Color32::from_rgb(249, 115, 22)
    } else {
        Color32::from_rgb(56, 189, 248)
    };
    let inner_r = dial_r - 2.0;
    let active_segs = ((segs as f32 * val_frac).ceil() as usize).max(1);
    for s in 0..active_segs {
        let f0 = (s as f32 / active_segs as f32) * val_frac;
        let f1 = ((s + 1) as f32 / active_segs as f32) * val_frac;
        let a0 = start_ang + f0 * sweep_ang;
        let a1 = start_ang + f1 * sweep_ang;
        let p0 = Pos2::new(center.x + a0.cos() * inner_r, center.y + a0.sin() * inner_r);
        let p1 = Pos2::new(center.x + a1.cos() * inner_r, center.y + a1.sin() * inner_r);
        painter.line_segment([p0, p1], Stroke::new(7.0, active_col));
    }

    // 3. Tick marks & labels
    let tick_step = if max_scale <= 4000.0 { 500.0 } else { 1000.0 };
    let n_ticks = (max_scale / tick_step).round() as usize;
    for k in 0..=n_ticks {
        let rpm_val = k as f64 * tick_step;
        let frac = (rpm_val / max_scale) as f32;
        let ang = start_ang + frac * sweep_ang;
        let is_red = rpm_val >= redline;
        let col = if is_red { Color32::from_rgb(239, 68, 68) } else { Color32::from_rgb(148, 163, 184) };
        let p_in = Pos2::new(center.x + ang.cos() * (dial_r - 12.0), center.y + ang.sin() * (dial_r - 12.0));
        let p_out = Pos2::new(center.x + ang.cos() * (dial_r - 2.0), center.y + ang.sin() * (dial_r - 2.0));
        painter.line_segment([p_in, p_out], Stroke::new(1.6, col));

        let lbl_r = dial_r - 23.0;
        let p_txt = Pos2::new(center.x + ang.cos() * lbl_r, center.y + ang.sin() * lbl_r);
        let k_val = rpm_val / 1000.0;
        let lbl = if (k_val - k_val.round()).abs() < 1e-3 {
            format!("{}", k_val.round() as i32)
        } else {
            format!("{k_val:.1}")
        };
        painter.text(p_txt, Align2::CENTER_CENTER, lbl, font_bold(10.5), col);
    }

    // 4. Needle (with -10px counterweight tail + 6px orange hub)
    let n_ang = start_ang + val_frac * sweep_ang;
    let tail = Pos2::new(center.x - n_ang.cos() * 10.0, center.y - n_ang.sin() * 10.0);
    let tip = Pos2::new(center.x + n_ang.cos() * (dial_r - 10.0), center.y + n_ang.sin() * (dial_r - 10.0));
    painter.line_segment([tail, tip], Stroke::new(2.6, Color32::from_rgb(248, 250, 252)));
    painter.circle_filled(center, 6.0, Color32::from_rgb(249, 115, 22));

    painter.text(
        Pos2::new(center.x, center.y + dial_r * 0.36),
        Align2::CENTER_CENTER,
        format!("{:.0}", tel.rpm),
        font_bold(17.0),
        Color32::from_rgb(248, 250, 252),
    );
    painter.text(
        Pos2::new(center.x, center.y + dial_r * 0.57),
        Align2::CENTER_CENTER,
        "RPM",
        font_bold(9.5),
        Color32::from_rgb(100, 116, 139),
    );

    // 5. Right Instrument Cluster: Gear (74x84) + Speed (84px tall) + GAS/LOAD/BRAKE Bars
    let rx = center.x + dial_r + 22.0;
    let rw = (rect.right() - rx - 14.0).max(120.0);

    let gear_rect = Rect::from_min_size(Pos2::new(rx, rect.top() + 16.0), Vec2::new(74.0, 84.0));
    painter.rect_filled(gear_rect, CornerRadius::same(8), Color32::from_rgb(21, 25, 34));
    painter.rect_stroke(
        gear_rect,
        CornerRadius::same(8),
        Stroke::new(1.5, if tel.shift_active { Color32::from_rgb(249, 115, 22) } else { Color32::from_rgb(42, 49, 64) }),
        StrokeKind::Inside,
    );
    painter.text(Pos2::new(gear_rect.center().x, gear_rect.top() + 13.0), Align2::CENTER_CENTER, "GEAR", font_bold(9.5), Color32::from_rgb(100, 116, 139));
    let g_txt = if !mode_car {
        "DYNO".to_string()
    } else if tel.gear == 0 {
        "N".to_string()
    } else {
        format!("{}", tel.gear)
    };
    let g_col = if g_txt == "N" {
        ACCENT_GOLD
    } else if tel.limiter_cut > 0.5 {
        ACCENT_RED
    } else {
        Color32::from_rgb(248, 250, 252)
    };
    let g_sz = if g_txt.len() == 1 { 34.0 } else if g_txt.len() == 2 { 26.0 } else { 16.0 };
    painter.text(Pos2::new(gear_rect.center().x, gear_rect.center().y + 10.0), Align2::CENTER_CENTER, g_txt, font_bold(g_sz), g_col);

    let sx = rx + 84.0;
    let sw = (rw - 84.0).max(80.0);
    let spd_rect = Rect::from_min_size(Pos2::new(sx, rect.top() + 16.0), Vec2::new(sw, 84.0));
    painter.rect_filled(spd_rect, CornerRadius::same(8), Color32::from_rgb(21, 25, 34));
    painter.rect_stroke(spd_rect, CornerRadius::same(8), Stroke::new(1.2, Color32::from_rgb(42, 49, 64)), StrokeKind::Inside);

    let kmh = tel.speed_kmh();
    let mph = (kmh * 0.621371).round() as i32;
    painter.text(Pos2::new(spd_rect.center().x, spd_rect.top() + 26.0), Align2::CENTER_CENTER, format!("{:.0}", kmh), font_bold(28.0), Color32::from_rgb(248, 250, 252));
    painter.text(Pos2::new(spd_rect.center().x, spd_rect.top() + 52.0), Align2::CENTER_CENTER, format!("km/h   ·   {mph} mph"), font_semibold(11.0), Color32::from_rgb(148, 163, 184));

    let (st_lbl, st_col) = if !active {
        ("ENGINE OFF", Color32::from_rgb(71, 85, 105))
    } else if !mode_car {
        ("DYNO MODE", Color32::from_rgb(167, 139, 250))
    } else if tel.limiter_cut > 0.5 {
        ("REV LIMITER!", Color32::from_rgb(239, 68, 68))
    } else if tel.shift_active {
        ("SHIFTING", Color32::from_rgb(245, 158, 11))
    } else if tel.clutch > 0.5 {
        ("CLUTCH / REV", Color32::from_rgb(56, 189, 248))
    } else if tel.throttle > 0.8 {
        ("FULL LOAD (WOT)", Color32::from_rgb(34, 197, 94))
    } else if tel.throttle > 0.05 {
        ("ON THROTTLE", Color32::from_rgb(134, 239, 172))
    } else if kmh > 3.0 {
        ("ENGINE BRAKE", Color32::from_rgb(251, 146, 60))
    } else {
        ("IDLE", Color32::from_rgb(148, 163, 184))
    };
    painter.text(Pos2::new(spd_rect.center().x, spd_rect.bottom() - 12.0), Align2::CENTER_CENTER, st_lbl, font_bold(10.0), st_col);

    // 6. Telemetry Horizontal Bars (11px rounded #1c222e tracks)
    for (idx, (lbl, val, col)) in [
        ("GAS", tel.throttle as f32, Color32::from_rgb(34, 197, 94)),
        ("LOAD", tel.load as f32, Color32::from_rgb(249, 115, 22)),
        ("BRAKE", tel.brake as f32, Color32::from_rgb(239, 68, 68)),
    ]
    .iter()
    .enumerate()
    {
        let y = rect.top() + 114.0 + idx as f32 * 24.0;
        painter.text(Pos2::new(rx, y + 5.5), Align2::LEFT_CENTER, *lbl, font_mono_bold(10.0), Color32::from_rgb(148, 163, 184));
        let track = Rect::from_min_size(Pos2::new(rx + 46.0, y), Vec2::new((rw - 82.0).max(40.0), 11.0));
        painter.rect_filled(track, CornerRadius::same(4), Color32::from_rgb(28, 34, 46));
        let fw = track.width() * val.clamp(0.0, 1.0);
        if fw > 1.0 {
            painter.rect_filled(Rect::from_min_size(track.min, Vec2::new(fw, 11.0)), CornerRadius::same(4), *col);
        }
        painter.text(Pos2::new(rx + rw, y + 5.5), Align2::RIGHT_CENTER, format!("{:.0}%", val * 100.0), font_mono_bold(10.0), Color32::from_rgb(203, 213, 225));
    }
}

fn draw_crossfade_curve_plot(
    painter: &egui::Painter,
    outer: Rect,
    loop_rpms: &[f64],
    loop_cats: &[String],
    blend_curve: &str,
    idle_gain_db: f64,
    redline_gain_db: f64,
    current_rpm: f64,
    idle_rpm: f64,
    redline_rpm: f64,
) {
    painter.rect_filled(outer, CornerRadius::same(4), Color32::from_rgb(13, 15, 19));
    let plot = Rect::from_min_max(
        Pos2::new(outer.left() + 52.0, outer.top() + 8.0),
        Pos2::new(outer.right() - 14.0, outer.bottom() - 32.0),
    );

    let min_r = (idle_rpm * 0.75).min(loop_rpms.first().copied().unwrap_or(idle_rpm) * 0.85).max(200.0);
    let max_r = (redline_rpm * 1.06).max(loop_rpms.last().copied().unwrap_or(redline_rpm) * 1.08);
    let span_r = (max_r - min_r).max(500.0);

    let r_to_x = |r: f64| -> f32 { plot.left() + ((r - min_r) / span_r).clamp(0.0, 1.0) as f32 * plot.width() };
    let g_to_y = |g: f64| -> f32 { plot.bottom() - ((g + 0.04) / 1.16).clamp(0.0, 1.0) as f32 * plot.height() };

    for k in 0..=5 {
        let g = k as f64 * 0.2;
        let y = g_to_y(g);
        painter.line_segment([Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)], Stroke::new(0.6, Color32::from_rgba_unmultiplied(255, 255, 255, 20)));
        let lbl = if k == 0 { "0".to_string() } else { format!("{g:.1}") };
        painter.text(Pos2::new(plot.left() - 8.0, y), Align2::RIGHT_CENTER, lbl, font_regular(11.0), TEXT_MUTED);
    }

    let step = if max_r <= 4000.0 { 500.0 } else { 1000.0 };
    let mut r = (min_r / step).ceil() * step;
    while r <= max_r {
        let x = r_to_x(r);
        painter.line_segment([Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())], Stroke::new(0.6, Color32::from_rgba_unmultiplied(255, 255, 255, 18)));
        painter.text(Pos2::new(x, plot.bottom() + 5.0), Align2::CENTER_TOP, format!("{r:.0}"), font_regular(11.0), TEXT_MUTED);
        r += step;
    }

    // Crisp PyQtGraph L-shaped left & bottom axis lines + titles
    let axis_col = Color32::from_rgb(165, 176, 196);
    painter.line_segment([Pos2::new(plot.left(), plot.top()), Pos2::new(plot.left(), plot.bottom())], Stroke::new(1.0, axis_col));
    painter.line_segment([Pos2::new(plot.left(), plot.bottom()), Pos2::new(plot.right(), plot.bottom())], Stroke::new(1.0, axis_col));
    painter.text(Pos2::new(plot.center().x, outer.bottom() - 10.0), Align2::CENTER_CENTER, "RPM", font_regular(11.0), TEXT_TITLE_AXIS);

    let n_pts = 180usize;
    let n_loops = loop_rpms.len();
    for i in 0..n_loops {
        let is_off = loop_cats.get(i).map(|c| c.to_lowercase().contains("off")).unwrap_or(false);
        let col = if is_off { ACCENT_CYAN } else { ACCENT_PURPLE };
        let mut pts = Vec::with_capacity(n_pts);
        for k in 0..n_pts {
            let rr = min_r + (k as f64 / (n_pts - 1) as f64) * span_r;
            let gain = if n_loops == 1 {
                1.0
            } else if i == 0 && rr <= loop_rpms[0] {
                1.0
            } else if i + 1 == n_loops && rr >= loop_rpms[i] {
                1.0
            } else if i > 0 && rr >= loop_rpms[i - 1] && rr <= loop_rpms[i] {
                let w = (rr - loop_rpms[i - 1]) / (loop_rpms[i] - loop_rpms[i - 1]).max(1.0);
                blend_weights(w, blend_curve).1
            } else if i + 1 < n_loops && rr >= loop_rpms[i] && rr <= loop_rpms[i + 1] {
                let w = (rr - loop_rpms[i]) / (loop_rpms[i + 1] - loop_rpms[i]).max(1.0);
                blend_weights(w, blend_curve).0
            } else {
                0.0
            };
            pts.push(Pos2::new(r_to_x(rr), g_to_y(gain)));
        }
        painter.add(egui::Shape::line(pts, Stroke::new(1.6, col)));
    }

    if n_loops >= 2 {
        let r0 = loop_rpms[0];
        let r1 = *loop_rpms.last().unwrap();
        let g0 = 10.0_f64.powf(idle_gain_db / 20.0).clamp(0.1, 1.1) * 0.72;
        let g1 = 10.0_f64.powf(redline_gain_db / 20.0).clamp(0.1, 1.1) * 0.72;
        painter.line_segment(
            [Pos2::new(r_to_x(r0), g_to_y(g0)), Pos2::new(r_to_x(r1), g_to_y(g1))],
            Stroke::new(1.5, Color32::WHITE),
        );
    }

    let cx = r_to_x(current_rpm);
    painter.line_segment([Pos2::new(cx, plot.top()), Pos2::new(cx, plot.bottom())], Stroke::new(1.8, ACCENT_GOLD));
}

const TEXT_TITLE_AXIS: Color32 = Color32::from_rgb(185, 194, 210);
