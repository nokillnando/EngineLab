//! Exact 1:1 port of the original PySide6 `theme.py` (DARK_QSS) widget engine:
//! - Loads Windows `Segoe UI` (Regular, Semibold, Bold) + `Consolas` (Regular, Bold)
//! - Custom `qt_spinbox_f64` / `qt_spinbox_u32` (left-aligned value + `#1e222a` box + right `▴/▾` steppers)
//! - Custom `qt_combobox` (`#1e222a` box + left-aligned text + subtle `#8f98aa` chevron, no giant egui triangle)
//! - Custom `qt_dashed_dropzone` (dashed `#353c4a` border + bold title + muted subtitle)
//! - Custom `studio_group` (exact `QGroupBox` with top-border notched title)
//! - Exact 6-stop dark-floor spectrogram LUT from `theme.py`.

use std::path::Path;

use eframe::egui::{
    self, Align2, Color32, ColorImage, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Id, Key, Pos2,
    Rect, Response, Sense, Stroke, StrokeKind, Vec2, Visuals,
};
use redfox_dsp::analysis::stft::StftResult;

pub const BG_WINDOW: Color32 = Color32::from_rgb(18, 20, 24);          // #121418
pub const BG_DARK: Color32 = Color32::from_rgb(20, 22, 27);            // #14161b
pub const BG_PANEL: Color32 = Color32::from_rgb(22, 24, 29);           // #16181d
pub const BG_LIST: Color32 = Color32::from_rgb(25, 28, 34);            // #191c22
pub const BG_TOOLBAR: Color32 = Color32::from_rgb(27, 30, 37);         // #1b1e25
pub const BG_INPUT: Color32 = Color32::from_rgb(30, 34, 42);           // #1e222a
pub const BG_CARD: Color32 = Color32::from_rgb(39, 44, 54);            // #272c36
pub const BG_HOVER: Color32 = Color32::from_rgb(50, 56, 70);           // #323846
pub const BG_TAB_INACTIVE: Color32 = Color32::from_rgb(29, 32, 39);    // #1d2027
pub const BG_TAB_ACTIVE: Color32 = Color32::from_rgb(38, 43, 53);      // #262b35
pub const ROW_SELECTED: Color32 = Color32::from_rgb(59, 42, 37);       // #3b2a25
pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(43, 48, 59);      // #2b303b
pub const BORDER_INPUT: Color32 = Color32::from_rgb(53, 59, 72);       // #353b48
pub const BORDER_BTN: Color32 = Color32::from_rgb(57, 64, 79);         // #39404f
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(230, 233, 239);    // #e6e9ef
pub const TEXT_TITLE: Color32 = Color32::from_rgb(207, 214, 228);      // #cfd6e4
pub const TEXT_MUTED: Color32 = Color32::from_rgb(143, 152, 170);      // #8f98aa
pub const TEXT_DARK: Color32 = Color32::from_rgb(18, 20, 24);          // #121418
pub const ACCENT_ORANGE: Color32 = Color32::from_rgb(224, 90, 43);     // #e05a2b
pub const ACCENT_ORANGE_BTN: Color32 = Color32::from_rgb(217, 83, 47); // #d9532f
pub const ACCENT_ORANGE_BDR: Color32 = Color32::from_rgb(235, 104, 69);// #eb6845
pub const ACCENT_PURPLE: Color32 = Color32::from_rgb(139, 92, 246);    // #8b5cf6
pub const ACCENT_GOLD: Color32 = Color32::from_rgb(250, 204, 21);      // #facc15
pub const ACCENT_GREEN: Color32 = Color32::from_rgb(74, 222, 128);     // #4ade80
pub const ACCENT_RED: Color32 = Color32::from_rgb(248, 113, 113);      // #f87171
pub const ACCENT_CYAN: Color32 = Color32::from_rgb(56, 189, 248);      // #38bdf8

/// Convert CSS/Qt pixel font size to `ab_glyph` em-box height for Segoe UI (1.13x calibrated exact match to Qt 96-DPI).
#[inline]
pub fn qt_font_px(css_px: f32) -> f32 {
    css_px * 1.13
}

#[inline]
pub fn font_regular(css_px: f32) -> FontId {
    FontId::proportional(qt_font_px(css_px))
}

#[inline]
pub fn font_semibold(css_px: f32) -> FontId {
    FontId::new(qt_font_px(css_px), FontFamily::Name("semibold".into()))
}

#[inline]
pub fn font_bold(css_px: f32) -> FontId {
    FontId::new(qt_font_px(css_px), FontFamily::Name("bold".into()))
}

#[inline]
pub fn font_mono(css_px: f32) -> FontId {
    FontId::monospace(css_px * 1.08)
}

#[inline]
pub fn font_mono_bold(css_px: f32) -> FontId {
    FontId::new(css_px * 1.08, FontFamily::Name("mono_bold".into()))
}

pub fn install_studio_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();

    let load = |p: &str| std::fs::read(Path::new(p)).ok();

    if let Some(b) = load(r"C:\Windows\Fonts\segoeui.ttf") {
        fonts.font_data.insert("segoe_ui".into(), FontData::from_owned(b).into());
        if let Some(fam) = fonts.families.get_mut(&FontFamily::Proportional) {
            fam.insert(0, "segoe_ui".into());
        }
    }
    let sb_bytes = load(r"C:\Windows\Fonts\seguisb.ttf").or_else(|| load(r"C:\Windows\Fonts\segoeuib.ttf"));
    if let Some(b) = sb_bytes {
        fonts.font_data.insert("segoe_sb".into(), FontData::from_owned(b).into());
        let mut chain = vec!["segoe_sb".to_string()];
        if let Some(def) = fonts.families.get(&FontFamily::Proportional) {
            chain.extend(def.iter().cloned());
        }
        fonts.families.insert(FontFamily::Name("semibold".into()), chain);
    } else if let Some(def) = fonts.families.get(&FontFamily::Proportional).cloned() {
        fonts.families.insert(FontFamily::Name("semibold".into()), def);
    }

    if let Some(b) = load(r"C:\Windows\Fonts\segoeuib.ttf") {
        fonts.font_data.insert("segoe_b".into(), FontData::from_owned(b).into());
        let mut chain = vec!["segoe_b".to_string()];
        if let Some(def) = fonts.families.get(&FontFamily::Proportional) {
            chain.extend(def.iter().cloned());
        }
        fonts.families.insert(FontFamily::Name("bold".into()), chain);
    } else if let Some(def) = fonts.families.get(&FontFamily::Proportional).cloned() {
        fonts.families.insert(FontFamily::Name("bold".into()), def);
    }

    if let Some(b) = load(r"C:\Windows\Fonts\consola.ttf") {
        fonts.font_data.insert("consolas".into(), FontData::from_owned(b).into());
        if let Some(fam) = fonts.families.get_mut(&FontFamily::Monospace) {
            fam.insert(0, "consolas".into());
        }
    }
    if let Some(b) = load(r"C:\Windows\Fonts\consolab.ttf") {
        fonts.font_data.insert("consolas_b".into(), FontData::from_owned(b).into());
        let mut chain = vec!["consolas_b".to_string()];
        if let Some(def) = fonts.families.get(&FontFamily::Monospace) {
            chain.extend(def.iter().cloned());
        }
        fonts.families.insert(FontFamily::Name("mono_bold".into()), chain);
    } else if let Some(def) = fonts.families.get(&FontFamily::Monospace).cloned() {
        fonts.families.insert(FontFamily::Name("mono_bold".into()), def);
    }

    ctx.set_fonts(fonts);
}

pub fn apply_studio_theme(ctx: &egui::Context) {
    install_studio_fonts(ctx);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(6.0, 5.0);
    style.spacing.button_padding = egui::vec2(10.0, 5.0);
    style.spacing.interact_size = egui::vec2(44.0, 25.0);
    style.spacing.slider_width = 130.0;
    style.spacing.slider_rail_height = 4.0;
    style.text_styles.insert(egui::TextStyle::Body, font_regular(12.0));
    style.text_styles.insert(egui::TextStyle::Button, font_semibold(12.0));
    style.text_styles.insert(egui::TextStyle::Monospace, font_mono(11.0));
    style.text_styles.insert(egui::TextStyle::Small, font_regular(10.5));
    style.text_styles.insert(egui::TextStyle::Heading, font_bold(14.0));

    let mut visuals = Visuals::dark();
    visuals.slider_trailing_fill = true;
    visuals.window_fill = BG_WINDOW;
    visuals.panel_fill = BG_PANEL;
    visuals.faint_bg_color = BG_LIST;
    visuals.extreme_bg_color = BG_INPUT;

    visuals.widgets.noninteractive.bg_fill = BG_PANEL;
    visuals.widgets.noninteractive.weak_bg_fill = BG_PANEL;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(4);

    visuals.widgets.inactive.bg_fill = BG_INPUT;
    visuals.widgets.inactive.weak_bg_fill = BG_CARD;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER_INPUT);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(4);

    visuals.widgets.hovered.bg_fill = BG_HOVER;
    visuals.widgets.hovered.weak_bg_fill = BG_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, Color32::from_rgb(79, 88, 107));
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(4);

    visuals.widgets.active.bg_fill = Color32::from_rgb(31, 35, 44);
    visuals.widgets.active.weak_bg_fill = Color32::from_rgb(31, 35, 44);
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT_ORANGE);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    visuals.widgets.active.corner_radius = CornerRadius::same(4);

    visuals.selection.bg_fill = ROW_SELECTED;
    visuals.selection.stroke = Stroke::new(1.0, ACCENT_ORANGE);

    style.visuals = visuals;
    ctx.set_style(style);
}

/// Exact Qt QGroupBox container: rounded `#2b303b` border with Semibold `#cfd6e4` title notched across the top border.
pub fn studio_group(ui: &mut egui::Ui, title: &str, add_contents: impl FnOnce(&mut egui::Ui)) {
    studio_group_bg(ui, title, BG_PANEL, add_contents);
}

pub fn studio_group_bg(ui: &mut egui::Ui, title: &str, mask_bg: Color32, add_contents: impl FnOnce(&mut egui::Ui)) {
    let start_pos = ui.cursor().min;
    let avail_w = ui.available_width();

    let inner = egui::Frame::NONE
        .fill(Color32::TRANSPARENT)
        .inner_margin(egui::Margin { left: 10, right: 10, top: 18, bottom: 9 })
        .show(ui, |ui| {
            ui.set_width((avail_w - 20.0).max(40.0));
            add_contents(ui);
        });

    let outer = Rect::from_min_max(
        Pos2::new(start_pos.x, start_pos.y + 8.0),
        Pos2::new(start_pos.x + avail_w, inner.response.rect.bottom()),
    );
    let p = ui.painter();
    p.rect_stroke(outer, CornerRadius::same(5), Stroke::new(1.0, BORDER_SUBTLE), StrokeKind::Inside);

    let galley = p.layout_no_wrap(title.to_string(), font_semibold(11.5), TEXT_TITLE);
    let tx = outer.left() + 10.0;
    let ty = outer.top() - galley.size().y * 0.52;
    let mask_rect = Rect::from_min_size(
        Pos2::new(tx - 4.0, ty - 1.0),
        Vec2::new(galley.size().x + 8.0, galley.size().y + 2.0),
    );
    p.rect_filled(mask_rect, CornerRadius::ZERO, mask_bg);
    p.galley(Pos2::new(tx, ty), galley, TEXT_TITLE);
}

/// Centered QPushButton match using real Segoe UI Semibold/Bold when `bold` is true.
pub fn centered_button(
    ui: &mut egui::Ui,
    text: &str,
    size: Vec2,
    fill: Color32,
    border: Color32,
    text_color: Color32,
    bold: bool,
) -> Response {
    let min_h = size.y.max(24.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(size.x, min_h), Sense::click());
    let enabled = ui.is_enabled();
    let bg = if !enabled {
        Color32::from_rgb(28, 31, 38)
    } else if resp.is_pointer_button_down_on() {
        Color32::from_rgb(fill.r().saturating_sub(18), fill.g().saturating_sub(18), fill.b().saturating_sub(18))
    } else if resp.hovered() {
        Color32::from_rgb(fill.r().saturating_add(14), fill.g().saturating_add(14), fill.b().saturating_add(14))
    } else {
        fill
    };
    let bdr = if !enabled { Color32::from_rgb(39, 43, 52) } else { border };
    let fg = if !enabled { Color32::from_rgb(101, 110, 128) } else { text_color };
    let p = ui.painter_at(rect);
    p.rect_filled(rect, CornerRadius::same(4), bg);
    p.rect_stroke(rect, CornerRadius::same(4), Stroke::new(1.0, bdr), StrokeKind::Inside);
    let font = if bold { font_bold(11.5) } else { font_semibold(11.5) };
    p.text(rect.center(), Align2::CENTER_CENTER, text, font, fg);
    resp
}

/// Dashed 2-line dropzone button matching `DropButton` in `samples_sidebar.py`.
pub fn qt_dashed_dropzone(ui: &mut egui::Ui, title: &str, subtitle: &str, height: f32) -> Response {
    let w = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, height), Sense::click());
    let p = ui.painter_at(rect);
    let bg = if resp.hovered() { Color32::from_rgb(28, 32, 40) } else { Color32::from_rgb(21, 24, 30) };
    let bdr = if resp.hovered() { ACCENT_ORANGE } else { Color32::from_rgb(54, 61, 76) };
    p.rect_filled(rect, CornerRadius::same(5), bg);

    // Draw dashed border around `rect`
    let dash = 5.0f32;
    let gap = 4.0f32;
    let r = rect.shrink(0.5);
    let mut x = r.left() + 4.0;
    while x < r.right() - 4.0 {
        let x2 = (x + dash).min(r.right() - 4.0);
        p.line_segment([Pos2::new(x, r.top()), Pos2::new(x2, r.top())], Stroke::new(1.0, bdr));
        p.line_segment([Pos2::new(x, r.bottom()), Pos2::new(x2, r.bottom())], Stroke::new(1.0, bdr));
        x += dash + gap;
    }
    let mut y = r.top() + 4.0;
    while y < r.bottom() - 4.0 {
        let y2 = (y + dash).min(r.bottom() - 4.0);
        p.line_segment([Pos2::new(r.left(), y), Pos2::new(r.left(), y2)], Stroke::new(1.0, bdr));
        p.line_segment([Pos2::new(r.right(), y), Pos2::new(r.right(), y2)], Stroke::new(1.0, bdr));
        y += dash + gap;
    }

    p.text(
        Pos2::new(rect.center().x, rect.center().y - 8.0),
        Align2::CENTER_CENTER,
        title,
        font_bold(11.0),
        TEXT_TITLE,
    );
    p.text(
        Pos2::new(rect.center().x, rect.center().y + 9.0),
        Align2::CENTER_CENTER,
        subtitle,
        font_regular(10.5),
        TEXT_MUTED,
    );
    resp
}

/// Consume mouse-wheel notches when `resp` is hovered, preventing parent `ScrollArea`s from scrolling
/// while returning exact discrete step counts (`+1` per wheel notch up, `-1` per wheel notch down).
pub fn consume_wheel_steps(ui: &egui::Ui, resp: &Response, id: egui::Id) -> i32 {
    if !ui.is_enabled() || !resp.hovered() {
        return 0;
    }
    let acc_id = id.with("wheel_acc");
    let mut steps = 0i32;
    let mut saw_wheel = false;

    ui.ctx().input_mut(|i| {
        for ev in &i.events {
            if let egui::Event::MouseWheel { unit, delta, .. } = ev {
                if delta.y.abs() > 1e-4 {
                    saw_wheel = true;
                    match unit {
                        egui::MouseWheelUnit::Line => {
                            let n = delta.y.round() as i32;
                            steps += if n != 0 { n } else { delta.y.signum() as i32 };
                        }
                        egui::MouseWheelUnit::Page => {
                            steps += (delta.y.signum() as i32) * 5;
                        }
                        egui::MouseWheelUnit::Point => {
                            let mut acc = ui.ctx().data_mut(|d| d.get_temp::<f32>(acc_id).unwrap_or(0.0));
                            acc += delta.y;
                            while acc >= 28.0 {
                                steps += 1;
                                acc -= 28.0;
                            }
                            while acc <= -28.0 {
                                steps -= 1;
                                acc += 28.0;
                            }
                            ui.ctx().data_mut(|d| d.insert_temp(acc_id, acc));
                        }
                    }
                }
            }
        }
        // Fallback if backend populated raw_scroll_delta without a Line event
        if !saw_wheel && i.raw_scroll_delta.y.abs() >= 20.0 {
            saw_wheel = true;
            let n = (i.raw_scroll_delta.y / 40.0).round() as i32;
            steps += if n != 0 { n } else { i.raw_scroll_delta.y.signum() as i32 };
        }
        // Prevent parent ScrollArea from scrolling while hovering this control
        if saw_wheel || i.smooth_scroll_delta.y.abs() > 0.0 || i.raw_scroll_delta.y.abs() > 0.0 {
            i.raw_scroll_delta.y = 0.0;
            i.smooth_scroll_delta.y = 0.0;
        }
    });

    steps
}

/// Exact Qt QSpinBox / QDoubleSpinBox: `#1e222a` box, `1px #353b48` border, LEFT-ALIGNED value,
/// right-side `17px` stepper column (`▴` / `▾`), mouse-wheel stepping, horizontal drag-scrub, and click-to-type!
pub fn qt_spinbox_f64(
    ui: &mut egui::Ui,
    id_salt: &str,
    value: &mut f64,
    range: std::ops::RangeInclusive<f64>,
    step: f64,
    decimals: usize,
    suffix: &str,
    width: f32,
) -> Response {
    let id = ui.make_persistent_id(id_salt);
    let edit_val: Option<String> = ui.data_mut(|d| d.get_temp::<String>(id));

    if let Some(mut buf) = edit_val {
        let te = egui::TextEdit::singleline(&mut buf)
            .id(id.with("te"))
            .desired_width(width.max(44.0));
        let mut resp = ui.add_sized([width.max(44.0), 25.0], te);
        resp.request_focus();
        let enter = ui.input(|i| i.key_pressed(Key::Enter));
        let esc = ui.input(|i| i.key_pressed(Key::Escape));
        if esc {
            ui.data_mut(|d| d.remove::<String>(id));
        } else if enter || resp.lost_focus() {
            let cleaned: String = buf
                .replace(',', ".")
                .chars()
                .filter(|c| c.is_ascii_digit() || *c == '.' || *c == '-')
                .collect();
            if let Ok(parsed) = cleaned.parse::<f64>() {
                let clamped = parsed.clamp(*range.start(), *range.end());
                if (clamped - *value).abs() > 1e-9 {
                    *value = clamped;
                    resp.mark_changed();
                }
            }
            ui.data_mut(|d| d.remove::<String>(id));
        } else {
            ui.data_mut(|d| d.insert_temp(id, buf));
        }
        return resp;
    }

    let (rect, mut resp) = ui.allocate_exact_size(Vec2::new(width.max(44.0), 25.0), Sense::click_and_drag());
    let enabled = ui.is_enabled();
    let step_x = rect.right() - 17.0;

    if enabled {
        let wheel_steps = consume_wheel_steps(ui, &resp, id);
        if wheel_steps != 0 {
            let mult = if ui.input(|i| i.modifiers.shift) { 5.0 } else { 1.0 };
            let nv = (*value + (wheel_steps as f64) * step * mult).clamp(*range.start(), *range.end());
            if (nv - *value).abs() > 1e-9 {
                *value = nv;
                resp.mark_changed();
            }
        } else if resp.double_clicked() {
            ui.data_mut(|d| d.insert_temp(id, format!("{:.prec$}", *value, prec = decimals)));
        } else if resp.clicked() {
            if let Some(pos) = resp.interact_pointer_pos() {
                if pos.x >= step_x {
                    let delta = if pos.y < rect.center().y { step } else { -step };
                    let nv = (*value + delta).clamp(*range.start(), *range.end());
                    if (nv - *value).abs() > 1e-9 {
                        *value = nv;
                        resp.mark_changed();
                    }
                } else {
                    ui.data_mut(|d| d.insert_temp(id, format!("{:.prec$}", *value, prec = decimals)));
                }
            }
        } else if resp.dragged() {
            let dx = resp.drag_delta().x as f64;
            if dx.abs() > 0.0 {
                let nv = (*value + dx * step * 0.35).clamp(*range.start(), *range.end());
                if (nv - *value).abs() > 1e-9 {
                    *value = nv;
                    resp.mark_changed();
                }
            }
        }
    }

    let p = ui.painter_at(rect);
    let bg = if !enabled { Color32::from_rgb(24, 27, 34) } else { BG_INPUT };
    let bdr = if resp.hovered() && enabled {
        Color32::from_rgb(76, 86, 106)
    } else {
        BORDER_INPUT
    };
    p.rect_filled(rect, CornerRadius::same(4), bg);
    p.rect_stroke(rect, CornerRadius::same(4), Stroke::new(1.0, bdr), StrokeKind::Inside);

    // Subtle right stepper divider + tiny up/down arrows (exact Qt Fusion QSpinBox look)
    p.line_segment(
        [Pos2::new(step_x, rect.top() + 2.0), Pos2::new(step_x, rect.bottom() - 2.0)],
        Stroke::new(1.0, Color32::from_rgb(42, 47, 58)),
    );
    let cx = step_x + 8.0;
    let ac = Color32::from_rgb(122, 132, 150);
    // Up micro-triangle
    p.add(egui::Shape::convex_polygon(
        vec![Pos2::new(cx, rect.top() + 5.5), Pos2::new(cx - 2.8, rect.top() + 9.2), Pos2::new(cx + 2.8, rect.top() + 9.2)],
        ac,
        Stroke::NONE,
    ));
    // Down micro-triangle
    p.add(egui::Shape::convex_polygon(
        vec![Pos2::new(cx, rect.bottom() - 5.5), Pos2::new(cx - 2.8, rect.bottom() - 9.2), Pos2::new(cx + 2.8, rect.bottom() - 9.2)],
        ac,
        Stroke::NONE,
    ));

    let txt = format!("{:.prec$}{}", *value, suffix, prec = decimals);
    p.text(
        Pos2::new(rect.left() + 7.0, rect.center().y),
        Align2::LEFT_CENTER,
        txt,
        font_regular(11.5),
        if enabled { TEXT_PRIMARY } else { TEXT_MUTED },
    );
    resp
}

pub fn qt_spinbox_u32(
    ui: &mut egui::Ui,
    id_salt: &str,
    value: &mut u32,
    range: std::ops::RangeInclusive<u32>,
    step: u32,
    suffix: &str,
    width: f32,
) -> Response {
    let mut fv = *value as f64;
    let r = qt_spinbox_f64(
        ui,
        id_salt,
        &mut fv,
        (*range.start() as f64)..=(*range.end() as f64),
        step.max(1) as f64,
        0,
        suffix,
        width,
    );
    if r.changed() {
        *value = fv.round() as u32;
    }
    r
}

// Backwards-compatible wrappers calling qt_spinbox
pub fn studio_spin_f64(
    ui: &mut egui::Ui,
    value: &mut f64,
    range: std::ops::RangeInclusive<f64>,
    speed: f64,
    suffix: &str,
    width: f32,
) -> Response {
    let salt = format!("sp_{}_{}_{}", suffix, range.start(), width as i32);
    let dec = if speed < 0.05 { 2 } else if speed < 1.0 { 1 } else { 0 };
    qt_spinbox_f64(ui, &salt, value, range, speed.max(0.01), dec, suffix, width)
}

pub fn studio_spin_u32(
    ui: &mut egui::Ui,
    value: &mut u32,
    range: std::ops::RangeInclusive<u32>,
    _speed: f64,
    suffix: &str,
    width: f32,
) -> Response {
    let salt = format!("spu_{}_{}_{}", suffix, range.start(), width as i32);
    qt_spinbox_u32(ui, &salt, value, range, 1, suffix, width)
}

/// Exact Qt QComboBox: `#1e222a` box, `1px #353b48` border, left-aligned text, tiny muted chevron (no giant white triangle!).
pub fn qt_combobox<T: PartialEq + Clone>(
    ui: &mut egui::Ui,
    id_salt: &str,
    current: &mut T,
    options: &[(T, &str)],
    width: f32,
) -> bool {
    let mut changed = false;
    let popup_id = ui.make_persistent_id(id_salt);
    let selected_label = options
        .iter()
        .find(|(v, _)| v == current)
        .map(|(_, l)| *l)
        .unwrap_or("");

    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width.max(48.0), 25.0), Sense::click());
    if resp.clicked() && ui.is_enabled() {
        ui.memory_mut(|m| m.toggle_popup(popup_id));
    }
    let is_open = ui.memory(|m| m.is_popup_open(popup_id));
    if !is_open && ui.is_enabled() && !options.is_empty() {
        let wheel_steps = consume_wheel_steps(ui, &resp, popup_id);
        if wheel_steps != 0 {
            if let Some(cur_idx) = options.iter().position(|(v, _)| v == current) {
                // Wheel up (+1) selects previous item, wheel down (-1) selects next item (standard Qt QComboBox behavior)
                let next_idx = (cur_idx as i32 - wheel_steps).clamp(0, options.len() as i32 - 1) as usize;
                if next_idx != cur_idx {
                    *current = options[next_idx].0.clone();
                    changed = true;
                }
            }
        }
    }

    let p = ui.painter_at(rect);
    let bdr = if is_open {
        ACCENT_ORANGE
    } else if resp.hovered() && ui.is_enabled() {
        Color32::from_rgb(76, 86, 106)
    } else {
        BORDER_INPUT
    };
    p.rect_filled(rect, CornerRadius::same(4), BG_INPUT);
    p.rect_stroke(rect, CornerRadius::same(4), Stroke::new(1.0, bdr), StrokeKind::Inside);

    p.text(
        Pos2::new(rect.left() + 7.0, rect.center().y),
        Align2::LEFT_CENTER,
        selected_label,
        font_regular(11.5),
        if ui.is_enabled() { TEXT_PRIMARY } else { TEXT_MUTED },
    );

    // Subtle tiny muted chevron (exact Qt Fusion dropdown indicator)
    let cx = rect.right() - 11.0;
    let cy = rect.center().y;
    let cc = Color32::from_rgb(135, 145, 164);
    p.line_segment([Pos2::new(cx - 3.5, cy - 1.5), Pos2::new(cx, cy + 2.0)], Stroke::new(1.4, cc));
    p.line_segment([Pos2::new(cx, cy + 2.0), Pos2::new(cx + 3.5, cy - 1.5)], Stroke::new(1.4, cc));

    egui::popup_below_widget(ui, popup_id, &resp, egui::PopupCloseBehavior::CloseOnClick, |ui| {
        ui.set_min_width((width - 8.0).max(80.0));
        for (val, lbl) in options {
            let sel = val == current;
            let (irect, iresp) = ui.allocate_exact_size(Vec2::new(ui.available_width().max(width - 12.0), 24.0), Sense::click());
            let ip = ui.painter_at(irect);
            if iresp.hovered() {
                ip.rect_filled(irect, CornerRadius::same(3), ACCENT_ORANGE_BTN);
            } else if sel {
                ip.rect_filled(irect, CornerRadius::same(3), ROW_SELECTED);
            }
            ip.text(
                Pos2::new(irect.left() + 8.0, irect.center().y),
                Align2::LEFT_CENTER,
                *lbl,
                font_regular(11.5),
                if iresp.hovered() || sel { Color32::WHITE } else { TEXT_PRIMARY },
            );
            if iresp.clicked() {
                *current = val.clone();
                changed = true;
            }
        }
    });

    changed
}

/// Render a full-width dark bordered read-only field box matching Qt QLineEdit/QSpinBox.
pub fn studio_readonly_box(ui: &mut egui::Ui, text: &str, width: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width.max(40.0), 25.0), Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, CornerRadius::same(4), BG_INPUT);
    p.rect_stroke(rect, CornerRadius::same(4), Stroke::new(1.0, BORDER_INPUT), StrokeKind::Inside);
    p.text(
        Pos2::new(rect.left() + 7.0, rect.center().y),
        Align2::LEFT_CENTER,
        text,
        font_regular(11.5),
        TEXT_PRIMARY,
    );
}

/// Exact QSlider match: 4px `#2f3542` groove, `#e05a2b` sub-page, 12px solid `#e05a2b` circle handle with `#f47c55` border.
pub fn studio_slider_f64(
    ui: &mut egui::Ui,
    value: &mut f64,
    range: std::ops::RangeInclusive<f64>,
    width: f32,
) -> Response {
    let min = *range.start();
    let max = *range.end();
    let span = (max - min).max(1e-9);

    let (rect, mut resp) = ui.allocate_exact_size(Vec2::new(width.max(36.0), 18.0), Sense::click_and_drag());
    if ui.is_enabled() {
        let wheel_steps = consume_wheel_steps(ui, &resp, resp.id);
        if wheel_steps != 0 {
            let frac_step = if ui.input(|i| i.modifiers.shift) { 0.10 } else { 0.02 };
            let new_val = (*value + (wheel_steps as f64) * span * frac_step).clamp(min, max);
            if (new_val - *value).abs() > 1e-9 {
                *value = new_val;
                resp.mark_changed();
            }
        } else if resp.dragged() || resp.clicked() {
            if let Some(pos) = resp.interact_pointer_pos() {
                let t = ((pos.x - (rect.left() + 6.0)) / (rect.width() - 12.0).max(1.0)).clamp(0.0, 1.0) as f64;
                let new_val = min + t * span;
                if (new_val - *value).abs() > 1e-9 {
                    *value = new_val;
                    resp.mark_changed();
                }
            }
        }
    }

    let frac = ((*value - min) / span).clamp(0.0, 1.0) as f32;
    let p = ui.painter_at(rect);
    let cy = rect.center().y;
    let x0 = rect.left() + 6.0;
    let x1 = rect.right() - 6.0;
    let hx = x0 + frac * (x1 - x0);

    p.rect_filled(
        Rect::from_min_max(Pos2::new(x0, cy - 2.0), Pos2::new(x1, cy + 2.0)),
        CornerRadius::same(2),
        Color32::from_rgb(47, 53, 66),
    );
    p.rect_filled(
        Rect::from_min_max(Pos2::new(x0, cy - 2.0), Pos2::new(hx, cy + 2.0)),
        CornerRadius::same(2),
        ACCENT_ORANGE,
    );
    let r = if resp.hovered() || resp.dragged() { 6.2 } else { 5.6 };
    p.circle_filled(Pos2::new(hx, cy), r, ACCENT_ORANGE);
    p.circle_stroke(Pos2::new(hx, cy), r, Stroke::new(1.0, Color32::from_rgb(244, 124, 85)));
    resp
}

pub fn studio_slider_f32(
    ui: &mut egui::Ui,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    width: f32,
) -> Response {
    let mut v = *value as f64;
    let r = studio_slider_f64(ui, &mut v, (*range.start() as f64)..=(*range.end() as f64), width);
    if r.changed() {
        *value = v as f32;
    }
    r
}

/// Exact QTabBar::tab match (#1d2027 inactive, #262b35 selected + 2px top #e05a2b border, seamlessly joining pane below).
pub fn studio_tab_button(ui: &mut egui::Ui, label: &str, selected: bool) -> Response {
    let text_col = if selected { Color32::WHITE } else { Color32::from_rgb(169, 178, 195) };
    let galley = ui.painter().layout_no_wrap(label.to_string(), font_semibold(11.5), text_col);
    let w = (galley.size().x + 28.0).max(88.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 30.0), Sense::click());
    let p = ui.painter_at(rect);
    let fill = if selected {
        BG_TAB_ACTIVE
    } else if resp.hovered() {
        Color32::from_rgb(34, 38, 47)
    } else {
        BG_TAB_INACTIVE
    };
    let cr = CornerRadius { nw: 4, ne: 4, sw: 0, se: 0 };
    p.rect_filled(rect, cr, fill);
    p.rect_stroke(rect, cr, Stroke::new(1.0, BORDER_SUBTLE), StrokeKind::Inside);
    if selected {
        p.line_segment(
            [Pos2::new(rect.left() + 1.0, rect.top() + 1.0), Pos2::new(rect.right() - 1.0, rect.top() + 1.0)],
            Stroke::new(2.0, ACCENT_ORANGE),
        );
    }
    p.text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        font_semibold(11.5),
        text_col,
    );
    resp
}

#[inline]
pub fn inferno_rgb(t: f32) -> Color32 {
    let x = t.clamp(0.0, 1.0);
    const STOPS: [(f32, [u8; 3]); 6] = [
        (0.00, [11, 13, 18]),
        (0.30, [16, 17, 28]),
        (0.52, [72, 28, 92]),
        (0.72, [185, 62, 72]),
        (0.88, [244, 162, 54]),
        (1.00, [255, 244, 180]),
    ];
    for w in STOPS.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if x <= t1 {
            let f = ((x - t0) / (t1 - t0).max(1e-6)).clamp(0.0, 1.0);
            let r = (c0[0] as f32 + (c1[0] as f32 - c0[0] as f32) * f) as u8;
            let g = (c0[1] as f32 + (c1[1] as f32 - c0[1] as f32) * f) as u8;
            let b = (c0[2] as f32 + (c1[2] as f32 - c0[2] as f32) * f) as u8;
            return Color32::from_rgb(r, g, b);
        }
    }
    Color32::from_rgb(255, 244, 180)
}

pub fn build_spectrogram_image(stft: &StftResult, max_hz: f64, db_floor: f32) -> ColorImage {
    if stft.n_frames == 0 || stft.n_freqs == 0 {
        return ColorImage::new([2, 2], Color32::from_rgb(11, 13, 18));
    }

    let max_bin = stft
        .freqs
        .iter()
        .position(|&f| f >= max_hz)
        .unwrap_or(stft.n_freqs - 1)
        .clamp(4, stft.n_freqs - 1);

    let out_w = stft.n_frames.min(1400).max(2);
    let out_h = (max_bin + 1).min(520).max(2);

    let mut true_peak = 1e-9f32;
    for fi in 1..=max_bin {
        let row = &stft.magnitude[fi * stft.n_frames..(fi + 1) * stft.n_frames];
        for &v in row {
            if v > true_peak {
                true_peak = v;
            }
        }
    }
    let peak_db = 20.0 * true_peak.log10();
    let min_db = peak_db + db_floor.clamp(-80.0, -30.0);
    let max_db = peak_db - 2.0;
    let inv_range = 1.0 / (max_db - min_db).max(12.0);

    let mut pixels = vec![Color32::from_rgb(11, 13, 18); out_w * out_h];
    for py in 0..out_h {
        let frac_y = 1.0 - (py as f32 / (out_h - 1) as f32);
        let fi = ((frac_y * max_bin as f32).round() as usize).min(max_bin);
        let row_offset = fi * stft.n_frames;
        let dst_row = py * out_w;

        for px in 0..out_w {
            let ti0 = (px * stft.n_frames) / out_w;
            let ti1 = (((px + 1) * stft.n_frames) / out_w).max(ti0 + 1).min(stft.n_frames);
            let mut m = 0.0f32;
            for ti in ti0..ti1 {
                let v = stft.magnitude[row_offset + ti];
                if v > m {
                    m = v;
                }
            }
            let db = 20.0 * m.max(1e-9).log10();
            let norm = ((db - min_db) * inv_range).clamp(0.0, 1.0);
            pixels[dst_row + px] = inferno_rgb(norm);
        }
    }

    ColorImage {
        size: [out_w, out_h],
        pixels,
    }
}
