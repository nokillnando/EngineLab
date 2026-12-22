#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod audio_io;
mod ui;

use eframe::egui;
use redfox_dsp::analysis::rpm_tracker::analyze_rpm;
use redfox_dsp::project::{EngineConfig, Project, RpmAnalysisSettings};
use redfox_dsp::simulator::car_physics::car_presets;

use crate::audio_io::AudioEngine;
use crate::ui::main_app::RedFoxApp;

fn run_smoke_test() -> i32 {
    let _audio = AudioEngine::new(true);
    let _proj = Project::default();
    let presets = car_presets();
    if presets.len() != 9 {
        return 2;
    }
    // Quick 0.5s synthetic DSP sanity check
    let sr = 44100u32;
    let mono: Vec<f32> = (0..(sr / 2))
        .map(|i| (2.0 * std::f32::consts::PI * 100.0 * (i as f32 / sr as f32)).sin() * 0.4)
        .collect();
    let res = analyze_rpm(&mono, sr, &EngineConfig::default(), &RpmAnalysisSettings::default(), None);
    if res.curve.is_empty() {
        return 3;
    }
    println!(
        "Red Fox Engine Lab (Rust) smoke-test OK: {} car presets, {} curve points.",
        presets.len(),
        res.curve.points.len()
    );
    0
}

fn main() -> eframe::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--smoke-test") {
        std::process::exit(run_smoke_test());
    }

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Red Fox Engine Lab (Rust)")
            .with_inner_size([1440.0, 880.0])
            .with_min_inner_size([1024.0, 640.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };

    eframe::run_native(
        "Red Fox Engine Lab",
        options,
        Box::new(|cc| Ok(Box::new(RedFoxApp::new(cc, false)))),
    )
}
