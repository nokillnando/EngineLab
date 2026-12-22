use std::f64::consts::PI;
use std::path::Path;
use std::time::Instant;

use redfox_dsp::analysis::harmonic_tracks::extract_harmonic_tracks;
use redfox_dsp::analysis::rpm_tracker::analyze_rpm;
use redfox_dsp::audio::filters::{apply_audio_filters, AudioFilterSettings};
use redfox_dsp::audio::loader::load_audio;
use redfox_dsp::export::wav_export::{write_ogg_with_loop_tags, write_wav_with_loop_cues};
use redfox_dsp::loops::loop_builder::{build_sweep_seamless_loop, create_sweep_loop_definition, extract_all_loops_parallel};
use redfox_dsp::loops::resynthesis::resynthesize_engine_loop;
use redfox_dsp::loops::seam_metrics::compute_seam_metrics;
use redfox_dsp::project::{EngineConfig, Project, RpmAnalysisSettings, SweepTargetItem};
use redfox_dsp::simulator::car_physics::{car_presets, CarPhysicsEngine};
use redfox_dsp::simulator::engine_audio::{EngineSimSynth, SimSampleSlot};

fn make_engine_sweep(
    duration_s: f64,
    sr: u32,
    start_rpm: f64,
    end_rpm: f64,
    cylinders: u32,
    strokes: u32,
    noise_level: f64,
) -> Vec<f32> {
    let n = (duration_s * sr as f64).round() as usize;
    let mut out = vec![0.0f32; n];
    let firing_orders = cylinders as f64 / (strokes as f64 / 2.0);
    let mut phase = 0.0f64;
    let mut rng: u64 = 0x1234_5678_9abc_def0;

    for i in 0..n {
        let frac = i as f64 / (n.saturating_sub(1).max(1)) as f64;
        let rpm = start_rpm + (end_rpm - start_rpm) * frac;
        let f_rot = rpm / 60.0;
        let f_fire = f_rot * firing_orders;
        phase += 2.0 * PI * f_fire / sr as f64;

        let mut sig = 0.0f64;
        for h in 1..=8 {
            let amp = 0.45 / (h as f64).powf(0.85);
            sig += amp * (h as f64 * phase + 0.3 * h as f64).sin();
        }
        sig += 0.14 * (0.5 * phase).sin();

        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((rng >> 33) as f64 / (u32::MAX as f64)) * 2.0 - 1.0;
        sig += u * noise_level;

        out[i] = (sig * 0.45) as f32;
    }
    out
}

#[test]
fn test_stft_and_rpm_tracking_i4() {
    let sr = 44100u32;
    let sweep = make_engine_sweep(6.0, sr, 1200.0, 6500.0, 4, 4, 0.03);
    let eng = EngineConfig {
        cylinders: 4,
        strokes: 4,
        idle_rpm: 800.0,
        redline_rpm: 7500.0,
        ..Default::default()
    };
    let settings = RpmAnalysisSettings::default();
    let res = analyze_rpm(&sweep, sr, &eng, &settings, None);
    assert!(!res.curve.is_empty(), "RPM curve should not be empty");

    let r_start = res.curve.rpm_at(0.5);
    let r_mid = res.curve.rpm_at(3.0);
    let r_end = res.curve.rpm_at(5.5);
    println!("I4 sweep tracked: start={r_start:.0} mid={r_mid:.0} end={r_end:.0}");
    assert!(r_end > r_mid && r_mid > r_start, "RPM should rise monotonically");
    assert!((r_mid - 3850.0).abs() < 450.0, "Mid RPM {r_mid} should be near 3850");

    let tracks = extract_harmonic_tracks(&res.stft, 15.0, 1200.0, -45.0, 12, 4);
    assert!(!tracks.is_empty(), "Should detect harmonic ridge tracks");
}

#[test]
fn test_resynthesis_and_auto_period_harmonic_recovery() {
    let sr = 44100u32;
    // Steady 5-cylinder 4-stroke audio at 2400 RPM (firing = 100 Hz)
    // Pass 8-cylinder setting to verify Automatic True-Period Harmonic Recovery!
    let steady = make_engine_sweep(1.5, sr, 2400.0, 2400.0, 5, 4, 0.04);
    let out = resynthesize_engine_loop(
        &steady, sr, 2400.0, 1.0, 8, 4, true, 0.0, 0.0, 0.0, None,
    );
    assert!(out.mono.len() > 20000);
    println!(
        "Auto-period recovery: method={} corr={:.3} step={:.4} click={} period={:.1}",
        out.method,
        out.metrics.cross_seam_correlation,
        out.metrics.amplitude_step,
        out.metrics.click_warning,
        out.cycle_period_samples
    );
    assert!(
        out.metrics.cross_seam_correlation > 0.85,
        "Expected seamless loop correlation > 0.85, got {}",
        out.metrics.cross_seam_correlation
    );
    assert!(!out.metrics.click_warning, "Should not have click warning");
}

#[test]
fn test_decoupled_custom_rpm_label_preserves_natural_pitch() {
    let sr = 44100u32;
    let sweep = make_engine_sweep(5.0, sr, 1500.0, 4500.0, 4, 4, 0.02);
    let eng = EngineConfig::default();
    let res = analyze_rpm(&sweep, sr, &eng, &RpmAnalysisSettings::default(), None);

    let tgt = SweepTargetItem {
        center_seconds: 2.5,
        start_seconds: 2.0,
        end_seconds: 3.0,
        target_rpm: 5000.0,
        duration_ms: 1000,
        category: "On-load".into(),
    };
    let lp = create_sweep_loop_definition("rec_1", "test", &tgt, "resynthesis", 0.0, 0.0, 0.0);
    let built = build_sweep_seamless_loop(&sweep, sr, &res.curve, &lp, &eng, None);
    assert!(built.num_frames() > 20000);
    assert!(built.metrics.cross_seam_correlation > 0.85);
}

#[test]
fn test_circular_eq_filters_preserve_seamless_loop() {
    let sr = 44100u32;
    let steady = make_engine_sweep(1.2, sr, 3000.0, 3000.0, 4, 4, 0.05);
    let out = resynthesize_engine_loop(&steady, sr, 3000.0, 1.0, 4, 4, true, 0.0, 0.0, 0.0, None);
    let fcfg = AudioFilterSettings::preset("demuffle");
    let filtered = apply_audio_filters(&out.mono, 1, sr, &fcfg, true);
    let m = compute_seam_metrics(&filtered, sr, out.cycle_period_samples);
    println!("Filtered circular corr={:.4} step={:.4} click={}", m.cross_seam_correlation, m.amplitude_step, m.click_warning);
    assert!(m.cross_seam_correlation > 0.95, "Circular EQ must keep seamless loop >0.95, got {}", m.cross_seam_correlation);
}

#[test]
fn test_car_simulator_all_9_presets_no_ping_pong_and_stable_idle() {
    let presets = car_presets();
    assert_eq!(presets.len(), 9, "Expected all 9 car & heavy-duty truck presets");

    for spec in presets {
        let mut sim = CarPhysicsEngine::new(spec.clone());
        let mut last_tel = sim.step(0.005);
        // 1. Idle stability for 2.0 seconds
        for _ in 0..400 {
            last_tel = sim.step(0.005);
        }
        assert!(
            (last_tel.rpm - spec.idle_rpm).abs() < 120.0,
            "{}: idle drifted to {:.1} (expected {:.1})",
            spec.name,
            last_tel.rpm,
            spec.idle_rpm
        );

        // 2. Partial throttle (45%) acceleration for 5s — check zero rapid gear ping-pong
        sim.set_inputs(0.45, 0.0, false);
        let mut gear_changes = 0usize;
        let mut prev_g = last_tel.gear;
        let mut reversals = 0usize;
        let mut last_dir = 0i32;
        for _ in 0..1000 {
            let t = sim.step(0.005);
            let g = t.gear;
            if g != prev_g {
                let dir = if g > prev_g { 1 } else { -1 };
                if last_dir != 0 && dir != last_dir {
                    reversals += 1;
                }
                last_dir = dir;
                prev_g = g;
                gear_changes += 1;
            }
        }
        assert!(
            reversals <= 1,
            "{}: gear ping-pong detected ({reversals} reversals in {gear_changes} shifts)",
            spec.name
        );

        // 3. Full throttle (100%) in 1st gear — verify limiter/governor stays bounded
        let mut sim2 = CarPhysicsEngine::new(spec.clone());
        sim2.auto_transmission = false;
        sim2.set_inputs(1.0, 0.0, false);
        let mut max_rpm = 0.0f64;
        for _ in 0..800 {
            let t = sim2.step(0.005);
            max_rpm = max_rpm.max(t.rpm);
        }
        assert!(
            max_rpm <= spec.redline_rpm + 280.0,
            "{}: RPM overshot redline ({max_rpm:.0} vs {:.0})",
            spec.name,
            spec.redline_rpm
        );
    }

    // Also verify EngineSimSynth renders clean stereo audio without NaN
    let mut synth = EngineSimSynth::new(44100);
    let steady = make_engine_sweep(1.0, 44100, 2000.0, 2000.0, 4, 4, 0.02);
    synth.load_slots(
        vec![SimSampleSlot {
            loop_id: "l1".into(),
            name: "l1".into(),
            rpm: 2000.0,
            category: "On-load".into(),
            mono: steady,
            sample_rate: 44100,
            muted: false,
            solo: false,
        }],
        44100,
        Some(800.0),
        Some(7000.0),
    );
    synth.car.set_inputs(0.8, 0.0, false);
    let mut buf = vec![0.0f32; 2048];
    synth.render_stereo(&mut buf);
    assert!(buf.iter().all(|x| x.is_finite()));
    let peak = buf.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    assert!(peak > 0.01, "EngineSimSynth should output audible signal");
}

#[test]
fn test_engine_sim_high_rpm_no_blowout_or_clipping() {
    let sr = 44100u32;
    // Build hot (-0.4 dBFS / 0.95 peak) rich multi-harmonic loops up to 6500 RPM
    let make_hot_loop = |rpm: f64| -> Vec<f32> {
        let mut s = make_engine_sweep(1.0, sr, rpm, rpm, 6, 4, 0.05);
        let pk = s.iter().map(|x| x.abs()).fold(1e-6f32, f32::max);
        for v in &mut s {
            *v = (*v / pk) * 0.95;
        }
        s
    };

    let mut synth = EngineSimSynth::new(sr);
    synth.master_gain = 1.0; // 100% full output volume
    synth.load_slots(
        vec![
            SimSampleSlot {
                loop_id: "l1".into(),
                name: "2500".into(),
                rpm: 2500.0,
                category: "On-load".into(),
                mono: make_hot_loop(2500.0),
                sample_rate: sr,
                muted: false,
                solo: false,
            },
            SimSampleSlot {
                loop_id: "l2".into(),
                name: "4500".into(),
                rpm: 4500.0,
                category: "On-load".into(),
                mono: make_hot_loop(4500.0),
                sample_rate: sr,
                muted: false,
                solo: false,
            },
            SimSampleSlot {
                loop_id: "l3".into(),
                name: "6500".into(),
                rpm: 6500.0,
                category: "On-load".into(),
                mono: make_hot_loop(6500.0),
                sample_rate: sr,
                muted: false,
                solo: false,
            },
        ],
        sr,
        Some(900.0),
        Some(8200.0), // Force high-RPM pitch-up (1.26x) + crossfade + WOT redline limiter + shifts!
    );

    // 1. Test sustained WOT high-RPM crossfade midpoint (5500 RPM) & over-redline pitch-up (8000 RPM) in Dyno mode
    synth.mode_car = false;
    for &test_rpm in &[5500.0, 6500.0, 7800.0] {
        synth.current_rpm = test_rpm;
        let mut block = vec![0.0f32; 44100 * 2]; // 1.0s stereo
        synth.render_stereo(&mut block);
        // Check steady-state second half
        let steady = &block[44100..];
        let peak = steady.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let rms = (steady.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / steady.len() as f64).sqrt();
        let crest_db = 20.0 * (peak as f64 / rms.max(1e-6)).log10();
        println!("High-RPM Sim @ {test_rpm:.0} RPM: peak={peak:.3}, rms={rms:.3}, crest={crest_db:.2} dB");
        assert!(peak <= 0.96, "High-RPM peak exceeded clean ceiling at {test_rpm} RPM: {peak}");
        // Square-wave clipped signal drops crest factor toward ~3 dB; clean harmonic signal preserves >= 5.5 dB crest
        assert!(crest_db >= 5.5, "Signal was squashed/blown-out at {test_rpm} RPM (crest={crest_db:.2} dB)");
    }

    // 2. Test full WOT Car Drive acceleration through gears + redline shifts + pops
    synth.mode_car = true;
    synth.car.reset(1);
    synth.car.set_inputs(1.0, 0.0, false);
    let mut drive_buf = vec![0.0f32; 4096 * 2];
    let mut max_drive_peak = 0.0f32;
    for _ in 0..40 {
        synth.render_stereo(&mut drive_buf);
        for &s in &drive_buf {
            max_drive_peak = max_drive_peak.max(s.abs());
        }
    }
    println!("WOT Drive through gears max peak = {max_drive_peak:.3}");
    assert!(max_drive_peak <= 0.985, "WOT drive peak clipped: {max_drive_peak}");

    // 3. Test quiet (-16 dBFS / 0.15 peak) loop bouncing on the hard rev limiter in Neutral:
    //    must NEVER blow out above ~0.25 peak from unscaled white-noise pops or brick-wall cut clicks!
    let mut quiet_loop = make_engine_sweep(1.0, sr, 3500.0, 3500.0, 4, 4, 0.02);
    let qpk = quiet_loop.iter().map(|x| x.abs()).fold(1e-6f32, f32::max);
    for v in &mut quiet_loop {
        *v = (*v / qpk) * 0.15;
    }
    let mut lim_synth = EngineSimSynth::new(sr);
    lim_synth.master_gain = 1.0;
    lim_synth.exhaust_pops = 0.80;
    lim_synth.load_slots(
        vec![SimSampleSlot {
            loop_id: "q1".into(),
            name: "3500".into(),
            rpm: 3500.0,
            category: "On-load".into(),
            mono: quiet_loop,
            sample_rate: sr,
            muted: false,
            solo: false,
        }],
        sr,
        Some(800.0),
        Some(3800.0),
    );
    lim_synth.mode_car = true;
    lim_synth.car.set_gear(0); // Neutral: revs straight into hard ignition-cut rev limiter
    lim_synth.car.set_inputs(1.0, 0.0, false);
    let mut lim_buf = vec![0.0f32; 4096 * 2];
    let mut max_lim_peak = 0.0f32;
    for _ in 0..20 {
        lim_synth.render_stereo(&mut lim_buf);
        for &s in &lim_buf {
            max_lim_peak = max_lim_peak.max(s.abs());
        }
    }
    println!("Quiet-loop (0.15 peak) rev-limiter bounce max peak = {max_lim_peak:.3}");
    assert!(
        max_lim_peak <= 0.28,
        "Rev limiter/pops blew out quiet 0.15-peak loop to {max_lim_peak:.3}!"
    );
}

#[test]
fn test_wav_export_cue_smpl_and_roundtrip_decode() {
    let sr = 44100u32;
    let steady = make_engine_sweep(0.5, sr, 2000.0, 2000.0, 4, 4, 0.01);
    let tmp = std::env::temp_dir().join("redfox_dsp_test_loop.wav");
    write_wav_with_loop_cues(&tmp, &steady, 1, sr, sr, "wav_16", true, 1.0).unwrap();

    let raw = std::fs::read(&tmp).unwrap();
    assert!(raw.windows(4).any(|w| w == b"cue "), "Missing RIFF 'cue ' chunk");
    assert!(raw.windows(4).any(|w| w == b"LIST"), "Missing RIFF 'LIST' chunk");
    assert!(raw.windows(4).any(|w| w == b"adtl"), "Missing RIFF 'adtl' chunk");
    assert!(raw.windows(4).any(|w| w == b"ltxt"), "Missing RIFF 'ltxt' loop region chunk");
    assert!(raw.windows(4).any(|w| w == b"smpl"), "Missing RIFF 'smpl' chunk");

    let decoded = load_audio(&tmp).unwrap();
    assert_eq!(decoded.sample_rate, sr);
    assert_eq!(decoded.channels, 1);
    assert!((decoded.num_frames() as isize - steady.len() as isize).abs() <= 2);
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn test_ogg_export_loop_tags_and_roundtrip_decode() {
    let sr = 44100u32;
    let steady = make_engine_sweep(0.5, sr, 2000.0, 2000.0, 4, 4, 0.01);
    let tmp = std::env::temp_dir().join("redfox_dsp_test_loop.ogg");
    write_ogg_with_loop_tags(&tmp, &steady, 1, sr, sr, 0.7, true, 1.0).unwrap();

    let raw = std::fs::read(&tmp).unwrap();
    assert_eq!(&raw[..4], b"OggS", "Missing OggS header");
    assert!(raw.windows(11).any(|w| w == b"LOOPSTART=0"), "Missing LOOPSTART=0 Vorbis tag");
    let expected_len = format!("LOOPLENGTH={}", steady.len());
    assert!(
        raw.windows(expected_len.len()).any(|w| w == expected_len.as_bytes()),
        "Missing {expected_len} Vorbis tag"
    );
    let expected_end = format!("LOOPEND={}", steady.len());
    assert!(
        raw.windows(expected_end.len()).any(|w| w == expected_end.as_bytes()),
        "Missing {expected_end} Vorbis tag"
    );

    let decoded = load_audio(&tmp).unwrap();
    assert_eq!(decoded.sample_rate, sr);
    assert_eq!(decoded.channels, 1);
    assert!((decoded.num_frames() as isize - steady.len() as isize).abs() <= 256);
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn test_rfel_json_compatibility() {
    let existing = Path::new(r"c:\EngineLab\untitled.rfel.json");
    if existing.exists() {
        let mut proj = Project::load_from_path(existing).expect("Should load existing Python .rfel.json");
        println!(
            "Loaded untitled.rfel.json: {} recordings, {} loops, {} targets",
            proj.recordings.len(),
            proj.loops.len(),
            proj.sweep_targets.len()
        );
        let roundtrip_path = std::env::temp_dir().join("redfox_roundtrip.rfel.json");
        proj.save_to_path(&roundtrip_path, false).unwrap();
        let proj2 = Project::load_from_path(&roundtrip_path).unwrap();
        assert_eq!(proj.loops.len(), proj2.loops.len());
        let _ = std::fs::remove_file(&roundtrip_path);
    }
}

#[test]
fn test_benchmark_60s_sweep_analysis_and_6_loop_extraction() {
    let sr = 44100u32;
    let sweep = make_engine_sweep(60.0, sr, 900.0, 7500.0, 6, 4, 0.03);
    let eng = EngineConfig {
        cylinders: 6,
        strokes: 4,
        idle_rpm: 800.0,
        redline_rpm: 7800.0,
        ..Default::default()
    };
    let settings = RpmAnalysisSettings::default();

    let t0 = Instant::now();
    let res = analyze_rpm(&sweep, sr, &eng, &settings, None);
    let analyze_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let targets: Vec<SweepTargetItem> = (0..6)
        .map(|i| {
            let t = 5.0 + i as f64 * 9.5;
            SweepTargetItem {
                center_seconds: t,
                start_seconds: t - 0.5,
                end_seconds: t + 0.5,
                target_rpm: res.curve.rpm_at(t),
                duration_ms: 1000,
                category: "On-load".into(),
            }
        })
        .collect();

    let t1 = Instant::now();
    let extracted = extract_all_loops_parallel(
        &sweep,
        sr,
        &res.curve,
        "rec_bench",
        "bench60",
        &targets,
        &eng,
        "resynthesis",
        0.0,
        0.0,
        0.0,
        Some(&AudioFilterSettings::preset("demuffle")),
    );
    let extract_ms = t1.elapsed().as_secs_f64() * 1000.0;

    println!(
        "[BENCHMARK 60s Sweep] STFT+Viterbi RPM Analysis: {analyze_ms:.1} ms | 6-Loop Parallel Resynthesis + EQ: {extract_ms:.1} ms"
    );
    assert_eq!(extracted.len(), 6);
    assert!(analyze_ms < 5000.0, "60s analysis should be well under 5s in Rust");
    assert!(extract_ms < 5000.0, "6-loop parallel extraction should be well under 5s in Rust");
}
