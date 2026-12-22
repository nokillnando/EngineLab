//! Real-time 64-sample sub-block Catmull-Rom cubic Hermite Engine Simulator audio synthesizer.

use std::f64::consts::{FRAC_PI_2, PI};

use crate::audio::resampler::catmull_rom;
use crate::simulator::car_physics::{car_presets, CarPhysicsEngine, CarSpec, CarTelemetry};

#[derive(Debug, Clone)]
pub struct SimSampleSlot {
    pub loop_id: String,
    pub name: String,
    pub rpm: f64,
    /// Mono float32 samples (seamless loop)
    pub mono: Vec<f32>,
    pub sample_rate: u32,
    pub category: String,
    pub muted: bool,
    pub solo: bool,
}

pub fn blend_weights(w: f64, curve: &str) -> (f64, f64) {
    let w = w.clamp(0.0, 1.0);
    match curve {
        "linear" => (1.0 - w, w),
        "cosine" => {
            let b = 0.5 * (1.0 - (PI * w).cos());
            (1.0 - b, b)
        }
        _ => ((w * FRAC_PI_2).cos(), (w * FRAC_PI_2).sin()),
    }
}

#[inline]
fn sample_cubic_loop(mono: &[f32], ph: f64) -> f64 {
    let n_len = mono.len();
    let idx_f = ph.floor() as isize;
    let fr = ph - idx_f as f64;
    let i0 = (idx_f - 1).rem_euclid(n_len as isize) as usize;
    let i1 = idx_f.rem_euclid(n_len as isize) as usize;
    let i2 = (idx_f + 1).rem_euclid(n_len as isize) as usize;
    let i3 = (idx_f + 2).rem_euclid(n_len as isize) as usize;
    catmull_rom(
        mono[i0] as f64,
        mono[i1] as f64,
        mono[i2] as f64,
        mono[i3] as f64,
        fr,
    )
}

pub struct EngineSimSynth {
    pub sample_rate: u32,
    pub mode_car: bool,
    pub car: CarPhysicsEngine,
    pub telemetry: CarTelemetry,
    pub slots: Vec<SimSampleSlot>,
    phases: Vec<f64>,
    prev_gains: Vec<f64>,
    pub current_rpm: f64,
    smoothed_rpm: f64,
    pub master_gain: f32,
    pub idle_gain_db: f64,
    pub redline_gain_db: f64,
    pub pitch_enabled: bool,
    pub crossfade_enabled: bool,
    pub blend_curve: String,
    pub load_dynamics: f64,
    pub exhaust_pops: f64,
    lp1: f32,
    lp2: f32,
    lp3: f32,
    cut_env: f32,
    eng_rms_env: f32,
    bus_lim_gain: f32,
    out_lim_gain: f32,
    pop_env: f64,
    pop_bp1: f64,
    pop_bp1b: f64,
    pop_bp2: f64,
    pop_rng: u32,
    pub ramp_active: bool,
    ramp_start: f64,
    ramp_end: f64,
    ramp_dur: f64,
    ramp_elapsed: f64,
    ramp_dir: f64,
}

impl EngineSimSynth {
    pub fn new(sample_rate: u32) -> Self {
        let spec = car_presets().into_iter().next().unwrap();
        let idle = spec.idle_rpm;
        Self {
            sample_rate: sample_rate.max(8000),
            mode_car: true,
            car: CarPhysicsEngine::new(spec),
            telemetry: CarTelemetry { rpm: idle, gear: 1, ..Default::default() },
            slots: Vec::new(),
            phases: Vec::new(),
            prev_gains: Vec::new(),
            current_rpm: idle,
            smoothed_rpm: idle,
            master_gain: 1.0,
            idle_gain_db: -1.5,
            redline_gain_db: 0.0,
            pitch_enabled: true,
            crossfade_enabled: true,
            blend_curve: "equal_power".into(),
            load_dynamics: 0.80,
            exhaust_pops: 0.45,
            lp1: 0.0,
            lp2: 0.0,
            lp3: 0.0,
            cut_env: 1.0,
            eng_rms_env: 0.10,
            bus_lim_gain: 1.0,
            out_lim_gain: 1.0,
            pop_env: 0.0,
            pop_bp1: 0.0,
            pop_bp1b: 0.0,
            pop_bp2: 0.0,
            pop_rng: 0x1234ABCD,
            ramp_active: false,
            ramp_start: 1000.0,
            ramp_end: 6500.0,
            ramp_dur: 4.0,
            ramp_elapsed: 0.0,
            ramp_dir: 1.0,
        }
    }

    pub fn load_slots(&mut self, mut slots: Vec<SimSampleSlot>, sample_rate: u32, idle: Option<f64>, redline: Option<f64>) {
        slots.sort_by(|a, b| a.rpm.partial_cmp(&b.rpm).unwrap_or(std::cmp::Ordering::Equal));
        self.sample_rate = sample_rate.max(8000);
        self.phases = vec![0.0; slots.len()];
        self.prev_gains = vec![0.0; slots.len()];
        if !slots.is_empty() {
            let lo = idle.unwrap_or_else(|| (slots[0].rpm * 0.85).clamp(450.0, 1150.0));
            let hi = redline.unwrap_or_else(|| (slots.last().unwrap().rpm * 1.08).max(lo + 900.0));
            self.car.set_rpm_bounds(lo, hi);
            self.current_rpm = lo;
            self.smoothed_rpm = lo;
            self.car.reset(1);
        }
        self.slots = slots;
    }

    pub fn set_car_spec(&mut self, spec: CarSpec, keep_rpm_range: bool) {
        self.car.set_spec(spec, keep_rpm_range);
    }

    pub fn start_ramp(&mut self, start_rpm: f64, end_rpm: f64, dur_s: f64) {
        self.mode_car = false;
        self.ramp_start = start_rpm;
        self.ramp_end = end_rpm.max(start_rpm + 200.0);
        self.ramp_dur = dur_s.max(0.5);
        self.ramp_elapsed = 0.0;
        self.ramp_dir = 1.0;
        self.ramp_active = true;
    }

    fn compute_bank_gains(&self, idxs: &[usize], rpm: f64, out: &mut [f64], bank_weight: f64) {
        if idxs.is_empty() {
            return;
        }
        if idxs.len() == 1 || rpm <= self.slots[idxs[0]].rpm {
            out[idxs[0]] += bank_weight;
            return;
        }
        let last = *idxs.last().unwrap();
        if rpm >= self.slots[last].rpm {
            out[last] += bank_weight;
            return;
        }
        let mut hi_p = 1usize;
        while hi_p + 1 < idxs.len() && self.slots[idxs[hi_p]].rpm < rpm {
            hi_p += 1;
        }
        let lo_i = idxs[hi_p - 1];
        let hi_i = idxs[hi_p];
        let w = (rpm - self.slots[lo_i].rpm) / (self.slots[hi_i].rpm - self.slots[lo_i].rpm).max(1.0);
        if self.crossfade_enabled {
            let (mut ga, mut gb) = blend_weights(w, &self.blend_curve);
            // Pitch-corrected adjacent engine loops share identical fundamental & harmonic frequencies,
            // so equal-power gains (0.707 + 0.707 = 1.414, +3.01 dB) constructively spike on aligned crests.
            // Compensate coherent crest buildup while keeping smooth, dip-free RMS across the crossfade.
            if self.pitch_enabled {
                let coherent_excess = (ga + gb - 1.0).max(0.0);
                if coherent_excess > 1e-4 {
                    let comp = 1.0 / (1.0 + 0.55 * coherent_excess);
                    ga *= comp;
                    gb *= comp;
                }
            }
            out[lo_i] += ga * bank_weight;
            out[hi_i] += gb * bank_weight;
        } else if w < 0.5 {
            out[lo_i] += bank_weight;
        } else {
            out[hi_i] += bank_weight;
        }
    }

    /// Render interleaved stereo float32 frames into `out_stereo` (length = `frames * 2`).
    pub fn render_stereo(&mut self, out_stereo: &mut [f32]) {
        out_stereo.fill(0.0);
        let frames = out_stereo.len() / 2;
        if self.slots.is_empty() || frames == 0 {
            return;
        }

        let any_solo = self.slots.iter().any(|s| s.solo);
        let active_idxs: Vec<usize> = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.mono.len() > 8 && if any_solo { s.solo } else { !s.muted })
            .map(|(i, _)| i)
            .collect();
        if active_idxs.is_empty() {
            return;
        }

        let off_idxs: Vec<usize> = active_idxs
            .iter()
            .copied()
            .filter(|&i| self.slots[i].category.to_lowercase().contains("off"))
            .collect();
        let mut on_idxs: Vec<usize> = active_idxs
            .iter()
            .copied()
            .filter(|&i| !off_idxs.contains(&i))
            .collect();
        let has_dual = !on_idxs.is_empty() && !off_idxs.is_empty();
        if on_idxs.is_empty() {
            on_idxs = active_idxs.clone();
        }

        let rpm_lo = self.slots[active_idxs[0]].rpm;
        let rpm_hi = self.slots[*active_idxs.last().unwrap()].rpm;
        let sr = self.sample_rate as f64;
        let sub_size = 64usize;
        let mut pos = 0usize;
        let mut target_gains = vec![0.0f64; self.slots.len()];

        while pos < frames {
            let n_sub = sub_size.min(frames - pos);
            let dt_sub = n_sub as f64 / sr;
            let rpm_start = self.smoothed_rpm;

            let (rpm_end, load_val, lim_cut, pop_trig) = if self.mode_car {
                let mut tel = self.car.step(dt_sub);
                let alpha = (dt_sub / 0.008).min(1.0);
                let re = rpm_start + (tel.rpm - rpm_start) * alpha;
                tel.rpm = re;
                self.telemetry = tel;
                self.current_rpm = re;
                (re, tel.load, tel.limiter_cut, tel.pop_energy)
            } else {
                if self.ramp_active {
                    self.ramp_elapsed += dt_sub;
                    let mut u = self.ramp_elapsed / self.ramp_dur;
                    if u >= 1.0 {
                        self.ramp_elapsed = 0.0;
                        self.ramp_dir = -self.ramp_dir;
                        u = 0.0;
                    }
                    self.current_rpm = if self.ramp_dir > 0.0 {
                        self.ramp_start + u * (self.ramp_end - self.ramp_start)
                    } else {
                        self.ramp_end - u * (self.ramp_end - self.ramp_start)
                    };
                }
                let alpha = (dt_sub / 0.012).min(1.0);
                let re = rpm_start + (self.current_rpm - rpm_start) * alpha;
                self.telemetry = CarTelemetry { rpm: re, throttle: 1.0, load: 1.0, ..Default::default() };
                (re, 1.0, 0.0, 0.0)
            };

            self.smoothed_rpm = rpm_end;
            let rpm_mid = 0.5 * (rpm_start + rpm_end);
            target_gains.fill(0.0);
            if has_dual {
                let (w_on, w_off) = blend_weights(1.0 - load_val, "equal_power");
                self.compute_bank_gains(&on_idxs, rpm_mid, &mut target_gains, w_on);
                self.compute_bank_gains(&off_idxs, rpm_mid, &mut target_gains, w_off);
            } else {
                self.compute_bank_gains(&on_idxs, rpm_mid, &mut target_gains, 1.0);
            }

            // Mix active loops with anti-aliased Catmull-Rom cubic resampling
            let mut sub_mono = [0.0f32; 64];
            let rpm_u = ((rpm_mid - rpm_lo) / (rpm_hi - rpm_lo).max(1.0)).clamp(0.0, 1.0);
            let vol_db = if active_idxs.len() >= 2 {
                self.idle_gain_db + rpm_u * (self.redline_gain_db - self.idle_gain_db)
            } else {
                0.0
            };
            let vol_lin = 10.0f64.powf(vol_db / 20.0);
            let mut weighted_pitch_sum = 0.0f64;
            let mut weight_sum = 0.0f64;

            for &idx in &active_idxs {
                let g0 = self.prev_gains[idx];
                let g1 = target_gains[idx];
                self.prev_gains[idx] = g1;
                if g0 < 1e-4 && g1 < 1e-4 {
                    continue;
                }
                let slot = &self.slots[idx];
                let n_len = slot.mono.len() as f64;
                let sr_ratio = slot.sample_rate as f64 / sr;
                let mut ph = self.phases[idx];

                let g_avg = 0.5 * (g0 + g1);
                let mid_pitch = if self.pitch_enabled {
                    (rpm_mid / slot.rpm.max(100.0)).clamp(0.45, 2.25)
                } else {
                    1.0
                };
                weighted_pitch_sum += mid_pitch * g_avg;
                weight_sum += g_avg;

                for k in 0..n_sub {
                    let frac_k = k as f64 / n_sub as f64;
                    let r_k = rpm_start + (rpm_end - rpm_start) * frac_k;
                    let pitch_r = if self.pitch_enabled {
                        (r_k / slot.rpm.max(100.0)).clamp(0.45, 2.25)
                    } else {
                        1.0
                    };
                    let step = pitch_r * sr_ratio;
                    let center_val = sample_cubic_loop(&slot.mono, ph);
                    // 3-tap zero-phase Hann anti-aliasing kernel when pitching up (`step > 1.02`):
                    // eliminates Catmull-Rom +12% inter-sample peak overshoot AND blocks Nyquist foldover aliasing.
                    let s_val = if step > 1.02 {
                        let aa_mix = ((step - 1.02) / 0.35).clamp(0.0, 1.0);
                        let half_step = 0.5 * step;
                        let prev_val = sample_cubic_loop(&slot.mono, (ph - half_step).rem_euclid(n_len));
                        let next_val = sample_cubic_loop(&slot.mono, (ph + half_step).rem_euclid(n_len));
                        let aa_val = 0.25 * prev_val + 0.50 * center_val + 0.25 * next_val;
                        center_val + aa_mix * (aa_val - center_val)
                    } else {
                        center_val
                    };
                    // Subtle Fletcher-Munson upward-pitch loudness trim (formant-anchoring LP handles HF surge)
                    let pitch_comp = if pitch_r > 1.0 { pitch_r.powf(-0.14) } else { 1.0 };
                    let g_k = (g0 + (g1 - g0) * frac_k) * vol_lin * pitch_comp;
                    sub_mono[k] += (s_val * g_k) as f32;
                    ph = (ph + step).rem_euclid(n_len);
                }
                self.phases[idx] = ph;
            }

            // Dynamic load lowpass + formant-anchoring high-pitch lowpass + ignition cut + headroom-aware pops
            let eff_pitch = if weight_sum > 1e-4 {
                (weighted_pitch_sum / weight_sum).max(1.0)
            } else {
                1.0
            };
            let ld = self.load_dynamics.clamp(0.0, 1.0);
            let load_gain = (1.0 - 0.22 * ld * (1.0 - load_val)) as f32;
            let load_cutoff_hz = if ld > 0.01 && self.mode_car {
                let min_c = 1600.0f64;
                let max_c = (sr * 0.42).min(12500.0);
                let open_u = (load_val.powf(0.75) * ld + (1.0 - ld)).clamp(0.0, 1.0);
                min_c * (max_c / min_c).powf(open_u)
            } else {
                sr * 0.45
            };
            // Formant-anchoring lowpass: keeps the exhaust/mic upper spectral envelope anchored when pitching UP,
            // preventing 3-8 kHz mechanical noise from shifting up into a +20 dB 6-20 kHz white-noise blowout!
            // pitch=1.0 -> wide open | pitch=1.3 -> ~9.7 kHz | pitch=1.6 -> ~7.2 kHz | pitch=2.0 -> ~5.3 kHz
            let pitch_ceiling_hz = if eff_pitch > 1.02 {
                let excess = (eff_pitch - 1.02).max(0.0);
                (14500.0 / (1.0 + 1.75 * excess)).clamp(3200.0, sr * 0.44)
            } else {
                sr * 0.45
            };
            let cutoff_hz = load_cutoff_hz.min(pitch_ceiling_hz);
            let lp_alpha = (1.0 - (-2.0 * PI * cutoff_hz.max(120.0) / sr).exp()) as f32;
            let apply_lp = cutoff_hz < sr * 0.43;
            let use_3pole = apply_lp && eff_pitch > 1.18;

            if pop_trig > 0.0 && self.exhaust_pops > 0.01 {
                self.pop_env = self.pop_env.max((pop_trig * self.exhaust_pops).min(1.0));
            }
            let pop_decay = (-1.0 / (sr * 0.018).max(1.0)).exp();
            // 2-pole warm exhaust chamber lowpass (~340 Hz) + HP (~85 Hz): punchy low-mid thump, zero 4-20 kHz hiss!
            let a_lp = (1.0 - (-2.0 * PI * 340.0 / sr).exp()).min(0.65);
            let a_hp = (1.0 - (-2.0 * PI * 85.0 / sr).exp()).min(0.65);
            let cut_target = if lim_cut > 0.5 { 0.22f32 } else { 1.0f32 };
            // Smooth 4.5 ms per-sample ignition-cut slew (prevents vertical brick-wall clicks at 15-22 Hz!)
            let cut_alpha = (1.0 - (-1.0 / (sr * 0.0045).max(1.0)).exp()) as f32;
            let rms_alpha = (1.0 - (-1.0 / (sr * 0.120).max(1.0)).exp()) as f32;

            // Transparent peak-envelope limiter time constants (~0.08 ms peak catch, ~75 ms smooth release)
            let lim_att = (-1.0 / (sr * 0.00008).max(1.0)).exp() as f32;
            let lim_rel = (-1.0 / (sr * 0.075).max(1.0)).exp() as f32;

            for k in 0..n_sub {
                let mut s = sub_mono[k] * load_gain;
                if apply_lp {
                    self.lp1 += lp_alpha * (s - self.lp1);
                    self.lp2 += lp_alpha * (self.lp1 - self.lp2);
                    if use_3pole {
                        self.lp3 += lp_alpha * (self.lp2 - self.lp3);
                        s = self.lp3;
                    } else {
                        self.lp3 = self.lp2;
                        s = self.lp2;
                    }
                } else {
                    self.lp1 = s;
                    self.lp2 = s;
                    self.lp3 = s;
                }
                // Track actual engine loudness so exhaust pops always scale proportionally to the user's loops
                self.eng_rms_env += rms_alpha * (s.abs() - self.eng_rms_env);

                self.cut_env += cut_alpha * (cut_target - self.cut_env);
                s *= self.cut_env;

                if self.pop_env > 1e-4 {
                    self.pop_rng = self.pop_rng.wrapping_mul(1664525).wrapping_add(1013904223);
                    let white = ((self.pop_rng >> 8) as f64 / 8388608.0) - 1.0;
                    self.pop_bp1 += a_lp * (white - self.pop_bp1);
                    self.pop_bp1b += a_lp * (self.pop_bp1 - self.pop_bp1b);
                    self.pop_bp2 += a_hp * (self.pop_bp1b - self.pop_bp2);
                    let pop_thump = (self.pop_bp1b - self.pop_bp2) as f32;
                    let pop_scale = (self.eng_rms_env * 1.45).clamp(0.015, 0.28);
                    s += pop_thump * (self.pop_env as f32) * pop_scale;
                    self.pop_env *= pop_decay;
                } else {
                    self.pop_env = 0.0;
                }

                // Stage 1: Pre-master engine bus envelope limiter (keeps internal bus cleanly <= 0.88 without square-wave clipping)
                let abs_bus = s.abs();
                let target_bus_g = if abs_bus > 0.88 { 0.88 / abs_bus } else { 1.0 };
                if target_bus_g < self.bus_lim_gain {
                    self.bus_lim_gain = target_bus_g + lim_att * (self.bus_lim_gain - target_bus_g);
                } else {
                    self.bus_lim_gain = 1.0 - lim_rel * (1.0 - self.bus_lim_gain);
                }
                let bus_s = s * self.bus_lim_gain;

                // Stage 2: Post-master output envelope limiter + soft ceiling (protects DAC even when OUT > 100%)
                let post_vol = bus_s * self.master_gain;
                let abs_out = post_vol.abs();
                let target_out_g = if abs_out > 0.93 { 0.93 / abs_out } else { 1.0 };
                if target_out_g < self.out_lim_gain {
                    self.out_lim_gain = target_out_g + lim_att * (self.out_lim_gain - target_out_g);
                } else {
                    self.out_lim_gain = 1.0 - lim_rel * (1.0 - self.out_lim_gain);
                }
                let lim_s = post_vol * self.out_lim_gain;
                let final_s = if lim_s.abs() <= 0.95 {
                    lim_s
                } else {
                    lim_s.signum() * (0.95 + 0.045 * ((lim_s.abs() - 0.95) / 0.045).tanh())
                };

                let out_i = (pos + k) * 2;
                out_stereo[out_i] = final_s;
                out_stereo[out_i + 1] = final_s;
            }
            pos += n_sub;
        }
    }
}
