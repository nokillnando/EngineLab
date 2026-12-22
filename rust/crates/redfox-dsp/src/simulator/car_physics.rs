//! Real-time Car & Heavy-Duty Truck Drivetrain, Transmission, Clutch, and Governor Physics Engine.

use std::f64::consts::PI;

#[derive(Debug, Clone)]
pub struct CarSpec {
    pub key: String,
    pub name: String,
    pub idle_rpm: f64,
    pub redline_rpm: f64,
    pub shift_rpm_auto: f64,
    pub downshift_rpm_auto: f64,
    pub gear_ratios: Vec<f64>,
    pub final_drive: f64,
    pub tire_radius_m: f64,
    pub mass_kg: f64,
    pub peak_torque_nm: f64,
    pub drag_coeff_area: f64,
    pub rolling_resist_n: f64,
    pub brake_force_n: f64,
    pub flywheel_inertia: f64,
    pub shift_cut_s: f64,
    pub shift_engage_s: f64,
    pub limiter_hz: f64,
    pub limiter_drop_rpm: f64,
    pub engine_braking_nm: f64,
    pub soft_governor: bool,
}

pub fn car_presets() -> Vec<CarSpec> {
    vec![
        CarSpec {
            key: "jdm_6spd".into(), name: "JDM Sport 6-Speed".into(),
            idle_rpm: 850.0, redline_rpm: 7600.0, shift_rpm_auto: 7350.0, downshift_rpm_auto: 2600.0,
            gear_ratios: vec![3.38, 2.12, 1.48, 1.12, 0.89, 0.74], final_drive: 4.05, tire_radius_m: 0.32,
            mass_kg: 1360.0, peak_torque_nm: 410.0, drag_coeff_area: 0.68, rolling_resist_n: 210.0,
            brake_force_n: 13500.0, flywheel_inertia: 0.20, shift_cut_s: 0.14, shift_engage_s: 0.06,
            limiter_hz: 14.0, limiter_drop_rpm: 185.0, engine_braking_nm: 95.0, soft_governor: false,
        },
        CarSpec {
            key: "street_5spd".into(), name: "Street Tuner 5-Speed".into(),
            idle_rpm: 820.0, redline_rpm: 7000.0, shift_rpm_auto: 6750.0, downshift_rpm_auto: 2200.0,
            gear_ratios: vec![3.32, 1.90, 1.31, 1.00, 0.78], final_drive: 3.85, tire_radius_m: 0.32,
            mass_kg: 1290.0, peak_torque_nm: 320.0, drag_coeff_area: 0.68, rolling_resist_n: 210.0,
            brake_force_n: 13500.0, flywheel_inertia: 0.24, shift_cut_s: 0.185, shift_engage_s: 0.075,
            limiter_hz: 12.5, limiter_drop_rpm: 185.0, engine_braking_nm: 95.0, soft_governor: false,
        },
        CarSpec {
            key: "track_seq".into(), name: "Track Sequential 6-Speed".into(),
            idle_rpm: 1050.0, redline_rpm: 8200.0, shift_rpm_auto: 7980.0, downshift_rpm_auto: 3200.0,
            gear_ratios: vec![3.10, 2.15, 1.62, 1.28, 1.04, 0.86], final_drive: 4.20, tire_radius_m: 0.32,
            mass_kg: 1180.0, peak_torque_nm: 465.0, drag_coeff_area: 0.75, rolling_resist_n: 210.0,
            brake_force_n: 15500.0, flywheel_inertia: 0.15, shift_cut_s: 0.075, shift_engage_s: 0.04,
            limiter_hz: 16.0, limiter_drop_rpm: 150.0, engine_braking_nm: 105.0, soft_governor: false,
        },
        CarSpec {
            key: "muscle_v8".into(), name: "Muscle V8 5-Speed".into(),
            idle_rpm: 720.0, redline_rpm: 6200.0, shift_rpm_auto: 5950.0, downshift_rpm_auto: 1800.0,
            gear_ratios: vec![2.97, 2.07, 1.43, 1.00, 0.74], final_drive: 3.55, tire_radius_m: 0.33,
            mass_kg: 1620.0, peak_torque_nm: 580.0, drag_coeff_area: 0.78, rolling_resist_n: 240.0,
            brake_force_n: 14500.0, flywheel_inertia: 0.31, shift_cut_s: 0.21, shift_engage_s: 0.08,
            limiter_hz: 11.0, limiter_drop_rpm: 185.0, engine_braking_nm: 130.0, soft_governor: false,
        },
        CarSpec {
            key: "drift_rev".into(), name: "Drift / Snappy Rev".into(),
            idle_rpm: 900.0, redline_rpm: 7800.0, shift_rpm_auto: 7550.0, downshift_rpm_auto: 2800.0,
            gear_ratios: vec![3.45, 2.20, 1.56, 1.18, 0.94, 0.78], final_drive: 4.35, tire_radius_m: 0.32,
            mass_kg: 1260.0, peak_torque_nm: 440.0, drag_coeff_area: 0.68, rolling_resist_n: 210.0,
            brake_force_n: 13500.0, flywheel_inertia: 0.16, shift_cut_s: 0.115, shift_engage_s: 0.05,
            limiter_hz: 15.0, limiter_drop_rpm: 220.0, engine_braking_nm: 95.0, soft_governor: false,
        },
        CarSpec {
            key: "high_rev_rotary".into(), name: "High-Rev Rotary / Bike 6-Speed".into(),
            idle_rpm: 1100.0, redline_rpm: 9500.0, shift_rpm_auto: 9200.0, downshift_rpm_auto: 3600.0,
            gear_ratios: vec![3.48, 2.02, 1.48, 1.19, 1.00, 0.84], final_drive: 4.44, tire_radius_m: 0.31,
            mass_kg: 1180.0, peak_torque_nm: 285.0, drag_coeff_area: 0.62, rolling_resist_n: 190.0,
            brake_force_n: 13500.0, flywheel_inertia: 0.11, shift_cut_s: 0.10, shift_engage_s: 0.045,
            limiter_hz: 16.5, limiter_drop_rpm: 210.0, engine_braking_nm: 75.0, soft_governor: false,
        },
        CarSpec {
            key: "heavy_pickup_diesel".into(), name: "Heavy Pickup Diesel 6-Speed".into(),
            idle_rpm: 700.0, redline_rpm: 3600.0, shift_rpm_auto: 3400.0, downshift_rpm_auto: 1450.0,
            gear_ratios: vec![4.17, 2.34, 1.52, 1.14, 0.87, 0.69], final_drive: 3.73, tire_radius_m: 0.41,
            mass_kg: 3400.0, peak_torque_nm: 1150.0, drag_coeff_area: 1.65, rolling_resist_n: 520.0,
            brake_force_n: 24000.0, flywheel_inertia: 0.42, shift_cut_s: 0.24, shift_engage_s: 0.10,
            limiter_hz: 7.0, limiter_drop_rpm: 75.0, engine_braking_nm: 220.0, soft_governor: true,
        },
        CarSpec {
            key: "detroit_2stroke_13spd".into(), name: "2-Stroke Diesel 13-Speed (Detroit)".into(),
            idle_rpm: 650.0, redline_rpm: 2950.0, shift_rpm_auto: 2800.0, downshift_rpm_auto: 1550.0,
            gear_ratios: vec![12.31, 8.64, 6.11, 4.38, 3.23, 2.29, 1.95, 1.62, 1.38, 1.17, 1.00, 0.86, 0.73],
            final_drive: 3.70, tire_radius_m: 0.50, mass_kg: 14500.0, peak_torque_nm: 1650.0,
            drag_coeff_area: 4.20, rolling_resist_n: 1400.0, brake_force_n: 58000.0,
            flywheel_inertia: 0.52, shift_cut_s: 0.34, shift_engage_s: 0.14,
            limiter_hz: 6.5, limiter_drop_rpm: 65.0, engine_braking_nm: 440.0, soft_governor: true,
        },
        CarSpec {
            key: "heavy_diesel_10spd".into(), name: "Semi Truck 10-Speed (Heavy Diesel)".into(),
            idle_rpm: 600.0, redline_rpm: 2200.0, shift_rpm_auto: 2050.0, downshift_rpm_auto: 1150.0,
            gear_ratios: vec![12.80, 9.25, 6.76, 4.90, 3.58, 2.61, 1.89, 1.38, 1.00, 0.73],
            final_drive: 3.55, tire_radius_m: 0.51, mass_kg: 18000.0, peak_torque_nm: 2200.0,
            drag_coeff_area: 5.20, rolling_resist_n: 1850.0, brake_force_n: 72000.0,
            flywheel_inertia: 0.78, shift_cut_s: 0.42, shift_engage_s: 0.16,
            limiter_hz: 6.0, limiter_drop_rpm: 60.0, engine_braking_nm: 520.0, soft_governor: true,
        },
    ]
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CarTelemetry {
    pub rpm: f64,
    pub speed_mps: f64,
    pub gear: usize,
    pub throttle: f64,
    pub brake: f64,
    pub clutch: f64,
    pub load: f64,
    pub limiter_cut: f64,
    pub shift_active: bool,
    pub pop_energy: f64,
}

impl CarTelemetry {
    pub fn speed_kmh(&self) -> f64 { self.speed_mps * 3.6 }
    pub fn speed_mph(&self) -> f64 { self.speed_mps * 2.23693629 }
}

pub struct CarPhysicsEngine {
    pub spec: CarSpec,
    pub auto_transmission: bool,
    pub rev_limiter_enabled: bool,
    target_throttle: f64,
    target_brake: f64,
    clutch_input: bool,
    pub rpm: f64,
    pub speed_mps: f64,
    pub gear: usize,
    throttle: f64,
    brake: f64,
    clutch: f64,
    load: f64,
    shift_active: bool,
    shift_phase_cut: bool,
    shift_timer: f64,
    shift_to_gear: usize,
    shift_dir: i32,
    shift_cooldown: f64,
    upshift_hold_timer: f64,
    limiter_phase: f64,
    limiter_cut: f64,
    idle_phase: f64,
    prev_throttle: f64,
    overrun_timer: f64,
    overrun_next_pop: f64,
    rng_state: u32,
}

impl CarPhysicsEngine {
    pub fn new(spec: CarSpec) -> Self {
        let idle = spec.idle_rpm;
        Self {
            spec,
            auto_transmission: true,
            rev_limiter_enabled: true,
            target_throttle: 0.0,
            target_brake: 0.0,
            clutch_input: false,
            rpm: idle,
            speed_mps: 0.0,
            gear: 1,
            throttle: 0.0,
            brake: 0.0,
            clutch: 0.0,
            load: 0.15,
            shift_active: false,
            shift_phase_cut: false,
            shift_timer: 0.0,
            shift_to_gear: 1,
            shift_dir: 0,
            shift_cooldown: 0.0,
            upshift_hold_timer: 0.0,
            limiter_phase: 0.0,
            limiter_cut: 0.0,
            idle_phase: 0.0,
            prev_throttle: 0.0,
            overrun_timer: 0.0,
            overrun_next_pop: 0.0,
            rng_state: 0x51A7F00D,
        }
    }

    pub fn set_spec(&mut self, mut spec: CarSpec, keep_rpm_range: bool) {
        if keep_rpm_range {
            spec.idle_rpm = self.spec.idle_rpm;
            spec.redline_rpm = self.spec.redline_rpm;
            spec.shift_rpm_auto = spec.idle_rpm + 0.945 * (spec.redline_rpm - spec.idle_rpm);
            spec.downshift_rpm_auto = spec.idle_rpm + 0.28 * (spec.redline_rpm - spec.idle_rpm);
        }
        self.spec = spec;
        if self.gear > self.spec.gear_ratios.len() {
            self.gear = self.spec.gear_ratios.len();
        }
        self.rpm = self.rpm.clamp(self.spec.idle_rpm, self.spec.redline_rpm);
    }

    pub fn set_rpm_bounds(&mut self, idle: f64, redline: f64) {
        let lo = idle.max(350.0);
        let hi = redline.max(lo + 700.0);
        self.spec.idle_rpm = lo;
        self.spec.redline_rpm = hi;
        self.spec.shift_rpm_auto = lo + 0.945 * (hi - lo);
        self.spec.downshift_rpm_auto = lo + 0.28 * (hi - lo);
        self.rpm = self.rpm.clamp(lo, hi);
    }

    pub fn set_inputs(&mut self, throttle: f64, brake: f64, clutch: bool) {
        self.target_throttle = throttle.clamp(0.0, 1.0);
        self.target_brake = brake.clamp(0.0, 1.0);
        self.clutch_input = clutch;
    }

    pub fn reset(&mut self, gear: usize) {
        self.speed_mps = 0.0;
        self.gear = gear.min(self.spec.gear_ratios.len());
        self.rpm = self.spec.idle_rpm;
        self.throttle = 0.0;
        self.brake = 0.0;
        self.clutch = 0.0;
        self.load = 0.15;
        self.shift_active = false;
        self.shift_timer = 0.0;
        self.shift_dir = 0;
        self.shift_cooldown = 0.0;
        self.upshift_hold_timer = 0.0;
        self.limiter_cut = 0.0;
        self.overrun_timer = 0.0;
    }

    pub fn shift_up(&mut self) -> bool {
        if self.shift_active || self.gear >= self.spec.gear_ratios.len() {
            return false;
        }
        if self.gear == 0 {
            self.gear = 1;
            return true;
        }
        self.begin_shift(self.gear + 1, 1);
        true
    }

    pub fn shift_down(&mut self) -> bool {
        if self.shift_active || self.gear == 0 {
            return false;
        }
        if self.gear == 1 {
            self.gear = 0;
            return true;
        }
        let target_g = self.gear - 1;
        if self.wheel_rpm_for_gear(target_g) > self.spec.redline_rpm * 1.12 {
            return false;
        }
        self.begin_shift(target_g, -1);
        true
    }

    pub fn set_gear(&mut self, g: usize) {
        self.shift_active = false;
        self.gear = g.min(self.spec.gear_ratios.len());
    }

    fn begin_shift(&mut self, to_gear: usize, dir: i32) {
        self.shift_active = true;
        self.shift_phase_cut = true;
        self.shift_timer = 0.0;
        self.shift_to_gear = to_gear;
        self.shift_dir = dir;
    }

    fn wheel_rpm_for_gear(&self, gear: usize) -> f64 {
        if gear == 0 || gear > self.spec.gear_ratios.len() {
            return self.spec.idle_rpm;
        }
        let ratio = self.spec.gear_ratios[gear - 1] * self.spec.final_drive;
        let wheel_rps = self.speed_mps / (2.0 * PI * self.spec.tire_radius_m.max(0.1));
        wheel_rps * 60.0 * ratio
    }

    fn engine_torque_nm(&self, rpm: f64, eff_throttle: f64) -> f64 {
        let s = &self.spec;
        let norm = ((rpm - s.idle_rpm) / (s.redline_rpm - s.idle_rpm).max(500.0)).clamp(0.0, 1.2);
        let shape = (0.62 + 0.56 * ((norm * 1.18).min(1.0) * PI * 0.78).sin() - 0.14 * norm.powf(2.4)).clamp(0.40, 1.05);
        let wot = s.peak_torque_nm * shape;
        let brake_fade = (norm / 0.08).clamp(0.0, 1.0);
        let brake_tq = s.engine_braking_nm * (0.28 + 0.95 * norm) * brake_fade;
        eff_throttle * wot - (1.0 - eff_throttle) * brake_tq
    }

    fn next_rand01(&mut self) -> f64 {
        self.rng_state = self.rng_state.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.rng_state >> 8) as f64 / 16777216.0
    }

    pub fn step(&mut self, dt_in: f64) -> CarTelemetry {
        let dt = dt_in.clamp(1e-5, 0.05);
        let mut pop_energy = 0.0f64;

        let th_tau = if self.target_throttle > self.throttle { 0.022 } else { 0.018 };
        self.throttle += (self.target_throttle - self.throttle) * (dt / th_tau).min(1.0);
        self.brake += (self.target_brake - self.brake) * (dt / 0.030).min(1.0);

        let rpm_span = (self.spec.redline_rpm - self.spec.idle_rpm).max(500.0);
        let rpm_frac = ((self.rpm - self.spec.idle_rpm) / rpm_span).max(0.0);
        let soft_gov = self.spec.soft_governor;

        if !soft_gov && self.prev_throttle > 0.50 && self.throttle < 0.12 && rpm_frac > 0.35 && self.overrun_timer <= 0.05 {
            self.overrun_timer = 0.45 + 0.50 * rpm_frac;
            self.overrun_next_pop = 0.04 + 0.05 * self.next_rand01();
        }
        self.prev_throttle = self.throttle;

        if self.overrun_timer > 0.0 {
            if self.throttle > 0.25 || rpm_frac < 0.16 || soft_gov {
                self.overrun_timer = 0.0;
            } else {
                self.overrun_timer = (self.overrun_timer - dt).max(0.0);
                self.overrun_next_pop -= dt;
                if self.overrun_next_pop <= 0.0 {
                    let r1 = self.next_rand01();
                    let r2 = self.next_rand01();
                    pop_energy = pop_energy.max((0.35 + 0.55 * rpm_frac) * (0.65 + 0.35 * r1));
                    self.overrun_next_pop = 0.065 + 0.12 * r2;
                }
            }
        }

        self.shift_cooldown = (self.shift_cooldown - dt).max(0.0);
        self.upshift_hold_timer = (self.upshift_hold_timer - dt).max(0.0);

        if self.auto_transmission && !self.shift_active && self.shift_cooldown <= 0.0 && !self.clutch_input {
            let dyn_shift = (self.spec.idle_rpm + (0.50 + 0.465 * self.throttle.powf(0.7)) * rpm_span)
                .min(self.spec.shift_rpm_auto);
            if self.gear >= 1 && self.gear < self.spec.gear_ratios.len() {
                if self.rpm >= dyn_shift && self.throttle > 0.12 && self.speed_mps > 0.6 {
                    self.begin_shift(self.gear + 1, 1);
                }
            }
            if !self.shift_active && self.gear > 1 {
                let kick_bonus = if self.throttle > 0.85 && self.upshift_hold_timer <= 0.0 {
                    0.14 * rpm_span
                } else {
                    0.0
                };
                let kickdown = self.spec.downshift_rpm_auto + kick_bonus;
                let max_safe = (self.spec.redline_rpm * 0.84).min(dyn_shift - 0.14 * rpm_span);
                if self.rpm <= kickdown && (self.upshift_hold_timer <= 0.0 || self.brake > 0.15) {
                    if self.wheel_rpm_for_gear(self.gear - 1) < max_safe {
                        self.begin_shift(self.gear - 1, -1);
                    }
                }
            }
        }

        let mut eff_throttle = self.throttle;
        let mut shift_clutch = 0.0;
        if self.shift_active {
            self.shift_timer += dt;
            if self.shift_phase_cut {
                shift_clutch = 1.0;
                let cut_dur = if self.shift_dir > 0 {
                    self.spec.shift_cut_s
                } else {
                    (self.spec.shift_cut_s * 0.80).max(0.08)
                };
                if self.shift_dir > 0 {
                    if !soft_gov && self.shift_timer <= dt * 1.5 && self.throttle > 0.65 && rpm_frac > 0.55 {
                        pop_energy = pop_energy.max(0.85 * rpm_frac);
                    }
                    eff_throttle = 0.0;
                } else {
                    let target_w = self.wheel_rpm_for_gear(self.shift_to_gear);
                    eff_throttle = if self.rpm < target_w - 120.0 {
                        (0.65 + 0.35 * (target_w - self.rpm) / 1500.0).min(1.0)
                    } else {
                        0.08
                    };
                }
                if self.shift_timer >= cut_dur {
                    self.gear = self.shift_to_gear;
                    self.shift_phase_cut = false;
                    self.shift_timer = 0.0;
                }
            } else {
                let u = (self.shift_timer / self.spec.shift_engage_s.max(0.025)).min(1.0);
                shift_clutch = 1.0 - u;
                if self.shift_dir > 0 {
                    eff_throttle = self.throttle * (0.25 + 0.75 * u);
                }
                if u >= 1.0 {
                    let was_up = self.shift_dir > 0;
                    self.shift_active = false;
                    self.shift_dir = 0;
                    self.shift_cooldown = 0.35;
                    if was_up {
                        self.upshift_hold_timer = 0.85;
                    }
                }
            }
        }

        let manual_clutch: f64 = if self.clutch_input || self.gear == 0 { 1.0 } else { 0.0 };
        let mut clutch: f64 = manual_clutch.max(shift_clutch);
        let wheel_rpm0 = self.wheel_rpm_for_gear(self.gear);
        let mut launch_slip = 0.0;
        if self.gear == 1 && clutch < 0.99 {
            let launch_rpm = (self.spec.idle_rpm + 1200.0).min(self.spec.idle_rpm + 0.28 * rpm_span);
            if wheel_rpm0 < launch_rpm {
                if self.throttle > 0.04 {
                    launch_slip = (1.0 - wheel_rpm0 / launch_rpm.max(300.0)).clamp(0.0, 0.92);
                } else if self.speed_mps < 1.8 {
                    launch_slip = 1.0 - (self.speed_mps / 1.8);
                }
            }
        }
        clutch = clutch.max(launch_slip);
        self.clutch = clutch;

        self.limiter_cut = 0.0;
        if self.rev_limiter_enabled && eff_throttle > 0.05 {
            if soft_gov {
                let gov_band = (rpm_span * 0.045).max(55.0);
                if self.rpm >= self.spec.redline_rpm - gov_band {
                    let over = (self.rpm - (self.spec.redline_rpm - gov_band)) / gov_band;
                    eff_throttle *= (1.0 - over).clamp(0.0, 1.0);
                }
            } else if self.rpm >= self.spec.redline_rpm - 25.0 {
                self.limiter_phase = (self.limiter_phase + dt * self.spec.limiter_hz) % 1.0;
                if self.limiter_phase < 0.48 {
                    self.limiter_cut = 1.0;
                    eff_throttle = 0.0;
                    if self.limiter_phase < dt * self.spec.limiter_hz * 1.1 && self.next_rand01() < 0.30 {
                        pop_energy = pop_energy.max(0.28);
                    }
                }
            } else {
                self.limiter_phase = 0.0;
            }
        } else {
            self.limiter_phase = 0.0;
        }

        let eng_tq = self.engine_torque_nm(self.rpm, eff_throttle);
        let coupling = (1.0 - clutch).clamp(0.0, 1.0);
        let aero_n = 0.5 * 1.225 * self.spec.drag_coeff_area * self.speed_mps * self.speed_mps;
        let roll_n = if self.speed_mps > 0.05 { self.spec.rolling_resist_n } else { 0.0 };
        let brake_n = if self.speed_mps > 0.02 { self.spec.brake_force_n * self.brake } else { 0.0 };

        let (drive_force_n, eff_mass) = if self.gear > 0 {
            let total_ratio = self.spec.gear_ratios[self.gear - 1] * self.spec.final_drive;
            let tire_r = self.spec.tire_radius_m.max(0.15);
            let mut df = (eng_tq * total_ratio * 0.88 / tire_r) * coupling;
            if launch_slip > 0.05 && self.gear == 1 && self.throttle > 0.04 && manual_clutch < 0.5 && !self.shift_active {
                let lf = eng_tq.max(0.0) * total_ratio * 0.72 / tire_r * self.throttle.min(0.85);
                df = df.max(lf);
            }
            let em = self.spec.mass_kg + self.spec.flywheel_inertia * (total_ratio / tire_r).powi(2) * 0.25 * coupling;
            (df, em)
        } else {
            (0.0, self.spec.mass_kg)
        };

        let accel = (drive_force_n - aero_n - roll_n - brake_n) / eff_mass.max(400.0);
        self.speed_mps = (self.speed_mps + accel * dt).max(0.0);
        let wheel_rpm = self.wheel_rpm_for_gear(self.gear);

        self.idle_phase += dt * 2.0 * PI * 2.6;
        let idle_target = self.spec.idle_rpm + 10.0 * self.idle_phase.sin() + 5.0 * (self.idle_phase * 2.37).sin();
        let idle_tq = if self.rpm < idle_target + 40.0 && eff_throttle < 0.12 {
            ((idle_target - self.rpm) * (0.45 * (self.spec.flywheel_inertia / 0.22).max(0.20))).max(0.0)
        } else {
            0.0
        };
        let free_drpm = ((eng_tq + idle_tq) / self.spec.flywheel_inertia.max(0.08)) * 9.5493 * 0.65;
        let mut free_rpm = self.rpm + free_drpm * dt;
        if self.shift_active && self.shift_phase_cut && self.shift_dir > 0 {
            let t_next = self.wheel_rpm_for_gear(self.shift_to_gear).max(self.spec.idle_rpm);
            free_rpm += (t_next - free_rpm) * (dt * 8.5).min(1.0);
        }

        if self.gear > 0 && coupling > 0.01 {
            let mut sync_rate = 16.0 + 44.0 * coupling.powf(1.5);
            let mut target_c = wheel_rpm.max(self.spec.idle_rpm * 0.95);
            if self.limiter_cut > 0.5 {
                target_c = target_c.min(self.spec.redline_rpm - self.spec.limiter_drop_rpm * 0.75);
                sync_rate = 22.0;
            }
            self.rpm = free_rpm + (target_c - free_rpm) * (dt * sync_rate * coupling).min(1.0);
        } else {
            self.rpm = free_rpm;
        }

        let min_floor = self.spec.idle_rpm * 0.85;
        let max_ceil = self.spec.redline_rpm + if self.rev_limiter_enabled { 35.0 } else { 400.0 };
        self.rpm = self.rpm.clamp(min_floor, max_ceil);

        let base_load = ((0.08 + 0.92 * eff_throttle) * (0.65 + 0.35 * coupling)).clamp(0.0, 1.0);
        let target_load = if self.limiter_cut > 0.5 {
            // Keep acoustic load filter stable during brief ignition cuts (cut_env provides the crisp BAP-BAP)
            (self.load * 0.85).max(0.35)
        } else {
            base_load
        };
        let load_tau = if target_load > self.load { 0.020 } else { 0.045 };
        self.load += (target_load - self.load) * (dt / load_tau).min(1.0);

        CarTelemetry {
            rpm: self.rpm,
            speed_mps: self.speed_mps,
            gear: self.gear,
            throttle: self.throttle,
            brake: self.brake,
            clutch: self.clutch,
            load: self.load,
            limiter_cut: self.limiter_cut,
            shift_active: self.shift_active,
            pop_energy,
        }
    }
}
