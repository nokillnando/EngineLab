"""Real-time Car Drivetrain, Transmission, Clutch, and Rev-Limiter Physics Engine.

Simulates realistic vehicle dynamics so extracted engine loops can be driven with
throttle, braking, clutch/free-revving, automatic or manual gear changes, RPM drops
between shifts, downshift rev-matching, engine braking, and redline rev-limiter cut.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class CarSpec:
    name: str
    idle_rpm: float = 850.0
    redline_rpm: float = 7600.0
    shift_rpm_auto: float = 7300.0
    downshift_rpm_auto: float = 2500.0
    gear_ratios: tuple[float, ...] = (3.32, 2.08, 1.45, 1.10, 0.87, 0.72)
    final_drive: float = 3.90
    tire_radius_m: float = 0.32
    mass_kg: float = 1380.0
    peak_torque_nm: float = 385.0
    drag_coeff_area: float = 0.68  # Cd * frontal area (m^2)
    rolling_resist_n: float = 210.0
    brake_force_n: float = 13500.0
    flywheel_inertia: float = 0.22  # lower = snappier free rev & faster shift drop
    shift_cut_s: float = 0.145
    shift_engage_s: float = 0.065
    limiter_hz: float = 13.5
    limiter_drop_rpm: float = 185.0
    engine_braking_nm: float = 95.0
    soft_governor: bool = False  # True for diesels / heavy duty (smooth fuel-rack governor, no spark cut)


CAR_PRESETS: dict[str, CarSpec] = {
    "jdm_6spd": CarSpec(
        name="JDM Sport 6-Speed",
        idle_rpm=850.0,
        redline_rpm=7600.0,
        shift_rpm_auto=7350.0,
        downshift_rpm_auto=2600.0,
        gear_ratios=(3.38, 2.12, 1.48, 1.12, 0.89, 0.74),
        final_drive=4.05,
        mass_kg=1360.0,
        peak_torque_nm=410.0,
        flywheel_inertia=0.20,
        shift_cut_s=0.14,
        shift_engage_s=0.06,
        limiter_hz=14.0,
    ),
    "street_5spd": CarSpec(
        name="Street Tuner 5-Speed",
        idle_rpm=820.0,
        redline_rpm=7000.0,
        shift_rpm_auto=6750.0,
        downshift_rpm_auto=2200.0,
        gear_ratios=(3.32, 1.90, 1.31, 1.00, 0.78),
        final_drive=3.85,
        mass_kg=1290.0,
        peak_torque_nm=320.0,
        flywheel_inertia=0.24,
        shift_cut_s=0.185,
        shift_engage_s=0.075,
        limiter_hz=12.5,
    ),
    "track_seq": CarSpec(
        name="Track Sequential 6-Speed",
        idle_rpm=1050.0,
        redline_rpm=8200.0,
        shift_rpm_auto=7980.0,
        downshift_rpm_auto=3200.0,
        gear_ratios=(3.10, 2.15, 1.62, 1.28, 1.04, 0.86),
        final_drive=4.20,
        mass_kg=1180.0,
        peak_torque_nm=465.0,
        flywheel_inertia=0.15,
        shift_cut_s=0.075,
        shift_engage_s=0.04,
        limiter_hz=16.0,
        limiter_drop_rpm=150.0,
    ),
    "muscle_v8": CarSpec(
        name="Muscle V8 5-Speed",
        idle_rpm=720.0,
        redline_rpm=6200.0,
        shift_rpm_auto=5950.0,
        downshift_rpm_auto=1800.0,
        gear_ratios=(2.97, 2.07, 1.43, 1.00, 0.74),
        final_drive=3.55,
        mass_kg=1620.0,
        peak_torque_nm=580.0,
        flywheel_inertia=0.31,
        shift_cut_s=0.21,
        shift_engage_s=0.08,
        limiter_hz=11.0,
        engine_braking_nm=130.0,
    ),
    "drift_rev": CarSpec(
        name="Drift / Snappy Rev",
        idle_rpm=900.0,
        redline_rpm=7800.0,
        shift_rpm_auto=7550.0,
        downshift_rpm_auto=2800.0,
        gear_ratios=(3.45, 2.20, 1.56, 1.18, 0.94, 0.78),
        final_drive=4.35,
        mass_kg=1260.0,
        peak_torque_nm=440.0,
        flywheel_inertia=0.16,
        shift_cut_s=0.115,
        shift_engage_s=0.05,
        limiter_hz=15.0,
        limiter_drop_rpm=220.0,
    ),
    "high_rev_rotary": CarSpec(
        name="High-Rev Rotary / Bike 6-Speed",
        idle_rpm=1100.0,
        redline_rpm=9500.0,
        shift_rpm_auto=9200.0,
        downshift_rpm_auto=3600.0,
        gear_ratios=(3.48, 2.02, 1.48, 1.19, 1.00, 0.84),
        final_drive=4.44,
        tire_radius_m=0.31,
        mass_kg=1180.0,
        peak_torque_nm=285.0,
        flywheel_inertia=0.11,
        shift_cut_s=0.10,
        shift_engage_s=0.045,
        limiter_hz=16.5,
        limiter_drop_rpm=210.0,
        engine_braking_nm=75.0,
    ),
    "heavy_pickup_diesel": CarSpec(
        name="Heavy Pickup Diesel 6-Speed",
        idle_rpm=700.0,
        redline_rpm=3600.0,
        shift_rpm_auto=3400.0,
        downshift_rpm_auto=1450.0,
        gear_ratios=(4.17, 2.34, 1.52, 1.14, 0.87, 0.69),
        final_drive=3.73,
        tire_radius_m=0.41,
        mass_kg=3400.0,
        peak_torque_nm=1150.0,
        drag_coeff_area=1.65,
        rolling_resist_n=520.0,
        brake_force_n=24000.0,
        flywheel_inertia=0.42,
        shift_cut_s=0.24,
        shift_engage_s=0.10,
        limiter_hz=7.0,
        limiter_drop_rpm=75.0,
        engine_braking_nm=220.0,
        soft_governor=True,
    ),
    "detroit_2stroke_13spd": CarSpec(
        name="2-Stroke Diesel 13-Speed (Detroit)",
        idle_rpm=650.0,
        redline_rpm=2950.0,
        shift_rpm_auto=2800.0,
        downshift_rpm_auto=1550.0,
        gear_ratios=(12.31, 8.64, 6.11, 4.38, 3.23, 2.29, 1.95, 1.62, 1.38, 1.17, 1.00, 0.86, 0.73),
        final_drive=3.70,
        tire_radius_m=0.50,
        mass_kg=14500.0,
        peak_torque_nm=1650.0,
        drag_coeff_area=4.20,
        rolling_resist_n=1400.0,
        brake_force_n=58000.0,
        flywheel_inertia=0.52,
        shift_cut_s=0.34,
        shift_engage_s=0.14,
        limiter_hz=6.5,
        limiter_drop_rpm=65.0,
        engine_braking_nm=440.0,
        soft_governor=True,
    ),
    "heavy_diesel_10spd": CarSpec(
        name="Semi Truck 10-Speed (Heavy Diesel)",
        idle_rpm=600.0,
        redline_rpm=2200.0,
        shift_rpm_auto=2050.0,
        downshift_rpm_auto=1150.0,
        gear_ratios=(12.80, 9.25, 6.76, 4.90, 3.58, 2.61, 1.89, 1.38, 1.00, 0.73),
        final_drive=3.55,
        tire_radius_m=0.51,
        mass_kg=18000.0,
        peak_torque_nm=2200.0,
        drag_coeff_area=5.20,
        rolling_resist_n=1850.0,
        brake_force_n=72000.0,
        flywheel_inertia=0.78,
        shift_cut_s=0.42,
        shift_engage_s=0.16,
        limiter_hz=6.0,
        limiter_drop_rpm=60.0,
        engine_braking_nm=520.0,
        soft_governor=True,
    ),
}


@dataclass
class CarTelemetry:
    rpm: float = 850.0
    speed_mps: float = 0.0
    gear: int = 1  # 0 = Neutral, 1..N = forward gears
    throttle: float = 0.0
    effective_throttle: float = 0.0
    brake: float = 0.0
    clutch: float = 0.0  # 0 = engaged, 1 = disengaged
    load: float = 0.15  # 0 = decel/coast, 1 = full WOT load
    limiter_cut: float = 0.0  # 0..1 ignition cut intensity
    shift_active: bool = False
    shift_direction: int = 0
    pop_energy: float = 0.0  # transient impulse for exhaust shift/overrun pop

    @property
    def speed_kmh(self) -> float:
        return self.speed_mps * 3.6

    @property
    def speed_mph(self) -> float:
        return self.speed_mps * 2.23693629

    @property
    def gear_label(self) -> str:
        return "N" if self.gear == 0 else str(self.gear)


class CarPhysicsEngine:
    """Stateful real-time car physics engine designed to step at audio sub-block rates (~1 kHz)."""

    def __init__(self, spec: CarSpec | None = None) -> None:
        self.spec: CarSpec = spec or CAR_PRESETS["jdm_6spd"]
        self.auto_transmission: bool = True
        self.rev_limiter_enabled: bool = True

        # Driver inputs
        self._target_throttle: float = 0.0
        self._target_brake: float = 0.0
        self._clutch_input: bool = False

        # Internal state
        self._rpm: float = self.spec.idle_rpm
        self._speed_mps: float = 0.0
        self._gear: int = 1
        self._throttle: float = 0.0
        self._brake: float = 0.0
        self._clutch: float = 0.0
        self._load: float = 0.15

        # Shift state machine
        self._shift_active: bool = False
        self._shift_phase: str = "idle"  # "idle" | "cut" | "engage"
        self._shift_timer: float = 0.0
        self._shift_from_gear: int = 1
        self._shift_to_gear: int = 1
        self._shift_dir: int = 0  # +1 up, -1 down
        self._shift_cooldown: float = 0.0
        self._upshift_hold_timer: float = 0.0

        # Rev limiter & organic idle lope
        self._limiter_phase: float = 0.0
        self._limiter_cut: float = 0.0
        self._idle_phase: float = 0.0

        # Exhaust overrun / liftoff burble state
        self._prev_throttle: float = 0.0
        self._overrun_timer: float = 0.0
        self._overrun_next_pop: float = 0.0
        self._rng_state: int = 0x51A7F00D

    def set_spec(self, spec: CarSpec, keep_rpm_range: bool = False) -> None:
        old_idle = self.spec.idle_rpm
        old_red = self.spec.redline_rpm
        self.spec = CarSpec(**spec.__dict__)
        if keep_rpm_range:
            self.spec.idle_rpm = old_idle
            self.spec.redline_rpm = old_red
            self.spec.shift_rpm_auto = old_idle + 0.955 * (old_red - old_idle)
            self.spec.downshift_rpm_auto = old_idle + 0.25 * (old_red - old_idle)
        if self._gear > len(self.spec.gear_ratios):
            self._gear = len(self.spec.gear_ratios)
        self._rpm = max(self.spec.idle_rpm, min(self._rpm, self.spec.redline_rpm))

    def set_rpm_bounds(self, idle_rpm: float, redline_rpm: float) -> None:
        lo = float(max(350.0, idle_rpm))
        hi = float(max(lo + 700.0, redline_rpm))
        self.spec.idle_rpm = lo
        self.spec.redline_rpm = hi
        self.spec.shift_rpm_auto = lo + 0.945 * (hi - lo)
        self.spec.downshift_rpm_auto = lo + 0.28 * (hi - lo)
        self._rpm = max(lo, min(self._rpm, hi))

    def set_inputs(
        self,
        throttle: float | None = None,
        brake: float | None = None,
        clutch: bool | None = None,
    ) -> None:
        if throttle is not None:
            self._target_throttle = float(max(0.0, min(1.0, throttle)))
        if brake is not None:
            self._target_brake = float(max(0.0, min(1.0, brake)))
        if clutch is not None:
            self._clutch_input = bool(clutch)

    def reset(self, gear: int = 1) -> None:
        self._speed_mps = 0.0
        self._gear = max(0, min(gear, len(self.spec.gear_ratios)))
        self._rpm = self.spec.idle_rpm
        self._throttle = 0.0
        self._brake = 0.0
        self._clutch = 0.0
        self._load = 0.15
        self._shift_active = False
        self._shift_phase = "idle"
        self._shift_timer = 0.0
        self._shift_dir = 0
        self._shift_cooldown = 0.0
        self._upshift_hold_timer = 0.0
        self._limiter_cut = 0.0
        self._overrun_timer = 0.0

    def shift_up(self) -> bool:
        max_g = len(self.spec.gear_ratios)
        if self._shift_active or self._gear >= max_g:
            return False
        if self._gear == 0:
            # Neutral -> 1st instant engage
            self._gear = 1
            return True
        self._begin_shift(self._gear + 1, direction=1)
        return True

    def shift_down(self) -> bool:
        if self._shift_active or self._gear <= 0:
            return False
        if self._gear == 1:
            # 1st -> Neutral
            self._gear = 0
            return True
        # Prevent catastrophic mechanical over-rev (> 1.12 * redline) on accidental downshift
        target_g = self._gear - 1
        proj_rpm = self._wheel_rpm_for_gear(target_g)
        if proj_rpm > self.spec.redline_rpm * 1.12:
            return False
        self._begin_shift(target_g, direction=-1)
        return True

    def set_gear(self, gear: int) -> None:
        g = max(0, min(int(gear), len(self.spec.gear_ratios)))
        self._shift_active = False
        self._shift_phase = "idle"
        self._gear = g

    def _begin_shift(self, to_gear: int, direction: int) -> None:
        self._shift_active = True
        self._shift_phase = "cut"
        self._shift_timer = 0.0
        self._shift_from_gear = self._gear
        self._shift_to_gear = to_gear
        self._shift_dir = direction

    def _wheel_rpm_for_gear(self, gear: int) -> float:
        if gear <= 0 or gear > len(self.spec.gear_ratios):
            return self.spec.idle_rpm
        ratio = self.spec.gear_ratios[gear - 1] * self.spec.final_drive
        wheel_rps = self._speed_mps / max(0.1, 2.0 * math.pi * self.spec.tire_radius_m)
        return wheel_rps * 60.0 * ratio

    def _engine_torque_nm(self, rpm: float, eff_throttle: float) -> float:
        """Normalized bell-shaped torque curve + engine braking on closed throttle."""
        s = self.spec
        norm = max(0.0, min(1.2, (rpm - s.idle_rpm) / max(500.0, s.redline_rpm - s.idle_rpm)))
        # Realistic sporty torque curve: strong midrange, tapers slightly near redline
        shape = 0.62 + 0.56 * math.sin(min(1.0, norm * 1.18) * math.pi * 0.78) - 0.14 * (norm ** 2.4)
        shape = max(0.40, min(1.05, shape))
        wot_torque = s.peak_torque_nm * shape
        # Engine braking tapers smoothly to zero right at idle so heavy diesels never stall/bounce off idle floor
        brake_fade = min(1.0, max(0.0, norm / 0.08))
        brake_tq = s.engine_braking_nm * (0.28 + 0.95 * norm) * brake_fade
        return eff_throttle * wot_torque - (1.0 - eff_throttle) * brake_tq

    def _next_rand01(self) -> float:
        # Fast deterministic LCG safe on the real-time audio thread (zero allocations)
        self._rng_state = (1664525 * self._rng_state + 1013904223) & 0xFFFFFFFF
        return (self._rng_state >> 8) / 16777216.0

    def step(self, dt: float) -> CarTelemetry:
        """Advance vehicle physics by `dt` seconds and return current telemetry."""
        dt = float(max(1e-5, min(0.05, dt)))
        s = self.spec
        pop_energy = 0.0

        # Smooth throttle & brake pedal response (fast tip-in, crisp liftoff)
        th_tau = 0.022 if self._target_throttle > self._throttle else 0.018
        br_tau = 0.030
        self._throttle += (self._target_throttle - self._throttle) * min(1.0, dt / th_tau)
        self._brake += (self._target_brake - self._brake) * min(1.0, dt / br_tau)

        # Detect sharp throttle liftoff at mid/high RPM for exhaust overrun burble/pops (gasoline / sport only)
        rpm_frac = max(0.0, (self._rpm - s.idle_rpm) / max(500.0, s.redline_rpm - s.idle_rpm))
        if (
            not s.soft_governor
            and self._prev_throttle > 0.50
            and self._throttle < 0.12
            and rpm_frac > 0.35
            and self._overrun_timer <= 0.05
        ):
            self._overrun_timer = 0.45 + 0.50 * rpm_frac
            self._overrun_next_pop = 0.04 + 0.05 * self._next_rand01()
        self._prev_throttle = self._throttle

        if self._overrun_timer > 0.0:
            if self._throttle > 0.25 or rpm_frac < 0.16 or s.soft_governor:
                self._overrun_timer = 0.0
            else:
                self._overrun_timer = max(0.0, self._overrun_timer - dt)
                self._overrun_next_pop -= dt
                if self._overrun_next_pop <= 0.0:
                    pop_energy = max(pop_energy, (0.35 + 0.55 * rpm_frac) * (0.65 + 0.35 * self._next_rand01()))
                    self._overrun_next_pop = 0.065 + 0.12 * self._next_rand01()

        if self._shift_cooldown > 0.0:
            self._shift_cooldown = max(0.0, self._shift_cooldown - dt)
        if self._upshift_hold_timer > 0.0:
            self._upshift_hold_timer = max(0.0, self._upshift_hold_timer - dt)

        # Automatic transmission shift decisions with strict hysteresis (eliminates gear ping-pong!)
        if self.auto_transmission and not self._shift_active and self._shift_cooldown <= 0.0 and not self._clutch_input:
            rpm_span = max(500.0, s.redline_rpm - s.idle_rpm)
            dyn_shift_rpm = s.idle_rpm + (0.50 + 0.465 * (self._throttle ** 0.7)) * rpm_span
            dyn_shift_rpm = min(s.shift_rpm_auto, dyn_shift_rpm)

            if 1 <= self._gear < len(s.gear_ratios):
                # Low speed threshold (0.6 m/s) ensures 10/13-speed crawler gears upshift cleanly too!
                if self._rpm >= dyn_shift_rpm and self._throttle > 0.12 and self._speed_mps > 0.6:
                    self._begin_shift(self._gear + 1, direction=1)
            if not self._shift_active and self._gear > 1:
                # Don't immediately kick back down right after an upshift unless braking/slowing sharply
                kick_bonus = (0.14 * rpm_span) if (self._throttle > 0.85 and self._upshift_hold_timer <= 0.0) else 0.0
                kickdown_rpm = s.downshift_rpm_auto + kick_bonus
                # Guarantee strict hysteresis: lower gear projected RPM must sit well below current upshift point!
                max_safe_proj = min(s.redline_rpm * 0.84, dyn_shift_rpm - 0.14 * rpm_span)
                if self._rpm <= kickdown_rpm and (self._upshift_hold_timer <= 0.0 or self._brake > 0.15):
                    proj = self._wheel_rpm_for_gear(self._gear - 1)
                    if proj < max_safe_proj:
                        self._begin_shift(self._gear - 1, direction=-1)

        # Shift state machine (upshift cut + RPM drop, downshift rev-match blip)
        eff_throttle = self._throttle
        shift_clutch = 0.0
        if self._shift_active:
            self._shift_timer += dt
            if self._shift_phase == "cut":
                shift_clutch = 1.0
                cut_dur = s.shift_cut_s if self._shift_dir > 0 else max(0.08, s.shift_cut_s * 0.80)
                if self._shift_dir > 0:
                    # Upshift: cut throttle cleanly and fire a crisp shift pop if shifting hard (non-diesel)!
                    if (
                        not s.soft_governor
                        and self._shift_timer <= dt * 1.5
                        and self._throttle > 0.65
                        and rpm_frac > 0.55
                    ):
                        pop_energy = max(pop_energy, 0.85 * rpm_frac)
                    eff_throttle = 0.0
                else:
                    # Downshift: quick rev-match throttle blip so RPM rises to meet the lower gear
                    target_w_rpm = self._wheel_rpm_for_gear(self._shift_to_gear)
                    if self._rpm < target_w_rpm - 120.0:
                        eff_throttle = min(1.0, 0.65 + 0.35 * (target_w_rpm - self._rpm) / 1500.0)
                    else:
                        eff_throttle = 0.08

                if self._shift_timer >= cut_dur:
                    self._gear = self._shift_to_gear
                    self._shift_phase = "engage"
                    self._shift_timer = 0.0
            elif self._shift_phase == "engage":
                eng_dur = max(0.025, s.shift_engage_s)
                u = min(1.0, self._shift_timer / eng_dur)
                shift_clutch = 1.0 - u
                if self._shift_dir > 0:
                    eff_throttle = self._throttle * (0.25 + 0.75 * u)
                if u >= 1.0:
                    was_up = self._shift_dir > 0
                    self._shift_active = False
                    self._shift_phase = "idle"
                    self._shift_dir = 0
                    self._shift_cooldown = 0.35
                    if was_up:
                        self._upshift_hold_timer = 0.85

        # Combine manual clutch + shift clutch + smooth 1st-gear launch slip
        manual_clutch = 1.0 if (self._clutch_input or self._gear == 0) else 0.0
        clutch = max(manual_clutch, shift_clutch)

        wheel_rpm = self._wheel_rpm_for_gear(self._gear)
        launch_slip = 0.0
        if self._gear == 1 and clutch < 0.99:
            launch_rpm = min(s.idle_rpm + 1200.0, s.idle_rpm + 0.28 * (s.redline_rpm - s.idle_rpm))
            if wheel_rpm < launch_rpm:
                if self._throttle > 0.04:
                    # Progressive clutch slip from standstill so engine pulls smoothly instead of stalling
                    launch_slip = max(0.0, min(0.92, 1.0 - (wheel_rpm / max(300.0, launch_rpm))))
                else:
                    # Disengage clutch at near-stop when off gas so engine settles at idle cleanly
                    if self._speed_mps < 1.8:
                        launch_slip = 1.0 - (self._speed_mps / 1.8)
        clutch = max(clutch, launch_slip)
        self._clutch = clutch

        # Redline rev-limiter (Hard spark-cut BAP-BAP vs Soft Diesel Fuel-Rack Governor)
        self._limiter_cut = 0.0
        if self.rev_limiter_enabled and eff_throttle > 0.05:
            if s.soft_governor:
                # Smooth diesel fuel-rack governor tapers fuel over the top band without harsh stutter
                gov_band = max(55.0, (s.redline_rpm - s.idle_rpm) * 0.045)
                if self._rpm >= s.redline_rpm - gov_band:
                    over = (self._rpm - (s.redline_rpm - gov_band)) / gov_band
                    eff_throttle *= max(0.0, min(1.0, 1.0 - over))
            elif self._rpm >= s.redline_rpm - 25.0:
                self._limiter_phase = (self._limiter_phase + dt * s.limiter_hz) % 1.0
                if self._limiter_phase < 0.48:
                    # Active spark/fuel cut half-cycle (cuts engine torque & momentarily unloads driveline cleanly)
                    self._limiter_cut = 1.0
                    eff_throttle = 0.0
                    if self._limiter_phase < dt * s.limiter_hz * 1.2:
                        pop_energy = max(pop_energy, 0.55)
            else:
                self._limiter_phase = 0.0
        else:
            self._limiter_phase = 0.0

        # Compute engine torque and vehicle longitudinal acceleration
        eng_tq = self._engine_torque_nm(self._rpm, eff_throttle)
        coupling = max(0.0, min(1.0, 1.0 - clutch))

        # Aerodynamic drag + rolling resistance + foot brakes
        aero_n = 0.5 * 1.225 * s.drag_coeff_area * (self._speed_mps ** 2)
        roll_n = s.rolling_resist_n if self._speed_mps > 0.05 else 0.0
        brake_n = s.brake_force_n * self._brake if self._speed_mps > 0.02 else 0.0

        if self._gear > 0:
            total_ratio = s.gear_ratios[self._gear - 1] * s.final_drive
            drive_force_n = (eng_tq * total_ratio * 0.88 / max(0.15, s.tire_radius_m)) * coupling
            # Include small clutch-launch transfer torque while launching in 1st
            if launch_slip > 0.05 and self._gear == 1 and self._throttle > 0.04 and manual_clutch < 0.5 and not self._shift_active:
                launch_force = max(0.0, eng_tq) * total_ratio * 0.72 / max(0.15, s.tire_radius_m) * min(0.85, self._throttle)
                drive_force_n = max(drive_force_n, launch_force)
            # Effective inertial mass increases slightly in lower gears due to flywheel reflection
            eff_mass = s.mass_kg + s.flywheel_inertia * (total_ratio / max(0.15, s.tire_radius_m)) ** 2 * 0.25 * coupling
        else:
            drive_force_n = 0.0
            eff_mass = s.mass_kg

        net_force_n = drive_force_n - aero_n - roll_n - brake_n
        accel_mps2 = net_force_n / max(400.0, eff_mass)
        self._speed_mps = max(0.0, self._speed_mps + accel_mps2 * dt)

        # Recompute wheel RPM after speed update
        wheel_rpm = self._wheel_rpm_for_gear(self._gear)

        # Free-engine RPM dynamics (when clutched/neutral/shifting/launching)
        # Idle governor gently holds idle RPM with realistic small breathing lope
        self._idle_phase += dt * 2.0 * math.pi * 2.6
        idle_target = s.idle_rpm + 10.0 * math.sin(self._idle_phase) + 5.0 * math.sin(self._idle_phase * 2.37)

        if self._rpm < idle_target + 40.0 and eff_throttle < 0.12:
            # Proportional idle governor scaled to flywheel inertia so heavy diesels & light bikes both idle rock-solid
            idle_err = idle_target - self._rpm
            idle_tq = max(0.0, idle_err * (0.45 * max(0.20, s.flywheel_inertia / 0.22)))
        else:
            idle_tq = 0.0

        # Viscous drag & compression drag slow the flywheel naturally when off throttle
        free_tq = eng_tq + idle_tq
        # Scale angular acceleration: rad/s^2 -> RPM/s (* 60 / 2pi = 9.5493)
        free_drpm = (free_tq / max(0.08, s.flywheel_inertia)) * 9.5493 * 0.65
        free_rpm = self._rpm + free_drpm * dt

        # During upshift cut, gently pull RPM down toward target next-gear RPM so shift drop feels crisp
        if self._shift_active and self._shift_phase == "cut" and self._shift_dir > 0:
            target_next = max(s.idle_rpm, self._wheel_rpm_for_gear(self._shift_to_gear))
            pull = (target_next - free_rpm) * min(1.0, dt * 8.5)
            free_rpm += pull

        # Smooth spring-damper sync between free-engine RPM and wheel-coupled RPM (NO hard snap teleporting!)
        if self._gear > 0 and coupling > 0.01:
            sync_rate = 16.0 + 44.0 * (coupling ** 1.5)
            target_coupled = max(s.idle_rpm * 0.95, wheel_rpm)
            if self._limiter_cut > 0.5:
                # On active spark-cut pulse, allow natural rhythmic rev-limiter drop without fighting wheel_rpm
                target_coupled = min(target_coupled, s.redline_rpm - s.limiter_drop_rpm * 0.75)
                sync_rate = 22.0
            self._rpm = free_rpm + (target_coupled - free_rpm) * min(1.0, dt * sync_rate * coupling)
        else:
            self._rpm = free_rpm

        # Clamp RPM to safe bounds (allow slight overshoot up to redline + 40 before cut kicks it back)
        min_floor = s.idle_rpm * 0.85
        max_ceil = s.redline_rpm + (35.0 if self.rev_limiter_enabled else 400.0)
        self._rpm = float(max(min_floor, min(max_ceil, self._rpm)))

        # Compute realistic acoustic engine load [0..1]
        # High under WOT in gear; moderate during free-rev accel; low during off-throttle decel/shift-cut
        in_gear_factor = 0.65 + 0.35 * coupling
        target_load = max(0.0, min(1.0, (0.08 + 0.92 * eff_throttle) * in_gear_factor))
        if self._limiter_cut > 0.5:
            target_load = 0.05
        load_tau = 0.020 if target_load > self._load else 0.045
        self._load += (target_load - self._load) * min(1.0, dt / load_tau)

        return CarTelemetry(
            rpm=self._rpm,
            speed_mps=self._speed_mps,
            gear=self._gear,
            throttle=self._throttle,
            effective_throttle=eff_throttle,
            brake=self._brake,
            clutch=self._clutch,
            load=self._load,
            limiter_cut=self._limiter_cut,
            shift_active=self._shift_active,
            shift_direction=self._shift_dir,
            pop_energy=pop_energy,
        )
