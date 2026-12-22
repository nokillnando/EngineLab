"""Real-time Engine & Car Simulator DSP: cubic resampling, RPM-locked blending, load dynamics, and car physics."""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
from typing import Optional
import numpy as np

from ..audio.loudness import db_to_linear
from .car_physics import CAR_PRESETS, CarPhysicsEngine, CarSpec, CarTelemetry

try:
    import sounddevice as sd
except Exception:  # pragma: no cover
    sd = None


@dataclass
class SimSampleSlot:
    loop_id: str
    name: str
    rpm: float
    audio: np.ndarray  # float32 (N, 2) stereo
    sample_rate: int
    gain_db: float = 0.0
    pitch_trim_cents: float = 0.0
    muted: bool = False
    solo: bool = False
    category: str = "On-load"  # "Idle" | "On-load" | "Off-load"


def blend_weights(w: float, curve: str = "equal_power") -> tuple[float, float]:
    """Compute (gain_a, gain_b) for normalized position w in [0, 1] between adjacent RPM loops."""
    u = float(np.clip(w, 0.0, 1.0))
    if curve == "linear":
        return 1.0 - u, u
    if curve == "cosine":
        gb = 0.5 * (1.0 - np.cos(np.pi * u))
        return 1.0 - gb, gb
    # equal_power (default for crossfading two different RPM loops)
    return float(np.cos(0.5 * np.pi * u)), float(np.sin(0.5 * np.pi * u))


def pitch_ratio_for_rpm(
    target_rpm: float,
    sample_rpm: float,
    enabled: bool = True,
    max_cents: float = 1200.0,
    trim_cents: float = 0.0,
) -> float:
    """Compute playback speed ratio to pitch-correct a sample from sample_rpm to target_rpm."""
    if not enabled or sample_rpm <= 0 or target_rpm <= 0:
        return float(2.0 ** (trim_cents / 1200.0))
    cents = 1200.0 * float(np.log2(max(target_rpm, 10.0) / float(sample_rpm))) + trim_cents
    cents = float(np.clip(cents, -abs(max_cents), abs(max_cents)))
    return float(2.0 ** (cents / 1200.0))


def _pitch_ratio_array(
    target_rpms: np.ndarray,
    sample_rpm: float,
    enabled: bool,
    max_cents: float,
    trim_cents: float,
) -> np.ndarray:
    """Vectorized per-sample pitch ratio calculation."""
    if not enabled or sample_rpm <= 0.0:
        return np.full(target_rpms.shape, float(2.0 ** (trim_cents / 1200.0)), dtype=np.float64)
    safe_r = np.maximum(target_rpms, 10.0)
    cents = 1200.0 * np.log2(safe_r / float(sample_rpm)) + trim_cents
    np.clip(cents, -abs(max_cents), abs(max_cents), out=cents)
    return np.power(2.0, cents / 1200.0)


def _read_cubic_loop(buf: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Vectorized 4-point Catmull-Rom cubic Hermite interpolation over a seamless circular loop."""
    n = buf.shape[0]
    i0 = np.floor(indices).astype(np.int64) % n
    t = (indices - np.floor(indices)).astype(np.float32)[:, None]
    im1 = (i0 - 1) % n
    i1 = (i0 + 1) % n
    i2 = (i0 + 2) % n

    y0 = buf[im1]
    y1 = buf[i0]
    y2 = buf[i1]
    y3 = buf[i2]

    t2 = t * t
    t3 = t2 * t
    # Catmull-Rom spline: crisp highs, zero staircase aliasing, exact pass-through at sample points
    return 0.5 * (
        (2.0 * y1)
        + (-y0 + y2) * t
        + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * t2
        + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * t3
    )


class EngineSimulatorAudio:
    """Real-time multi-loop Engine & Car Simulator running cleanly on the audio thread."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self._lock = threading.Lock()
        self._stream = None
        self._sample_rate = int(sample_rate)
        self._slots: list[SimSampleSlot] = []
        self._phases: list[float] = []
        self._prev_gains: list[float] = []
        self._running: bool = False

        # Operating mode: "car" (drivetrain physics + throttle/gears) or "dyno" (direct RPM slider/ramp)
        self._mode: str = "car"
        self._car = CarPhysicsEngine(CAR_PRESETS["jdm_6spd"])
        self._telemetry = CarTelemetry()

        self._current_rpm: float = 1500.0
        self._smoothed_rpm: float = 1500.0
        self._master_gain: float = 1.0
        self._idle_gain_db: float = -3.0
        self._redline_gain_db: float = 1.5
        self._pitch_enabled: bool = True
        self._crossfade_enabled: bool = True
        self._blend_curve: str = "equal_power"
        self._max_pitch_cents: float = 1400.0

        # Acoustic car-realism parameters
        self._load_dynamics: float = 0.80  # 0..1 off-throttle unloading & WOT punch
        self._exhaust_pops: float = 0.45  # 0..1 shift-cut & overrun decel pop level
        self._lp_state_1 = np.zeros(2, dtype=np.float32)
        self._lp_state_2 = np.zeros(2, dtype=np.float32)
        self._cut_env: float = 1.0

        # Exhaust pop resonator state (band-passed damped exhaust thump/crackle)
        self._pop_env: float = 0.0
        self._pop_bp_1: float = 0.0
        self._pop_bp_2: float = 0.0
        self._pop_rng: int = 0x1234ABCD

        # Automatic ramp state (for Dyno mode)
        self._ramp_active: bool = False
        self._ramp_start_rpm: float = 1500.0
        self._ramp_end_rpm: float = 6500.0
        self._ramp_duration_s: float = 4.0
        self._ramp_elapsed_s: float = 0.0
        self._ramp_loop: bool = True
        self._ramp_direction: int = 1  # +1 up, -1 down

        self._peak: float = 0.0
        self._rms: float = 0.0
        self._last_error: str = ""

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def mode(self) -> str:
        with self._lock:
            return self._mode

    @property
    def current_rpm(self) -> float:
        with self._lock:
            return self._current_rpm

    @property
    def telemetry(self) -> CarTelemetry:
        with self._lock:
            return CarTelemetry(**self._telemetry.__dict__)

    @property
    def meter_levels(self) -> tuple[float, float]:
        with self._lock:
            return self._peak, self._rms

    @property
    def last_error(self) -> str:
        return self._last_error

    @staticmethod
    def _to_stereo(audio: np.ndarray) -> np.ndarray:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim == 1:
            return np.column_stack((arr, arr)).astype(np.float32)
        if arr.shape[1] == 1:
            return np.column_stack((arr[:, 0], arr[:, 0])).astype(np.float32)
        return np.ascontiguousarray(arr[:, :2], dtype=np.float32)

    def load_slots(
        self,
        slots: list[SimSampleSlot],
        sample_rate: int,
        idle_rpm: float | None = None,
        redline_rpm: float | None = None,
    ) -> None:
        sorted_slots = sorted(slots, key=lambda s: s.rpm)
        for s in sorted_slots:
            s.audio = self._to_stereo(s.audio)
        sr_changed = False
        with self._lock:
            sr_changed = self._sample_rate != int(sample_rate)
            self._sample_rate = int(sample_rate)
            self._slots = sorted_slots
            self._phases = [0.0 for _ in sorted_slots]
            self._prev_gains = [0.0 for _ in sorted_slots]
            if sorted_slots:
                lo = idle_rpm if idle_rpm is not None else max(450.0, min(1100.0, sorted_slots[0].rpm * 0.85))
                hi = redline_rpm if redline_rpm is not None else max(lo + 900.0, sorted_slots[-1].rpm * 1.08)
                self._car.set_rpm_bounds(lo, hi)
                if not self._running:
                    self._current_rpm = lo
                    self._smoothed_rpm = lo
                    self._car.reset(gear=1)
        if sr_changed and self._stream is not None:
            was = self._running
            self._close_stream()
            if was:
                self._open_and_start()

    def set_mode(self, mode: str) -> None:
        with self._lock:
            m = "car" if str(mode).lower() == "car" else "dyno"
            if m != self._mode:
                self._mode = m
                if m == "car":
                    self._ramp_active = False
                    self._smoothed_rpm = self._car._rpm
                    self._current_rpm = self._car._rpm
                else:
                    self._smoothed_rpm = self._current_rpm

    def set_car_preset(self, preset_key: str, keep_rpm_range: bool = True) -> None:
        spec = CAR_PRESETS.get(preset_key)
        if spec is None:
            return
        with self._lock:
            self._car.set_spec(spec, keep_rpm_range=keep_rpm_range)

    def get_car_spec(self):
        from .car_physics import CarSpec
        with self._lock:
            return CarSpec(**self._car.spec.__dict__)

    def set_car_spec(self, spec, keep_rpm_range: bool = False) -> None:
        with self._lock:
            self._car.set_spec(spec, keep_rpm_range=keep_rpm_range)

    def set_car_rpm_bounds(self, idle_rpm: float, redline_rpm: float) -> None:
        with self._lock:
            self._car.set_rpm_bounds(idle_rpm, redline_rpm)

    def set_car_transmission(self, auto: bool, rev_limiter: bool = True) -> None:
        with self._lock:
            self._car.auto_transmission = bool(auto)
            self._car.rev_limiter_enabled = bool(rev_limiter)

    def set_car_inputs(
        self,
        throttle: float | None = None,
        brake: float | None = None,
        clutch: bool | None = None,
    ) -> None:
        with self._lock:
            self._car.set_inputs(throttle=throttle, brake=brake, clutch=clutch)

    def shift_up(self) -> bool:
        with self._lock:
            return self._car.shift_up()

    def shift_down(self) -> bool:
        with self._lock:
            return self._car.shift_down()

    def set_gear(self, gear: int) -> None:
        with self._lock:
            self._car.set_gear(gear)

    def reset_car(self, gear: int = 1) -> None:
        with self._lock:
            self._car.reset(gear=gear)
            self._current_rpm = self._car._rpm
            self._smoothed_rpm = self._car._rpm

    def set_acoustic_realism(self, load_dynamics: float, exhaust_pops: float) -> None:
        with self._lock:
            self._load_dynamics = float(np.clip(load_dynamics, 0.0, 1.0))
            self._exhaust_pops = float(np.clip(exhaust_pops, 0.0, 1.0))

    def set_rpm(self, rpm: float) -> None:
        with self._lock:
            self._current_rpm = float(max(100.0, rpm))
            if not self._running:
                self._smoothed_rpm = self._current_rpm

    def set_master_volume_db(self, db: float) -> None:
        with self._lock:
            self._master_gain = float(db_to_linear(db))

    def set_master_gain_linear(self, gain: float) -> None:
        with self._lock:
            self._master_gain = float(max(0.0, min(2.5, gain)))

    def set_volume_curve(self, idle_gain_db: float, redline_gain_db: float) -> None:
        with self._lock:
            self._idle_gain_db = float(idle_gain_db)
            self._redline_gain_db = float(redline_gain_db)

    def set_options(
        self,
        pitch_enabled: bool = True,
        crossfade_enabled: bool = True,
        blend_curve: str = "equal_power",
        max_pitch_cents: float = 1400.0,
    ) -> None:
        with self._lock:
            self._pitch_enabled = bool(pitch_enabled)
            self._crossfade_enabled = bool(crossfade_enabled)
            self._blend_curve = str(blend_curve)
            self._max_pitch_cents = float(max_pitch_cents)

    def start_ramp(self, start_rpm: float, end_rpm: float, duration_s: float, loop: bool = True) -> None:
        with self._lock:
            self._mode = "dyno"
            self._ramp_start_rpm = float(start_rpm)
            self._ramp_end_rpm = float(end_rpm)
            self._ramp_duration_s = max(0.3, float(duration_s))
            self._ramp_elapsed_s = 0.0
            self._ramp_loop = bool(loop)
            self._ramp_direction = 1
            self._current_rpm = float(start_rpm)
            self._smoothed_rpm = float(start_rpm)
            self._ramp_active = True

    def stop_ramp(self) -> None:
        with self._lock:
            self._ramp_active = False

    def start(self) -> bool:
        with self._lock:
            if not self._slots:
                return False
            self._running = True
            self._lp_state_1.fill(0.0)
            self._lp_state_2.fill(0.0)
            self._cut_env = 1.0
            self._pop_env = 0.0
            self._pop_bp_1 = 0.0
            self._pop_bp_2 = 0.0
        return self._open_and_start()

    def stop(self) -> None:
        with self._lock:
            self._running = False
            self._ramp_active = False
            self._car.set_inputs(throttle=0.0, brake=0.0, clutch=False)
            self._peak = 0.0
            self._rms = 0.0

    def close(self) -> None:
        self.stop()
        self._close_stream()

    def _compute_bank_gains(self, idxs: list[int], rpm: float) -> dict[int, float]:
        """Compute active loop gains for a single RPM-sorted bank of slot indices."""
        if not idxs:
            return {}
        rpms = [self._slots[i].rpm for i in idxs]
        if len(idxs) == 1 or rpm <= rpms[0]:
            return {idxs[0]: 1.0}
        if rpm >= rpms[-1]:
            return {idxs[-1]: 1.0}
        hi_pos = 1
        while hi_pos < len(rpms) - 1 and rpms[hi_pos] < rpm:
            hi_pos += 1
        lo_pos = hi_pos - 1
        idx_a = idxs[lo_pos]
        idx_b = idxs[hi_pos]
        w = (rpm - rpms[lo_pos]) / max(1.0, rpms[hi_pos] - rpms[lo_pos])
        if self._crossfade_enabled:
            ga, gb = blend_weights(w, self._blend_curve)
            return {idx_a: ga, idx_b: gb}
        return {idx_a if w < 0.5 else idx_b: 1.0}

    def _render_exhaust_pop_subblock(self, n_sub: int, sr: float, pop_trigger: float) -> np.ndarray:
        """Synthesize a crisp, band-limited exhaust shift/overrun pop transient."""
        if pop_trigger > 0.0 and self._exhaust_pops > 0.01:
            self._pop_env = max(self._pop_env, min(1.0, pop_trigger * self._exhaust_pops))
        if self._pop_env < 1e-4:
            self._pop_env = 0.0
            return np.zeros(n_sub, dtype=np.float32)

        # Exponential burst decay (~22 ms punchy exhaust bark/crackle)
        decay = math.exp(-1.0 / max(1.0, sr * 0.020))
        out = np.empty(n_sub, dtype=np.float32)
        env = self._pop_env
        bp1 = self._pop_bp_1
        bp2 = self._pop_bp_2
        rng = self._pop_rng
        # Band-pass coefficients (~140 Hz..480 Hz resonant exhaust chamber)
        a_lp = min(0.85, 2.0 * math.pi * 420.0 / sr)
        a_hp = min(0.85, 2.0 * math.pi * 95.0 / sr)
        for k in range(n_sub):
            rng = (1664525 * rng + 1013904223) & 0xFFFFFFFF
            white = ((rng >> 8) / 8388608.0) - 1.0
            # Soft-clipped thump burst
            bp1 += a_lp * (white - bp1)
            bp2 += a_hp * (bp1 - bp2)
            pop_s = (bp1 - bp2) * env * 1.45
            out[k] = math.tanh(pop_s) * 0.52
            env *= decay
        self._pop_env = env
        self._pop_bp_1 = bp1
        self._pop_bp_2 = bp2
        self._pop_rng = rng
        return out

    def _apply_two_pole_lp(self, block: np.ndarray, cutoff_hz: float, sr: float) -> np.ndarray:
        """Smooth cascade one-pole lowpass (zero overshoot, warm exhaust muffling on off-throttle)."""
        if cutoff_hz >= sr * 0.42:
            # Nearly wide-open: keep filter state tracking signal gently so re-closing is click-free
            self._lp_state_1 = block[-1].copy()
            self._lp_state_2 = block[-1].copy()
            return block
        alpha = float(1.0 - math.exp(-2.0 * math.pi * max(120.0, cutoff_hz) / max(1000.0, sr)))
        s1 = self._lp_state_1
        s2 = self._lp_state_2
        out = np.empty_like(block)
        # Sub-block is small (<= 64 samples), so direct recurrence is ultra-fast and click-free
        for k in range(block.shape[0]):
            s1 = s1 + alpha * (block[k] - s1)
            s2 = s2 + alpha * (s1 - s2)
            out[k] = s2
        self._lp_state_1 = s1
        self._lp_state_2 = s2
        return out

    def render_block(self, frames: int) -> np.ndarray:
        """Render `frames` stereo float32 samples with sub-block physics and cubic resampling."""
        out = np.zeros((frames, 2), dtype=np.float32)
        with self._lock:
            if not self._slots or frames <= 0:
                return out

            sr = float(max(1, self._sample_rate))
            any_solo = any(s.solo for s in self._slots)
            active_idxs = [
                i for i, s in enumerate(self._slots)
                if s.audio.shape[0] > 8 and (s.solo if any_solo else not s.muted)
            ]
            if not active_idxs:
                return out

            # Split into On-load (incl. Idle) and Off-load banks if both exist!
            off_idxs = [i for i in active_idxs if "off" in self._slots[i].category.lower()]
            on_idxs = [i for i in active_idxs if i not in off_idxs]
            has_dual_load = bool(on_idxs and off_idxs)
            if not on_idxs:
                on_idxs = active_idxs

            all_rpms = [self._slots[i].rpm for i in active_idxs]
            rpm_lo_ref = all_rpms[0]
            rpm_hi_ref = all_rpms[-1]

            # Process in 64-sample (~1.4 ms) sub-blocks for crisp shifts, rev limiter, and zero stepping!
            sub_size = 64
            pos = 0
            while pos < frames:
                n_sub = min(sub_size, frames - pos)
                dt_sub = n_sub / sr
                rpm_start = self._smoothed_rpm

                if self._mode == "car":
                    tel = self._car.step(dt_sub)
                    # Gentle 8 ms anti-jitter slew keeps tachometer needle & audio pitch silky smooth
                    alpha_c = min(1.0, dt_sub / 0.008)
                    rpm_end = rpm_start + (tel.rpm - rpm_start) * alpha_c
                    tel.rpm = rpm_end
                    self._telemetry = tel
                    self._current_rpm = rpm_end
                    load_val = tel.load
                    limiter_cut = tel.limiter_cut
                    pop_trig = tel.pop_energy
                else:
                    if self._ramp_active:
                        self._ramp_elapsed_s += dt_sub
                        u = self._ramp_elapsed_s / self._ramp_duration_s
                        if u >= 1.0:
                            if self._ramp_loop:
                                self._ramp_elapsed_s = 0.0
                                self._ramp_direction *= -1
                                u = 0.0
                            else:
                                u = 1.0
                                self._ramp_active = False
                        if self._ramp_direction > 0:
                            self._current_rpm = self._ramp_start_rpm + u * (self._ramp_end_rpm - self._ramp_start_rpm)
                        else:
                            self._current_rpm = self._ramp_end_rpm - u * (self._ramp_end_rpm - self._ramp_start_rpm)
                    # Smooth dyno slider tracking (~12 ms slew kills zipper stepping)
                    alpha_r = min(1.0, dt_sub / 0.012)
                    rpm_end = rpm_start + (self._current_rpm - rpm_start) * alpha_r
                    load_val = 1.0
                    limiter_cut = 0.0
                    pop_trig = 0.0

                self._smoothed_rpm = rpm_end
                rpm_arr = np.linspace(rpm_start, rpm_end, n_sub, dtype=np.float64)
                rpm_mid = 0.5 * (rpm_start + rpm_end)

                # Compute target gain per slot for this sub-block
                target_gains = [0.0] * len(self._slots)
                if has_dual_load:
                    w_on, w_off = blend_weights(1.0 - load_val, "equal_power")
                    for idx, g in self._compute_bank_gains(on_idxs, rpm_mid).items():
                        target_gains[idx] += g * w_on
                    for idx, g in self._compute_bank_gains(off_idxs, rpm_mid).items():
                        target_gains[idx] += g * w_off
                else:
                    for idx, g in self._compute_bank_gains(on_idxs, rpm_mid).items():
                        target_gains[idx] = g

                sub_buf = np.zeros((n_sub, 2), dtype=np.float32)

                for slot_idx in active_idxs:
                    g0 = self._prev_gains[slot_idx]
                    g1 = target_gains[slot_idx]
                    self._prev_gains[slot_idx] = g1
                    if g0 <= 1e-5 and g1 <= 1e-5:
                        continue

                    slot = self._slots[slot_idx]
                    buf = slot.audio
                    n = buf.shape[0]
                    sr_scale = slot.sample_rate / sr
                    ratios = _pitch_ratio_array(
                        rpm_arr,
                        slot.rpm,
                        enabled=self._pitch_enabled,
                        max_cents=self._max_pitch_cents,
                        trim_cents=slot.pitch_trim_cents,
                    )
                    speeds = ratios * sr_scale
                    phase0 = self._phases[slot_idx]
                    # Per-sample cumulative phase eliminates pitch staircase completely!
                    rel_steps = np.cumsum(speeds) - speeds[0]
                    indices = (phase0 + rel_steps) % n
                    chunk = _read_cubic_loop(buf, indices)

                    slot_lin = float(db_to_linear(slot.gain_db))
                    if abs(g1 - g0) > 1e-5:
                        gain_ramp = np.linspace(g0 * slot_lin, g1 * slot_lin, n_sub, dtype=np.float32)[:, None]
                        sub_buf += chunk * gain_ramp
                    else:
                        sub_buf += chunk * float(g1 * slot_lin)

                    self._phases[slot_idx] = float((phase0 + float(np.sum(speeds))) % n)

                # RPM-dependent volume curve (Idle gain -> Redline gain)
                if len(all_rpms) >= 2 and (abs(self._idle_gain_db) > 1e-3 or abs(self._redline_gain_db) > 1e-3):
                    t_vol = float(np.clip((rpm_mid - rpm_lo_ref) / max(1.0, rpm_hi_ref - rpm_lo_ref), 0.0, 1.0))
                    curve_db = self._idle_gain_db + t_vol * (self._redline_gain_db - self._idle_gain_db)
                    curve_lin = float(db_to_linear(curve_db))
                else:
                    curve_lin = 1.0

                # Acoustic car load shaping (dynamic filter + unload volume + WOT warmth + rev-limiter cut)
                if self._mode == "car" and self._load_dynamics > 1e-3:
                    ld = self._load_dynamics
                    # Off-throttle lowpass closes gently (less aggressively if user already has Off-load loops)
                    if not has_dual_load:
                        min_cut = 1150.0 + 0.25 * rpm_mid
                        max_cut = min(sr * 0.44, 19000.0)
                        open_frac = float(np.clip(load_val ** 0.85, 0.0, 1.0))
                        # Exponential cutoff sweep sounds natural to human ears
                        cutoff = min_cut * ((max_cut / max(min_cut, 200.0)) ** (1.0 - ld * (1.0 - open_frac)))
                        sub_buf = self._apply_two_pole_lp(sub_buf, cutoff, sr)

                    # Off-throttle volume drops naturally (-6.5 dB coasting -> 0 dB WOT)
                    load_db = -6.5 * ld * (1.0 - load_val)
                    load_lin = float(db_to_linear(load_db))

                    # Subtle WOT combustion grit/warmth when flooring the throttle
                    drive = 1.0 + 0.55 * ld * (load_val ** 1.5)
                    if drive > 1.03:
                        norm_d = 1.0 / math.tanh(drive)
                        sub_buf = (np.tanh(sub_buf * drive) * norm_d).astype(np.float32)

                    # Rev-limiter ignition cut envelope (snappy 4 ms attack/release)
                    target_cut = 0.22 if limiter_cut > 0.5 else 1.0
                    c_start = self._cut_env
                    c_end = c_start + (target_cut - c_start) * min(1.0, dt_sub / 0.004)
                    self._cut_env = c_end
                    if abs(c_end - c_start) > 1e-4:
                        cut_ramp = np.linspace(c_start, c_end, n_sub, dtype=np.float32)[:, None]
                        sub_buf *= cut_ramp * (curve_lin * load_lin)
                    else:
                        sub_buf *= float(c_end * curve_lin * load_lin)

                    # Layer subtle shift-cut / overrun decel exhaust pop
                    if self._exhaust_pops > 0.01 and (pop_trig > 0.0 or self._pop_env > 1e-4):
                        pop_mono = self._render_exhaust_pop_subblock(n_sub, sr, pop_trig)
                        sub_buf[:, 0] += pop_mono
                        sub_buf[:, 1] += pop_mono
                else:
                    sub_buf *= curve_lin

                out[pos:pos + n_sub] = sub_buf
                pos += n_sub

            out *= self._master_gain
            # Transparent soft ceiling above 0.90 so shifts/pops never hard-clip harshly
            peak_raw = float(np.max(np.abs(out))) if out.size else 0.0
            if peak_raw > 0.90:
                over = np.abs(out) > 0.90
                out[over] = np.sign(out[over]) * (0.90 + 0.095 * np.tanh((np.abs(out[over]) - 0.90) / 0.10))
            np.clip(out, -1.0, 1.0, out=out)
            self._peak = max(float(np.max(np.abs(out))), self._peak * 0.75)
            self._rms = float(np.sqrt(np.mean(out * out)))
            return out

    def _callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        if not self._running:
            outdata.fill(0.0)
            return
        outdata[:] = self.render_block(frames)

    def _open_and_start(self) -> bool:
        if sd is None:
            self._last_error = "sounddevice unavailable"
            return False
        if self._stream is not None:
            if not self._stream.active:
                self._stream.start()
            return True
        try:
            self._stream = sd.OutputStream(
                samplerate=self._sample_rate,
                channels=2,
                dtype="float32",
                blocksize=512,
                callback=self._callback,
            )
            self._stream.start()
            self._last_error = ""
            return True
        except Exception as exc:  # pragma: no cover
            self._last_error = str(exc)
            self._stream = None
            self._running = False
            return False

    def _close_stream(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
