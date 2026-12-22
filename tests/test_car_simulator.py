"""Unit tests for the Car Drivetrain Physics Engine and upgraded Car/Engine Simulator DSP."""

import numpy as np

from engine_lab.simulator.car_physics import CAR_PRESETS, CarPhysicsEngine
from engine_lab.simulator.engine_simulator import EngineSimulatorAudio, SimSampleSlot
from tests.synth_audio import synthesize_engine_audio


def _make_test_slots(sr: int = 44100, include_offload: bool = False) -> list[SimSampleSlot]:
    slots: list[SimSampleSlot] = []
    for rpm in (1200.0, 3000.0, 5000.0, 7000.0):
        audio, _, _ = synthesize_engine_audio(
            rpm_fn=lambda t, r=rpm: np.full_like(t, r),
            duration_seconds=0.6,
            sample_rate=sr,
            cylinders=6,
            strokes=4,
            noise_level=0.01,
        )
        slots.append(
            SimSampleSlot(
                loop_id=f"on_{int(rpm)}",
                name=f"test_{int(rpm)}rpm",
                rpm=rpm,
                audio=audio,
                sample_rate=sr,
                category="On-load",
            )
        )
        if include_offload:
            slots.append(
                SimSampleSlot(
                    loop_id=f"off_{int(rpm)}",
                    name=f"test_{int(rpm)}rpm_off",
                    rpm=rpm,
                    audio=(audio * 0.65).astype(np.float32),
                    sample_rate=sr,
                    category="Off-load",
                )
            )
    return slots


def test_car_acceleration_auto_upshift_and_rpm_drop():
    car = CarPhysicsEngine(CAR_PRESETS["jdm_6spd"])
    car.auto_transmission = True
    car.set_inputs(throttle=1.0, brake=0.0, clutch=False)

    gears_seen = set()
    max_speed_kmh = 0.0
    saw_shift_drop = False
    prev_rpm = car._rpm
    prev_gear = 1

    # Simulate 8 seconds of full-throttle acceleration at 1 kHz
    for _ in range(8000):
        tel = car.step(0.001)
        gears_seen.add(tel.gear)
        max_speed_kmh = max(max_speed_kmh, tel.speed_kmh)
        if tel.gear > prev_gear and tel.rpm < prev_rpm - 500.0:
            saw_shift_drop = True
        if not tel.shift_active:
            prev_rpm = tel.rpm
            prev_gear = tel.gear

    assert max_speed_kmh > 130.0
    assert 1 in gears_seen and 2 in gears_seen and 3 in gears_seen
    assert saw_shift_drop


def test_car_manual_rev_limiter_and_downshift_blip():
    car = CarPhysicsEngine(CAR_PRESETS["drift_rev"])
    car.auto_transmission = False
    car.rev_limiter_enabled = True
    car.set_gear(1)
    car.set_inputs(throttle=1.0)

    limiter_hits = 0
    for _ in range(4000):
        tel = car.step(0.001)
        if tel.limiter_cut > 0.5:
            limiter_hits += 1
    assert limiter_hits > 50, "Holding 1st gear at WOT in manual mode should bounce off rev limiter"

    # Shift to 2nd, accelerate a bit, lift off, then downshift -> should trigger rev-match blip
    assert car.shift_up()
    for _ in range(1200):
        car.step(0.001)
    assert car._gear == 2

    car.set_inputs(throttle=0.0, brake=0.9)
    for _ in range(1400):
        car.step(0.001)

    pre_down_rpm = car._rpm
    assert car.shift_down()
    peak_blip_rpm = pre_down_rpm
    for _ in range(400):
        tel = car.step(0.001)
        peak_blip_rpm = max(peak_blip_rpm, tel.rpm)
    assert car._gear == 1
    assert peak_blip_rpm > pre_down_rpm + 250.0


def test_car_neutral_free_rev_and_decel_pops():
    car = CarPhysicsEngine(CAR_PRESETS["jdm_6spd"])
    car.set_gear(0)
    car.set_inputs(throttle=1.0)
    for _ in range(700):
        car.step(0.001)
    peak_rpm = car._rpm
    assert peak_rpm > 5000.0
    assert car._speed_mps < 0.01  # neutral should not move the car

    # Snap off throttle -> RPM drops smoothly toward idle and generates overrun pop triggers
    car.set_inputs(throttle=0.0)
    pops = 0
    for _ in range(1500):
        tel = car.step(0.001)
        if tel.pop_energy > 0.0:
            pops += 1
    assert car._rpm < peak_rpm - 2000.0
    assert pops >= 1


def test_simulator_dsp_car_mode_and_dual_load_rendering():
    sr = 44100
    sim = EngineSimulatorAudio(sr)
    sim.load_slots(_make_test_slots(sr, include_offload=False), sr, idle_rpm=850.0, redline_rpm=7400.0)
    sim.set_mode("car")
    sim.set_acoustic_realism(load_dynamics=0.85, exhaust_pops=0.5)

    # Full-throttle pull vs off-throttle coasting should produce noticeably different loudness & spectrum
    sim.set_car_inputs(throttle=1.0, brake=0.0, clutch=False)
    wot_blocks = [sim.render_block(512) for _ in range(180)]
    wot_audio = np.concatenate(wot_blocks, axis=0)
    assert wot_audio.shape == (180 * 512, 2)
    assert np.all(np.isfinite(wot_audio))
    assert float(np.max(np.abs(wot_audio))) <= 1.0
    wot_rms = float(np.sqrt(np.mean(wot_audio[-20000:] ** 2)))
    assert wot_rms > 0.05

    # Lift off throttle -> engine unloads (RMS drops cleanly without NaN or hard-clip spikes)
    sim.set_car_inputs(throttle=0.0, brake=0.2, clutch=False)
    coast_blocks = [sim.render_block(512) for _ in range(90)]
    coast_audio = np.concatenate(coast_blocks, axis=0)
    assert np.all(np.isfinite(coast_audio))
    coast_rms = float(np.sqrt(np.mean(coast_audio[-20000:] ** 2)))
    assert coast_rms < wot_rms * 0.85

    # Verify dual-bank On-load + Off-load mode also renders cleanly
    sim.load_slots(_make_test_slots(sr, include_offload=True), sr, idle_rpm=850.0, redline_rpm=7400.0)
    sim.set_car_inputs(throttle=0.8)
    dual_out = sim.render_block(1024)
    assert dual_out.shape == (1024, 2)
    assert np.all(np.isfinite(dual_out))
    assert float(np.sqrt(np.mean(dual_out ** 2))) > 0.02


def test_heavy_duty_diesel_presets_and_soft_governor():
    # Verify Detroit 2-stroke 13-speed & Semi 10-speed launch and auto-upshift out of 1st crawler gear
    for key in ("detroit_2stroke_13spd", "heavy_diesel_10spd"):
        truck = CarPhysicsEngine(CAR_PRESETS[key])
        truck.auto_transmission = True
        truck.set_inputs(throttle=1.0, brake=0.0, clutch=False)
        gears_seen = set()
        for _ in range(12000):
            tel = truck.step(0.001)
            gears_seen.add(tel.gear)
        assert 1 in gears_seen and 2 in gears_seen and 3 in gears_seen, f"{key} failed to upshift: {gears_seen}"

    # Verify soft diesel governor holds redline smoothly without ignition cut or exhaust pops
    detroit = CarPhysicsEngine(CAR_PRESETS["detroit_2stroke_13spd"])
    detroit.auto_transmission = False
    detroit.rev_limiter_enabled = True
    detroit.set_gear(0)
    detroit.set_inputs(throttle=1.0)
    cut_hits = 0
    pops = 0
    for _ in range(3000):
        tel = detroit.step(0.001)
        if tel.limiter_cut > 0.5:
            cut_hits += 1
        if tel.pop_energy > 0.0:
            pops += 1
    assert cut_hits == 0, "Soft diesel governor should hold redline smoothly without spark-cut stutter"
    assert pops == 0, "Soft diesel governor should not emit gasoline exhaust pops"
    assert detroit._rpm <= detroit.spec.redline_rpm + 20.0
    assert detroit._rpm >= detroit.spec.redline_rpm - 120.0


def test_steady_crossing_preferred_on_multi_rev_clip():
    from engine_lab.extraction.targets import find_best_crossing_time
    from engine_lab.project.project_model import RpmCurve, RpmPoint

    # Build a synthetic multi-rev curve hitting 1850 RPM twice:
    # t=1.0s: violent fast spike (+3000 RPM/s), t=4.0s: clean steady hold (0 RPM/s)
    ts = np.linspace(0.0, 6.0, 241)
    rpms = np.full_like(ts, 900.0)
    for i, t in enumerate(ts):
        if 0.6 <= t <= 1.4:
            rpms[i] = 900.0 + 3000.0 * (t - 0.6)  # crosses 1850 around t=0.92s very steeply
        elif 1.4 < t <= 2.0:
            rpms[i] = 3300.0 - 4000.0 * (t - 1.4)
        elif 3.4 <= t <= 4.6:
            rpms[i] = 1850.0  # clean steady hold!
    curve = RpmCurve(points=[RpmPoint(float(t), float(r), 0.9, "auto") for t, r in zip(ts, rpms)])
    best_t = find_best_crossing_time(curve, 1850.0)
    assert 3.4 <= best_t <= 4.6, f"Expected steady hold [3.4..4.6s], got {best_t:.2f}s"


def test_no_gear_ping_pong_or_rpm_jitter_across_all_presets():
    """Verify auto transmission never rapidly ping-pongs between two gears at partial/full throttle,
    and heavy diesels hold idle smoothly without bouncing against the RPM floor."""
    for key, spec in CAR_PRESETS.items():
        # 1. Idle stability (2 seconds off throttle -> RPM stays right near spec.idle_rpm)
        car = CarPhysicsEngine(spec)
        car.set_inputs(throttle=0.0, brake=0.0, clutch=False)
        rpms_idle = [car.step(0.001).rpm for _ in range(2000)]
        assert abs(float(np.mean(rpms_idle[-500:])) - spec.idle_rpm) < 40.0, f"{key} idle drifted: {np.mean(rpms_idle[-500:])}"

        # 2. Partial (45%) and Full (100%) throttle pulls -> zero upshift/downshift ping-pong!
        for th in (0.45, 1.0):
            car = CarPhysicsEngine(spec)
            car.auto_transmission = True
            car.set_inputs(throttle=th, brake=0.0, clutch=False)
            gear_changes: list[tuple[int, int]] = []
            prev_g = 1
            for ms in range(8000):
                tel = car.step(0.001)
                if tel.gear != prev_g:
                    gear_changes.append((ms, tel.gear))
                    prev_g = tel.gear
            # Verify gears only increase during constant positive throttle (never ping-ponging down!)
            gears_seq = [g for _, g in gear_changes]
            assert gears_seq == sorted(gears_seq), f"{key} @ {int(th*100)}% throttle ping-ponged gears: {gear_changes}"
