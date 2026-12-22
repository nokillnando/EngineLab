"""Engine firing-frequency and RPM mathematical relationships."""

from __future__ import annotations


def firing_frequency_from_rpm(rpm: float, cylinders: int, strokes: int = 4) -> float:
    """Convert engine RPM to firing fundamental frequency in Hz.

    A 4-stroke engine completes 1 firing cycle per cylinder every 2 crank revolutions
    (revs_per_cycle = strokes / 2 = 2); a 2-stroke engine fires every revolution
    (revs_per_cycle = 1).

    f_firing = RPM * cylinders / (60 * (strokes / 2))
             = RPM * cylinders / (30 * strokes)

    Examples for 4-stroke engines:
      - 4 cylinders: f_firing = RPM / 30  (RPM = f_firing * 30)
      - 6 cylinders: f_firing = RPM / 20  (RPM = f_firing * 20)
      - 8 cylinders: f_firing = RPM / 15  (RPM = f_firing * 15)
    """
    if cylinders <= 0:
        raise ValueError("cylinders must be positive")
    if strokes not in (2, 4):
        raise ValueError("strokes must be 2 or 4")
    revs_per_cycle = float(strokes) / 2.0
    return float(rpm) * float(cylinders) / (60.0 * revs_per_cycle)


def rpm_from_firing_frequency(freq_hz: float, cylinders: int, strokes: int = 4) -> float:
    """Convert firing fundamental frequency in Hz to engine RPM.

    RPM = f_firing * 60 * (strokes / 2) / cylinders
    """
    if cylinders <= 0:
        raise ValueError("cylinders must be positive")
    if strokes not in (2, 4):
        raise ValueError("strokes must be 2 or 4")
    revs_per_cycle = float(strokes) / 2.0
    return float(freq_hz) * 60.0 * revs_per_cycle / float(cylinders)


def firing_period_seconds(rpm: float, cylinders: int, strokes: int = 4) -> float:
    """Return the duration in seconds of a single firing event at the given RPM."""
    f = firing_frequency_from_rpm(rpm, cylinders, strokes)
    if f <= 0.0:
        raise ValueError("RPM must be positive to compute firing period")
    return 1.0 / f


def rpm_bounds_to_freq_bounds(
    idle_rpm: float,
    redline_rpm: float,
    cylinders: int,
    strokes: int,
    min_freq_hz: float,
    max_freq_hz: float,
    sample_rate: int,
) -> tuple[float, float]:
    """Compute effective firing-frequency search bounds combining engine limits and user limits."""
    low_rpm = max(100.0, idle_rpm * 0.55)
    # Allow generous headroom above redline so V6/V8 recordings dropped on default 4-cyl
    # still track their firing ridge cleanly without hitting a hard ceiling!
    high_rpm = max(low_rpm + 200.0, redline_rpm * 1.45)
    f_low_engine = firing_frequency_from_rpm(low_rpm, cylinders, strokes)
    f_high_engine = firing_frequency_from_rpm(high_rpm, cylinders, strokes)

    f_min = max(5.0, min_freq_hz, f_low_engine)
    nyquist = sample_rate * 0.45
    f_max = min(nyquist, max_freq_hz, f_high_engine)
    if f_max <= f_min + 5.0:
        f_min = max(5.0, min(min_freq_hz, nyquist * 0.5))
        f_max = min(nyquist, max(max_freq_hz, f_min + 20.0))
    return float(f_min), float(f_max)
