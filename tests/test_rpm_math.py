"""Tests for firing-frequency and RPM math conversions."""

import pytest

from engine_lab.analysis.rpm_math import (
    firing_frequency_from_rpm,
    firing_period_seconds,
    rpm_from_firing_frequency,
)


@pytest.mark.parametrize(
    "cyl,strokes,rpm,expected_hz",
    [
        (4, 4, 3000.0, 100.0),   # 4-cyl 4-stroke: RPM = f * 30
        (6, 4, 3000.0, 150.0),   # 6-cyl 4-stroke: RPM = f * 20
        (8, 4, 3000.0, 200.0),   # V8 4-stroke: RPM = f * 15
        (1, 2, 6000.0, 100.0),   # 1-cyl 2-stroke: RPM = f * 60
        (2, 2, 3000.0, 100.0),   # 2-cyl 2-stroke: RPM = f * 30
    ],
)
def test_rpm_firing_frequency_roundtrip(cyl, strokes, rpm, expected_hz):
    hz = firing_frequency_from_rpm(rpm, cyl, strokes)
    assert hz == pytest.approx(expected_hz, rel=1e-6)
    recovered = rpm_from_firing_frequency(hz, cyl, strokes)
    assert recovered == pytest.approx(rpm, rel=1e-6)
    period = firing_period_seconds(rpm, cyl, strokes)
    assert period == pytest.approx(1.0 / expected_hz, rel=1e-6)


def test_invalid_engine_params():
    with pytest.raises(ValueError):
        firing_frequency_from_rpm(1000.0, 0, 4)
    with pytest.raises(ValueError):
        firing_frequency_from_rpm(1000.0, 4, 3)
