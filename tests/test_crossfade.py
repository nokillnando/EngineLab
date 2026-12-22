"""Tests for crossfade gain curves and seam overlap blending."""

import numpy as np
import pytest

from engine_lab.loops.crossfade import apply_loop_crossfade, generate_crossfade_gains


@pytest.mark.parametrize("curve", ["linear", "equal_power", "cosine", "adjustable"])
def test_crossfade_gain_endpoints_and_bounds(curve):
    fi, fo = generate_crossfade_gains(256, curve=curve, exponent=1.5)
    assert fi.size == 256
    assert fo.size == 256
    assert fi[0] == pytest.approx(0.0, abs=1e-5)
    assert fi[-1] == pytest.approx(1.0, abs=1e-5)
    assert fo[0] == pytest.approx(1.0, abs=1e-5)
    assert fo[-1] == pytest.approx(0.0, abs=1e-5)
    assert np.all((fi >= -1e-6) & (fi <= 1.0 + 1e-6))
    assert np.all((fo >= -1e-6) & (fo <= 1.0 + 1e-6))

    if curve == "equal_power":
        power = fi * fi + fo * fo
        assert np.allclose(power, 1.0, atol=1e-5)
    elif curve in ("linear", "cosine"):
        assert np.allclose(fi + fo, 1.0, atol=1e-5)


def test_apply_loop_crossfade_preserves_length_and_smooths_seam():
    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr
    # Pure periodic 100 Hz sine wave -> period = 480 samples
    sig = (0.7 * np.sin(2.0 * np.pi * 100.0 * t)).astype(np.float32)

    # Deliberately choose a slightly off-phase end boundary so raw seam jumps
    s = 2000
    e = 2000 + 480 * 20 + 120
    out = apply_loop_crossfade(sig, s, e, crossfade_samples=512, curve="linear")

    assert out.shape[0] == e - s
    assert np.all(np.isfinite(out))
    # Crossfade pulls the tail end smoothly toward pre-start (which directly precedes sig[s])
    raw_jump = abs(float(sig[e - 1]) - float(sig[s]))
    blended_jump = abs(float(out[-1]) - float(out[0]))
    assert blended_jump < raw_jump * 0.25


def test_apply_loop_crossfade_stereo():
    stereo = np.random.default_rng(1).normal(0.0, 0.2, size=(10000, 2)).astype(np.float32)
    out = apply_loop_crossfade(stereo, 1000, 8000, crossfade_samples=400, curve="cosine")
    assert out.shape == (7000, 2)
    assert np.all(np.isfinite(out))
