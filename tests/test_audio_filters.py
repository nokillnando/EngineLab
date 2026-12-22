"""Tests for circular-safe zero-phase audio conditioning filters (HPF, LPF, Presence, Clarity, Exciter)."""

import numpy as np

from engine_lab.audio.filters import AudioFilterSettings, FILTER_PRESETS, apply_audio_filters
from engine_lab.loops.seam_metrics import compute_seam_metrics
from tests.synth_audio import synthesize_engine_audio


def test_filters_preserve_circular_loop_seamlessness():
    sr = 44100
    # Exact periodic 2000 RPM 4-cyl loop (exact integer number of cycles)
    n_cyc = 15
    period = 120.0 * sr / 2000.0  # 2646.0 samples exact
    n_samples = int(round(n_cyc * period))
    t = np.arange(n_samples, dtype=np.float64) / sr
    # Rich multi-harmonic loop with low rumble + mid bark + upper air
    f0 = 1.0 / (period / sr)
    sig = sum((1.0 / k) * np.sin(2.0 * np.pi * k * f0 * t) for k in range(1, 25))
    sig = (0.3 * sig / np.max(np.abs(sig))).astype(np.float32)

    for name, cfg in FILTER_PRESETS.items():
        out = apply_audio_filters(sig, sr, cfg, circular=True)
        assert out.shape == sig.shape
        assert np.all(np.isfinite(out))
        assert float(np.max(np.abs(out))) <= 0.99
        m = compute_seam_metrics(out, sr, period_samples=period)
        assert m.cross_seam_correlation > 0.98, f"Preset {name} broke seam correlation: {m.cross_seam_correlation}"
        assert not m.click_warning, f"Preset {name} caused seam click warning"


def test_hpf_lpf_and_demuffle_presence_spectral_effect():
    sr = 44100
    n = sr
    rng = np.random.default_rng(123)
    noise = (0.25 * rng.standard_normal(n)).astype(np.float32)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)

    def _band_energy(x, lo, hi):
        P = np.abs(np.fft.rfft(x)) ** 2
        return float(np.sum(P[(freqs >= lo) & (freqs <= hi)]))

    # High-pass 200 Hz should strongly attenuate 30..100 Hz rumble
    hpf_out = apply_audio_filters(noise, sr, AudioFilterSettings(enabled=True, highpass_hz=220.0), circular=True)
    assert _band_energy(hpf_out, 30, 100) < _band_energy(noise, 30, 100) * 0.10

    # Low-pass 3000 Hz should strongly attenuate 8000..15000 Hz hiss
    lpf_out = apply_audio_filters(noise, sr, AudioFilterSettings(enabled=True, lowpass_hz=3000.0), circular=True)
    assert _band_energy(lpf_out, 8000, 15000) < _band_energy(noise, 8000, 15000) * 0.05

    # De-Muffle preset should lift upper-mid/presence energy (3000..10000 Hz) relative to low-mid (200..800 Hz)
    muffled = apply_audio_filters(noise, sr, AudioFilterSettings(enabled=True, lowpass_hz=2200.0), circular=True)
    crisp = apply_audio_filters(muffled, sr, FILTER_PRESETS["demuffle"], circular=True)
    ratio_before = _band_energy(muffled, 3000, 10000) / (_band_energy(muffled, 200, 800) + 1e-12)
    ratio_after = _band_energy(crisp, 3000, 10000) / (_band_energy(crisp, 200, 800) + 1e-12)
    assert ratio_after > ratio_before * 2.0
