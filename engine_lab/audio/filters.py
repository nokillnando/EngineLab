"""Zero-phase, circularly-seamless audio conditioning filters (HPF, LPF, Presence/Crispness, Clarity, Exciter).

All filters operate with circular wrap-padding when `circular=True` so filtering an
extracted engine loop NEVER introduces a seam click or boundary discontinuity.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.signal import butter, sosfiltfilt


@dataclass
class AudioFilterSettings:
    enabled: bool = False
    highpass_hz: float = 20.0       # 20..400 Hz (<= 22 Hz = bypassed)
    lowpass_hz: float = 20000.0     # 1500..20000 Hz (>= 19500 Hz = bypassed)
    presence_db: float = 0.0        # -6..+12 dB high-shelf crispness at 2800 Hz
    clarity_db: float = 0.0         # -6..+12 dB mid-punch peaking EQ at 1400 Hz
    air_exciter: float = 0.0        # 0..1 gentle upper-harmonic de-muffle sheen

    def is_active(self) -> bool:
        if not self.enabled:
            return False
        return (
            self.highpass_hz > 22.0
            or self.lowpass_hz < 19500.0
            or abs(self.presence_db) > 0.15
            or abs(self.clarity_db) > 0.15
            or self.air_exciter > 0.01
        )


FILTER_PRESETS: dict[str, AudioFilterSettings] = {
    "off": AudioFilterSettings(enabled=False),
    "demuffle": AudioFilterSettings(
        enabled=True, highpass_hz=45.0, lowpass_hz=16500.0, presence_db=5.5, clarity_db=2.0, air_exciter=0.35
    ),
    "crisp_exhaust": AudioFilterSettings(
        enabled=True, highpass_hz=35.0, lowpass_hz=14500.0, presence_db=3.5, clarity_db=3.0, air_exciter=0.20
    ),
    "clean_hiss_rumble": AudioFilterSettings(
        enabled=True, highpass_hz=65.0, lowpass_hz=9500.0, presence_db=1.5, clarity_db=0.0, air_exciter=0.0
    ),
}


def _biquad_high_shelf_sos(fc: float, gain_db: float, sample_rate: int, q: float = 0.707) -> np.ndarray:
    """RBJ Audio EQ Cookbook high-shelf biquad returned as a single (1, 6) SOS section."""
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * max(20.0, min(fc, sample_rate * 0.45)) / float(sample_rate)
    cos_w = math.cos(w0)
    sin_w = math.sin(w0)
    alpha = sin_w / (2.0 * max(0.2, q))
    two_sqrt_a_alpha = 2.0 * math.sqrt(a_lin) * alpha

    b0 = a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cos_w + two_sqrt_a_alpha)
    b1 = -2.0 * a_lin * ((a_lin - 1.0) + (a_lin + 1.0) * cos_w)
    b2 = a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cos_w - two_sqrt_a_alpha)
    a0 = (a_lin + 1.0) - (a_lin - 1.0) * cos_w + two_sqrt_a_alpha
    a1 = 2.0 * ((a_lin - 1.0) - (a_lin + 1.0) * cos_w)
    a2 = (a_lin + 1.0) - (a_lin - 1.0) * cos_w - two_sqrt_a_alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _biquad_peaking_sos(fc: float, gain_db: float, sample_rate: int, q: float = 1.1) -> np.ndarray:
    """RBJ Audio EQ Cookbook peaking bell biquad returned as a single (1, 6) SOS section."""
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * max(20.0, min(fc, sample_rate * 0.45)) / float(sample_rate)
    cos_w = math.cos(w0)
    sin_w = math.sin(w0)
    alpha = sin_w / (2.0 * max(0.2, q))

    b0 = 1.0 + alpha * a_lin
    b1 = -2.0 * cos_w
    b2 = 1.0 - alpha * a_lin
    a0 = 1.0 + alpha / a_lin
    a1 = -2.0 * cos_w
    a2 = 1.0 - alpha / a_lin
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _filter_channel(
    x: np.ndarray,
    sample_rate: int,
    cfg: AudioFilterSettings,
    circular: bool = True,
) -> np.ndarray:
    n = x.size
    if n < 32:
        return x.copy()

    nyq = 0.5 * float(sample_rate)
    in_rms = float(np.sqrt(np.mean(x * x) + 1e-12))

    pad = min(2048, max(32, n // 2)) if circular else min(512, n // 4)
    if circular and pad > 0:
        work = np.concatenate((x[-pad:], x, x[:pad])).astype(np.float64, copy=False)
    else:
        work = x.astype(np.float64, copy=True)

    # 1. High-Pass Filter (cuts muddy rumble/wind/dyno floor boom)
    if cfg.highpass_hz > 22.0 and cfg.highpass_hz < nyq * 0.85:
        sos_hp = butter(2, cfg.highpass_hz / nyq, btype="highpass", output="sos")
        work = sosfiltfilt(sos_hp, work)

    # 2. Low-Pass Filter (tames harsh static/hiss)
    if cfg.lowpass_hz < min(19500.0, nyq * 0.96) and cfg.lowpass_hz > max(120.0, cfg.highpass_hz * 1.4):
        sos_lp = butter(2, cfg.lowpass_hz / nyq, btype="lowpass", output="sos")
        work = sosfiltfilt(sos_lp, work)

    # 3. Mid-Clarity / Bark Peaking Bell (1400 Hz)
    if abs(cfg.clarity_db) > 0.15 and 1400.0 < nyq * 0.85:
        # sosfiltfilt doubles gain, so apply half gain per pass for exact target dB!
        sos_mid = _biquad_peaking_sos(1400.0, cfg.clarity_db * 0.5, sample_rate, q=1.05)
        work = sosfiltfilt(sos_mid, work)

    # 4. Crispness / Presence High-Shelf (2800 Hz)
    if abs(cfg.presence_db) > 0.15 and 2800.0 < nyq * 0.85:
        sos_hs = _biquad_high_shelf_sos(2800.0, cfg.presence_db * 0.5, sample_rate, q=0.72)
        work = sosfiltfilt(sos_hs, work)

    y = work[pad : pad + n] if (circular and pad > 0) else work

    # 5. Subtle Harmonic Air / De-Muffle Exciter (generates crisp upper overtones for dull MP3/phone clips)
    exc = float(np.clip(cfg.air_exciter, 0.0, 1.0))
    if exc > 0.01 and nyq > 3200.0:
        w_exc = np.concatenate((y[-pad:], y, y[:pad])) if (circular and pad > 0) else y
        sos_bp = butter(2, [min(1200.0, nyq * 0.4) / nyq, min(5500.0, nyq * 0.85) / nyq], btype="bandpass", output="sos")
        mid_hi = sosfiltfilt(sos_bp, w_exc)
        # Asymmetric gentle saturation generates warm 2nd & 3rd upper harmonics (crispness without fizz)
        norm = float(np.sqrt(np.mean(mid_hi * mid_hi) + 1e-12))
        if norm > 1e-6:
            drv = mid_hi / norm
            harm = np.tanh(1.65 * drv + 0.25 * drv * drv) - drv
            sos_hp2 = butter(2, min(2600.0, nyq * 0.65) / nyq, btype="highpass", output="sos")
            sheen = sosfiltfilt(sos_hp2, harm * norm)
            if circular and pad > 0:
                sheen = sheen[pad : pad + n]
            y = y + (0.28 * exc) * sheen

    # Gentle loudness preservation + transparent ceiling so EQ boosts never clip!
    out_rms = float(np.sqrt(np.mean(y * y) + 1e-12))
    if out_rms > 1e-6 and in_rms > 1e-6:
        # Keep within +2 dB of original RMS while allowing subtle perceptual lift
        gain = float(np.clip(in_rms / out_rms, 0.65, 1.35))
        y = y * gain

    peak = float(np.max(np.abs(y))) if y.size > 0 else 0.0
    if peak > 0.98:
        knee = 0.90
        head = 0.085
        mag = np.abs(y)
        over = mag > knee
        if np.any(over):
            y = y.copy()
            y[over] = np.sign(y[over]) * (knee + head * np.tanh((mag[over] - knee) / head))

    return np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)


def apply_audio_filters(
    audio: np.ndarray,
    sample_rate: int,
    cfg: AudioFilterSettings | None,
    circular: bool = True,
) -> np.ndarray:
    """Apply HPF / LPF / Presence / Clarity / De-Muffle Exciter to 1D mono or 2D stereo float32 audio."""
    arr = np.asarray(audio, dtype=np.float32)
    if cfg is None or not cfg.is_active() or arr.size < 32 or sample_rate <= 0:
        return arr

    if arr.ndim == 1:
        return _filter_channel(arr.astype(np.float64), sample_rate, cfg, circular=circular).astype(np.float32)

    out_chs = [
        _filter_channel(arr[:, ch].astype(np.float64), sample_rate, cfg, circular=circular).astype(np.float32)
        for ch in range(arr.shape[1])
    ]
    return np.stack(out_chs, axis=1)
