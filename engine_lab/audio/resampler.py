"""Audio resampling using polyphase filtering."""

from __future__ import annotations

import math
import numpy as np
from scipy.signal import resample_poly


def resample_audio(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1D (mono) or 2D (N, C) float audio cleanly without altering input."""
    if orig_sr == target_sr or samples.size == 0:
        return np.asarray(samples, dtype=np.float32).copy()

    orig_sr = int(orig_sr)
    target_sr = int(target_sr)
    g = math.gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g

    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        out = resample_poly(arr, up, down).astype(np.float32)
        return out

    channels = [resample_poly(arr[:, ch], up, down) for ch in range(arr.shape[1])]
    return np.stack(channels, axis=1).astype(np.float32)
