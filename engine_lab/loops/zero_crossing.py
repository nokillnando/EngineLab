"""Zero-crossing snapping with optional slope-direction matching."""

from __future__ import annotations

import numpy as np


def _to_mono_1d(samples: np.ndarray) -> np.ndarray:
    if samples.ndim == 2:
        return np.mean(samples, axis=1, dtype=np.float32)
    return np.asarray(samples, dtype=np.float32)


def find_nearest_zero_crossing(
    samples: np.ndarray,
    target_idx: int,
    search_radius: int = 256,
    slope_direction: int = 0,
) -> int:
    """Find the sample index closest to target_idx where the waveform crosses zero.

    slope_direction:
        +1 -> rising zero crossing (x[i-1] <= 0 and x[i] >= 0)
        -1 -> falling zero crossing (x[i-1] >= 0 and x[i] <= 0)
         0 -> any zero crossing
    """
    x = _to_mono_1d(samples)
    n = x.size
    if n < 2:
        return max(0, min(n - 1, int(target_idx)))

    target = max(1, min(n - 1, int(target_idx)))
    lo = max(1, target - max(1, int(search_radius)))
    hi = min(n - 1, target + max(1, int(search_radius)))

    prev = x[lo - 1 : hi]
    curr = x[lo : hi + 1]

    if slope_direction > 0:
        crossings = np.flatnonzero((prev <= 0.0) & (curr > 0.0)) + lo
    elif slope_direction < 0:
        crossings = np.flatnonzero((prev >= 0.0) & (curr < 0.0)) + lo
    else:
        crossings = np.flatnonzero(((prev <= 0.0) & (curr > 0.0)) | ((prev >= 0.0) & (curr < 0.0))) + lo

    if crossings.size == 0:
        # Fallback: minimum absolute amplitude in window
        sub = np.abs(x[lo : hi + 1])
        return int(lo + np.argmin(sub))

    nearest = crossings[int(np.argmin(np.abs(crossings - target)))]
    return int(nearest)


def snap_pair_to_zero_crossings(
    samples: np.ndarray,
    start_idx: int,
    end_idx: int,
    search_radius: int = 256,
) -> tuple[int, int]:
    """Snap both start and end loop markers to matching rising zero crossings."""
    s = find_nearest_zero_crossing(samples, start_idx, search_radius=search_radius, slope_direction=+1)
    e = find_nearest_zero_crossing(samples, end_idx, search_radius=search_radius, slope_direction=+1)
    if e <= s + 16:
        return start_idx, end_idx
    return s, e
