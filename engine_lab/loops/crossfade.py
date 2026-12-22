"""Crossfade curve generation and overlap seam crossfading for granular engine loops."""

from __future__ import annotations

import numpy as np


def generate_crossfade_gains(
    n_samples: int,
    curve: str = "equal_power",
    exponent: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (fade_in, fade_out) float32 gain curves of length n_samples in [0, 1]."""
    n = int(n_samples)
    if n <= 0:
        empty = np.array([], dtype=np.float32)
        return empty, empty
    if n == 1:
        return np.array([0.5], dtype=np.float32), np.array([0.5], dtype=np.float32)

    t = np.linspace(0.0, 1.0, n, dtype=np.float64)

    if curve == "linear":
        fade_in = t
        fade_out = 1.0 - t
    elif curve == "cosine":
        fade_in = 0.5 * (1.0 - np.cos(np.pi * t))
        fade_out = 0.5 * (1.0 + np.cos(np.pi * t))
    elif curve == "adjustable":
        p = float(np.clip(exponent, 0.1, 5.0))
        fade_in = np.power(t, p)
        fade_out = np.power(1.0 - t, p)
    else:
        # equal_power
        fade_in = np.sin(0.5 * np.pi * t)
        fade_out = np.cos(0.5 * np.pi * t)

    return fade_in.astype(np.float32), fade_out.astype(np.float32)


def apply_loop_crossfade(
    segment_audio: np.ndarray,
    loop_start: int,
    loop_end: int,
    crossfade_samples: int,
    curve: str = "equal_power",
    exponent: float = 1.0,
) -> np.ndarray:
    """Extract [loop_start:loop_end] and crossfade its loop seam seamlessly.

    Prefers blending audio immediately preceding `loop_start` into the loop tail
    (preserving exact loop duration and phase alignment). If not enough pre-start
    audio exists, blends post-end audio into the loop head, or falls back to
    internal fold-overlap if no outside margin is available.
    """
    arr = np.asarray(segment_audio, dtype=np.float32)
    n_total = arr.shape[0]
    s = max(0, min(n_total - 1, int(loop_start)))
    e = max(s + 1, min(n_total, int(loop_end)))
    loop_len = e - s

    out = arr[s:e].copy()
    xf = max(0, min(int(crossfade_samples), loop_len // 2))
    if xf <= 1:
        return out

    fade_in, fade_out = generate_crossfade_gains(xf, curve=curve, exponent=exponent)
    if out.ndim == 2:
        fade_in = fade_in[:, None]
        fade_out = fade_out[:, None]

    # Case 1: Enough source audio BEFORE loop_start -> blend pre-start into loop tail
    # At the seam (end of loop -> start of loop), pre-start flows directly into loop_start!
    if s >= xf:
        pre = arr[s - xf : s]
        out[-xf:] = out[-xf:] * fade_out + pre * fade_in
        return out

    # Case 2: Enough source audio AFTER loop_end -> blend post-end into loop head
    if n_total - e >= xf:
        post = arr[e : e + xf]
        out[:xf] = post * fade_out + out[:xf] * fade_in
        return out

    # Case 3: Split available margins or internal fold when segment has tight bounds
    pre_avail = min(s, xf)
    post_avail = min(n_total - e, xf)
    if pre_avail >= post_avail and pre_avail > 1:
        fi, fo = generate_crossfade_gains(pre_avail, curve=curve, exponent=exponent)
        if out.ndim == 2:
            fi, fo = fi[:, None], fo[:, None]
        out[-pre_avail:] = out[-pre_avail:] * fo + arr[s - pre_avail : s] * fi
        return out
    if post_avail > 1:
        fi, fo = generate_crossfade_gains(post_avail, curve=curve, exponent=exponent)
        if out.ndim == 2:
            fi, fo = fi[:, None], fo[:, None]
        out[:post_avail] = arr[e : e + post_avail] * fo + out[:post_avail] * fi
        return out

    # Internal fold fallback (reduces length by xf if zero margin exists)
    if loop_len > xf * 2:
        head = out[:xf]
        tail = out[-xf:]
        body = out[xf:-xf]
        blended = tail * fade_out + head * fade_in
        return np.concatenate([blended, body], axis=0)

    return out
