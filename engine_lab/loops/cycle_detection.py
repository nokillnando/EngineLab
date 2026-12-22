"""Cycle period estimation and correlation-based loop boundary snapping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np

from ..analysis.rpm_math import firing_period_seconds


@dataclass
class CycleSnapCandidate:
    end_sample: int
    period_count: int
    correlation: float
    label: str


def _to_mono_1d(samples: np.ndarray) -> np.ndarray:
    if samples.ndim == 2:
        return np.mean(samples, axis=1, dtype=np.float32)
    return np.asarray(samples, dtype=np.float32)


def estimate_period_samples(
    samples: np.ndarray,
    sample_rate: int,
    rpm: float,
    cylinders: int = 4,
    strokes: int = 4,
) -> float:
    """Estimate the dominant repeating cycle period in samples near the firing period.

    Refines the theoretical firing period via local autocorrelation so the snap
    aligns with actual repeating waveform structure.
    """
    x = _to_mono_1d(samples)
    if rpm <= 0 or sample_rate <= 0:
        return float(max(64, sample_rate // 50))

    firing_p = firing_period_seconds(rpm, cylinders, strokes) * sample_rate
    if x.size < int(firing_p * 3):
        return float(firing_p)

    # Search autocorrelation around 1x firing period (+/- 15%)
    win_len = min(x.size, max(int(firing_p * 6), 2048))
    seg = x[:win_len] - float(np.mean(x[:win_len]))
    nfft = 1 << (2 * win_len - 1).bit_length()
    spec = np.fft.rfft(seg, n=nfft)
    ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[:win_len]
    if ac[0] <= 1e-12:
        return float(firing_p)
    ac = ac / ac[0]

    lo = max(8, int(round(firing_p * 0.85)))
    hi = min(win_len - 2, int(round(firing_p * 1.15)))
    if hi <= lo:
        return float(firing_p)

    best_lag = lo + int(np.argmax(ac[lo : hi + 1]))
    if ac[best_lag] > 0.25:
        return float(best_lag)
    return float(firing_p)


def find_best_correlated_end(
    samples: np.ndarray,
    start_idx: int,
    target_end_idx: int,
    search_radius: int,
    window_len: int = 512,
) -> tuple[int, float]:
    """Find an end index near target_end_idx whose following/local waveform best correlates with start_idx."""
    x = _to_mono_1d(samples)
    n = x.size
    win = max(64, min(int(window_len), (target_end_idx - start_idx) // 3, n // 4))
    if win < 32 or start_idx + win >= n:
        return target_end_idx, 0.0

    ref = x[start_idx : start_idx + win].astype(np.float64)
    ref = ref - np.mean(ref)
    ref_norm = float(np.linalg.norm(ref))
    if ref_norm < 1e-9:
        return target_end_idx, 0.0

    lo = max(start_idx + win * 2, target_end_idx - max(1, int(search_radius)))
    hi = min(n - win, target_end_idx + max(1, int(search_radius)))
    if hi <= lo:
        return max(start_idx + 16, min(n - 1, target_end_idx)), 0.0

    best_idx = target_end_idx
    best_corr = -2.0

    # Vectorized normalized correlation over the search window
    cand_block = x[lo : hi + win].astype(np.float64)
    n_cands = hi - lo + 1
    # Sliding dot product via numpy correlate
    dots = np.correlate(cand_block, ref, mode="valid")[:n_cands]
    # Sliding energy via cumsum
    csum = np.concatenate(([0.0], np.cumsum(cand_block)))
    csum2 = np.concatenate(([0.0], np.cumsum(cand_block * cand_block)))
    means = (csum[win : win + n_cands] - csum[:n_cands]) / win
    sq_sums = csum2[win : win + n_cands] - csum2[:n_cands] - win * means * means
    norms = np.sqrt(np.maximum(sq_sums, 1e-12))
    corrs = dots / (norms * ref_norm)

    rel_best = int(np.argmax(corrs))
    best_idx = lo + rel_best
    best_corr = float(np.clip(corrs[rel_best], -1.0, 1.0))
    return int(best_idx), best_corr


def suggest_cycle_snap_candidates(
    samples: np.ndarray,
    sample_rate: int,
    start_idx: int,
    current_end_idx: int,
    rpm: float,
    cylinders: int = 4,
    strokes: int = 4,
    max_candidates: int = 6,
) -> list[CycleSnapCandidate]:
    """Generate firing-period and correlation-matched end-boundary snap candidates."""
    x = _to_mono_1d(samples)
    n = x.size
    period = estimate_period_samples(x, sample_rate, rpm, cylinders, strokes)
    if period <= 4.0 or n <= start_idx + 64:
        return []

    win = max(64, min(int(round(period * 1.5)), 2048))
    cur_len = max(int(round(period * 2)), current_end_idx - start_idx)
    base_cycles = max(2, int(round(cur_len / period)))

    # Probe nearby integer cycle counts (including full-cycle 4-stroke multiples)
    cycle_offsets = sorted(
        set(
            [
                max(2, base_cycles - 2),
                max(2, base_cycles - 1),
                base_cycles,
                base_cycles + 1,
                base_cycles + 2,
                max(cylinders, int(round(base_cycles / max(1, cylinders))) * cylinders),
            ]
        )
    )

    candidates: list[CycleSnapCandidate] = []
    seen_ends: set[int] = set()
    search_rad = max(8, int(round(period * 0.2)))

    for cyc in cycle_offsets:
        est_end = start_idx + int(round(cyc * period))
        if est_end >= n - 16 or est_end <= start_idx + 32:
            continue
        refined_end, corr = find_best_correlated_end(
            x,
            start_idx=start_idx,
            target_end_idx=est_end,
            search_radius=search_rad,
            window_len=win,
        )
        if refined_end in seen_ends:
            continue
        seen_ends.add(refined_end)
        dur_ms = 1000.0 * (refined_end - start_idx) / sample_rate
        candidates.append(
            CycleSnapCandidate(
                end_sample=refined_end,
                period_count=cyc,
                correlation=corr,
                label=f"{cyc} cycles ({dur_ms:.1f} ms, corr {corr:.2f})",
            )
        )

    candidates.sort(key=lambda c: c.correlation, reverse=True)
    return candidates[:max_candidates]
