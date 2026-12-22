"""Machine-readable JSON export manifest with integer sample loop positions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

MANIFEST_FORMAT_VERSION = 1


def build_manifest_entry(
    sample_id: str,
    filename: str,
    target_rpm: float,
    measured_rpm: float,
    loop_start_sample: int,
    loop_end_sample: int,
    gain_db: float = 0.0,
    pitch_cents: float = 0.0,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "id": str(sample_id),
        "file": str(filename),
        "rpm": int(round(target_rpm)),
        "measured_rpm": round(float(measured_rpm), 2),
        "gain_db": round(float(gain_db), 3),
        "pitch_cents": round(float(pitch_cents), 2),
        "loop_start": int(loop_start_sample),
        "loop_end": int(loop_end_sample),
        "tags": list(tags or ["steady"]),
    }


def build_manifest(
    engine_name: str,
    bank_name: str,
    sample_rate: int,
    channels: int,
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a documented manifest dictionary sorted by RPM."""
    sorted_samples = sorted(samples, key=lambda s: (s.get("rpm", 0), s.get("file", "")))
    return {
        "format_version": MANIFEST_FORMAT_VERSION,
        "loop_position_units": "samples",
        "engine": str(engine_name),
        "bank": str(bank_name),
        "sample_rate": int(sample_rate),
        "channels": int(channels),
        "samples": sorted_samples,
    }


def write_manifest(manifest: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return target
