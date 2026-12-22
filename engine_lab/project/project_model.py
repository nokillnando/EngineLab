"""Versioned data model for Red Fox Engine Lab.

Anticipates Phases 0-6 (recordings, RPM curves, sweep extraction, loops,
sample banks, simulator settings, and export presets) so project files remain
forward-compatible from the first release.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Optional
import uuid

import numpy as np

SCHEMA_VERSION = 1


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


@dataclass
class EngineConfig:
    cylinders: int = 4
    strokes: int = 4  # 4 for four-stroke, 2 for two-stroke
    firing_order: str = ""
    idle_rpm: float = 800.0
    redline_rpm: float = 7000.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EngineConfig":
        return cls(
            cylinders=int(data.get("cylinders", 4)),
            strokes=int(data.get("strokes", 4)),
            firing_order=str(data.get("firing_order", "")),
            idle_rpm=float(data.get("idle_rpm", 800.0)),
            redline_rpm=float(data.get("redline_rpm", 7000.0)),
        )


@dataclass
class SpectrogramSettings:
    fft_size: int = 4096
    hop_size: int = 512
    window: str = "hann"
    min_freq_hz: float = 20.0
    max_freq_hz: float = 2000.0
    dynamic_range_db: float = 80.0
    log_scale: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpectrogramSettings":
        return cls(
            fft_size=int(data.get("fft_size", 4096)),
            hop_size=int(data.get("hop_size", 512)),
            window=str(data.get("window", "hann")),
            min_freq_hz=float(data.get("min_freq_hz", 20.0)),
            max_freq_hz=float(data.get("max_freq_hz", 2000.0)),
            dynamic_range_db=float(data.get("dynamic_range_db", 80.0)),
            log_scale=bool(data.get("log_scale", True)),
        )


@dataclass
class RpmAnalysisSettings:
    fft_size: int = 4096
    hop_size: int = 512
    min_freq_hz: float = 15.0
    max_freq_hz: float = 1500.0
    smoothing_strength: float = 0.25
    peak_threshold_db: float = -45.0
    max_rpm_rate: float = 4500.0  # max RPM/second acceleration/deceleration
    harmonic_multiplier: float = 1.0
    tracking_direction: str = "bidirectional"  # forward, backward, bidirectional
    estimator_mode: str = "combined"  # combined, harmonic, spectral, autocorrelation

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RpmAnalysisSettings":
        return cls(
            fft_size=int(data.get("fft_size", 4096)),
            hop_size=int(data.get("hop_size", 512)),
            min_freq_hz=float(data.get("min_freq_hz", 15.0)),
            max_freq_hz=float(data.get("max_freq_hz", 1500.0)),
            smoothing_strength=float(data.get("smoothing_strength", 0.25)),
            peak_threshold_db=float(data.get("peak_threshold_db", -45.0)),
            max_rpm_rate=float(data.get("max_rpm_rate", 4500.0)),
            harmonic_multiplier=float(data.get("harmonic_multiplier", 1.0)),
            tracking_direction=str(data.get("tracking_direction", "bidirectional")),
            estimator_mode=str(data.get("estimator_mode", "combined")),
        )


@dataclass
class RpmPoint:
    time_seconds: float
    rpm: float
    confidence: float = 1.0
    source: str = "automatic"  # automatic, manual, ridge, interpolated

    def to_dict(self) -> dict[str, Any]:
        return {
            "time_seconds": float(self.time_seconds),
            "rpm": float(self.rpm),
            "confidence": float(self.confidence),
            "source": str(self.source),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RpmPoint":
        return cls(
            time_seconds=float(data["time_seconds"]),
            rpm=float(data["rpm"]),
            confidence=float(data.get("confidence", 1.0)),
            source=str(data.get("source", "automatic")),
        )


@dataclass
class LockedRegion:
    start_seconds: float
    end_seconds: float

    def contains(self, t: float) -> bool:
        lo, hi = min(self.start_seconds, self.end_seconds), max(self.start_seconds, self.end_seconds)
        return lo <= t <= hi

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_seconds": float(min(self.start_seconds, self.end_seconds)),
            "end_seconds": float(max(self.start_seconds, self.end_seconds)),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LockedRegion":
        return cls(
            start_seconds=float(data["start_seconds"]),
            end_seconds=float(data["end_seconds"]),
        )


@dataclass
class RpmCurve:
    points: list[RpmPoint] = field(default_factory=list)
    locked_regions: list[LockedRegion] = field(default_factory=list)

    def sort(self) -> None:
        self.points.sort(key=lambda p: p.time_seconds)

    def is_empty(self) -> bool:
        return len(self.points) == 0

    def is_locked(self, t: float) -> bool:
        return any(region.contains(t) for region in self.locked_regions)

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.points:
            empty = np.array([], dtype=np.float64)
            return empty, empty, empty
        self.sort()
        times = np.array([p.time_seconds for p in self.points], dtype=np.float64)
        rpms = np.array([p.rpm for p in self.points], dtype=np.float64)
        confs = np.array([p.confidence for p in self.points], dtype=np.float64)
        return times, rpms, confs

    def rpm_at(self, t: float | np.ndarray) -> float | np.ndarray:
        times, rpms, _ = self.arrays()
        if times.size == 0:
            if np.ndim(t) == 0:
                return 0.0
            return np.zeros_like(t, dtype=np.float64)
        res = np.interp(t, times, rpms)
        if np.ndim(t) == 0:
            return float(res)
        return res

    def confidence_at(self, t: float | np.ndarray) -> float | np.ndarray:
        times, _, confs = self.arrays()
        if times.size == 0:
            if np.ndim(t) == 0:
                return 0.0
            return np.zeros_like(t, dtype=np.float64)
        res = np.interp(t, times, confs)
        if np.ndim(t) == 0:
            return float(res)
        return res

    def rpm_range(self, min_confidence: float = 0.0) -> tuple[float, float]:
        if not self.points:
            return (0.0, 0.0)
        valid = [p.rpm for p in self.points if p.confidence >= min_confidence and p.rpm > 0]
        if not valid:
            valid = [p.rpm for p in self.points if p.rpm > 0]
        if not valid:
            return (0.0, 0.0)
        return (float(min(valid)), float(max(valid)))

    def copy(self) -> "RpmCurve":
        return RpmCurve.from_dict(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "points": [p.to_dict() for p in self.points],
            "locked_regions": [r.to_dict() for r in self.locked_regions],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RpmCurve":
        return cls(
            points=[RpmPoint.from_dict(p) for p in data.get("points", [])],
            locked_regions=[LockedRegion.from_dict(r) for r in data.get("locked_regions", [])],
        )


@dataclass
class SourceRecording:
    id: str
    name: str
    file_path: str
    file_hash: str = ""
    sample_rate: int = 48000
    channels: int = 1
    duration_seconds: float = 0.0
    subtype: str = "PCM_16"
    peak_linear: float = 0.0
    rms_linear: float = 0.0
    dc_offset: float = 0.0
    has_clipping: bool = False
    has_dc_offset: bool = False
    channel_mode: str = "mono"  # mono, left, right, stereo
    trim_start_seconds: float = 0.0
    trim_end_seconds: Optional[float] = None
    engine_config: EngineConfig = field(default_factory=EngineConfig)
    spectrogram_settings: SpectrogramSettings = field(default_factory=SpectrogramSettings)
    rpm_settings: RpmAnalysisSettings = field(default_factory=RpmAnalysisSettings)
    rpm_curve: RpmCurve = field(default_factory=RpmCurve)

    @property
    def effective_trim_end(self) -> float:
        if self.trim_end_seconds is None or self.trim_end_seconds <= self.trim_start_seconds:
            return self.duration_seconds
        return min(self.trim_end_seconds, self.duration_seconds)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "file_path": self.file_path,
            "file_hash": self.file_hash,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "duration_seconds": self.duration_seconds,
            "subtype": self.subtype,
            "peak_linear": self.peak_linear,
            "rms_linear": self.rms_linear,
            "dc_offset": self.dc_offset,
            "has_clipping": self.has_clipping,
            "has_dc_offset": self.has_dc_offset,
            "channel_mode": self.channel_mode,
            "trim_start_seconds": self.trim_start_seconds,
            "trim_end_seconds": self.trim_end_seconds,
            "engine_config": self.engine_config.to_dict(),
            "spectrogram_settings": self.spectrogram_settings.to_dict(),
            "rpm_settings": self.rpm_settings.to_dict(),
            "rpm_curve": self.rpm_curve.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SourceRecording":
        return cls(
            id=str(data.get("id", new_id("rec"))),
            name=str(data.get("name", "Recording")),
            file_path=str(data.get("file_path", "")),
            file_hash=str(data.get("file_hash", "")),
            sample_rate=int(data.get("sample_rate", 48000)),
            channels=int(data.get("channels", 1)),
            duration_seconds=float(data.get("duration_seconds", 0.0)),
            subtype=str(data.get("subtype", "PCM_16")),
            peak_linear=float(data.get("peak_linear", 0.0)),
            rms_linear=float(data.get("rms_linear", 0.0)),
            dc_offset=float(data.get("dc_offset", 0.0)),
            has_clipping=bool(data.get("has_clipping", False)),
            has_dc_offset=bool(data.get("has_dc_offset", False)),
            channel_mode=str(data.get("channel_mode", "mono")),
            trim_start_seconds=float(data.get("trim_start_seconds", 0.0)),
            trim_end_seconds=(
                float(data["trim_end_seconds"])
                if data.get("trim_end_seconds") is not None
                else None
            ),
            engine_config=EngineConfig.from_dict(data.get("engine_config", {})),
            spectrogram_settings=SpectrogramSettings.from_dict(data.get("spectrogram_settings", {})),
            rpm_settings=RpmAnalysisSettings.from_dict(data.get("rpm_settings", {})),
            rpm_curve=RpmCurve.from_dict(data.get("rpm_curve", {})),
        )


@dataclass
class TargetRpmConfig:
    mode: str = "range"  # range, custom, auto_count
    start_rpm: float = 1000.0
    end_rpm: float = 6500.0
    step_rpm: float = 500.0
    custom_targets: list[float] = field(default_factory=list)
    auto_count: int = 10
    include_idle: bool = True
    include_redline: bool = False
    clamp_to_detected: bool = True
    duration_mode: str = "fixed"  # fixed, cycles
    segment_duration_seconds: float = 0.8
    min_duration_seconds: float = 0.3
    max_duration_seconds: float = 3.0
    target_cycles: int = 24
    max_rpm_deviation: float = 150.0
    max_rpm_slope: float = 600.0
    min_confidence: float = 0.30
    search_window_seconds: float = 1.5
    max_alternatives: int = 3

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TargetRpmConfig":
        return cls(
            mode=str(data.get("mode", "range")),
            start_rpm=float(data.get("start_rpm", 1000.0)),
            end_rpm=float(data.get("end_rpm", 6500.0)),
            step_rpm=float(data.get("step_rpm", 500.0)),
            custom_targets=[float(x) for x in data.get("custom_targets", [])],
            auto_count=int(data.get("auto_count", 10)),
            include_idle=bool(data.get("include_idle", True)),
            include_redline=bool(data.get("include_redline", False)),
            clamp_to_detected=bool(data.get("clamp_to_detected", True)),
            duration_mode=str(data.get("duration_mode", "fixed")),
            segment_duration_seconds=float(data.get("segment_duration_seconds", 0.8)),
            min_duration_seconds=float(data.get("min_duration_seconds", 0.3)),
            max_duration_seconds=float(data.get("max_duration_seconds", 3.0)),
            target_cycles=int(data.get("target_cycles", 24)),
            max_rpm_deviation=float(data.get("max_rpm_deviation", 150.0)),
            max_rpm_slope=float(data.get("max_rpm_slope", 600.0)),
            min_confidence=float(data.get("min_confidence", 0.30)),
            search_window_seconds=float(data.get("search_window_seconds", 1.5)),
            max_alternatives=int(data.get("max_alternatives", 3)),
        )


@dataclass
class CandidateSegment:
    id: str
    recording_id: str
    target_rpm: float
    start_seconds: float
    end_seconds: float
    measured_rpm: float
    rpm_min: float
    rpm_max: float
    rpm_std: float
    rpm_slope: float
    confidence: float
    peak_linear: float
    rms_linear: float
    transient_penalty: float
    score: float
    status: str = "pending"  # pending, accepted, rejected
    rank: int = 0  # 0 = best candidate for this target

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.end_seconds - self.start_seconds)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CandidateSegment":
        return cls(
            id=str(data.get("id", new_id("cand"))),
            recording_id=str(data["recording_id"]),
            target_rpm=float(data["target_rpm"]),
            start_seconds=float(data["start_seconds"]),
            end_seconds=float(data["end_seconds"]),
            measured_rpm=float(data["measured_rpm"]),
            rpm_min=float(data.get("rpm_min", data["measured_rpm"])),
            rpm_max=float(data.get("rpm_max", data["measured_rpm"])),
            rpm_std=float(data.get("rpm_std", 0.0)),
            rpm_slope=float(data.get("rpm_slope", 0.0)),
            confidence=float(data.get("confidence", 0.0)),
            peak_linear=float(data.get("peak_linear", 0.0)),
            rms_linear=float(data.get("rms_linear", 0.0)),
            transient_penalty=float(data.get("transient_penalty", 0.0)),
            score=float(data.get("score", 0.0)),
            status=str(data.get("status", "pending")),
            rank=int(data.get("rank", 0)),
        )


@dataclass
class ExtractedSegment:
    id: str
    name: str
    recording_id: str
    target_rpm: float
    measured_rpm: float
    rpm_std: float
    confidence: float
    start_seconds: float
    end_seconds: float
    sample_rate: int
    channels: int = 1
    peak_linear: float = 0.0
    rms_linear: float = 0.0
    tags: list[str] = field(default_factory=lambda: ["steady"])

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.end_seconds - self.start_seconds)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExtractedSegment":
        return cls(
            id=str(data.get("id", new_id("seg"))),
            name=str(data.get("name", "Segment")),
            recording_id=str(data["recording_id"]),
            target_rpm=float(data["target_rpm"]),
            measured_rpm=float(data["measured_rpm"]),
            rpm_std=float(data.get("rpm_std", 0.0)),
            confidence=float(data.get("confidence", 1.0)),
            start_seconds=float(data["start_seconds"]),
            end_seconds=float(data["end_seconds"]),
            sample_rate=int(data.get("sample_rate", 48000)),
            channels=int(data.get("channels", 1)),
            peak_linear=float(data.get("peak_linear", 0.0)),
            rms_linear=float(data.get("rms_linear", 0.0)),
            tags=list(data.get("tags", ["steady"])),
        )


@dataclass
class CrossfadeSettings:
    length_ms: float = 0.0
    curve: str = "auto_seamless"  # auto_seamless, cosine, equal_power, linear, adjustable
    curve_exponent: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CrossfadeSettings":
        return cls(
            length_ms=float(data.get("length_ms", 0.0)),
            curve=str(data.get("curve", "auto_seamless")),
            curve_exponent=float(data.get("curve_exponent", 1.0)),
        )


@dataclass
class LoopDefinition:
    id: str
    name: str
    segment_id: str
    recording_id: str
    target_rpm: float
    measured_rpm: float
    loop_start_sample: int
    loop_end_sample: int
    rotation_offset_samples: int = 0
    crossfade: CrossfadeSettings = field(default_factory=CrossfadeSettings)
    duration_mode: str = "preserve"  # preserve, repeat_cycles, repeat_loop
    target_duration_seconds: float = 1.0
    gain_db: float = 0.0
    pan: float = 0.0  # -1.0 left .. +1.0 right
    pitch_cents: float = 0.0
    category: str = "On-load"  # Idle, On-load, Off-load, Steady, Exhaust, Intake, Mechanical
    pitch_flatten: bool = True
    level_envelope: bool = True
    source_center_seconds: float = 0.0
    source_start_seconds: float = 0.0
    source_end_seconds: float = 0.0
    loudness_mode: str = "none"  # none, rms, peak
    loudness_target_db: float = -18.0
    is_imported_steady: bool = False
    imported_file_path: str = ""
    tags: list[str] = field(default_factory=lambda: ["steady"])
    processing_history: list[str] = field(default_factory=list)
    mode: str = "resynthesis"  # resynthesis, granular, concatenative, harmonic, standard
    natural_drift: float = 0.0  # 0.0 .. 1.0
    noise_texture: float = 0.0  # 0.0 .. 1.0
    growl_amount: float = 0.0  # 0.0 .. 1.0 (optional extra combustion roughness & exhaust bark)
    source_measured_rpm: float = 0.0  # actual RPM of source slice (allows synthetic idle < sweep min)

    def copy(self) -> "LoopDefinition":
        return LoopDefinition.from_dict(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "segment_id": self.segment_id,
            "recording_id": self.recording_id,
            "target_rpm": self.target_rpm,
            "measured_rpm": self.measured_rpm,
            "loop_start_sample": int(self.loop_start_sample),
            "loop_end_sample": int(self.loop_end_sample),
            "rotation_offset_samples": int(self.rotation_offset_samples),
            "crossfade": self.crossfade.to_dict(),
            "duration_mode": self.duration_mode,
            "target_duration_seconds": self.target_duration_seconds,
            "gain_db": self.gain_db,
            "pan": self.pan,
            "pitch_cents": self.pitch_cents,
            "category": self.category,
            "pitch_flatten": self.pitch_flatten,
            "level_envelope": self.level_envelope,
            "source_center_seconds": self.source_center_seconds,
            "source_start_seconds": self.source_start_seconds,
            "source_end_seconds": self.source_end_seconds,
            "loudness_mode": self.loudness_mode,
            "loudness_target_db": self.loudness_target_db,
            "is_imported_steady": self.is_imported_steady,
            "imported_file_path": self.imported_file_path,
            "tags": list(self.tags),
            "processing_history": list(self.processing_history),
            "mode": self.mode,
            "natural_drift": self.natural_drift,
            "noise_texture": self.noise_texture,
            "growl_amount": self.growl_amount,
            "source_measured_rpm": self.source_measured_rpm,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LoopDefinition":
        return cls(
            id=str(data.get("id", new_id("loop"))),
            name=str(data.get("name", "Loop")),
            segment_id=str(data.get("segment_id", "")),
            recording_id=str(data.get("recording_id", "")),
            target_rpm=float(data.get("target_rpm", 1000.0)),
            measured_rpm=float(data.get("measured_rpm", 1000.0)),
            loop_start_sample=int(data.get("loop_start_sample", 0)),
            loop_end_sample=int(data.get("loop_end_sample", 0)),
            rotation_offset_samples=int(data.get("rotation_offset_samples", 0)),
            crossfade=CrossfadeSettings.from_dict(data.get("crossfade", {})),
            duration_mode=str(data.get("duration_mode", "preserve")),
            target_duration_seconds=float(data.get("target_duration_seconds", 1.0)),
            gain_db=float(data.get("gain_db", 0.0)),
            pan=float(data.get("pan", 0.0)),
            pitch_cents=float(data.get("pitch_cents", 0.0)),
            category=str(data.get("category", "On-load")),
            pitch_flatten=bool(data.get("pitch_flatten", True)),
            level_envelope=bool(data.get("level_envelope", True)),
            source_center_seconds=float(data.get("source_center_seconds", 0.0)),
            source_start_seconds=float(data.get("source_start_seconds", 0.0)),
            source_end_seconds=float(data.get("source_end_seconds", 0.0)),
            loudness_mode=str(data.get("loudness_mode", "none")),
            loudness_target_db=float(data.get("loudness_target_db", -18.0)),
            is_imported_steady=bool(data.get("is_imported_steady", False)),
            imported_file_path=str(data.get("imported_file_path", "")),
            tags=list(data.get("tags", ["steady"])),
            processing_history=list(data.get("processing_history", [])),
            mode=str(data.get("mode", "resynthesis")),
            natural_drift=float(data.get("natural_drift", 0.0)),
            noise_texture=float(data.get("noise_texture", 0.0)),
            growl_amount=float(data.get("growl_amount", 0.0)),
            source_measured_rpm=float(data.get("source_measured_rpm", 0.0)),
        )


@dataclass
class SampleBank:
    """Anticipates Phase 4 Sample Bank organization."""
    id: str = field(default_factory=lambda: new_id("bank"))
    name: str = "Base"
    loop_ids: list[str] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SampleBank":
        return cls(
            id=str(data.get("id", new_id("bank"))),
            name=str(data.get("name", "Base")),
            loop_ids=list(data.get("loop_ids", [])),
            notes=str(data.get("notes", "")),
        )


@dataclass
class SimulatorSettings:
    """Anticipates Phase 4 Engine Simulator."""
    master_volume_db: float = 0.0
    pitch_correction_enabled: bool = True
    max_pitch_cents: float = 600.0
    crossfade_enabled: bool = True
    blend_curve: str = "equal_power"
    ramp_start_rpm: float = 1000.0
    ramp_end_rpm: float = 6500.0
    ramp_duration_seconds: float = 5.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SimulatorSettings":
        return cls(
            master_volume_db=float(data.get("master_volume_db", 0.0)),
            pitch_correction_enabled=bool(data.get("pitch_correction_enabled", True)),
            max_pitch_cents=float(data.get("max_pitch_cents", 600.0)),
            crossfade_enabled=bool(data.get("crossfade_enabled", True)),
            blend_curve=str(data.get("blend_curve", "equal_power")),
            ramp_start_rpm=float(data.get("ramp_start_rpm", 1000.0)),
            ramp_end_rpm=float(data.get("ramp_end_rpm", 6500.0)),
            ramp_duration_seconds=float(data.get("ramp_duration_seconds", 5.0)),
        )


@dataclass
class ExportPreset:
    name: str = "Default WAV"
    audio_format: str = "wav_16"  # wav_16, wav_24, wav_float, ogg (Phase 5)
    sample_rate: int = 48000
    channels: int = 1  # 1 = mono, 2 = stereo
    filename_template: str = "{engine}_{rpm}.wav"
    ogg_quality: float = 0.7
    write_manifest: bool = True
    embed_loop_cues: bool = True  # Embed Source Engine/GMod cue + RIFF smpl loop markers in WAV
    export_volume: float = 1.0  # Master output volume multiplier applied on export (1.0 = 100%)
    overwrite_existing: bool = False
    output_directory: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExportPreset":
        return cls(
            name=str(data.get("name", "Default WAV")),
            audio_format=str(data.get("audio_format", "wav_16")),
            sample_rate=int(data.get("sample_rate", 48000)),
            channels=int(data.get("channels", 1)),
            filename_template=str(data.get("filename_template", "{engine}_{rpm}.wav")),
            ogg_quality=float(data.get("ogg_quality", 0.7)),
            write_manifest=bool(data.get("write_manifest", True)),
            embed_loop_cues=bool(data.get("embed_loop_cues", True)),
            export_volume=float(data.get("export_volume", 1.0)),
            overwrite_existing=bool(data.get("overwrite_existing", False)),
            output_directory=str(data.get("output_directory", "")),
        )


@dataclass
class Project:
    schema_version: int = SCHEMA_VERSION
    name: str = "Untitled Engine Project"
    engine_name: str = "RedFox_Engine"
    project_path: Optional[str] = None
    recordings: list[SourceRecording] = field(default_factory=list)
    active_recording_id: Optional[str] = None
    target_config: TargetRpmConfig = field(default_factory=TargetRpmConfig)
    candidates: list[CandidateSegment] = field(default_factory=list)
    extracted_segments: list[ExtractedSegment] = field(default_factory=list)
    loops: list[LoopDefinition] = field(default_factory=list)
    sweep_targets: list[dict[str, Any]] = field(default_factory=list)
    loop_filters: dict[str, dict[str, Any]] = field(default_factory=dict)
    sample_banks: list[SampleBank] = field(default_factory=lambda: [SampleBank(name="Base")])
    simulator_settings: SimulatorSettings = field(default_factory=SimulatorSettings)
    export_presets: list[ExportPreset] = field(default_factory=lambda: [ExportPreset()])

    def get_recording(self, recording_id: Optional[str] = None) -> Optional[SourceRecording]:
        target_id = recording_id or self.active_recording_id
        for rec in self.recordings:
            if rec.id == target_id:
                return rec
        return self.recordings[0] if self.recordings else None

    def get_segment(self, segment_id: str) -> Optional[ExtractedSegment]:
        for seg in self.extracted_segments:
            if seg.id == segment_id:
                return seg
        return None

    def get_loop(self, loop_id: str) -> Optional[LoopDefinition]:
        for lp in self.loops:
            if lp.id == loop_id:
                return lp
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "engine_name": self.engine_name,
            "recordings": [r.to_dict() for r in self.recordings],
            "active_recording_id": self.active_recording_id,
            "target_config": self.target_config.to_dict(),
            "candidates": [c.to_dict() for c in self.candidates],
            "extracted_segments": [s.to_dict() for s in self.extracted_segments],
            "loops": [lp.to_dict() for lp in self.loops],
            "sweep_targets": list(self.sweep_targets),
            "loop_filters": dict(self.loop_filters),
            "sample_banks": [b.to_dict() for b in self.sample_banks],
            "simulator_settings": self.simulator_settings.to_dict(),
            "export_presets": [p.to_dict() for p in self.export_presets],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], project_path: Optional[str] = None) -> "Project":
        banks = [SampleBank.from_dict(b) for b in data.get("sample_banks", [])]
        if not banks:
            banks = [SampleBank(name="Base")]
        presets = [ExportPreset.from_dict(p) for p in data.get("export_presets", [])]
        if not presets:
            presets = [ExportPreset()]
        return cls(
            schema_version=int(data.get("schema_version", SCHEMA_VERSION)),
            name=str(data.get("name", "Untitled Engine Project")),
            engine_name=str(data.get("engine_name", "RedFox_Engine")),
            project_path=project_path,
            recordings=[SourceRecording.from_dict(r) for r in data.get("recordings", [])],
            active_recording_id=data.get("active_recording_id"),
            target_config=TargetRpmConfig.from_dict(data.get("target_config", {})),
            candidates=[CandidateSegment.from_dict(c) for c in data.get("candidates", [])],
            extracted_segments=[ExtractedSegment.from_dict(s) for s in data.get("extracted_segments", [])],
            loops=[LoopDefinition.from_dict(lp) for lp in data.get("loops", [])],
            sweep_targets=list(data.get("sweep_targets", [])),
            loop_filters=dict(data.get("loop_filters", {})),
            sample_banks=banks,
            simulator_settings=SimulatorSettings.from_dict(data.get("simulator_settings", {})),
            export_presets=presets,
        )
