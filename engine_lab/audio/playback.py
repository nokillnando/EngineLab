"""Real-time audio playback engine for inspection, loop audition, seam preview, and A/B switching."""

from __future__ import annotations

import threading
from typing import Optional
import numpy as np

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - headless fallback
    sd = None


class AudioPlaybackEngine:
    """Thread-safe audio playback engine running outside the GUI thread.

    Supports normal playback, loop-region playback, altered-speed inspection,
    seam wraparound audition, and instant A/B buffer swapping.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stream = None
        self._buffer: np.ndarray = np.zeros((0, 2), dtype=np.float32)
        self._sample_rate: int = 48000
        self._playhead: float = 0.0  # fractional sample index
        self._playing: bool = False
        self._loop_enabled: bool = False
        self._loop_start: int = 0
        self._loop_end: int = 0
        self._speed: float = 1.0
        self._gain: float = 1.0
        self._peak_meter: float = 0.0
        self._rms_meter: float = 0.0
        self._last_error: str = ""

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def speed(self) -> float:
        return self._speed

    @property
    def is_altered_speed(self) -> bool:
        return abs(self._speed - 1.0) > 1e-3

    @property
    def position_seconds(self) -> float:
        with self._lock:
            if self._sample_rate <= 0:
                return 0.0
            return self._playhead / float(self._sample_rate)

    @property
    def duration_seconds(self) -> float:
        with self._lock:
            if self._sample_rate <= 0:
                return 0.0
            return self._buffer.shape[0] / float(self._sample_rate)

    @property
    def meter_levels(self) -> tuple[float, float]:
        with self._lock:
            return self._peak_meter, self._rms_meter

    @property
    def last_error(self) -> str:
        return self._last_error

    @staticmethod
    def _to_stereo(samples: np.ndarray) -> np.ndarray:
        arr = np.asarray(samples, dtype=np.float32)
        if arr.size == 0:
            return np.zeros((0, 2), dtype=np.float32)
        if arr.ndim == 1:
            return np.column_stack((arr, arr)).astype(np.float32, copy=False)
        if arr.shape[1] == 1:
            return np.column_stack((arr[:, 0], arr[:, 0])).astype(np.float32, copy=False)
        return np.ascontiguousarray(arr[:, :2], dtype=np.float32)

    def load_buffer(
        self,
        samples: np.ndarray,
        sample_rate: int,
        loop: bool = False,
        loop_start: int = 0,
        loop_end: Optional[int] = None,
        preserve_position: bool = False,
    ) -> None:
        stereo = self._to_stereo(samples)
        n = stereo.shape[0]
        l_start = max(0, min(n, int(loop_start)))
        l_end = n if loop_end is None else max(l_start, min(n, int(loop_end)))
        sr_changed = False

        with self._lock:
            sr_changed = self._sample_rate != int(sample_rate)
            self._buffer = stereo
            self._sample_rate = int(sample_rate)
            self._loop_enabled = bool(loop)
            self._loop_start = l_start
            self._loop_end = l_end
            if preserve_position and n > 0:
                if self._loop_enabled and l_end > l_start:
                    span = l_end - l_start
                    self._playhead = float(l_start + (int(self._playhead - l_start) % span))
                else:
                    self._playhead = min(self._playhead, float(max(0, n - 1)))
            else:
                self._playhead = float(l_start if loop else 0)

        if sr_changed and self._stream is not None:
            was_playing = self._playing
            self._close_stream()
            if was_playing:
                self._open_and_start_stream()

    def set_loop(self, enabled: bool, start_sample: Optional[int] = None, end_sample: Optional[int] = None) -> None:
        with self._lock:
            n = self._buffer.shape[0]
            self._loop_enabled = bool(enabled)
            if start_sample is not None:
                self._loop_start = max(0, min(n, int(start_sample)))
            if end_sample is not None:
                self._loop_end = max(self._loop_start, min(n, int(end_sample)))

    def set_speed(self, speed: float) -> None:
        with self._lock:
            self._speed = float(np.clip(speed, 0.25, 2.0))

    def set_gain(self, gain_linear: float) -> None:
        with self._lock:
            self._gain = float(np.clip(gain_linear, 0.0, 4.0))

    def seek_seconds(self, seconds: float) -> None:
        with self._lock:
            n = self._buffer.shape[0]
            pos = max(0.0, min(float(max(0, n - 1)), seconds * self._sample_rate))
            self._playhead = pos

    def play(self, start_seconds: Optional[float] = None) -> bool:
        with self._lock:
            if self._buffer.shape[0] == 0:
                return False
            if start_seconds is not None:
                self._playhead = max(
                    0.0,
                    min(float(self._buffer.shape[0] - 1), start_seconds * self._sample_rate),
                )
            elif not self._loop_enabled and self._playhead >= self._buffer.shape[0] - 1:
                self._playhead = 0.0
            self._playing = True
        return self._open_and_start_stream()

    def pause(self) -> None:
        with self._lock:
            self._playing = False
            self._peak_meter = 0.0
            self._rms_meter = 0.0

    def stop(self) -> None:
        with self._lock:
            self._playing = False
            self._playhead = float(self._loop_start if self._loop_enabled else 0.0)
            self._peak_meter = 0.0
            self._rms_meter = 0.0

    def close(self) -> None:
        self.stop()
        self._close_stream()

    def _open_and_start_stream(self) -> bool:
        if sd is None:
            self._last_error = "sounddevice is not available in this environment."
            return False
        if self._stream is not None:
            if not self._stream.active:
                try:
                    self._stream.start()
                except Exception as exc:  # pragma: no cover
                    self._last_error = str(exc)
                    return False
            return True
        try:
            self._stream = sd.OutputStream(
                samplerate=self._sample_rate,
                channels=2,
                dtype="float32",
                blocksize=512,
                callback=self._callback,
            )
            self._stream.start()
            self._last_error = ""
            return True
        except Exception as exc:  # pragma: no cover
            self._last_error = str(exc)
            self._stream = None
            self._playing = False
            return False

    def _close_stream(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def _callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        outdata.fill(0.0)
        with self._lock:
            if not self._playing or self._buffer.shape[0] == 0:
                self._peak_meter *= 0.8
                self._rms_meter *= 0.8
                return

            buf = self._buffer
            n = buf.shape[0]
            speed = self._speed
            gain = self._gain
            loop_en = self._loop_enabled
            l_start = self._loop_start
            l_end = self._loop_end if self._loop_end > l_start else n
            pos = self._playhead

            if loop_en:
                span = max(1, l_end - l_start)
                if pos < l_start or pos >= l_end:
                    pos = float(l_start)
                if abs(speed - 1.0) < 1e-6:
                    # Fast path: 1.0x speed copy across loop wraps
                    written = 0
                    ipos = int(pos)
                    while written < frames:
                        avail = l_end - ipos
                        take = min(frames - written, avail)
                        if take <= 0:
                            ipos = l_start
                            continue
                        outdata[written : written + take] = buf[ipos : ipos + take]
                        written += take
                        ipos += take
                        if ipos >= l_end:
                            ipos = l_start
                    self._playhead = float(ipos)
                else:
                    offsets = (pos - l_start + np.arange(frames, dtype=np.float64) * speed) % span
                    indices = l_start + offsets
                    i0 = np.floor(indices).astype(np.int64)
                    frac = (indices - i0).astype(np.float32)[:, None]
                    i1 = i0 + 1
                    i1 = np.where(i1 >= l_end, l_start, i1)
                    outdata[:] = buf[i0] * (1.0 - frac) + buf[i1] * frac
                    self._playhead = float(l_start + ((pos - l_start + frames * speed) % span))
            else:
                if pos >= n - 1:
                    self._playing = False
                    self._peak_meter = 0.0
                    self._rms_meter = 0.0
                    return
                if abs(speed - 1.0) < 1e-6:
                    ipos = int(pos)
                    take = min(frames, n - ipos)
                    outdata[:take] = buf[ipos : ipos + take]
                    self._playhead = float(ipos + take)
                    if self._playhead >= n:
                        self._playing = False
                else:
                    indices = pos + np.arange(frames, dtype=np.float64) * speed
                    valid = indices < (n - 1)
                    count = int(np.sum(valid))
                    if count > 0:
                        idx = indices[:count]
                        i0 = np.floor(idx).astype(np.int64)
                        frac = (idx - i0).astype(np.float32)[:, None]
                        outdata[:count] = buf[i0] * (1.0 - frac) + buf[i0 + 1] * frac
                    self._playhead = float(pos + frames * speed)
                    if count < frames:
                        self._playing = False

            if gain != 1.0:
                outdata *= gain

            peak = float(np.max(np.abs(outdata)))
            rms = float(np.sqrt(np.mean(outdata * outdata)))
            self._peak_meter = max(peak, self._peak_meter * 0.75)
            self._rms_meter = rms
