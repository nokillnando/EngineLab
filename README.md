# Red Fox Engine Lab

An offline-first Windows desktop application for analyzing engine recordings, tracking RPM curves, extracting stable RPM segments, building seamless granular engine loops, and exporting batch WAV sample packs with machine-readable JSON manifests.

## Implemented Scope (First Usable Release — Phases 0–3)

- **Foundation**: PySide6 dark DAW shell, versioned JSON project save/load with SHA-256 source hashing and autosave, non-destructive editing, undo/redo, background worker threads with progress & cancellation, and real-time audio playback.
- **Recording Analyzer**: Import WAV/FLAC/OGG/MP3 (with FFmpeg fallback for additional formats), inspect sample rate, channels, duration, peak/RMS, clipping & DC offset warnings, channel audition/mono downmix, non-destructive trim, and interactive waveform + configurable STFT spectrogram.
- **RPM Tracker**: Multi-estimator RPM detection (spectral peak tracking, harmonic summation with missing-fundamental support, autocorrelation), multi-factor confidence scoring, manual harmonic ridge click-and-track, and full manual RPM contour editing (add/move/delete/freehand draw, smooth, interpolate, lock regions, region re-analysis).
- **Sweep Extractor**: Target RPM generation (range/step, custom list, detected-range clamping), sliding-window stable-segment scoring (variance, slope, confidence, transient/clipping penalties), alternative candidate browsing, segment preview, accept/reject, manual boundary adjustment, and batch extraction.
- **Loop Workshop**: Granular loop authoring with start/end markers, zoomed waveform and seam view, firing-cycle & correlation snap candidates, slope-matched zero-crossing snap, linear/equal-power/cosine/adjustable crossfades, circular seam relocation (swap halves), advisory seam quality metrics, loop & seam audition, A/B comparison, and batch loop generation.
- **Batch WAV Export**: 16-bit PCM, 24-bit PCM, and 32-bit float WAV export with mono/stereo conversion, resampling, sanitized filename templates, and a versioned JSON manifest with integer sample loop indices.

## Quick Start

```powershell
# Activate the project virtual environment (or create one with Python 3.11+)
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Launch the application
python app.py

# Run the test suite
pytest
```
