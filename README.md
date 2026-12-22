# Red Fox Engine Lab

An offline-first Windows desktop audio workstation for analyzing engine sweep recordings, tracking RPM curves, synthesizing seamless RPM-locked engine loops, test-driving them in a real-time Car & Heavy-Duty Simulator, and exporting loop-ready **WAV** and **OGG** sample packs (with native Source Engine / Garry's Mod loop cues and `manifest.json`).

Built in **pure Rust** (`redfox-dsp` + `redfox-app`) into a single standalone ~8.8 MB Windows executable with zero external runtime dependencies, alongside a Python DSP R&D library (`engine_lab/`) for rapid algorithm prototyping.

---

## Features

### 1. Sweep Extractor
- **Fast Multi-Format Import**: Drag-and-drop or import `WAV`, `MP3`, `FLAC`, and `OGG` sweep recordings with instant STFT spectrogram + waveform preview (no forced auto-analysis).
- **Engine-Aware RPM Tracking**: Viterbi harmonic-comb RPM tracker configurable for cylinders, 4-stroke / 2-stroke cycles, RPM range, search Hz bounds, smoothing, and peak threshold.
- **Interactive Contour Editing**:
  - **VIEW**: Drag target dots horizontally along the curve with optional **Lock RPM Labels** (decoupled pitch vs. RPM label).
  - **BEND**: Smoothly reshape the tracked RPM contour vertically.
  - **TRACKS**: Click any harmonic ridge on the spectrogram (`1x`, `2x`, `3x`, `0.5x`, etc.) to lock or Shift+Click to stitch a segment.
  - **DRAW**: Sketch custom waypoints directly on the spectrogram.
  - **Octave / Harmonic Shift**: Quick `÷4`, `÷3`, `÷2`, `×2`, `×3`, `×4`, and custom multiplier scaling (full curve or selected time range) with `Ctrl+Z` / `Ctrl+Y` undo/redo.
- **Parallel Seamless Loop Resynthesis**: Extracts all target RPM loops in parallel (`rayon`), combining pitch-flattened harmonic resynthesis, automatic period recovery, Growl/Bite shaping, Natural Drift, and Noise Texture — zero clicks, zero splices.
- **Circular De-Muffle EQ & Filters**: Per-loop or batch zero-seam circular EQ (High-Pass, Low-Pass, Low Shelf, Mid Bell, Air/Crispness) with presets (`De-Muffle`, `Crisp Exhaust`, `Clean Rumble`, `Raw`).

### 2. Loop Editor & Inspector
- Zoomed waveform & seam-boundary inspection with live playhead, start/end sample trimming, crossfade settings, RMS/Peak loudness normalization (`APPLY` / `APPLY ALL`), gain/pan controls, and adjacent-loop pitch-blend diagnostics.

### 3. Real-Time Car & Heavy-Duty Simulator
- **Car Drive & Dyno Slider Modes**: Drive your extracted loops live with keyboard (`W/Space` Gas, `S` Brake, `C/Shift` Clutch, `E/Q` Shift, `N` Neutral, `R` Reset) or automated Dyno RPM ramps.
- **9 Vehicle Presets + Custom Drivetrain Tuning**: Sports cars, muscle V8s, sportbikes, and heavy-duty multi-gear diesel trucks (`Soft Diesel Governor`, `Hard Ignition Cut`, custom gear ratios, final drive, tire radius, mass, torque, flywheel inertia, engine/Jake brake).
- **Clean Real-Time Audio Engine**: Lock-free `cpal` stereo output with anti-aliased Catmull-Rom cubic resampling, formant-anchoring pitch-up roll-off, coherent crossfade headroom compensation, proportional exhaust pops, and a two-stage peak-envelope limiter.

### 4. Loop-Ready WAV & OGG Export
- **1-Click Quick Export & Batch Export Tab**: Export directly from the top toolbar (`↑ EXPORT`) or customize everything in the `EXPORT` tab with live `manifest.json` preview.
- **WAV (`16-bit`, `24-bit`, `32-bit float`)**: Embeds native RIFF **`cue ` + `LIST/adtl/ltxt`** chunks (for **Source Engine / Garry's Mod** `ACF` / `CreateSound` native looping without Wavosaur) **and** **`smpl`** forward-loop chunks (for **Wwise, FMOD, Unity, Unreal, and DAWs**).
- **OGG Vorbis (`.ogg`)**: Pure-Rust `vorbis-enc` (aoTuV VBR) encoder with embedded **`LOOPSTART`**, **`LOOPLENGTH`**, and **`LOOPEND`** Vorbis Comment tags.

### 5. Project Workflow
- Full `.rfel.json` project save/load (`Ctrl+S`, `Ctrl+Shift+S` Save As, `Ctrl+O` Open) preserving recordings, edited RPM contours, sweep targets, and per-loop EQ settings without forcing re-analysis.
- Mouse-wheel value scrolling across all spinboxes, dropdowns, and sliders (`Shift + Wheel` for `5×` coarse steps).

---

## Building & Running (Rust Standalone App)

Requires [Rust (1.88+)](https://rustup.rs/) on Windows (MSVC toolchain).

```powershell
# Run in release mode
cargo run --manifest-path rust/Cargo.toml -p redfox-app --release

# Run DSP test suite (10 tests incl. 60s sweep benchmark & WAV/OGG loop-marker verification)
cargo test --manifest-path rust/Cargo.toml -p redfox-dsp --release -- --nocapture

# Build single-file standalone executable -> dist_rust/RedFoxEngineLab.exe
powershell -ExecutionPolicy Bypass -File rust/build_release.ps1
```

---

## Python DSP R&D (`engine_lab/`)

The `engine_lab/` package and `tests/` suite are retained for offline DSP algorithm research and benchmarking.

```powershell
# Activate or create a Python 3.11+ virtual environment
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run Python DSP tests
pytest
```

---

## Repository Layout

```text
rust/
  crates/
    redfox-dsp/      # Core DSP: STFT, Viterbi RPM tracker, harmonic resynthesis, circular EQ, car physics, WAV/OGG export
    redfox-app/      # Native egui/eframe desktop UI + real-time cpal audio engine
  build_release.ps1  # LTO + stripped single-file Windows .exe packager
engine_lab/          # Python DSP R&D modules (analysis, audio, loops, simulator, export, project)
tests/               # Python DSP unit & synthesis tests
```
