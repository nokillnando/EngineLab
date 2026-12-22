# Red Fox Engine Lab

## Functional and Technical Specification

**Version:** 1.0\
**Purpose:** Build a free, offline-first Windows application for
analyzing engine recordings, extracting RPM-specific audio loops,
editing loop seams, previewing RPM transitions, and exporting sample
banks for game audio systems such as StarfallEx.

------------------------------------------------------------------------

## 1. Project goal

Create an independent application inspired by the *workflow and feature
set* of commercial engine-loop authoring tools. The application must
turn one or more engine recordings into a usable collection of
stable-RPM audio loops.

The primary use case is:

1.  Import an engine recording (for example, an unloaded idle-to-redline
    sweep).
2.  Analyze its frequency content and estimate RPM over time.
3.  Allow automatic and manual correction of the RPM curve.
4.  Select target RPM values.
5.  Find the steadiest recording segment near each target.
6.  Extract and refine seamless loops.
7.  Preview how the loops transition as RPM changes.
8.  Export WAV/OGG samples and a machine-readable manifest.

The application must be usable without a paid account, cloud service,
online activation, or export restriction. Processing should happen
locally.

### 1.1 Non-goals for the first release

-   Reproducing any proprietary source code or undocumented algorithm.
-   Replacing a full digital audio workstation.
-   Automatically inventing realistic engine load, exhaust overrun, gear
    shifts, or transmission sounds from a single unloaded recording.
-   Full Wwise/FMOD authoring integration.
-   Training or running a large generative audio model.
-   Requiring an internet connection for normal operation.

### 1.2 Design principles

-   **Non-destructive editing:** preserve the original recording and
    store edits as project metadata.
-   **Manual override everywhere:** automatic RPM and loop detection
    must be correctable.
-   **Auditable results:** show why a segment or loop was selected and
    expose confidence/quality measurements.
-   **Repeatability:** the same project and settings should produce the
    same exports.
-   **Audio-first:** prioritize convincing sound and clean transitions
    over excessive automation.
-   **Extensible export:** use a documented manifest so game-specific
    integrations can be added later.

------------------------------------------------------------------------

## 2. Product overview

The software is organized into seven main workspaces.

  -----------------------------------------------------------------------
  Workspace                           Responsibility
  ----------------------------------- -----------------------------------
  Recording Analyzer                  Import, inspect, and manage source
                                      recordings

  RPM Tracker                         Detect and edit RPM over time

  Sweep Extractor                     Generate target RPMs and extract
                                      stable segments

  Loop Workshop                       Create, inspect, and repair
                                      seamless loops

  Sample Bank                         Organize loops and manually
                                      recorded RPM samples

  Engine Simulator                    Preview blending, pitch correction,
                                      gain, and transitions

  Export Manager                      Batch export audio and metadata
  -----------------------------------------------------------------------

A project can contain multiple source recordings and multiple sample
banks. A sample bank may combine automatically extracted loops with
separately recorded idle, steady-RPM, acceleration, deceleration, or
load samples.

------------------------------------------------------------------------

## 3. User workflow

### 3.1 Typical sweep-extraction workflow

1.  Create a project.
2.  Import a recording.
3.  Set engine configuration:
    -   Cylinder count.
    -   Two-stroke or four-stroke cycle.
    -   Firing-order preset (optional in early versions).
    -   Expected idle RPM.
    -   Expected redline RPM.
4.  Run automatic RPM analysis.
5.  Inspect the spectrogram and detected RPM curve.
6.  Correct the curve manually if necessary.
7.  Set target RPMs, for example every 250 or 500 RPM.
8.  Run stable-segment search.
9.  Review candidate segments and their quality scores.
10. Extract loops.
11. Refine loop boundaries and crossfades.
12. Add the loops to a sample bank.
13. Configure the Engine Simulator.
14. Preview RPM ramps and transitions.
15. Export WAV/OGG and the manifest.

### 3.2 Alternative sample-bank workflow

Users must also be able to import already-separated recordings:

-   Idle recording.
-   Individual steady-RPM recordings.
-   Acceleration recordings.
-   Deceleration recordings.
-   Different throttle/load recordings.

The application should estimate RPM for each imported sample but always
permit manual RPM assignment.

------------------------------------------------------------------------

## 4. Recording Analyzer

### 4.1 Supported input formats

Minimum: - WAV (PCM and IEEE float). - FLAC. - OGG Vorbis. - MP3.

Optional: - M4A/AAC. - AIFF.

Use a decoder library or bundled FFmpeg. Do not silently resample or
overwrite source files.

### 4.2 Audio properties

Display: - Sample rate. - Channel count. - Duration. - Bit
depth/encoding where available. - Peak level. - RMS level. - Clipping
warning. - DC offset warning.

Allow: - Mono/stereo selection or downmix. - Channel audition. -
Non-destructive trim. - Region selection. - Playback speed for
inspection, clearly distinguishing altered-speed playback from
original-speed playback.

### 4.3 Waveform and spectrogram

The main timeline should support: - Zoom and horizontal scrolling. -
Waveform display. - Spectrogram display. - Adjustable spectrogram
range. - Frequency scale in Hz. - Time ruler. - Selection regions. - RPM
curve overlay. - Markers for target RPMs and extracted segments.

Spectrogram settings: - FFT size. - Hop size. - Window function. -
Frequency minimum and maximum. - Dynamic range. - Linear/logarithmic
frequency scale.

Recommended starting values: - FFT size: 4096 or 8192. - Hop size:
256--1024 samples, depending on sample rate and desired temporal
resolution. - Hann window. - Log-frequency display for visual
inspection.

These are defaults, not fixed requirements. Larger FFT sizes improve
frequency resolution but reduce time resolution.

------------------------------------------------------------------------

## 5. RPM Tracker

This is a core subsystem. It must estimate engine RPM from the recording
and provide a confidence measure.

### 5.1 Engine firing-frequency relationship

For a conventional evenly firing engine:

`f_firing = RPM * cylinders / (60 * strokes)`

Where `strokes` is 4 for a four-stroke engine and 2 for a two-stroke
engine.

Therefore:

`RPM = f_firing * 60 * strokes / cylinders`

Examples for four-stroke engines: - 4 cylinders: RPM = firing frequency
× 30. - 6 cylinders: RPM = firing frequency × 20. - 8 cylinders: RPM =
firing frequency × 15.

**Important:** this relationship is only valid when the detected
frequency corresponds to the engine's firing fundamental. Real
recordings contain harmonics, exhaust resonances, mechanical orders,
alternator/accessory noise, road noise, and other sources. The
application must not blindly treat the strongest spectral peak as the
firing fundamental.

### 5.2 Detection methods

Implement multiple estimators and compare their results:

1.  **Spectral peak tracking**
    -   STFT per frame.
    -   Find candidate peaks in a configurable frequency range.
    -   Track peaks over time using continuity constraints.
    -   Identify harmonic families.
2.  **Harmonic summation**
    -   Score candidate fundamentals by energy at integer multiples.
    -   Permit missing fundamentals.
    -   Penalize candidates that jump implausibly between frames.
3.  **Autocorrelation**
    -   Estimate periodicity in time-domain frames.
    -   Useful where the fundamental is weak but periodic structure is
        present.
4.  **Manual harmonic selection**
    -   Let the user click a visible spectrogram ridge.
    -   Track the selected ridge forward/backward.
    -   Allow the user to specify whether the selected ridge is the
        fundamental or a harmonic multiple.
5.  **Manual RPM contour**
    -   Draw or edit RPM points directly.
    -   Add, move, delete, and smooth control points.
    -   Interpolate between points.

### 5.3 Tracking controls

Expose: - Cylinder count. - Stroke cycle. - Expected RPM
minimum/maximum. - Frequency search minimum/maximum. - Analysis FFT size
and hop size. - Smoothing strength. - Peak sensitivity/threshold. -
Maximum allowed RPM acceleration/deceleration. - Harmonic number or
multiplier. - Tracking direction (forward, backward, bidirectional).

Do not expose obscure signal-processing parameters without tooltips and
sensible defaults.

### 5.4 RPM curve representation

Store a time series of points:

``` json
{
  "time_seconds": 2.35,
  "rpm": 2840.0,
  "confidence": 0.91,
  "source": "automatic"
}
```

The curve should be resampled/interpolated for queries at arbitrary
timestamps.

### 5.5 Confidence and diagnostics

For each frame, calculate a confidence score using factors such as: -
Harmonic-family consistency. - Peak prominence. - Temporal continuity. -
Agreement between spectral and autocorrelation estimators. -
Plausibility against configured RPM limits.

Show low-confidence areas clearly. Do not hide gaps by inventing a
confident curve.

### 5.6 Manual editing

Required tools: - Add point. - Move point. - Delete point. - Draw
freehand contour. - Smooth selected range. - Interpolate between two
anchors. - Lock a section against automatic re-analysis. - Re-run
detection on a selected region.

Manual corrections must survive changes to unrelated analysis settings.

------------------------------------------------------------------------

## 6. Sweep Extractor

### 6.1 Target RPM generation

Allow: - Start RPM. - End RPM. - Step size (e.g. 250, 500, 1000 RPM). -
Explicit custom target list. - Automatic target count. - Include/exclude
idle and redline. - Generate targets only within the detected recording
range.

Example:

``` text
Start: 1000 RPM
End: 7000 RPM
Step: 500 RPM
Targets: 1000, 1500, 2000 ... 7000
```

### 6.2 Stable-segment search

Do not simply extract the instant at which the RPM curve crosses a
target.

For every target RPM:

1.  Find all timestamps where the curve is near the target.
2.  Search a configurable time window around each timestamp.
3.  Evaluate candidate segments of the requested duration.
4.  Prefer low RPM variance and low RPM slope.
5.  Reject segments with low tracking confidence.
6.  Penalize clipping, abrupt transients, silence, and unrelated noise.
7.  Return the best candidate and optionally alternative candidates.

A possible stability score:

`score = w1 * normalized_rpm_variance + w2 * normalized_abs_rpm_slope + w3 * (1 - confidence) + w4 * transient_penalty`

Lower is better. Weights must be configurable internally and tuned using
test recordings.

Do not assume this exact formula is used by any commercial product; it
is a proposed implementation.

### 6.3 Candidate review

For each target, display: - Target RPM. - Measured average RPM. - RPM
range during segment. - RPM standard deviation. - Average slope in
RPM/s. - Tracking confidence. - Peak and RMS. - Segment start/end. -
Preview button. - Accept/reject. - Alternative candidates.

Allow the user to adjust the segment manually before extraction.

### 6.4 Extraction duration

Support: - Fixed duration. - Per-target duration. - Minimum/maximum
duration. - Automatic duration based on engine cycles.

The extracted raw segment and the final loop must remain separate
objects so the user can retry loop generation without repeating RPM
analysis.

------------------------------------------------------------------------

## 7. Loop Workshop

This workspace turns a selected recording segment into a repeatable
loop.

### 7.1 Loop editing

Required: - Start and end markers. - Zoomed waveform. - Loop playback. -
Seam preview. - A/B comparison. - Undo/redo. - Snap to zero crossing. -
Snap to cycle. - Crossfade length. - Crossfade curve. - Manual seam
adjustment. - Optional loop-region fade preview.

### 7.2 Cycle detection

Estimate the periodicity using: - Autocorrelation. -
Cross-correlation. - Spectral periodicity. - The detected engine firing
frequency.

For a selected RPM and engine configuration, estimate the firing period:

`period_seconds = 60 * strokes / (RPM * cylinders)`

This is the firing-event period for an evenly firing engine. It is not
necessarily the period of every audible waveform component.

Offer snap candidates based on: - Firing-event period. - Multiple firing
periods. - Stronger repeating waveform patterns.

The user must be able to override the suggested snap points.

### 7.3 Seam quality metrics

Display at least: - Sample discontinuity at the seam. - Short-window RMS
difference. - Correlation across the seam. - Local spectral
difference. - Click/transient warning.

These metrics should be advisory. A numerically smooth seam can still
sound wrong, so auditioning is mandatory.

### 7.4 Crossfades

Support: - Linear. - Equal-power. - Cosine. - User-adjustable curve.

Avoid assuming equal-power is always best. Correlated periodic signals
can become louder or quieter depending on phase.

### 7.5 Swap halves / seam relocation

Provide an optional operation that rotates the loop's starting point or
moves the seam to a different location in the source segment.

This should be implemented as a circular rotation of the selected loop
region, not as an arbitrary destructive reordering of audio.

### 7.6 Loop duration

Allow: - Preserve extracted duration. - Set a target duration by
repeating complete cycles. - Set a target duration by repeating the
loop. - Export a loop region separately from a preview render.

Do not stretch audio merely to achieve an arbitrary duration unless the
user explicitly selects time-stretching.

### 7.7 Granular mode

Granular mode should preserve the source recording as much as
possible: - Select a stable source region. - Find periodic/correlated
boundaries. - Construct a loop. - Crossfade the seam. - Preserve the
original texture and transients.

This should be the first fully implemented loop mode.

------------------------------------------------------------------------

## 8. Optional Resynthesis Workshop

This is an advanced feature and should come after reliable granular
extraction.

The goal is to create a steady-RPM loop by separating or modeling
periodic tonal content and less-periodic noise.

A conceptual model is:

`audio(t) = tonal_component(t) + noise_component(t)`

Possible approaches: - Harmonic sinusoidal modeling. - Spectral envelope
estimation. - Phase-vocoder techniques. - Residual/noise extraction. -
Repeating or generating a noise bed. - Spectral resynthesis at a
specified fundamental frequency.

Requirements: - Preserve the original recording as the reference. - Let
the user compare original granular and resynthesized versions. - Expose
harmonic/noise balance. - Expose spectral smoothing. - Expose transient
preservation. - Avoid metallic or artificial artifacts. - Never claim
that synthesized noise is the original engine's actual noise.

Do not attempt to implement a sophisticated resynthesis system before
the basic extraction and loop editor are reliable.

------------------------------------------------------------------------

## 9. Sample Bank

A sample bank contains loops and their metadata.

### 9.1 Sample types

Support tags such as: - Idle. - Steady RPM. - Acceleration. -
Deceleration. - Low load. - High load. - Wide-open throttle. - Partial
throttle. - Exhaust. - Intake. - Mechanical. - Limiter. - Special
effect.

The first version may use these as organizational tags without
implementing separate playback behavior for every type.

### 9.2 Sample metadata

Each sample should store: - Unique ID. - Name. - Source recording. -
Source time range. - Target RPM. - Measured RPM. - RPM variation. -
Confidence. - Sample rate. - Channels. - Duration. - Peak. - RMS/LUFS
where available. - Gain trim. - Pitch offset. - Loop start/end. -
Crossfade settings. - Tags. - Processing history.

### 9.3 Manual imports

Allow users to import pre-existing loops and assign RPM manually.

Provide optional RPM analysis for imported files.

Support duplicate detection and warnings for missing or moved source
files.

------------------------------------------------------------------------

## 10. Engine Simulator

The simulator is essential. It demonstrates whether the sample bank
actually sounds convincing when RPM changes.

### 10.1 Core controls

-   RPM slider.
-   RPM numeric input.
-   RPM ramp start/end.
-   Ramp duration.
-   Acceleration/deceleration direction.
-   Playback/pause.
-   Loop enable.
-   Master volume.
-   Pitch correction enable.
-   Crossfade enable.
-   Sample solo/mute.

### 10.2 RPM sample selection

At a requested RPM: 1. Find the nearest lower sample. 2. Find the
nearest higher sample. 3. Calculate normalized position between them. 4.
Apply the configured blend curves. 5. Apply optional pitch correction.
6. Apply sample gain and master gain.

For adjacent samples `rpm_a` and `rpm_b`:

`w = clamp((rpm - rpm_a) / (rpm_b - rpm_a), 0, 1)`

A basic linear blend is:

`output = (1 - w) * sample_a + w * sample_b`

Provide alternative blend curves and per-sample curves.

### 10.3 Crossfade curves

Allow users to configure: - Blend start. - Blend end. - Peak/center
RPM. - Lower and upper sample gain. - Curve shape. - Curve
visualization.

Do not restrict the system to linear blending. Support user-editable
curves or a set of named curve types.

### 10.4 Pitch correction

For a sample recorded at `sample_rpm`, a basic pitch offset in cents is:

`cents = 1200 * log2(target_rpm / sample_rpm)`

This is a useful approximation for periodic engine tone, but it is not a
complete physical engine model.

Provide: - Pitch correction on/off. - Maximum correction range. -
Per-sample pitch trim. - Optional high-quality pitch-preserving time
stretch as a later feature.

Warn when a sample is being used too far from its recorded RPM.

### 10.5 Loudness and gain

Support: - Per-sample gain. - Idle gain. - Redline gain. - Master
gain. - Optional loudness matching. - Peak and clipping meter.

Do not automatically normalize all samples to the same loudness by
default. Natural engine loudness often changes with RPM.

### 10.6 Playback engine

The simulator must avoid glitches when changing samples: - Preload
neighboring samples. - Use short transitions. - Avoid blocking the
GUI/audio callback. - Keep audio processing out of the UI thread. -
Handle sample-rate conversion consistently. - Avoid abrupt phase-related
level changes where possible.

The simulator is a preview of the sample-bank logic, not necessarily a
bit-identical simulation of the final StarfallEx playback
implementation.

------------------------------------------------------------------------

## 11. Export Manager

### 11.1 Audio formats

Required: - WAV PCM 16-bit. - WAV PCM 24-bit. - WAV float (optional). -
OGG Vorbis.

Optional: - FLAC.

Allow: - Mono/stereo export. - Sample-rate selection. - Bitrate/quality
for OGG. - Filename template. - Batch export. - Export selected samples
or entire bank.

### 11.2 Filename templates

Examples: - `{rpm}.wav` - `{engine}_{rpm}.wav` -
`{bank}_{rpm}_{type}.ogg`

Sanitize filenames and prevent accidental overwrites.

### 11.3 Manifest

Export a documented JSON manifest alongside the audio.

Example:

``` json
{
  "format_version": 1,
  "engine": "RedFox_Inline4",
  "bank": "Base",
  "sample_rate": 48000,
  "channels": 1,
  "samples": [
    {
      "id": "sample_001",
      "file": "1000.wav",
      "rpm": 1000,
      "measured_rpm": 1012.5,
      "gain_db": -1.5,
      "pitch_cents": 0,
      "loop_start": 0,
      "loop_end": 48000,
      "tags": ["steady", "low-load"]
    }
  ]
}
```

The manifest must define whether loop positions are measured in samples
or seconds. Prefer integer sample positions to avoid ambiguity.

### 11.4 StarfallEx export profile

Provide a dedicated export preset for the Red Fox Engine: - Configurable
sample rate. - Mono conversion. - OGG Vorbis quality setting. -
Predictable filenames. - RPM metadata. - Loop metadata. - Optional
per-sample gain and pitch data. - A generated folder structure
compatible with the user's sound-loading workflow.

Do not assume the application can directly upload files to a Starfall
server. Export a portable package first.

------------------------------------------------------------------------

## 12. User interface requirements

### 12.1 General layout

Recommended desktop layout: - Left: project and sample-bank browser. -
Center: waveform/spectrogram/timeline. - Right: contextual properties
and processing controls. - Bottom: transport controls, meters, and
status.

Use a dark, professional audio-workstation aesthetic, but maintain
readable contrast and accessible controls.

### 12.2 Important UX requirements

-   Tooltips for technical controls.
-   Sensible defaults.
-   Background processing with progress indicators.
-   Cancel long-running analysis.
-   No frozen GUI during audio processing.
-   Undo/redo for editing operations.
-   Autosave project metadata.
-   Clear warnings for low-confidence RPM tracking.
-   A/B auditioning.
-   Keyboard shortcuts for transport and editing.
-   Resizable panels.
-   Persistent user preferences.

### 12.3 Project file

Use a versioned JSON project format, or a ZIP-based project containing
JSON metadata and optional derived assets.

The project must store: - Source file references. - Source file
hashes. - Engine configuration. - RPM analysis settings. - Manual RPM
corrections. - Target RPM list. - Extracted segment definitions. - Loop
editing metadata. - Sample-bank metadata. - Simulator settings. - Export
presets.

Do not embed large original recordings by default. Offer a
portable-project option that copies source audio into the project
folder.

------------------------------------------------------------------------

## 13. Suggested technical architecture

A Python desktop application is appropriate for the first
implementation.

### 13.1 Suggested stack

  Area                    Suggested technology
  ----------------------- ---------------------------------------
  Language                Python 3.11+
  GUI                     PySide6
  Numerical processing    NumPy
  Signal processing       SciPy
  Audio file I/O          SoundFile
  Audio playback          SoundDevice
  Spectrogram             SciPy STFT + PySideGraph/pyqtgraph
  Plotting                pyqtgraph
  OGG encoding            FFmpeg or a maintained Vorbis encoder
  Pitch/time processing   Rubber Band library, optional
  Project metadata        JSON
  Packaging               PyInstaller
  Testing                 pytest

Check library licenses and redistribution requirements before bundling
dependencies in a public release.

### 13.2 Architecture separation

Keep the GUI independent from DSP logic.

Suggested package layout:

``` text
red_fox_engine_lab/
├── app.py
├── requirements.txt
├── README.md
├── engine_lab/
│   ├── project/
│   │   ├── project_model.py
│   │   ├── project_io.py
│   │   └── migrations.py
│   ├── audio/
│   │   ├── loader.py
│   │   ├── resampler.py
│   │   ├── playback.py
│   │   ├── export.py
│   │   └── loudness.py
│   ├── analysis/
│   │   ├── stft.py
│   │   ├── spectral_peaks.py
│   │   ├── harmonic_tracker.py
│   │   ├── autocorrelation.py
│   │   ├── rpm_tracker.py
│   │   └── confidence.py
│   ├── extraction/
│   │   ├── targets.py
│   │   ├── stability.py
│   │   └── segment_extractor.py
│   ├── loops/
│   │   ├── cycle_detection.py
│   │   ├── zero_crossing.py
│   │   ├── seam_metrics.py
│   │   ├── crossfade.py
│   │   └── loop_builder.py
│   ├── simulator/
│   │   ├── sample_selector.py
│   │   ├── blend_curves.py
│   │   ├── pitch.py
│   │   └── engine_simulator.py
│   ├── export/
│   │   ├── wav_export.py
│   │   ├── ogg_export.py
│   │   ├── manifest.py
│   │   └── starfall_profile.py
│   └── gui/
│       ├── main_window.py
│       ├── analyzer_view.py
│       ├── rpm_editor.py
│       ├── extractor_view.py
│       ├── loop_editor.py
│       ├── sample_bank_view.py
│       ├── simulator_view.py
│       └── export_view.py
└── tests/
    ├── test_rpm_math.py
    ├── test_rpm_tracking.py
    ├── test_stability.py
    ├── test_loop_builder.py
    ├── test_crossfade.py
    └── test_manifest.py
```

This is a suggested structure, not a requirement to create every file
immediately.

### 13.3 Threading and performance

-   Use worker threads or processes for analysis and export.
-   Never perform heavy FFT or file encoding work in the GUI thread.
-   Use chunked processing for long recordings.
-   Cache spectrogram tiles or analysis frames.
-   Avoid copying full recordings repeatedly.
-   Use float32 buffers where sufficient.
-   Keep the audio callback short and allocation-free where practical.
-   Communicate progress and cancellation safely.

------------------------------------------------------------------------

## 14. Algorithm implementation details

### 14.1 Short-time Fourier transform

For each analysis frame: 1. Apply a window. 2. Compute FFT. 3. Convert
magnitude to dB. 4. Identify local peaks. 5. Track candidate frequency
ridges over time.

Use overlap between frames to avoid losing continuity.

### 14.2 Harmonic candidate scoring

For a candidate fundamental frequency `f0`, score energy near:

`f0, 2*f0, 3*f0, ... N*f0`

Use a tolerance around each expected harmonic to account for FFT-bin
resolution and engine modulation.

A candidate with a weak fundamental but strong higher harmonics should
still be considered.

### 14.3 Temporal continuity

Do not independently choose the strongest peak in each frame. That
causes octave/harmonic jumps.

Use a tracking cost that considers: - Difference from previous
frequency. - Difference from predicted frequency. - Harmonic-family
score. - RPM acceleration plausibility. - Confidence.

A Viterbi-style tracker or dynamic programming approach can be
considered after a simpler continuity-constrained tracker works.

### 14.4 Stability detection

For each candidate segment: - Calculate mean RPM. - Calculate standard
deviation. - Calculate maximum deviation. - Fit a line to RPM versus
time and measure slope. - Measure tracking confidence. - Check for
abrupt discontinuities.

Allow a user-defined maximum RPM deviation and maximum RPM/s slope.

### 14.5 Loop boundary selection

A useful approach: 1. Estimate expected period. 2. Generate possible
start/end boundaries near the desired duration. 3. Compare waveform
neighborhoods around each candidate seam. 4. Score waveform
discontinuity and local spectral mismatch. 5. Select the best
candidates. 6. Let the user audition and choose.

The best mathematical seam is not guaranteed to sound best. Always
provide manual control and auditioning.

------------------------------------------------------------------------

## 15. Testing and validation

Create a small reference dataset containing: - Four-cylinder four-stroke
sweep. - Six-cylinder four-stroke sweep. - V8 four-stroke sweep. -
Two-stroke recording if available. - Stable idle. - Stable mid-RPM. -
Stable high-RPM. - Noisy recording. - Recording with a weak
fundamental. - Recording with an abrupt throttle change.

For each test recording, store known or manually verified RPM reference
points.

### 15.1 RPM tests

Measure: - Mean absolute RPM error. - Median absolute RPM error. - 95th
percentile error. - Harmonic/octave error rate. - Percentage of
low-confidence frames. - Tracking continuity.

### 15.2 Extraction tests

Verify: - Correct target ordering. - No extraction outside source
bounds. - Stable segment score behaves sensibly. - Manual corrections
are preserved. - Candidate previews match exported segments.

### 15.3 Loop tests

Verify: - No invalid loop boundaries. - No NaN/Inf samples. - No
unexpected clipping. - Correct duration. - Seam metrics match the actual
output. - Loop playback does not introduce a major audible click.

### 15.4 Export tests

Verify: - WAV sample rate and bit depth. - OGG decode/playback. -
Manifest schema. - Filename sanitization. - Correct loop sample
indices. - Reproducible output.

------------------------------------------------------------------------

## 16. Development roadmap

### Phase 0 --- Foundation

-   Create project structure.
-   Create PySide6 main window.
-   Implement project save/load.
-   Implement audio import and playback.
-   Display waveform.
-   Add background worker infrastructure.

**Deliverable:** a usable audio project shell.

### Phase 1 --- RPM Analyzer

-   Implement STFT.
-   Display spectrogram.
-   Implement peak detection.
-   Implement harmonic scoring.
-   Implement RPM conversion.
-   Add manual RPM contour.
-   Add confidence visualization.

**Deliverable:** RPM analysis that can be inspected and corrected.

### Phase 2 --- Sweep Extractor

-   Target RPM generation.
-   Stable-segment search.
-   Candidate ranking.
-   Segment preview.
-   Batch extraction.
-   WAV export.

**Deliverable:** automatically generated RPM-specific raw samples.

### Phase 3 --- Loop Workshop

-   Loop markers.
-   Cycle detection.
-   Zero-crossing snap.
-   Seam metrics.
-   Crossfade modes.
-   Loop audition.
-   Batch loop generation.

**Deliverable:** clean, reusable engine loops.

### Phase 4 --- Sample Bank and Simulator

-   Sample-bank management.
-   Manual sample imports.
-   RPM sorting.
-   Neighbor selection.
-   Blend curves.
-   Pitch correction.
-   Gain/loudness curves.
-   RPM ramp playback.

**Deliverable:** a working engine sample-bank authoring tool.

### Phase 5 --- Export and StarfallEx integration

-   OGG export.
-   JSON manifest.
-   Filename templates.
-   StarfallEx profile.
-   Batch packaging.
-   Documentation.

**Deliverable:** ready-to-use sample packs.

### Phase 6 --- Advanced audio processing

-   Resynthesis experiments.
-   Noise-layer modeling.
-   Better pitch-preserving processing.
-   Multiple throttle/load layers.
-   More advanced simulator behavior.

**Deliverable:** advanced engine audio authoring features.

------------------------------------------------------------------------

## 17. Acceptance criteria for the first usable release

The first usable release is complete when a user can:

1.  Open the application without an account or network connection.
2.  Import a WAV recording.
3.  View its waveform and spectrogram.
4.  Configure cylinder count and engine stroke cycle.
5.  Generate an RPM curve.
6.  Manually correct the RPM curve.
7.  Generate a list of target RPM values.
8.  Find stable recording segments for those targets.
9.  Preview and accept/reject candidate segments.
10. Extract individual samples.
11. Create and audition loops.
12. Export a batch of WAV files.
13. Save and reopen the project without losing edits.

The simulator, OGG export, and advanced resynthesis can follow, but the
data model should anticipate them from the beginning.

------------------------------------------------------------------------

## 18. Important engineering cautions

### RPM is not always directly observable

A recording may not contain a clean firing fundamental. Exhaust systems,
microphones, recording distance, background noise, and engine
configuration all affect the spectrum.

The application must expose uncertainty and allow manual correction.

### A stable RPM does not guarantee a good loop

An engine can maintain constant RPM while its sound changes due to
throttle, load, exhaust flow, microphone movement, or other factors.

The extraction system should find a good segment, not claim to
reconstruct every operating condition.

### Pitch shifting is not equivalent to a real RPM recording

Pitch shifting changes frequencies but does not reproduce all changes in
engine timbre, combustion, exhaust behavior, or mechanical noise.

Keep pitch correction moderate and let users hear the result.

### Crossfading can cause phase cancellation

Two similar loops can interfere destructively when blended. Offer
multiple curves, gain controls, and auditioning.

### Preserve source material

Never overwrite the user's original recordings. All processing should
create derived assets.

------------------------------------------------------------------------

## 19. Final implementation priorities

If development time is limited, prioritize in this order:

1.  Reliable RPM tracking with manual correction.
2.  Stable segment detection.
3.  Good granular loop extraction.
4.  Fast and clear loop auditioning.
5.  Batch WAV export.
6.  Sample-bank management.
7.  RPM crossfade simulator.
8.  OGG and StarfallEx export profile.
9.  Resynthesis and advanced features.

**The central objective is not to create a complicated audio
workstation. It is to make the path from an engine recording to a clean,
correctly labeled, seamlessly looping RPM sample bank as automatic and
reliable as possible.**
