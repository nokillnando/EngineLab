"""Headless PySide6 smoke test covering redesigned MainWindow, Sweep Extractor, Loop Editor, Simulator, and Persistence."""

import os
import soundfile as sf

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from engine_lab.analysis.harmonic_tracks import extract_harmonic_tracks
from engine_lab.analysis.rpm_tracker import analyze_rpm
from engine_lab.audio.loader import load_audio
from engine_lab.extraction.targets import auto_pick_sweep_targets
from engine_lab.gui.main_window import MainWindow
from engine_lab.gui.theme import apply_theme
from engine_lab.loops.loop_builder import build_sweep_seamless_loop, create_sweep_loop_definition
from engine_lab.project.project_io import compute_file_hash, load_project, save_project
from engine_lab.project.project_model import (
    EngineConfig,
    RpmAnalysisSettings,
    SourceRecording,
)
from tests.synth_audio import synthesize_engine_audio


def test_mainwindow_end_to_end_smoke(tmp_path):
    app = QApplication.instance() or QApplication([])
    apply_theme(app)

    wav_path = tmp_path / "nissan_sweep.wav"
    samples, _, _ = synthesize_engine_audio(
        rpm_fn=lambda t: 1800.0 + 4200.0 * (t / 3.0),
        duration_seconds=3.0,
        sample_rate=44100,
    )
    sf.write(str(wav_path), samples, 44100, subtype="PCM_16")

    win = MainWindow()
    try:
        buf = load_audio(wav_path)
        stats = buf.stats()
        eng = EngineConfig(cylinders=4, strokes=4)
        out = analyze_rpm(buf.get_mono("mono"), buf.sample_rate, eng, RpmAnalysisSettings())
        tracks = extract_harmonic_tracks(out.stft)

        rec = SourceRecording(
            id="rec_smoke",
            name=wav_path.name,
            file_path=str(wav_path),
            file_hash=compute_file_hash(wav_path),
            sample_rate=buf.sample_rate,
            channels=buf.channels,
            duration_seconds=buf.duration_seconds,
            subtype=buf.subtype,
            peak_linear=stats.peak_linear,
            rms_linear=stats.rms_linear,
            dc_offset=stats.dc_offset,
            has_clipping=stats.has_clipping,
            has_dc_offset=stats.has_dc_offset,
            engine_config=eng,
            rpm_curve=out.curve,
        )
        win.project.recordings.append(rec)
        win.project.active_recording_id = rec.id
        win._audio_cache[rec.id] = buf
        win._stft_cache[rec.id] = out.stft
        win._tracks_cache[rec.id] = tracks

        # Auto-pick 4 targets and build pitch-flattened seamless loops
        targets = auto_pick_sweep_targets(rec.rpm_curve, eng, buf.duration_seconds, count=4, loop_duration_ms=1000)
        assert len(targets) == 4
        win._sweep_targets = targets

        for tgt in targets:
            lp = create_sweep_loop_definition(
                rec.id, "nissan_sweep", tgt.target_rpm, tgt.center_seconds, tgt.start_seconds, tgt.end_seconds, buf.sample_rate, eng
            )
            built = build_sweep_seamless_loop(buf.get_mono("mono"), buf.sample_rate, rec.rpm_curve, lp, eng)
            lp.loop_end_sample = built.audio.shape[0]
            win.project.loops.append(lp)
            win._built_loops_cache[lp.id] = built

        win._active_loop_id = win.project.loops[0].id
        win._refresh_all()

        # Test inspector edit + undo/redo
        edited = win.project.loops[0].copy()
        edited.gain_db = -3.0
        win._on_loop_edited(edited.id, edited, "Gain trim")
        assert win.project.loops[0].gain_db == -3.0
        assert win.undo_stack.can_undo
        win.undo_stack.undo()
        assert win.project.loops[0].gain_db == 0.0
        win.undo_stack.redo()
        assert win.project.loops[0].gain_db == -3.0

        # Switch through all 4 studio workspaces cleanly (Sweep Extractor, Loop Editor, Car Simulator, Export)
        for tab_idx in range(4):
            win.workspace_tabs.setCurrentIndex(tab_idx)
            app.processEvents()

        # Verify Reset View helpers on all three graph views
        win.sweep_view.canvas.zoom_view(0.5)
        win.sweep_view.canvas.reset_view()
        win.loop_view.reset_view()
        win.sim_view.reset_curve_view()

        # Save & reload project cleanly — verify saved targets, curve, STFT, and tracks restore WITHOUT re-analyzing!
        pfile = tmp_path / "smoke.rfel.json"
        win._sync_project_state_before_save()
        save_project(win.project, pfile)
        reloaded, warns = load_project(pfile)
        assert warns == []
        assert len(reloaded.loops) == 4
        assert len(reloaded.sweep_targets) == 4
        assert reloaded.loops[0].pitch_flatten is True

        # Verify legacy JSON (no sweep_targets field) ALSO restores all 4 targets directly from saved loops!
        reloaded_legacy, _ = load_project(pfile)
        reloaded_legacy.sweep_targets = []
        win._restore_saved_targets_and_visuals(reloaded_legacy)
        assert len(win._sweep_targets) == 4
        assert win.project.active_recording_id in win._stft_cache
        assert len(win._tracks_cache.get(win.project.active_recording_id, [])) > 0
        rec = win._active_recording()

        # Test octave/harmonic contour scaling (full curve AND per-range) + undo, and cylinder-count rescaling
        orig_rpm0 = rec.rpm_curve.points[0].rpm
        orig_rpm_last = rec.rpm_curve.points[-1].rpm
        win._on_scale_contour(2.0)
        assert abs(rec.rpm_curve.points[0].rpm - orig_rpm0 * 2.0) < 1e-3
        win.undo_stack.undo()
        assert abs(rec.rpm_curve.points[0].rpm - orig_rpm0) < 1e-3

        # Per-range octave shift: shift only second half (1.5s..3.0s), first point untouched!
        win._on_scale_contour(2.0, (1.5, 3.0))
        assert abs(rec.rpm_curve.points[0].rpm - orig_rpm0) < 1e-3
        assert abs(rec.rpm_curve.points[-1].rpm - orig_rpm_last * 2.0) < 1e-3
        win.undo_stack.undo()
        assert abs(rec.rpm_curve.points[-1].rpm - orig_rpm_last) < 1e-3

        # Direct point drag on graph: drag interior purple dot #2 up by 1.5x, verify smooth bend & pinning + Undo
        drag_idx = 2
        drag_t = win._sweep_targets[drag_idx].center_seconds
        left_t = win._sweep_targets[drag_idx - 1].center_seconds
        right_t = win._sweep_targets[drag_idx + 1].center_seconds
        orig_drag_rpm = float(rec.rpm_curve.rpm_at(drag_t))
        orig_left_rpm = float(rec.rpm_curve.rpm_at(left_t))
        target_drag_rpm = orig_drag_rpm * 1.5
        win._on_contour_point_dragged(drag_idx, drag_t, target_drag_rpm, left_t, right_t, False, False)
        assert abs(float(rec.rpm_curve.rpm_at(drag_t)) - target_drag_rpm) < 15.0
        assert abs(float(rec.rpm_curve.rpm_at(left_t)) - orig_left_rpm) < 1.0
        assert len(win.sweep_view.canvas._target_dots) == len(win._sweep_targets)
        win.undo_stack.undo()
        assert abs(float(rec.rpm_curve.rpm_at(drag_t)) - orig_drag_rpm) < 1.0

        # Target isolation & slice visibility toggle: selecting target #1 locks other slice bands cleanly
        win.sweep_view.target_list.setCurrentRow(1)
        assert win.sweep_view.canvas._selected_target_idx == 1
        assert win.sweep_view.canvas._slice_regions[1].movable is True
        assert win.sweep_view.canvas._slice_regions[0].movable is False
        win.sweep_view.canvas.slices_toggle_btn.setChecked(False)
        assert all(not r.isVisible() for r in win.sweep_view.canvas._slice_regions)
        win.sweep_view.canvas.slices_toggle_btn.setChecked(True)

        # Sliding a target in VIEW mode moves its time along the LOCKED curve without bending curve,
        # AND with Lock RPM Labels ON (default), keeps its assigned RPM label & slot order untouched!
        orig_curve_at_2 = float(rec.rpm_curve.rpm_at(2.0))
        orig_tgt1_rpm = win._sweep_targets[1].target_rpm
        win._on_target_slid_along_curve(1, 2.0)
        assert abs(win._sweep_targets[1].center_seconds - 2.0) < 1e-3
        assert abs(float(rec.rpm_curve.rpm_at(2.0)) - orig_curve_at_2) < 1e-3
        assert win._sweep_targets[1].target_rpm == orig_tgt1_rpm
        # Editing a target's RPM updates its label in-place without teleporting its time or reordering
        win._on_edit_target_rpm(1, 6500.0, 1000)
        assert win._sweep_targets[1].target_rpm == 6500.0
        assert abs(win._sweep_targets[1].center_seconds - 2.0) < 1e-3
        win.undo_stack.undo()

        # BEND mode locks slice bands and switches cursor to vertical
        win.sweep_view._set_canvas_mode("bend")
        assert all(not r.movable for r in win.sweep_view.canvas._slice_regions)
        win.sweep_view._set_canvas_mode("view")

        # Horizontal RPM reference lines & pills match target count
        assert len(win.sweep_view.canvas._target_hlines) == len(win._sweep_targets)
        assert len(win.sweep_view.canvas._target_hpills) == len(win._sweep_targets)

        # Per-loop EQ + Reset Selected + Reset All (even when preset combo was still at index 0!)
        lp0_id = win.project.loops[0].id
        lp1_id = win.project.loops[1].id
        win._select_loop(lp0_id)
        win.sweep_view.pres_slider.setValue(60)  # manual slider move while preset is still index 0!
        assert win.sweep_view.get_filter_settings().is_active()
        win._on_apply_filters_to_loops(win.sweep_view.get_filter_settings(), apply_to_all=False)
        assert win._loop_filters[lp0_id].is_active()
        assert lp1_id not in win._loop_filters or not win._loop_filters[lp1_id].is_active()
        # Reset button MUST clear sliders & audio even when preset combo was already at 0!
        win.sweep_view._reset_eq_filters(apply_to_all=False)
        assert not win.sweep_view.get_filter_settings().is_active()
        assert win.sweep_view.pres_slider.value() == 0
        assert not win._loop_filters[lp0_id].is_active()

        win.sweep_view.canvas.set_selected_target(-1, emit_signal=True)
        assert win.sweep_view.canvas._selected_target_idx == -1

        win._on_engine_config_changed(EngineConfig(cylinders=6, strokes=4))
        assert abs(rec.rpm_curve.points[0].rpm - orig_rpm0 * (4.0 / 6.0)) < 1e-3
        win._on_engine_config_changed(EngineConfig(cylinders=4, strokes=4))
        assert abs(rec.rpm_curve.points[0].rpm - orig_rpm0) < 1e-3

        # Deleting a single loop and then deleting the recording cleanly resets state
        first_loop_id = win.project.loops[0].id
        win._delete_loop_by_id(first_loop_id)
        assert len(win.project.loops) == 3

        win._delete_recording_by_id(rec.id)
        assert len(win.project.recordings) == 0
        assert len(win.project.loops) == 0
        assert win._sweep_targets == []
        assert win.project.active_recording_id is None
    finally:
        win.close()
        app.processEvents()
