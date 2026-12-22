"""Background worker infrastructure for non-blocking DSP and export tasks."""

from __future__ import annotations

import threading
import traceback
from typing import Any, Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal


class CancelledError(Exception):
    """Raised inside a worker when the user requests cancellation."""


class CancellationToken:
    """Thread-safe cancellation flag and progress reporter."""

    def __init__(self, progress_cb: Callable[[int, str], None] | None = None) -> None:
        self._event = threading.Event()
        self._progress_cb = progress_cb

    def cancel(self) -> None:
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def check_cancelled(self) -> None:
        if self._event.is_set():
            raise CancelledError("Operation cancelled by user.")

    def report(self, percent: int, message: str = "") -> None:
        self.check_cancelled()
        if self._progress_cb is not None:
            self._progress_cb(int(max(0, min(100, percent))), message)


class WorkerSignals(QObject):
    progress = Signal(int, str)
    finished = Signal(object)
    error = Signal(str)
    cancelled = Signal()


class FunctionWorker(QRunnable):
    """Execute a function on the Qt global thread pool with progress and cancellation."""

    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self.signals = WorkerSignals()
        self.token = CancellationToken(progress_cb=self._emit_progress)

    def _emit_progress(self, percent: int, message: str) -> None:
        self.signals.progress.emit(percent, message)

    def cancel(self) -> None:
        self.token.cancel()

    def run(self) -> None:
        try:
            result = self.fn(*self.args, token=self.token, **self.kwargs)
        except CancelledError:
            self.signals.cancelled.emit()
        except Exception as exc:
            detail = f"{exc}\n\n{traceback.format_exc()}"
            self.signals.error.emit(detail)
        else:
            if self.token.is_cancelled:
                self.signals.cancelled.emit()
            else:
                self.signals.finished.emit(result)


def run_in_background(
    fn: Callable[..., Any],
    *args: Any,
    on_finished: Callable[[Any], None] | None = None,
    on_error: Callable[[str], None] | None = None,
    on_progress: Callable[[int, str], None] | None = None,
    on_cancelled: Callable[[], None] | None = None,
    **kwargs: Any,
) -> FunctionWorker:
    """Create, connect, and schedule a FunctionWorker on QThreadPool."""
    worker = FunctionWorker(fn, *args, **kwargs)
    if on_finished is not None:
        worker.signals.finished.connect(on_finished)
    if on_error is not None:
        worker.signals.error.connect(on_error)
    if on_progress is not None:
        worker.signals.progress.connect(on_progress)
    if on_cancelled is not None:
        worker.signals.cancelled.connect(on_cancelled)
    QThreadPool.globalInstance().start(worker)
    return worker
