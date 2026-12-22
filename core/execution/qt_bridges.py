# Author: Professor Thiago Santos at UFOP, Brazil
from __future__ import annotations

import queue
import threading
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QObject, Signal, Slot

from core.execution.telemetry import write_json_atomic


class LLMTaskBridge(QObject):
    """Run a callable in a QThread and emit result/error back to the UI thread."""

    result_ready = Signal(object)
    partial_update = Signal(object)
    error = Signal(str)
    done = Signal()

    def __init__(self, fn: Callable[..., Any], *, use_partial_callback: bool = False) -> None:
        super().__init__()
        self._fn = fn
        self._use_partial_callback = bool(use_partial_callback)

    @Slot()
    def run(self) -> None:
        try:
            if self._use_partial_callback:
                result = self._fn(self.partial_update.emit)
            else:
                result = self._fn()
        except Exception as exc:  # noqa: BLE001
            self.error.emit(str(exc))
        else:
            self.result_ready.emit(result)
        finally:
            self.done.emit()


class BackgroundCall(QObject):
    """Run ``fn()`` in a plain thread and deliver ``(result, error)`` in the thread that owns this object.

    The thread is not a daemon: a file being written when the application quits is still completed.
    """

    finished = Signal(object, str)

    def __init__(self, fn: Callable[[], Any], *, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._fn = fn
        self._thread = threading.Thread(target=self._run, name="emopylab-background")

    def start(self) -> None:
        self._thread.start()

    def wait(self, timeout: float | None = None) -> bool:
        """Block until the call ends; ``False`` on timeout. ``finished`` is still delivered by the event loop."""
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def _run(self) -> None:
        try:
            result, error = self._fn(), ""
        except Exception as exc:  # noqa: BLE001
            result, error = None, str(exc) or type(exc).__name__
        try:
            self.finished.emit(result, error)
        except RuntimeError:  # the owner was destroyed while the call was running
            pass


class BackgroundJsonWriter(QObject):
    """Write JSON files outside the interface thread, one at a time and in the order they were requested."""

    #: success, path, error message
    finished = Signal(bool, str, str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._jobs: queue.Queue[tuple[Path, Any]] = queue.Queue()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def save(self, path: str | Path, data: Any) -> None:
        """Queue one file. ``data`` must not be modified until ``finished`` is emitted."""
        with self._lock:
            self._jobs.put((Path(path), data))
            if self._thread is None:
                self._thread = threading.Thread(target=self._drain, name="emopylab-json-writer")
                self._thread.start()

    @property
    def busy(self) -> bool:
        return self._thread is not None

    def wait(self, timeout: float | None = None) -> bool:
        """Block until every queued file is on disk; ``False`` on timeout."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return self._thread is None

    def _drain(self) -> None:
        while True:
            with self._lock:
                if self._jobs.empty():
                    self._thread = None
                    return
                path, data = self._jobs.get()
            error = ""
            try:
                write_json_atomic(path, data)
            except Exception as exc:  # noqa: BLE001
                error = str(exc) or type(exc).__name__
            del data
            try:
                self.finished.emit(not error, str(path), error)
            except RuntimeError:  # the owner was destroyed; the file is written all the same
                pass
