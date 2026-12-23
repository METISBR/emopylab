"""Optional local-AI startup flow for EmoPyLab.

The scientific workspace never requires a local LLM. This module provides a
small visual bootstrap surface, lets a user opt into MLX-LM per session,
validates OpenAI-compatible endpoints strictly, and starts model loading in
the background only after that explicit choice.
"""

from __future__ import annotations

import json
import logging
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional
logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_MLX_PORT = 8080
StatusCallback = Callable[[dict[str, Any]], None]


@dataclass(frozen=True)
class EndpointProbe:
    """Validated result of checking an OpenAI-compatible models endpoint."""

    status: str
    base_url: str
    models: tuple[str, ...] = ()
    detail: str = ""

    @property
    def ready(self) -> bool:
        return self.status == "ready"

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "base_url": self.base_url,
            "models": list(self.models),
            "detail": self.detail,
            "ready": self.ready,
        }


@dataclass(frozen=True)
class SplashDecision:
    """The session-level local-AI decision made in the startup splash."""

    use_local_ai: bool
    base_url: str
    port: int
    already_ready: bool = False
    probe_status: str = "not_listening"


@dataclass(frozen=True)
class LLMStartupUpdate:
    """One visible lifecycle transition emitted by local-AI startup."""

    stage: str
    message: str
    state: str = "working"
    elapsed_seconds: int = 0
    progress: int | None = None
    terminal: bool = False
    ready: bool = False
    base_url: str = DEFAULT_BASE_URL

    def as_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "message": self.message,
            "state": self.state,
            "elapsed_seconds": self.elapsed_seconds,
            "progress": self.progress,
            "terminal": self.terminal,
            "ready": self.ready,
            "base_url": self.base_url,
        }


def base_url_for_port(port: int) -> str:
    """Return the canonical local OpenAI-compatible URL for a port."""
    return f"http://127.0.0.1:{int(port)}/v1"


def probe_openai_models(base_url: str, timeout: float = 0.75) -> EndpointProbe:
    """Strictly validate ``GET /models`` instead of trusting HTTP 200 alone.

    Ports in _BLOCKED_PORTS are unconditionally rejected — they belong to
    non-emopylab services (e.g. 20128 = omp/9router local gateway) that happen
    to expose an OpenAI-compatible /models endpoint.
    """
    # Ports that must never be used as an LLM backend, regardless of response.
    _BLOCKED_PORTS: frozenset[int] = frozenset({20128})

    normalized = str(base_url).rstrip("/")
    # Extract port from URL and reject immediately if blocked.
    try:
        import urllib.parse as _urlparse
        _parsed_port = _urlparse.urlparse(normalized).port
        if _parsed_port in _BLOCKED_PORTS:
            return EndpointProbe("not_listening", normalized, detail=f"Port {_parsed_port} is reserved for internal services.")
    except Exception:
        pass

    url = f"{normalized}/models"
    try:
        with urllib.request.urlopen(url, timeout=max(0.05, float(timeout))) as response:
            content_type = str(response.headers.get("Content-Type", "")).lower()
            raw = response.read(256 * 1024)
    except urllib.error.HTTPError as exc:
        return EndpointProbe("invalid_response", normalized, detail=f"HTTP {exc.code}")
    except (urllib.error.URLError, ConnectionError, TimeoutError, socket.timeout, OSError) as exc:
        return EndpointProbe("not_listening", normalized, detail=str(exc))

    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        status = "wrong_service" if "text/html" in content_type else "invalid_response"
        detail = "Endpoint returned HTML, not an OpenAI-compatible model list." if status == "wrong_service" else "Endpoint did not return JSON."
        return EndpointProbe(status, normalized, detail=detail)

    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        return EndpointProbe("invalid_response", normalized, detail="JSON did not contain a models data list.")

    model_ids = tuple(
        str(entry.get("id", "")).strip()
        for entry in payload["data"]
        if isinstance(entry, dict) and str(entry.get("id", "")).strip()
    )
    if not model_ids:
        return EndpointProbe("invalid_response", normalized, detail="Model list contained no model identifiers.")
    return EndpointProbe("ready", normalized, model_ids)


def wait_for_server(
    base_url: str,
    timeout: float = 30.0,
    poll_interval: float = 0.5,
    request_timeout: float = 0.75,
) -> bool:
    """Poll a strictly validated OpenAI-compatible ``/models`` endpoint."""
    deadline = time.monotonic() + max(0.0, float(timeout))
    while time.monotonic() < deadline:
        result = probe_openai_models(
            base_url,
            timeout=min(max(0.05, request_timeout), max(0.05, deadline - time.monotonic())),
        )
        if result.ready:
            return True
        time.sleep(min(max(0.05, poll_interval), max(0.05, deadline - time.monotonic())))
    return False


def wait_for_port(
    host: str,
    port: int,
    timeout: float = 5.0,
    poll_interval: float = 0.25,
) -> bool:
    """Open a TCP socket repeatedly until it succeeds or ``timeout`` expires."""
    deadline = time.monotonic() + max(0.0, float(timeout))
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, int(port)), timeout=0.5):
                return True
        except (ConnectionRefusedError, socket.timeout, OSError):
            time.sleep(min(max(0.05, poll_interval), max(0.05, deadline - time.monotonic())))
    return False


def find_available_local_port(preferred_port: int = DEFAULT_MLX_PORT, span: int = 32) -> int | None:
    """Return a free loopback TCP port without altering any occupied service."""
    for port in range(int(preferred_port), int(preferred_port) + max(1, int(span))):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    return None


class LocalLLMStartupCoordinator:
    """Best-effort background startup for an explicitly requested local LLM."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        model: Optional[str] = None,
        port: int = DEFAULT_MLX_PORT,
        readiness_timeout: float = 120.0,
        status_callback: StatusCallback | None = None,
        auto_start: bool = True,
    ) -> None:
        self.base_url = str(base_url).rstrip("/")
        self.model = model
        self.port = int(port)
        self.readiness_timeout = max(1.0, float(readiness_timeout))
        self.auto_start = bool(auto_start)
        self._status_callback = status_callback
        self._cancel_event = threading.Event()
        self._done_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._ready = False
        self._last_update: dict[str, Any] | None = None

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def running(self) -> bool:
        return bool(self._thread is not None and self._thread.is_alive())

    def start(self) -> "LocalLLMStartupCoordinator":
        with self._lock:
            if self.running or self._done_event.is_set():
                return self
            self._thread = threading.Thread(target=self._run, name="emopylab-local-llm-startup", daemon=True)
            self._thread.start()
        return self

    def cancel_waiting(self) -> None:
        """Stop waiting; never terminate a user-owned or shared MLX process."""
        self._cancel_event.set()

    def wait(self, timeout: float | None = None) -> bool:
        self._done_event.wait(timeout)
        return self._ready

    def run_blocking(self) -> bool:
        self._run()
        return self._ready

    def _emit(
        self,
        stage: str,
        message: str,
        *,
        started_at: float,
        state: str = "working",
        progress: int | None = None,
        terminal: bool = False,
        ready: bool = False,
    ) -> None:
        update = LLMStartupUpdate(
            stage=stage,
            message=message,
            state=state,
            elapsed_seconds=int(max(0.0, time.monotonic() - started_at)),
            progress=progress,
            terminal=terminal,
            ready=ready,
            base_url=self.base_url,
        ).as_dict()
        self._last_update = update
        if self._status_callback is None:
            print(f"[emopylab-startup] {message}", flush=True)
            return
        try:
            self._status_callback(update)
        except Exception:  # noqa: BLE001
            logger.exception("Local LLM startup status callback failed")

    def _finish(self, stage: str, message: str, *, state: str, started_at: float, ready: bool = False) -> None:
        self._ready = bool(ready)
        self._emit(stage, message, state=state, started_at=started_at, progress=100, terminal=True, ready=ready)
        self._done_event.set()

    def _run(self) -> None:
        started_at = time.monotonic()
        try:
            from .local_llm import (
                auto_backend_status,
                ensure_mlx_server_running,
                is_apple_silicon,
                llama_cpp_python_available,
                select_local_model,
            )

            self._emit("runtime", "Inspecting local AI runtime…", started_at=started_at, progress=10)
            probe = probe_openai_models(self.base_url, timeout=0.5)
            if probe.ready:
                self._finish("ready", f"Local AI is ready at {self.base_url}.", state="success", started_at=started_at, ready=True)
                return
            if self._cancel_event.is_set():
                self._finish("cancelled", "Local AI loading canceled. EmoPyLab remains fully available.", state="idle", started_at=started_at)
                return

            # Resolve the model from models/ at run time; never use a hardcoded name.
            choice = select_local_model(self.model)
            model_label = str(choice["filename"]) if choice else "no local model in models/"
            if choice is None:
                self._finish("unavailable", "No GGUF model found in models/; local AI unavailable. EmoPyLab remains fully available.", state="idle", started_at=started_at)
                return
            if probe.status == "wrong_service":
                self._finish("port_conflict", f"{self.base_url} belongs to another app; local AI was not started.", state="warning", started_at=started_at)
                return
            if choice["format"] == "gguf" and llama_cpp_python_available():
                self._finish("ready", f"Local AI is available in-process from models/{model_label}.", state="success", started_at=started_at, ready=True)
                return

            status = auto_backend_status()
            if not (self.auto_start and is_apple_silicon() and bool(status.get("mlx_available"))):
                self._finish("unavailable", f"Local AI backend unavailable for models/{model_label}. EmoPyLab remains fully available.", state="idle", started_at=started_at)
                return

            self._emit("starting", f"Starting mlx-lm for models/{model_label}…", started_at=started_at, progress=35)
            if not ensure_mlx_server_running(self.base_url, None, self.port, start_if_missing=True):
                self._finish("unavailable", f"Could not serve models/{model_label} with mlx-lm.", state="warning", started_at=started_at)
                return

            deadline = time.monotonic() + self.readiness_timeout
            while not self._cancel_event.is_set() and time.monotonic() < deadline:
                elapsed = int(max(0.0, time.monotonic() - started_at))
                self._emit("loading", f"Loading {model_label} from models/ — {elapsed} s elapsed. The workspace is ready to use.", started_at=started_at)
                if wait_for_server(self.base_url, timeout=min(0.75, max(0.05, deadline - time.monotonic())), poll_interval=0.1, request_timeout=0.35):
                    self._finish("ready", f"Local AI is ready at {self.base_url}.", state="success", started_at=started_at, ready=True)
                    return

            if self._cancel_event.is_set():
                self._finish("cancelled", "Local AI continues independently; EmoPyLab remains fully available.", state="idle", started_at=started_at)
            else:
                self._finish("timeout", f"Local AI is still starting ({model_label}). EmoPyLab remains fully available.", state="warning", started_at=started_at)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Local AI startup coordinator failed")
            self._finish("error", f"Local AI startup could not be checked ({exc}). EmoPyLab remains fully available.", state="warning", started_at=started_at)


def _load_splash_tokens() -> dict[str, Any]:
    """Load EmoPyLab visual roles without making the headless path depend on Qt."""
    tokens: dict[str, Any] = {
        "primary": "#0E6577",
        "primary_dark": "#0A4D5C",
        "primary_subtle": "#E0F2F5",
        "success": "#0E6577",
        "warning": "#F2B93B",
        "danger": "#F97066",
        "surface": "#111827",
        "surface_variant": "#1F2937",
        "text_primary": "#F8FAFC",
        "text_secondary": "#CBD5E1",
        "text_muted": "#94A3B8",
        "border": "#334155",
        "border_light": "#253247",
        "splash_blue": "#55B8C8",
        "font_family": "Segoe UI",
        "logo_gradient": ("#E39E15", "#3FB169", "#0EA5E9"),
    }
    try:
        from styles import AppStyles  # type: ignore
        colors = AppStyles.colors
        typography = AppStyles.typography
        for key in tuple(tokens):
            if hasattr(colors, key):
                tokens[key] = getattr(colors, key)
        tokens["font_family"] = typography.font_family
    except Exception:
        pass
    return tokens


def _make_progress_bar(maximum: int, track_color: str, stops: tuple[str, ...]) -> Any:
    """Slim progress bar in the colors of the logo, with a highlight that keeps travelling while the value stands still."""
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath
    from PySide6.QtWidgets import QProgressBar

    track = QColor(track_color)

    class SplashProgressBar(QProgressBar):
        phase = 0.0

        def paintEvent(self, event: Any) -> None:  # noqa: N802
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            area = QRectF(self.rect())
            radius = area.height() / 2
            painter.setBrush(track)
            painter.drawRoundedRect(area, radius, radius)
            share = self.value() / max(1, self.maximum())
            if share > 0:
                filled = QRectF(area)
                filled.setWidth(max(area.height(), area.width() * share))
                shape = QPainterPath()
                shape.addRoundedRect(filled, radius, radius)
                base = QLinearGradient(0, 0, area.width(), 0)
                for index, color in enumerate(stops):
                    base.setColorAt(index / max(1, len(stops) - 1), QColor(color))
                painter.fillPath(shape, base)
                center = (self.phase * 1.4 - 0.2) * area.width()
                glow = QLinearGradient(center - 60, 0, center + 60, 0)
                glow.setColorAt(0, QColor(255, 255, 255, 0))
                glow.setColorAt(0.5, QColor(255, 255, 255, 130))
                glow.setColorAt(1, QColor(255, 255, 255, 0))
                painter.fillPath(shape, glow)
            painter.end()

    bar = SplashProgressBar()
    bar.setRange(0, maximum)
    bar.setValue(0)
    bar.setTextVisible(False)
    return bar


class EmoPyLabStartupSplash:
    """Startup splash screen of EmoPyLab.

    :meth:`run_with_progress` runs a loading step in a worker thread while the splash stays alive; the bar follows
    the fraction the step reports. :meth:`update_progress` serves the steps that must run in the interface thread.
    """

    #: Internal steps of the bar per percentage point; fine steps make the movement continuous.
    BAR_SCALE = 10

    def __init__(
        self,
        qt_app: Optional[Any] = None,
        *,
        preferred_port: int = DEFAULT_MLX_PORT,
        base_url: str | None = None,
    ) -> None:
        self.qt_app = qt_app
        self.port = int(preferred_port)
        self.target_url = str(base_url or base_url_for_port(self.port)).rstrip("/")
        self.probe = EndpointProbe("not_listening", self.target_url)
        self._widget: Any = None
        self._progress_bar: Any = None
        self._status_label: Any = None
        self._sub_label: Any = None
        self._step_label: Any = None
        self._footer_label: Any = None
        self._llm_coordinator: LocalLLMStartupCoordinator | None = None
        self._target = 0.0
        self._create_ui()

    def _create_ui(self) -> None:
        if self.qt_app is None:
            return
        try:
            from PySide6.QtCore import Qt
            from PySide6.QtGui import QColor, QFont, QPixmap
            from PySide6.QtWidgets import (
                QFrame,
                QGraphicsDropShadowEffect,
                QHBoxLayout,
                QLabel,
                QVBoxLayout,
                QWidget,
            )

            tokens = _load_splash_tokens()
            bg_color = "#0f172a"
            card_bg = "#1e293b"
            text_color = "#f8fafc"
            sub_color = "#94a3b8"
            milestone_color = "#cbd5e1"
            accent_cyan = "#55B8C8"  # brand accent on the dark splash
            border_color = tokens["border"]

            self._widget = QWidget()
            self._widget.setWindowFlags(
                Qt.WindowType.SplashScreen
                | Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
            )
            self._widget.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            self._widget.setFixedSize(580, 380)

            root_layout = QVBoxLayout(self._widget)
            root_layout.setContentsMargins(16, 16, 16, 16)
            root_layout.setSpacing(0)

            container = QFrame()
            container.setObjectName("SplashContainer")
            container.setStyleSheet(f"""
                QFrame#SplashContainer {{
                    background-color: {bg_color};
                    border: 1px solid {border_color};
                    border-radius: 12px;
                }}
            """)

            shadow = QGraphicsDropShadowEffect(container)
            shadow.setBlurRadius(28)
            shadow.setColor(QColor(0, 0, 0, 180))
            shadow.setOffset(0, 8)
            container.setGraphicsEffect(shadow)

            main_layout = QVBoxLayout(container)
            main_layout.setContentsMargins(28, 24, 28, 24)
            main_layout.setSpacing(14)

            # Header / Logo area
            header_layout = QHBoxLayout()
            header_layout.setSpacing(18)
            header_layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)

            logo_path = Path(__file__).resolve().parent.parent.parent / "emopylab.png"
            logo_label = QLabel()
            if logo_path.exists():
                pix = QPixmap(str(logo_path)).scaled(
                    120,
                    120,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                logo_label.setPixmap(pix)
            logo_label.setFixedSize(120, 120)
            logo_label.setStyleSheet("background: transparent; border: none;")
            header_layout.addWidget(logo_label)

            title_vbox = QVBoxLayout()
            title_vbox.setSpacing(4)
            title_vbox.setAlignment(Qt.AlignmentFlag.AlignVCenter)

            title_lbl = QLabel("EmoPyLab")
            title_lbl.setStyleSheet(
                f"font-size: 22px; font-weight: 800; color: {text_color}; letter-spacing: -0.5px; background: transparent; border: none;"
            )

            subtitle_lbl = QLabel("Tensor-Native Evolutionary Multi/Many-Objective Optimization")
            subtitle_lbl.setWordWrap(True)
            subtitle_lbl.setStyleSheet(
                f"font-size: 13px; font-weight: 500; color: {sub_color}; line-height: 1.3; background: transparent; border: none;"
            )

            badge_lbl = QLabel("Scientific Workstation & Offline AI Agent")
            badge_lbl.setStyleSheet(
                f"font-size: 11px; font-weight: 600; color: {accent_cyan}; background: transparent; border: none;"
            )

            title_vbox.addWidget(title_lbl)
            title_vbox.addWidget(subtitle_lbl)
            title_vbox.addWidget(badge_lbl)
            header_layout.addLayout(title_vbox, 1)

            main_layout.addLayout(header_layout)

            # Card container for loading status & progress bar
            card = QFrame()
            card.setObjectName("StatusCard")
            card.setStyleSheet(f"""
                QFrame#StatusCard {{
                    background-color: {card_bg};
                    border: 1px solid {border_color};
                    border-radius: 8px;
                }}
            """)
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(16, 12, 16, 12)
            card_layout.setSpacing(8)

            status_header = QHBoxLayout()
            self._status_label = QLabel("Starting EmoPyLab")
            self._status_label.setStyleSheet(
                f"font-size: 12px; font-weight: 600; color: {milestone_color}; background: transparent; border: none;"
            )
            status_header.addWidget(self._status_label, 1)

            self._step_label = QLabel("0%")
            self._step_label.setStyleSheet(
                f"font-size: 11px; font-weight: 700; color: {accent_cyan}; background: transparent; border: none;"
            )
            status_header.addWidget(self._step_label, 0)
            card_layout.addLayout(status_header)

            self._progress_bar = _make_progress_bar(100 * self.BAR_SCALE, "#334155", tokens["logo_gradient"])
            self._progress_bar.setFixedHeight(6)
            card_layout.addWidget(self._progress_bar)

            self._sub_label = QLabel("Preparing the scientific workspace")
            self._sub_label.setStyleSheet(
                f"font-size: 11px; color: {sub_color}; background: transparent; border: none;"
            )
            card_layout.addWidget(self._sub_label)

            main_layout.addWidget(card)

            footer = QLabel()
            footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
            main_layout.addWidget(footer)
            self._footer_label = footer
            self._footer_color = sub_color
            self._refresh_local_model_footer()
            root_layout.addWidget(container)

            # Center on screen
            screen = self.qt_app.primaryScreen()
            if screen:
                geo = screen.availableGeometry()
                x = geo.center().x() - 290
                y = geo.center().y() - 190
                self._widget.move(x, y)
        except Exception as exc:
            logger.debug("Could not build graphical splash screen: %s", exc)
            self._widget = None

    def show(self) -> "EmoPyLabStartupSplash":
        if self._widget is not None:
            try:
                self._widget.show()
                if self.qt_app is not None:
                    self.qt_app.processEvents()
            except Exception:
                pass
        return self

    def _draw_frame(self, elapsed: float, *, jump: bool = False) -> None:
        """Move the bar toward the target (all the way with ``jump``) and advance the highlight."""
        bar = self._progress_bar
        if bar is None:
            return
        goal = self._target * self.BAR_SCALE
        value = float(bar.value())
        if jump or goal - value < 1.0:
            value = max(value, goal)
        else:
            value += max(1.0, (goal - value) * min(1.0, elapsed * 9.0))
        bar.setValue(int(min(value, max(goal, bar.value()))))
        bar.phase = (bar.phase + elapsed / 1.6) % 1.0
        bar.update()
        if self._step_label is not None:
            self._step_label.setText(f"{bar.value() // self.BAR_SCALE}%")

    def update_progress(
        self,
        value: float,
        message: str,
        detail: str | None = None,
        step_text: str | None = None,
    ) -> None:
        """Show ``value`` percent and redraw once. For steps that run in the interface thread."""
        if self._widget is None:
            return
        try:
            self._target = max(self._target, min(100.0, float(value)))
            self._draw_frame(0.05, jump=True)
            if self._status_label is not None:
                self._status_label.setText(str(message))
            if self._sub_label is not None and detail:
                self._sub_label.setText(str(detail))
            if self._step_label is not None and step_text:
                self._step_label.setText(str(step_text))
            self._refresh_local_model_footer()
            self._pump()
        except Exception:  # noqa: BLE001  (the splash never prevents the workspace from opening)
            logger.debug("Splash update failed", exc_info=True)

    def _pump(self) -> None:
        if self.qt_app is not None:
            from PySide6.QtCore import QEventLoop

            # No clicks or keys: the workspace behind the splash is still being built.
            self.qt_app.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)

    def run_with_progress(
        self,
        job: Callable[[Callable[[float, str], None]], Any],
        *,
        start: float,
        end: float,
        title: str,
    ) -> Any:
        """Run ``job(progress)`` in a worker thread and return its result, or raise its exception.

        ``job`` calls ``progress(fraction, detail)`` with the fraction done, 0 to 1, shown between ``start`` and
        ``end`` percent. ``job`` must not touch widgets.
        """
        if self._widget is None or self.qt_app is None:
            return job(lambda _fraction, _detail: None)

        from PySide6.QtCore import QEventLoop, QTimer

        latest: list[tuple[float, str]] = [(0.0, "")]
        outcome: dict[str, Any] = {}

        def report(fraction: float, detail: str) -> None:
            latest[0] = (float(fraction), str(detail))

        def work() -> None:
            try:
                outcome["result"] = job(report)
            except BaseException as exc:  # noqa: BLE001  (raised again below, in the calling thread)
                outcome["error"] = exc

        self._target = max(self._target, float(start))
        if self._status_label is not None:
            self._status_label.setText(title)
        worker = threading.Thread(target=work, name="emopylab-startup", daemon=True)
        loop = QEventLoop()
        timer = QTimer()
        clock = [time.monotonic()]

        def frame() -> None:
            now = time.monotonic()
            elapsed, clock[0] = now - clock[0], now
            fraction, detail = latest[0]
            self._target = max(self._target, start + (end - start) * min(1.0, max(0.0, fraction)))
            if self._sub_label is not None and detail:
                self._sub_label.setText(detail)
            self._draw_frame(elapsed)
            if not worker.is_alive():
                loop.quit()

        timer.timeout.connect(frame)
        timer.start(16)
        worker.start()
        loop.exec()
        timer.stop()
        worker.join()
        if "error" in outcome:
            raise outcome["error"]
        return outcome.get("result")

    def _refresh_local_model_footer(self) -> None:
        """Name the model found in ``models/`` right now, shortened to the width of the splash."""
        if self._footer_label is None:
            return
        try:
            from PySide6.QtCore import Qt

            from .local_llm import active_local_model_name

            name = active_local_model_name()
            self._footer_label.setStyleSheet(
                f"font-size: 11px; color: {self._footer_color}; background: transparent; border: none;"
            )
            self._footer_label.ensurePolished()
            text = f"Local AI model: {name}" if name else "No local AI model in models/"
            self._footer_label.setText(
                self._footer_label.fontMetrics().elidedText(text, Qt.TextElideMode.ElideMiddle, 480)
            )
        except Exception:  # noqa: BLE001
            pass

    def update_step(self, step: int, detail: str | None = None, *, completed_through: int | None = None) -> None:
        from .local_llm import active_local_model_name as _active_model_name
        model = _active_model_name() or "no local model in models/"
        milestones = [
            ("Initializing Tensor Runtime & Hardware Acceleration...", "Detecting PyTorch CUDA/MPS, JAX, Apple MLX, and CPU SIMD"),
            (f"Loading Local AI Engine ({model})...", f"Initializing offline AI model from models/"),
            ("Loading the scientific catalog", "Algorithms, problems, metrics and operators"),
            ("Workspace Ready.", "Scientific Workspace Initialized"),
        ]
        idx = max(0, min(step - 1, len(milestones) - 1))
        title, default_detail = milestones[idx]
        pct = min(100, int(step * 25))
        self.update_progress(pct, title, detail or default_detail, step_text=f"Phase {step}/4")

    def start_background_llm_probe(self) -> None:
        """Probe or initialize the local LLM in background without blocking GUI."""
        if self._llm_coordinator is not None and self._llm_coordinator.running:
            return
        self._llm_coordinator = LocalLLMStartupCoordinator(
            base_url=self.target_url,
            port=self.port,
            readiness_timeout=120.0,
            auto_start=True,
        )
        self._llm_coordinator.start()

    def choose_local_ai(self) -> SplashDecision:
        return SplashDecision(
            use_local_ai=True,
            base_url=self.target_url,
            port=self.port,
            probe_status=self.probe.status,
        )

    def close(self) -> None:
        if self._widget is not None:
            try:
                self._widget.close()
                self._widget.deleteLater()
                self._widget = None
            except Exception:
                pass

    def complete(self, summary: str | None = None) -> None:
        self.update_progress(100, "Workspace ready", summary or "Opening the workspace")
        if self.qt_app is not None:
            try:
                self.qt_app.processEvents()
            except Exception:
                pass
        self.close()


def show_startup_splash(
    qt_app: Optional[Any],
    *,
    preferred_port: int = DEFAULT_MLX_PORT,
    base_url: str | None = None,
) -> SplashDecision:
    """Senior non-blocking splash screen that shows loading milestones and starts local AI."""
    splash = EmoPyLabStartupSplash(qt_app, preferred_port=preferred_port, base_url=base_url)
    splash.show()
    splash.update_progress(
        25,
        "Initializing Tensor Runtime & Hardware Acceleration...",
        "Detecting PyTorch CUDA/MPS, JAX, Apple MLX, and CPU SIMD",
        step_text="Phase 1/4",
    )
    splash.update_step(2)
    splash.update_progress(
        75,
        "Loading the scientific catalog",
        "Algorithms, problems, metrics and operators",
        step_text="Phase 3/4",
    )
    decision = splash.choose_local_ai()
    splash.update_progress(
        100,
        "Workspace Ready.",
        "Opening EmoPyLab Scientific Desktop Workstation…",
        step_text="Phase 4/4",
    )
    splash.complete()
    return decision

def ensure_llm_ready_or_skip(
    qt_app: Optional[Any] = None,
    base_url: str = DEFAULT_BASE_URL,
    model: Optional[str] = None,
    port: int = DEFAULT_MLX_PORT,
    timeout: float = 120.0,
    auto_start: bool = True,
) -> bool:
    """Legacy blocking API retained for CLI/headless callers only."""
    _ = qt_app
    coordinator = LocalLLMStartupCoordinator(
        base_url=base_url,
        model=model,
        port=port,
        readiness_timeout=timeout,
        auto_start=auto_start,
    )
    return coordinator.run_blocking()


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MLX_PORT",
    "EndpointProbe",
    "LLMStartupUpdate",
    "EmoPyLabStartupSplash",
    "SplashDecision",
    "base_url_for_port",
    "ensure_llm_ready_or_skip",
    "find_available_local_port",
    "probe_openai_models",
    "show_startup_splash",
    "wait_for_port",
    "wait_for_server",
]
