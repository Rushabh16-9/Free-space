"""PySide6 dark frosted-glass morphing overlay for Freefall on Windows.

Features:
- Expanded dark-glass card (bottom-center) while idle/listening with full wrapped transcript
- Smoothly morphs into a compact top-center glass pill while Freefall is executing
- Full-screen click-through frosted blur + subtle edge glow while working
  (excluded from screen capture via WDA_EXCLUDEFROMCAPTURE so vision models see cleanly)
- Gradient sound-reactive waveform + idle/working breathing animation
- Start (▶), Stop (■), Cancel/Close (✕ / Esc), draggable anywhere
- Keeps Freefall voice mode (--live --yes-live --no-confirm --voice), whisper:turbo,
  and auto-fallback to Ollama on Gemini 429
"""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
import sys
import threading
from collections import deque
from pathlib import Path

import numpy as np
import sounddevice as sd
from PySide6.QtCore import (
    QEasingCurve,
    QObject,
    QPropertyAnimation,
    QRect,
    QRectF,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFontMetrics,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRegion,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from freefall.audio import local_speech
from freefall.audio.utterance import clean_transcript
from freefall.audio.vad import EnergyVAD, rms_dbfs
from freefall.doc_converter import find_document_paths
from freefall.model_router import MODEL_SPECS, ModelRouter

ENV_FILE = ROOT / ".env"
FREEFALL_EXE = ROOT / ".venv" / "Scripts" / "freefall.exe"

MODEL_CHAIN: list[tuple[str, str]] = [(m.spec, m.label) for m in MODEL_SPECS]
PRIMARY_PROVIDER = MODEL_CHAIN[0][0]
FALLBACK_PROVIDER = MODEL_CHAIN[-1][0]
DEFAULT_STT = "whisper:turbo"

BARS = 16
SENSITIVITY = 7.5
USE_WINDOWS_BLUR = True
BLUR_SCREEN_WHEN_WORKING = True

EXPANDED_SIZE = (560, 174)
COMPACT_SIZE = (460, 48)


def load_env_file(path: Path) -> dict[str, str]:
    """Load KEY=VALUE pairs from .env into a copy of the current environment."""
    env = os.environ.copy()
    if not path.exists():
        return env
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if key and value:
            env[key] = value
    return env


def _is_rate_limit(text: str) -> bool:
    low = text.lower()
    return any(
        tok in low
        for tok in (
            "429",
            "503",
            "rate limit",
            "quota",
            "resource_exhausted",
            "exhausted",
            "high demand",
            "unavailable",
            "readtimeout",
            "timed out",
        )
    )


def _ensure_ollama_running() -> bool:
    """Ensure local Ollama server is listening on 127.0.0.1:11434; start it if needed."""
    import socket
    import time

    def _is_up() -> bool:
        try:
            with socket.create_connection(("127.0.0.1", 11434), timeout=0.6):
                return True
        except OSError:
            return False

    if _is_up():
        return True
    try:
        subprocess.Popen(
            ["ollama", "serve"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
    except Exception:
        return False
    for _ in range(16):
        time.sleep(0.35)
        if _is_up():
            return True
    return False


def enable_windows_blur(hwnd: int, abgr_tint: int = 0xAA241B16, rounded: bool = True) -> None:
    """Enable Windows 11 Acrylic frosted blur behind a frameless window."""
    if sys.platform != "win32":
        return
    if rounded:
        try:
            corner = ctypes.c_int(2)  # DWMWCP_ROUND
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                int(hwnd), 33, ctypes.byref(corner), ctypes.sizeof(corner)
            )
        except Exception:
            pass

    class ACCENT(ctypes.Structure):
        _fields_ = [
            ("AccentState", ctypes.c_int),
            ("AccentFlags", ctypes.c_int),
            ("GradientColor", ctypes.c_uint),
            ("AnimationId", ctypes.c_int),
        ]

    class WCA(ctypes.Structure):
        _fields_ = [
            ("Attribute", ctypes.c_int),
            ("Data", ctypes.c_void_p),
            ("SizeOfData", ctypes.c_size_t),
        ]

    # AccentState=4 (ACCENT_ENABLE_ACRYLICBLURBEHIND), GradientColor in AABBGGRR
    accent = ACCENT(4, 2, abgr_tint, 0)
    data = WCA(19, ctypes.cast(ctypes.pointer(accent), ctypes.c_void_p), ctypes.sizeof(accent))
    try:
        ctypes.windll.user32.SetWindowCompositionAttribute(int(hwnd), ctypes.byref(data))
    except Exception:
        pass


def exclude_from_capture(hwnd: int) -> None:
    """Keep overlay visible to the user but invisible to screen capture / vision agents."""
    if sys.platform != "win32":
        return
    try:
        WDA_EXCLUDEFROMCAPTURE = 0x00000011
        ctypes.windll.user32.SetWindowDisplayAffinity(int(hwnd), WDA_EXCLUDEFROMCAPTURE)
    except Exception:
        pass


class WorkerSignals(QObject):
    """Thread-safe signals from audio/Freefall workers to the Qt UI."""

    voice_active = Signal()
    transcribing = Signal()
    heard = Signal(str)     # user's transcribed command
    working = Signal(str)   # active step / execution update
    finished = Signal(str)  # final outcome


class ScreenBlurOverlay(QWidget):
    """Full-screen click-through frosted blur + soft AI glow border while working."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowFlags(
            Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.Tool
            | Qt.WindowTransparentForInput
        )
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setWindowOpacity(0.0)

        self._pulse = 0.0
        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(30)
        self._pulse_timer.timeout.connect(self._tick_pulse)

        self._fade_anim = QPropertyAnimation(self, b"windowOpacity", self)
        self._fade_anim.setDuration(260)
        self._fade_anim.setEasingCurve(QEasingCurve.OutCubic)
        self._fade_anim.finished.connect(self._on_fade_done)
        self._hiding = False

    def _tick_pulse(self) -> None:
        self._pulse += 0.08
        self.update()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        exclude_from_capture(self.winId())
        if USE_WINDOWS_BLUR:
            # Stronger translucent frost (AABBGGRR) for clear desktop blur
            enable_windows_blur(self.winId(), abgr_tint=0x440C0F1A, rounded=False)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect())

        # Smoothly cycling hue for color-transition aura
        h1 = (self._pulse * 0.04) % 1.0
        h2 = (h1 + 0.22) % 1.0
        h3 = (h1 + 0.48) % 1.0

        c1 = QColor.fromHsvF(h1, 0.72, 0.95, 0.14)
        c2 = QColor.fromHsvF(h2, 0.72, 0.95, 0.12)
        c3 = QColor.fromHsvF(h3, 0.72, 0.95, 0.14)

        wash = QLinearGradient(0, 0, r.width(), r.height())
        wash.setColorAt(0.0, c1)
        wash.setColorAt(0.5, c2)
        wash.setColorAt(1.0, c3)
        p.fillRect(r, wash)
        p.fillRect(r, QColor(8, 10, 18, 42))

        # Animated color-transition edge glow while AI is active
        border_alpha = int(145 + 45 * math.sin(self._pulse * 1.4))
        b1 = QColor.fromHsvF(h1, 0.82, 1.0, border_alpha / 255.0)
        b2 = QColor.fromHsvF(h2, 0.82, 1.0, border_alpha / 255.0)
        b3 = QColor.fromHsvF(h3, 0.82, 1.0, border_alpha / 255.0)
        grad = QLinearGradient(0, 0, r.width(), r.height())
        grad.setColorAt(0.0, b1)
        grad.setColorAt(0.5, b2)
        grad.setColorAt(1.0, b3)

        pen = QPen(grad, 3)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawRect(r.adjusted(1.5, 1.5, -1.5, -1.5))

    def fade_in(self) -> None:
        if not BLUR_SCREEN_WHEN_WORKING:
            return
        screen = QApplication.primaryScreen().geometry()
        self.setGeometry(screen)
        self._hiding = False
        self._fade_anim.stop()
        self.show()
        self._pulse_timer.start()
        self._fade_anim.setStartValue(self.windowOpacity())
        self._fade_anim.setEndValue(0.72)
        self._fade_anim.start()

    def fade_out(self) -> None:
        if not self.isVisible():
            return
        self._hiding = True
        self._fade_anim.stop()
        self._fade_anim.setStartValue(self.windowOpacity())
        self._fade_anim.setEndValue(0.0)
        self._fade_anim.start()

    def _on_fade_done(self) -> None:
        if self._hiding:
            self._pulse_timer.stop()
            self.hide()


class GradientWave(QWidget):
    """Sound-reactive & AI-breathing gradient waveform."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(62, 24)
        self.levels = [0.15] * BARS
        self.mode = "idle"  # idle | listening | working

    def set_levels(self, target: list[float]) -> None:
        self.levels = [lv + (t - lv) * 0.38 for lv, t in zip(self.levels, target)]
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)

        grad = QLinearGradient(0, 0, self.width(), 0)
        if self.mode == "listening":
            grad.setColorAt(0.0, QColor("#ffffff"))
            grad.setColorAt(0.5, QColor("#d8d8d8"))
            grad.setColorAt(1.0, QColor("#9a9a9a"))
        elif self.mode == "working":
            grad.setColorAt(0.0, QColor("#ffffff"))
            grad.setColorAt(0.5, QColor("#e7e7e7"))
            grad.setColorAt(1.0, QColor("#ffffff"))
        else:
            grad.setColorAt(0.0, QColor(154, 154, 154, 140))
            grad.setColorAt(1.0, QColor(216, 216, 216, 140))

        p.setBrush(grad)
        bar_w = 2.4
        gap = 1.45
        total_w = BARS * bar_w + (BARS - 1) * gap
        start_x = (self.width() - total_w) / 2.0

        for i, lv in enumerate(self.levels):
            # Subtle bell curve taper so center bars rise higher like Apple/AI waves
            center_weight = 1.0 - 0.45 * abs((i / (BARS - 1)) * 2.0 - 1.0)
            h = max(3.5, min(22.0, lv * 22.0 * center_weight + 2.0))
            x = start_x + i * (bar_w + gap)
            p.drawRoundedRect(QRectF(x, (24.0 - h) / 2.0, bar_w, h), 1.2, 1.2)


class GlassBar(QWidget):
    """Dark frosted-glass morphing overlay wired to Freefall voice & execution."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground)

        self.blur_overlay = ScreenBlurOverlay()

        self.mode = "idle"  # idle | listening | working
        self.is_compact = False
        self.full_status_text = "Freefall"
        self.transcript_text = "Press \u25B6 and speak your command"
        self.heard_task = ""
        self.router = ModelRouter()
        self.active_model_idx = 0
        self._drag_moved = False
        self._press_pos = None

        self.stream: sd.InputStream | None = None
        self.vad: EnergyVAD | None = None
        self.utterance_captured = False
        self.level = 0.0
        self.sound_detected = False
        self.anim_phase = 0.0
        self.hist: deque[float] = deque([0.08] * BARS, maxlen=BARS)
        self.drag_offset = None

        self.proc: subprocess.Popen[str] | None = None
        self.stopped_by_user = False

        self.signals = WorkerSignals()
        self.signals.voice_active.connect(self._on_voice_active)
        self.signals.transcribing.connect(self._on_transcribing)
        self.signals.heard.connect(self._on_heard)
        self.signals.working.connect(self._on_working)
        self.signals.finished.connect(self._on_worker_finished)

        # Warm up whisper:turbo once in background so voice recognition is fast
        local_speech.preload(DEFAULT_STT)

        self._build_ui()

        self.morph_anim = QPropertyAnimation(self, b"geometry", self)
        self.morph_anim.setDuration(320)
        self.morph_anim.setEasingCurve(QEasingCurve.OutCubic)

        self.timer = QTimer(self)
        self.timer.setInterval(20)
        self.timer.timeout.connect(self.tick)
        self.timer.start()

        QShortcut(QKeySequence("Esc"), self).activated.connect(self.close)

        # Start as expanded card near bottom-center
        self.setGeometry(self._expanded_rect())

    def _build_ui(self) -> None:
        self.root_layout = QVBoxLayout(self)
        self.root_layout.setContentsMargins(16, 10, 10, 10)
        self.root_layout.setSpacing(6)

        # Top row: wave + status + Start / Stop / Cancel buttons
        top_row = QHBoxLayout()
        top_row.setSpacing(8)

        self.wave = GradientWave()

        self.status_label = QLabel(self.full_status_text)
        self.status_label.setStyleSheet(
            "color: #ffffff; font-family: 'Inter', 'Segoe UI Variable', 'Segoe UI'; "
            "font-size: 13px; font-weight: 500; letter-spacing: -0.02em; background: transparent;"
        )
        self.status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

        self.toggle_btn = QPushButton("\u25B6")
        self.close_btn = QPushButton("\u2715")

        self.toggle_btn.setToolTip("Start listening")
        self.close_btn.setToolTip("Cancel & close (Esc)")

        for b in (self.toggle_btn, self.close_btn):
            b.setFixedSize(30, 30)
            b.setCursor(Qt.PointingHandCursor)

        self._style_toggle_btn(running=False)
        self.close_btn.setStyleSheet(
            "QPushButton{"
            "background: rgba(8, 8, 8, 140); color: #9a9a9a;"
            "border: 1px solid rgba(255, 255, 255, 40); border-radius: 15px; font-size: 11px;"
            "}"
            "QPushButton:hover{background: rgba(255, 255, 255, 20); color: #ffffff; border-color: rgba(255, 255, 255, 90);}"
        )

        top_row.addWidget(self.wave)
        top_row.addWidget(self.status_label, 1)
        top_row.addWidget(self.toggle_btn)
        top_row.addWidget(self.close_btn)

        # Second row: readable heard transcript (auto-hidden when docked compact at top)
        self.transcript_label = QLabel(self.transcript_text)
        self.transcript_label.setWordWrap(True)
        self.transcript_label.setMaximumHeight(68)
        self.transcript_label.setStyleSheet(
            "color: #9a9a9a; font-family: 'Inter', 'Segoe UI Variable', 'Segoe UI'; "
            "font-size: 12px; font-weight: 400; letter-spacing: -0.015em; background: transparent; padding-left: 2px;"
        )

        # Third row: type section (auto-hidden when docked compact at top)
        self.input_row = QWidget()
        self.input_row.setStyleSheet("background: transparent;")
        input_layout = QHBoxLayout(self.input_row)
        input_layout.setContentsMargins(0, 2, 0, 0)
        input_layout.setSpacing(6)

        self.cmd_input = QLineEdit()
        self.cmd_input.setPlaceholderText("Type a command and press Enter\u2026")
        self.cmd_input.setFixedHeight(30)
        self.cmd_input.setStyleSheet(
            "QLineEdit{"
            "background: rgba(255, 255, 255, 14); color: #ffffff;"
            "border: 1px solid rgba(255, 255, 255, 38); border-radius: 15px;"
            "padding: 0 12px; font-family: 'Inter', 'Segoe UI Variable', 'Segoe UI'; font-size: 12px;"
            "}"
            "QLineEdit:focus{border-color: rgba(255, 255, 255, 110); background: rgba(255, 255, 255, 20);}"
            "QLineEdit:disabled{color: #6b7280;}"
        )

        self.send_btn = QPushButton("\u21B5")
        self.send_btn.setFixedSize(30, 30)
        self.send_btn.setCursor(Qt.PointingHandCursor)
        self.send_btn.setToolTip("Run typed command")
        self.send_btn.setStyleSheet(
            "QPushButton{"
            "background: qlineargradient(x1:0,y1:0,x2:1,y2:0.3,stop:0 #050505,stop:0.48 #2a2a2a,stop:1 #4a4a4a);"
            "color: #f3f3f3; border: 1px solid rgba(198,198,198,140); border-radius: 15px; font-size: 13px;"
            "}"
            "QPushButton:hover{background: qlineargradient(x1:0,y1:0,x2:1,y2:0.3,stop:0 #111111,stop:0.45 #3a3a3a,stop:1 #6a6a6a); border-color: rgba(235,235,235,230);}"
            "QPushButton:disabled{opacity: 0.4;}"
        )

        input_layout.addWidget(self.cmd_input, 1)
        input_layout.addWidget(self.send_btn)

        self.root_layout.addLayout(top_row)
        self.root_layout.addWidget(self.transcript_label)
        self.root_layout.addWidget(self.input_row)

        self.toggle_btn.clicked.connect(self._on_toggle_clicked)
        self.close_btn.clicked.connect(self.close)
        self.cmd_input.returnPressed.connect(self.run_typed_command)
        self.send_btn.clicked.connect(self.run_typed_command)

    def _style_toggle_btn(self, running: bool) -> None:
        if running:
            self.toggle_btn.setText("\u25A0")
            self.toggle_btn.setToolTip("Stop")
            self.toggle_btn.setStyleSheet(
                "QPushButton{"
                "background: qlineargradient(x1:0,y1:0,x2:1,y2:0.3,stop:0 #050505,stop:0.48 #2a2a2a,stop:1 #4a4a4a);"
                "color: #f3f3f3; border: 1px solid rgba(198,198,198,140); border-radius: 15px; font-size: 10px;"
                "}"
                "QPushButton:hover{"
                "background: qlineargradient(x1:0,y1:0,x2:1,y2:0.3,stop:0 #111111,stop:0.45 #3a3a3a,stop:1 #6a6a6a);"
                "border-color: rgba(235,235,235,230);"
                "}"
            )
        else:
            self.toggle_btn.setText("\u25B6")
            self.toggle_btn.setToolTip("Start listening")
            self.toggle_btn.setStyleSheet(
                "QPushButton{"
                "background: qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #ffffff,stop:0.48 #e7e7e7,stop:1 #cfcfcf);"
                "color: #111111; border: 1px solid #ffffff; border-radius: 15px; font-size: 11px; font-weight: 600;"
                "}"
                "QPushButton:hover{"
                "background: qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #ffffff,stop:0.42 #f3f6ff,stop:1 #d5def2);"
                "border-color: #f2f6ff;"
                "}"
            )

    def _on_toggle_clicked(self) -> None:
        if self.mode in ("listening", "working") or (self.proc is not None and self.proc.poll() is None):
            self.stop_listening()
        else:
            self.start_listening()

    # ----- geometry & morphing -----
    def _expanded_rect(self) -> QRect:
        screen = QApplication.primaryScreen().availableGeometry()
        w, h = EXPANDED_SIZE
        return QRect(screen.center().x() - w // 2, screen.bottom() - h - 28, w, h)

    def _compact_rect(self) -> QRect:
        screen = QApplication.primaryScreen().geometry()
        w, h = COMPACT_SIZE
        return QRect(screen.center().x() - w // 2, screen.top(), w, h)

    def morph_to_compact(self) -> None:
        if self.is_compact:
            return
        self.is_compact = True
        self.transcript_label.hide()
        self.input_row.hide()
        self.root_layout.setContentsMargins(14, 6, 8, 6)
        self._animate_geometry(self._compact_rect())
        self.blur_overlay.fade_in()
        self._refresh_elided_status()

    def morph_to_expanded(self) -> None:
        self.blur_overlay.fade_out()
        if not self.is_compact:
            return
        self.is_compact = False
        self.transcript_label.show()
        self.input_row.show()
        self.root_layout.setContentsMargins(16, 10, 10, 10)
        self._animate_geometry(self._expanded_rect())
        self._refresh_elided_status()

    def _animate_geometry(self, target: QRect) -> None:
        self.morph_anim.stop()
        self.morph_anim.setStartValue(self.geometry())
        self.morph_anim.setEndValue(target)
        self.morph_anim.start()

    def _refresh_elided_status(self) -> None:
        avail_w = max(80, self.status_label.width())
        fm = QFontMetrics(self.status_label.font())
        elided = fm.elidedText(self.full_status_text, Qt.ElideRight, avail_w)
        self.status_label.setText(elided)
        self.status_label.setToolTip(self.full_status_text)

    # ----- dark glass painting (smooth anti-aliased curved corners, no setMask) -----
    def _docked_top_path(self, r: QRectF, bottom_r: float) -> QPainterPath:
        """Rectangle flush with the top edge of Windows, with curved bottom corners."""
        path = QPainterPath()
        path.moveTo(r.left(), r.top())
        path.lineTo(r.right(), r.top())
        path.lineTo(r.right(), r.bottom() - bottom_r)
        path.quadTo(r.right(), r.bottom(), r.right() - bottom_r, r.bottom())
        path.lineTo(r.left() + bottom_r, r.bottom())
        path.quadTo(r.left(), r.bottom(), r.left(), r.bottom() - bottom_r)
        path.closeSubpath()
        return path

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        bg = QLinearGradient(0, 0, 0, self.height())
        bg.setColorAt(0.0, QColor(14, 14, 14, 232))
        bg.setColorAt(1.0, QColor(0, 0, 0, 244))
        p.setBrush(bg)

        border_grad = QLinearGradient(0, 0, self.width(), self.height())
        if self.mode == "working":
            border_grad.setColorAt(0.0, QColor(235, 235, 235, 190))
            border_grad.setColorAt(0.5, QColor(198, 198, 198, 140))
            border_grad.setColorAt(1.0, QColor(255, 255, 255, 70))
        elif self.mode == "listening":
            border_grad.setColorAt(0.0, QColor(255, 255, 255, 210))
            border_grad.setColorAt(1.0, QColor(180, 195, 220, 140))
        else:
            border_grad.setColorAt(0.0, QColor(255, 255, 255, 64))
            border_grad.setColorAt(1.0, QColor(255, 255, 255, 32))

        p.setPen(QPen(border_grad, 1.3))
        if self.is_compact:
            rect = QRectF(0.75, 0.0, self.width() - 1.5, self.height() - 0.75)
            path = self._docked_top_path(rect, 14.0)
            p.drawPath(path)
        else:
            rect = QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75)
            radius = min(23.0, self.height() / 2.0)
            p.drawRoundedRect(rect, radius, radius)

            sheen = QLinearGradient(0, 1, 0, 14)
            sheen.setColorAt(0.0, QColor(255, 255, 255, 36))
            sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
            p.setPen(Qt.NoPen)
            p.setBrush(sheen)
            p.drawRoundedRect(rect.adjusted(2, 1, -2, -rect.height() * 0.55), radius - 1, radius - 1)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        exclude_from_capture(self.winId())

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh_elided_status()

    # ----- audio & wave animation -----
    def set_status(self, mode: str, status_text: str, transcript: str | None = None) -> None:
        self.mode = mode
        self.wave.mode = mode
        busy = mode in ("listening", "working")
        self._style_toggle_btn(running=busy)
        self.cmd_input.setEnabled(not busy)
        self.send_btn.setEnabled(not busy)
        self.full_status_text = status_text
        self._refresh_elided_status()
        if transcript is not None:
            self.transcript_text = transcript
            shown = transcript if len(transcript) <= 155 else transcript[:152].rstrip() + "\u2026"
            self.transcript_label.setText(shown)
            self.transcript_label.setToolTip(transcript)
        self.update()

    def audio_callback(self, indata, _frames, _time, _status) -> None:
        if self.vad is None or self.utterance_captured:
            return
        pcm = np.asarray(indata, dtype=np.int16).tobytes()
        db = rms_dbfs(pcm)
        gate_db = max(self.vad.min_db, self.vad.noise_db + 7.0)
        voiced_now = db > gate_db or self.vad._active
        self.sound_detected = voiced_now
        if voiced_now:
            arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
            self.level = float(np.sqrt(np.mean(arr ** 2))) if len(arr) else 0.0
        else:
            self.level = 0.0

        for ev in self.vad.feed(pcm, emit_speech=False):
            if ev.kind == "start":
                self.signals.voice_active.emit()
            elif ev.kind == "end":
                self.utterance_captured = True
                self.sound_detected = False
                self.level = 0.0
                pcm_final = ev.pcm
                self.signals.transcribing.emit()
                threading.Thread(
                    target=self._transcribe_and_run,
                    args=(pcm_final,),
                    daemon=True,
                ).start()
                break

    def start_mic_listener(self) -> bool:
        self.close_stream()
        self.hist.extend([0.08] * BARS)
        self.vad = EnergyVAD(rate=16000)
        self.utterance_captured = False
        self.sound_detected = False
        self.level = 0.0
        try:
            self.stream = sd.InputStream(
                samplerate=16000,
                channels=1,
                dtype="int16",
                blocksize=480,
                callback=self.audio_callback,
            )
            self.stream.start()
            return True
        except Exception:
            self.stream = None
            self.vad = None
            return False

    def close_stream(self) -> None:
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        self.vad = None
        self.sound_detected = False
        self.level = 0.0

    def tick(self) -> None:
        self.anim_phase += 0.14
        if self.mode == "listening":
            # Only move bars when real sound is detected; keep flat when quiet
            val = max(0.08, min(1.0, self.level * SENSITIVITY)) if self.sound_detected else 0.08
            self.hist.append(val)
            self.wave.set_levels(list(self.hist))
        elif self.mode == "working":
            # Smooth travelling AI wave while model executes
            wave_vals = [
                0.28 + 0.32 * (0.5 + 0.5 * math.sin(self.anim_phase + i * 0.45))
                for i in range(BARS)
            ]
            self.wave.set_levels(wave_vals)
        else:
            # Calm flat idle bars
            self.wave.set_levels([0.08] * BARS)

    # ----- Freefall start / stop -----
    def start_listening(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        if not FREEFALL_EXE.exists():
            self.set_status("idle", f"Missing {FREEFALL_EXE.name}", str(FREEFALL_EXE))
            return

        self.stopped_by_user = False
        self.heard_task = ""
        self.morph_to_expanded()
        if not self.start_mic_listener():
            self.set_status("idle", "Microphone unavailable", "Check Windows microphone permission")
            return
        self.set_status("listening", "Listening\u2026", "Speak now \u2014 waiting for sound")

    def run_typed_command(self) -> None:
        if self.mode in ("listening", "working") or (self.proc is not None and self.proc.poll() is None):
            return
        text = self.cmd_input.text().strip()
        if not text:
            return
        if not FREEFALL_EXE.exists():
            self.set_status("idle", f"Missing {FREEFALL_EXE.name}", str(FREEFALL_EXE))
            return
        self.cmd_input.clear()
        self.stopped_by_user = False
        self.active_model_idx = 0
        self.close_stream()
        self._on_heard(text)
        self._launch_model_index(0, text)

    def _transcribe_and_run(self, pcm: bytes) -> None:
        if self.stopped_by_user:
            return
        try:
            raw = local_speech._run(DEFAULT_STT, pcm, 16000)
            text = clean_transcript(raw)
        except Exception as exc:
            self.signals.finished.emit(f"Speech error: {exc}")
            return
        if self.stopped_by_user:
            return
        if not text:
            self.signals.finished.emit("Didn\u2019t catch that \u2014 try speaking again")
            return
        self.signals.heard.emit(text)
        self.active_model_idx = 0
        self._launch_model_index(0, text)

    def _launch_model_index(self, model_idx: int, task: str) -> None:
        picked_idx, skipped = self.router.pick_best(model_idx)
        docs = find_document_paths(task)
        if docs and model_idx == 0:
            names = ", ".join(p.name for p in docs[:2])
            self.signals.working.emit(f"Converting {names} to text\u2026")
        spec, label = MODEL_CHAIN[picked_idx]
        if skipped:
            self.signals.working.emit(f"Skipped {', '.join(skipped[:2])} \u2192 {label}\u2026")
        if spec.startswith("ollama:"):
            self.signals.working.emit(f"Starting Ollama ({label})\u2026")
            _ensure_ollama_running()
        self.active_model_idx = picked_idx
        cmd = self._build_text_cmd(spec, task)
        self._launch_freefall(cmd, initial_task=task, model_idx=picked_idx, provider_label=label)

    def _build_text_cmd(self, provider: str, task: str) -> list[str]:
        return [
            str(FREEFALL_EXE),
            "run",
            "--live",
            "--yes-live",
            "--no-confirm",
            "--max-turns",
            "18",
            "--provider",
            provider,
            "--decider",
            "local",
            "--text",
            task,
        ]

    def _launch_freefall(
        self,
        cmd: list[str],
        initial_task: str | None,
        model_idx: int = 0,
        provider_label: str = MODEL_CHAIN[0][1],
    ) -> None:
        env = load_env_file(ENV_FILE)
        env["PYTHONUNBUFFERED"] = "1"

        def worker() -> None:
            last_msg = "Done"
            heard_task = initial_task
            hit_limit = False
            limit_error_text = ""
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(ROOT),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
                )
                self.proc = proc
                if proc.stdout:
                    for raw in proc.stdout:
                        line = raw.strip()
                        if not line:
                            continue
                        if "] voice:" in line and not heard_task:
                            self.signals.working.emit("Listening\u2026")
                        elif "] voice intent:" in line or "] voice final:" in line:
                            raw_txt = line.split(":", 2)[-1].strip().strip("'\"")
                            if raw_txt:
                                heard_task = raw_txt
                                last_msg = raw_txt
                                self.signals.heard.emit(raw_txt)
                        elif "] task:" in line:
                            heard_task = line.split("] task:", 1)[1].strip()
                            last_msg = heard_task
                            self.signals.heard.emit(heard_task)
                        elif "] turn " in line and heard_task:
                            self.router.record_turn(MODEL_CHAIN[model_idx][0])
                            self.signals.working.emit(f"[{provider_label}] Taking screenshot & thinking\u2026")
                        elif "] say:" in line:
                            said = line.split("] say:", 1)[1].strip().strip('"').replace("\\n", "\n")
                            if said:
                                last_msg = said
                                self.signals.working.emit(said)
                        elif "] cmd " in line:
                            step = line.split("] ", 1)[1].strip()
                            last_msg = step
                            self.signals.working.emit(f"[{provider_label}] {step}")
                        elif "] result:" in line:
                            res = line.split("] result:", 1)[1].strip()
                            if not (res.lower().startswith("done") and last_msg and last_msg != heard_task and not last_msg.startswith("cmd ")):
                                last_msg = res
                            if _is_rate_limit(res):
                                hit_limit = True
                                if not limit_error_text:
                                    limit_error_text = res
                        elif "speech-to-text failed" in line.lower() or "voice input unavailable" in line.lower() or "no utterance addressed" in line.lower():
                            last_msg = line.split("] ", 1)[-1].strip()
                            self.signals.working.emit(last_msg)
                        elif "error" in line.lower():
                            last_msg = line
                            if _is_rate_limit(line) or "provider error" in line.lower():
                                hit_limit = True
                                limit_error_text = (limit_error_text + " " + line).strip()
                            self.signals.working.emit(f"[{provider_label}] {line}")
                rc = proc.wait()

                next_idx = model_idx + 1
                if rc != 0 and hit_limit and heard_task and not self.stopped_by_user:
                    wait_s = self.router.mark_cooldown(MODEL_CHAIN[model_idx][0], limit_error_text or last_msg)
                    if next_idx < len(MODEL_CHAIN):
                        picked_idx, _ = self.router.pick_best(next_idx)
                        next_label = MODEL_CHAIN[picked_idx][1]
                        self.signals.working.emit(
                            f"Changing model: {provider_label} (reloads {wait_s}s) \u2192 {next_label}\u2026"
                        )
                        self._launch_model_index(picked_idx, heard_task)
                        return

                self.signals.finished.emit(last_msg)
            except Exception as exc:
                self.signals.finished.emit(f"Error: {exc}")

        threading.Thread(target=worker, daemon=True).start()

    def _on_voice_active(self) -> None:
        if self.mode == "listening":
            self.set_status("listening", "Hearing voice\u2026", "Listening to what you\u2019re saying\u2026")

    def _on_transcribing(self) -> None:
        self.close_stream()
        if not self.stopped_by_user:
            self.set_status("working", "Transcribing\u2026", "Understanding what you said\u2026")

    def _on_heard(self, task_text: str) -> None:
        # Show what user said in the bottom section immediately, then dock to top after 2s
        self.close_stream()
        self.heard_task = task_text
        self._allow_compact = False
        self.set_status("working", f"Running \u00B7 \u201c{task_text}\u201d", f"You said: \u201c{task_text}\u201d")
        QTimer.singleShot(2000, self._enter_working_dock)

    def _enter_working_dock(self) -> None:
        self._allow_compact = True
        if self.mode == "working":
            self.morph_to_compact()

    def _on_working(self, step_text: str) -> None:
        if self.heard_task:
            self.close_stream()
            compact_msg = f"{step_text} \u00B7 \u201c{self.heard_task}\u201d"
            self.set_status("working", compact_msg, f"You said: \u201c{self.heard_task}\u201d")
            if getattr(self, "_allow_compact", False) and not self.is_compact:
                self.morph_to_compact()
        else:
            self.set_status("listening", step_text)

    def _on_worker_finished(self, text: str) -> None:
        self.close_stream()
        self.morph_to_expanded()
        low = text.lower()
        if low.startswith("done"):
            title = "Completed"
        elif low.startswith("max_turns"):
            title = "Max steps reached"
        elif low.startswith("timeout"):
            title = "Timed out"
        elif low.startswith("stopped"):
            title = "Stopped"
        elif low.startswith("error") or "error" in low:
            title = "Failed"
        else:
            title = "Finished"
        bottom = f"You said: \u201c{self.heard_task}\u201d \u2014 {text}" if self.heard_task else text
        self.set_status("idle", title, bottom)

    def stop_listening(self) -> None:
        self.stopped_by_user = True
        was_running = self.stream is not None or self.mode in ("listening", "working") or (
            self.proc is not None and self.proc.poll() is None
        )
        self.close_stream()
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
        self.morph_to_expanded()
        if was_running:
            bottom = f"You said: \u201c{self.heard_task}\u201d" if self.heard_task else "Press \u25B6 when ready"
            self.set_status("idle", "Stopped", bottom)
        else:
            self.set_status("idle", "Freefall", "Press \u25B6 and speak your command")

    # ----- drag the bar or click compact pill to restore normal size -----
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._drag_moved = False
            self._press_pos = event.globalPosition().toPoint()
            self.drag_offset = self._press_pos - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, event) -> None:
        if self.drag_offset is not None and event.buttons() & Qt.LeftButton:
            cur = event.globalPosition().toPoint()
            if self._press_pos is not None and (cur - self._press_pos).manhattanLength() > 5:
                self._drag_moved = True
            if self._drag_moved:
                self.move(cur - self.drag_offset)

    def mouseReleaseEvent(self, _event) -> None:
        was_click = not self._drag_moved
        self.drag_offset = None
        self._press_pos = None
        self._drag_moved = False
        if was_click and self.is_compact:
            self.morph_to_expanded()

    def closeEvent(self, event) -> None:
        self.stopped_by_user = True
        self.close_stream()
        self.blur_overlay.hide()
        self.blur_overlay.close()
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    bar = GlassBar()
    bar.show()
    sys.exit(app.exec())