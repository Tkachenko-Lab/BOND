"""Shared startup splash screen for the BOND desktop applications."""

from __future__ import annotations

from importlib import resources
import math
import time

from PySide6.QtCore import QRectF, QTimer, Qt
from PySide6.QtGui import QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QSplashScreen, QWidget

_SPLASH_DURATION_MS = 1000
_SPLASH_CORNER_RADIUS = 24.0
_SPLASH_BORDER_WIDTH = 3.0
_SPLASH_PADDING = 12
_SPLASH_RESOURCE = ("assets", "bond_splash.png")


def create_startup_splash(app: QApplication) -> QSplashScreen | None:
    """Load and scale the packaged BOND artwork for the active screen."""
    pixmap = _load_splash_pixmap()
    if pixmap.isNull():
        return None

    screen = app.primaryScreen()
    if screen is not None:
        available = screen.availableGeometry()
        max_width = max(240, min(620, int(available.width() * 0.55)))
        max_height = max(180, min(420, int(available.height() * 0.55)))
        pixmap = pixmap.scaled(
            max(1, max_width - 2 * _SPLASH_PADDING),
            max(1, max_height - 2 * _SPLASH_PADDING),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

    pixmap = _frame_splash_pixmap(pixmap)

    splash = QSplashScreen(
        pixmap,
        Qt.WindowType.SplashScreen | Qt.WindowType.FramelessWindowHint,
    )
    splash.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
    splash.setMask(pixmap.mask())
    splash.setWindowTitle("BOND")
    return splash


def _frame_splash_pixmap(pixmap: QPixmap) -> QPixmap:
    """Place the artwork inside a thin white inset and rounded black frame."""
    rounded_pixmap = QPixmap(
        pixmap.width() + 2 * _SPLASH_PADDING,
        pixmap.height() + 2 * _SPLASH_PADDING,
    )
    rounded_pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(rounded_pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    inset = _SPLASH_BORDER_WIDTH / 2.0
    rounded_path = QPainterPath()
    rounded_path.addRoundedRect(
        QRectF(rounded_pixmap.rect()).adjusted(inset, inset, -inset, -inset),
        _SPLASH_CORNER_RADIUS,
        _SPLASH_CORNER_RADIUS,
    )
    painter.fillPath(rounded_path, Qt.GlobalColor.white)
    painter.setClipPath(rounded_path)
    painter.drawPixmap(_SPLASH_PADDING, _SPLASH_PADDING, pixmap)
    painter.setClipping(False)
    painter.setPen(QPen(Qt.GlobalColor.black, _SPLASH_BORDER_WIDTH))
    painter.drawPath(rounded_path)
    painter.end()
    return rounded_pixmap


def set_application_icon(app: QApplication) -> QIcon:
    """Apply the packaged BOND artwork to application and top-level windows."""
    icon = QIcon(_load_splash_pixmap())
    if not icon.isNull():
        app.setWindowIcon(icon)
    return icon


def show_startup_splash(app: QApplication) -> tuple[QSplashScreen | None, float]:
    """Show the splash immediately and return its display start time."""
    splash = create_startup_splash(app)
    shown_at = time.monotonic()
    if splash is not None:
        splash.show()
        app.processEvents()
    return splash, shown_at


def finish_startup_splash(
    splash: QSplashScreen | None,
    window: QWidget,
    shown_at: float,
) -> None:
    """Reveal the main window after about one second of total splash time."""
    window.show()
    if splash is None:
        return

    elapsed_ms = (time.monotonic() - shown_at) * 1000.0
    remaining_ms = max(0, math.ceil(_SPLASH_DURATION_MS - elapsed_ms))

    def finish() -> None:
        splash.finish(window)
        window.raise_()
        window.activateWindow()

    QTimer.singleShot(remaining_ms, finish)


def _load_splash_pixmap() -> QPixmap:
    try:
        resource = resources.files("adndp.gui")
        for component in _SPLASH_RESOURCE:
            resource = resource.joinpath(component)
        payload = resource.read_bytes()
    except (FileNotFoundError, ModuleNotFoundError, OSError):
        return QPixmap()

    pixmap = QPixmap()
    pixmap.loadFromData(payload, "PNG")
    return pixmap
