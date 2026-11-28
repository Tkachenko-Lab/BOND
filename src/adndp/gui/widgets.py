"""Shared Qt widgets with predictable scrolling and selection behavior."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractScrollArea,
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QWidget,
)


def _forward_wheel_to_scroll_area(widget: QWidget, event) -> None:
    """Scroll the enclosing panel without modifying the hovered input value."""
    parent = widget.parentWidget()
    while parent is not None:
        if isinstance(parent, QAbstractScrollArea):
            pixel_delta = event.pixelDelta()
            angle_delta = event.angleDelta()
            use_horizontal = abs(pixel_delta.x()) > abs(pixel_delta.y()) or (
                pixel_delta.isNull() and abs(angle_delta.x()) > abs(angle_delta.y())
            )
            bar = parent.horizontalScrollBar() if use_horizontal else parent.verticalScrollBar()
            raw_delta = pixel_delta.x() if use_horizontal else pixel_delta.y()
            if raw_delta == 0:
                angle = angle_delta.x() if use_horizontal else angle_delta.y()
                raw_delta = (angle / 120.0) * max(1, QApplication.wheelScrollLines()) * max(1, bar.singleStep())
            bar.setValue(bar.value() - int(round(raw_delta)))
            event.accept()
            return
        parent = parent.parentWidget()
    event.accept()


class _ScrollSafeInput:
    def wheelEvent(self, event) -> None:  # noqa: N802
        _forward_wheel_to_scroll_area(self, event)


class ScrollSafeComboBox(_ScrollSafeInput, QComboBox):
    """Combo box whose value cannot be changed by the mouse wheel."""


class ScrollSafeSpinBox(_ScrollSafeInput, QSpinBox):
    """Integer spinner whose value cannot be changed by the mouse wheel."""


class ScrollSafeDoubleSpinBox(_ScrollSafeInput, QDoubleSpinBox):
    """Floating-point spinner whose value cannot be changed by the mouse wheel."""


_TABLE_STYLE = """
QTableWidget::item:selected {
    background-color: #dbeafe;
    color: #111827;
    border: 0;
}
QTableWidget::item:focus {
    border: 0;
    outline: none;
}
"""


def configure_result_table(table: QTableWidget) -> None:
    """Use row highlighting without native per-cell focus rectangles."""
    table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    table.setStyleSheet(_TABLE_STYLE)


def configure_control_panel_scroll(scroller: QScrollArea) -> None:
    """Keep long side panels reachable on laptops and macOS overlay-scrollbar setups."""
    scroller.setWidgetResizable(True)
    scroller.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
    scroller.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)


def resize_window_to_available_screen(window: QWidget, preferred_width: int, preferred_height: int) -> None:
    """Choose a startup size that fits the current screen instead of opening below the dock."""
    screen = QApplication.primaryScreen()
    if screen is None:
        window.resize(preferred_width, preferred_height)
        return

    available = screen.availableGeometry()
    width = min(preferred_width, max(640, available.width() - 80))
    height = min(preferred_height, max(520, available.height() - 120))
    window.resize(width, height)
