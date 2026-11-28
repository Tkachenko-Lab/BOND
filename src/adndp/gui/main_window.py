"""Qt main window for the AdNDP desktop application."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QUrl
from PySide6.QtGui import QAction, QColor, QDesktopServices, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from adndp.api import analyze_path, parse_path
from adndp.config.models import AnalysisConfig, ExportConfig
from adndp.core.enums import CoreCutMode, RunMode, SearchMode, SpinMode
from adndp.core.results import AnalysisTraceEvent, BondResult, ParsedJob, RunBundle
from adndp.exporters.csv_export import export_bonds_csv
from adndp.exporters.json_export import export_json
from adndp.exporters.mkl_export import export_mkl
from adndp.exporters.molden_export import export_molden
from adndp.exporters.report import render_report
from adndp.gui.molecule_viewer import MoleculeCanvas as OpenGLMoleculeCanvas
from adndp.gui.widgets import (
    ScrollSafeComboBox as QComboBox,
    ScrollSafeDoubleSpinBox as QDoubleSpinBox,
    ScrollSafeSpinBox as QSpinBox,
    configure_control_panel_scroll,
    configure_result_table,
    resize_window_to_available_screen,
)
from adndp.services.project_io import copy_output_tree, to_jsonable, write_text
from adndp.services.inspection import (
    FragmentSearchResult,
    compute_residual_density_by_atom,
    compute_residual_density_matrices,
    evaluate_fragment_searches,
    fragment_search_result_to_bond_result,
)
from adndp.utils.thresholds import build_center_thresholds, build_distance_thresholds


class MoleculeCanvas(QWidget):
    """2D/3D molecular viewer with residual coloring, highlighting, and simple interaction."""

    _COVALENT_RADII = {
        "H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
        "P": 1.07, "S": 1.05, "Cl": 1.02, "Br": 1.20, "I": 1.39,
    }

    _ATOM_COLORS = {
        "H": "#E6E6E6",
        "C": "#4A4A4A",
        "N": "#3182BD",
        "O": "#CB181D",
        "F": "#31A354",
        "P": "#756BB1",
        "S": "#E6AB02",
        "Cl": "#2CA25F",
        "Br": "#8C510A",
        "I": "#6A51A3",
    }

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._molecule = None
        self._residual_map: dict[int, float] = {}
        self._highlight_atoms: set[int] = set()
        self._view_mode = "2d"
        self._show_atom_labels = True
        self._yaw = float(np.deg2rad(32.0))
        self._pitch = float(np.deg2rad(-18.0))
        self._zoom = 1.0
        self._last_drag_position: QPointF | None = None
        self.setMinimumHeight(280)
        self.setMouseTracking(True)

    def set_scene(self, molecule, residual_rows: list[dict[str, float | int | str]] | None, highlight_atoms: list[int] | None = None) -> None:
        self._molecule = molecule
        self._highlight_atoms = set(highlight_atoms or [])
        self._residual_map = {}
        for row in residual_rows or []:
            atom_index = int(row.get("atom_index", 0))
            self._residual_map[atom_index] = float(row.get("total_residual", 0.0) or 0.0)
        self.update()

    def set_view_mode(self, mode: str) -> None:
        normalized = "3d" if str(mode).lower().startswith("3") else "2d"
        if normalized != self._view_mode:
            self._view_mode = normalized
            self.update()

    def reset_view(self) -> None:
        self._yaw = float(np.deg2rad(32.0))
        self._pitch = float(np.deg2rad(-18.0))
        self._zoom = 1.0
        self.update()

    def set_show_atom_labels(self, visible: bool) -> None:
        self._show_atom_labels = bool(visible)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#fbfaf7"))

        if self._molecule is None or not self._molecule.atoms:
            painter.setPen(QColor("#5f6368"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Load a result to inspect the structure.")
            return

        points, depths, scales = self._project_atoms()
        for left, right in self._bond_pairs():
            bond_scale = (scales[left] + scales[right]) / 2.0
            painter.setPen(QPen(QColor("#8b949e"), 1.6 + 0.8 * bond_scale))
            painter.drawLine(points[left], points[right])

        draw_order = sorted(range(len(self._molecule.atoms)), key=lambda index: depths[index])
        for atom_position in draw_order:
            atom = self._molecule.atoms[atom_position]
            display_index = atom_position + 1
            point = points[atom_position]
            highlight = display_index in self._highlight_atoms
            scale_factor = scales[atom_position]
            radius = (16.0 if highlight else 13.0) * scale_factor
            ring_color = self._residual_color(display_index)
            body_color = self._atom_color(atom.symbol)
            outline = QColor("#c62828") if highlight else QColor("#3c4043")

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(ring_color)
            painter.drawEllipse(point, radius + 3.0, radius + 3.0)

            painter.setBrush(body_color)
            painter.setPen(QPen(outline, 2.1 if highlight else 1.4))
            painter.drawEllipse(point, radius, radius)

            if self._show_atom_labels:
                self._draw_atom_label(painter, point, atom.symbol, display_index, highlight, scale_factor)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self._view_mode == "3d" and event.button() == Qt.MouseButton.LeftButton:
            self._last_drag_position = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._view_mode == "3d" and self._last_drag_position is not None and event.buttons() & Qt.MouseButton.LeftButton:
            delta = event.position() - self._last_drag_position
            self._yaw += float(delta.x()) * 0.01
            self._pitch = float(np.clip(self._pitch + float(delta.y()) * 0.01, -1.35, 1.35))
            self._last_drag_position = event.position()
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._last_drag_position = None
            self.unsetCursor()
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if self._view_mode == "3d":
            self.reset_view()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event) -> None:  # noqa: N802
        if self._view_mode == "3d":
            step = event.angleDelta().y() / 120.0
            scale_factor = 1.0 + 0.12 * step
            self._zoom = float(np.clip(self._zoom * max(scale_factor, 0.4), 0.45, 4.0))
            self.update()
            event.accept()
            return
        super().wheelEvent(event)

    def _draw_atom_label(
        self,
        painter: QPainter,
        point: QPointF,
        symbol: str,
        display_index: int,
        highlight: bool,
        scale_factor: float,
    ) -> None:
        label = f"{symbol}{display_index}"
        label_width = 46.0 + 8.0 * (scale_factor - 1.0)
        label_rect = QRectF(point.x() + 15.0, point.y() - 28.0, label_width, 22.0)
        if label_rect.right() > self.width() - 6.0:
            label_rect.moveLeft(point.x() - (label_width + 14.0))
        if label_rect.top() < 6.0:
            label_rect.moveTop(point.y() + 10.0)

        painter.setPen(QPen(QColor("#c62828") if highlight else QColor("#5f6368"), 1.0))
        painter.setBrush(QColor(255, 255, 255, 235))
        painter.drawRoundedRect(label_rect, 6.0, 6.0)
        painter.setPen(QColor("#202124"))
        painter.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, label)

    def _project_atoms(self) -> tuple[list[QPointF], list[float], list[float]]:
        coordinates = np.array([[atom.x, atom.y, atom.z] for atom in self._molecule.atoms], dtype=float)
        if self._view_mode == "3d":
            return self._project_atoms_3d(coordinates)
        return self._project_atoms_2d(coordinates)

    def _project_atoms_2d(self, coordinates: np.ndarray) -> tuple[list[QPointF], list[float], list[float]]:
        centered = coordinates - coordinates.mean(axis=0, keepdims=True)

        if len(coordinates) >= 3 and np.any(np.ptp(coordinates, axis=0) > 1e-8):
            covariance = np.cov(centered.T)
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            order = np.argsort(eigenvalues)[::-1]
            projection_axes = eigenvectors[:, order]
        else:
            projection_axes = np.eye(3)

        projected = centered @ projection_axes
        xs = projected[:, 0]
        ys = projected[:, 1]
        depths = projected[:, 2].tolist() if projected.shape[1] > 2 else [0.0 for _ in coordinates]
        points = self._fit_points(xs, ys)
        return points, depths, [1.0 for _ in coordinates]

    def _project_atoms_3d(self, coordinates: np.ndarray) -> tuple[list[QPointF], list[float], list[float]]:
        centered = coordinates - coordinates.mean(axis=0, keepdims=True)
        cos_yaw, sin_yaw = np.cos(self._yaw), np.sin(self._yaw)
        cos_pitch, sin_pitch = np.cos(self._pitch), np.sin(self._pitch)
        rotation_y = np.array([[cos_yaw, 0.0, sin_yaw], [0.0, 1.0, 0.0], [-sin_yaw, 0.0, cos_yaw]])
        rotation_x = np.array([[1.0, 0.0, 0.0], [0.0, cos_pitch, -sin_pitch], [0.0, sin_pitch, cos_pitch]])
        rotated = centered @ rotation_y.T @ rotation_x.T

        xs = rotated[:, 0]
        ys = rotated[:, 1]
        zs = rotated[:, 2]
        points = self._fit_points(xs, ys, zoom=self._zoom)
        if len(zs) == 0:
            return points, [], []

        min_depth = float(np.min(zs))
        max_depth = float(np.max(zs))
        if abs(max_depth - min_depth) < 1e-8:
            scales = [1.0 for _ in zs]
        else:
            scales = [0.82 + 0.38 * ((float(depth) - min_depth) / (max_depth - min_depth)) for depth in zs]
        return points, zs.tolist(), scales

    def _fit_points(self, xs: np.ndarray, ys: np.ndarray, zoom: float = 1.0) -> list[QPointF]:
        min_x, max_x = float(np.min(xs)), float(np.max(xs))
        min_y, max_y = float(np.min(ys)), float(np.max(ys))
        width = max(max_x - min_x, 1.0)
        height = max(max_y - min_y, 1.0)
        padding = 42.0
        usable_width = max(self.width() - padding * 2.0, 1.0)
        usable_height = max(self.height() - padding * 2.0, 1.0)
        scale = min(usable_width / width, usable_height / height) * zoom
        x_offset = padding + (usable_width - width * scale) / 2.0
        y_offset = padding + (usable_height - height * scale) / 2.0

        points: list[QPointF] = []
        for x_value, y_value in zip(xs, ys):
            x_pos = x_offset + (float(x_value) - min_x) * scale
            y_pos = y_offset + (max_y - float(y_value)) * scale
            points.append(QPointF(x_pos, y_pos))
        return points

    def _bond_pairs(self) -> list[tuple[int, int]]:
        if self._molecule is None or len(self._molecule.atoms) < 2:
            return []

        pairs: list[tuple[int, int]] = []
        for left in range(len(self._molecule.atoms)):
            atom_left = self._molecule.atoms[left]
            radius_left = self._covalent_radius(atom_left.symbol)
            for right in range(left + 1, len(self._molecule.atoms)):
                atom_right = self._molecule.atoms[right]
                radius_right = self._covalent_radius(atom_right.symbol)
                dx = atom_left.x - atom_right.x
                dy = atom_left.y - atom_right.y
                dz = atom_left.z - atom_right.z
                distance = float(np.sqrt(dx * dx + dy * dy + dz * dz))
                cutoff = min(2.15, 1.20 * (radius_left + radius_right))
                if distance <= cutoff:
                    pairs.append((left, right))
        return pairs

    def _residual_color(self, atom_index: int) -> QColor:
        if not self._residual_map:
            return QColor("#d7ccc8")
        values = list(self._residual_map.values())
        low = min(values)
        high = max(values)
        if abs(high - low) < 1e-8:
            fraction = 0.5
        else:
            fraction = (self._residual_map.get(atom_index, low) - low) / (high - low)
        red = int(192 + 42 * fraction)
        green = int(220 - 80 * fraction)
        blue = int(235 - 125 * fraction)
        return QColor(red, green, blue)

    def _atom_color(self, symbol: str) -> QColor:
        return QColor(self._ATOM_COLORS.get(self._normalized_symbol(symbol), "#777777"))

    def _covalent_radius(self, symbol: str) -> float:
        return float(self._COVALENT_RADII.get(self._normalized_symbol(symbol), 0.77))

    def _normalized_symbol(self, symbol: str) -> str:
        symbol = symbol.strip()
        if not symbol:
            return symbol
        if len(symbol) == 1:
            return symbol.upper()
        return symbol[0].upper() + symbol[1:].lower()


class MainWindow(QMainWindow):
    """Three-pane scientific workstation for AdNDP runs."""

    def __init__(self, initial_path: str | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._preview_job: ParsedJob | None = None
        self._bundle: RunBundle | None = None
        self._residual_rows: list[dict[str, float | int | str]] = []
        self._direct_results: list[FragmentSearchResult] = []
        self._direct_search_runs: list[dict[str, object]] = []
        self._committed_direct_results: list[BondResult] = []
        self._appended_direct_results: list[BondResult] = []
        self._artifact_paths: list[Path] = []
        self._workflow_actions: list[dict[str, object]] = []
        self._workflow_run_state: dict[str, object] | None = None
        self._selected_element_result: BondResult | FragmentSearchResult | None = None
        self._element_surface_cache: dict[tuple[str, str, float, tuple[int, ...], bytes], object] = {}
        self._surface_percentages = {"enclosed_density": 90.0, "relative_amplitude": 12.0}
        self._surface_mode_key = "enclosed_density"
        self._viewer_element_status = ""

        self.setWindowTitle("AdNDP Workbench")
        resize_window_to_available_screen(self, 1520, 920)
        self._build_actions()
        self._build_ui()
        self._connect_signals()
        self._toggle_advanced_thresholds(self.advanced_thresholds_checkbox.isChecked())
        self._sync_artifact_actions()
        self._sync_direct_actions()
        self._sync_fragment_actions()
        self._update_open_shell_controls()
        self._update_viewer_note()

        if initial_path:
            self.input_path_edit.setText(initial_path)
            self._load_input_preview()

    def _build_actions(self) -> None:
        self.open_action = QAction("Open", self)
        self.reload_action = QAction("Reload", self)
        self.import_workflow_action = QAction("Import Workflow", self)
        self.run_action = QAction("Run Analysis", self)
        self.open_report_action = QAction("Open Report", self)
        self.open_molden_action = QAction("Open Molden", self)
        self.choose_output_dir_action = QAction("Choose Output Directory...", self)
        self.export_all_action = QAction("Export All Data...", self)
        self.export_all_action.setEnabled(False)
        self.report_export_action = QAction("Write report.md", self)
        self.json_export_action = QAction("Write results.json", self)
        self.csv_export_action = QAction("Write bonds.csv", self)
        self.molden_export_action = QAction("Write orbitals.molden", self)
        self.mkl_export_action = QAction("Write orbitals.mkl", self)
        for action, checked in (
            (self.report_export_action, True),
            (self.json_export_action, True),
            (self.csv_export_action, True),
            (self.molden_export_action, True),
            (self.mkl_export_action, False),
        ):
            action.setCheckable(True)
            action.setChecked(checked)
        self.exit_action = QAction("Exit", self)

        file_menu = self.menuBar().addMenu("File")
        file_menu.addAction(self.open_action)
        file_menu.addAction(self.reload_action)
        file_menu.addAction(self.import_workflow_action)
        file_menu.addSeparator()
        file_menu.addAction(self.exit_action)

        run_menu = self.menuBar().addMenu("Run")
        run_menu.addAction(self.run_action)

        view_menu = self.menuBar().addMenu("View")
        view_menu.addAction(self.open_report_action)
        view_menu.addAction(self.open_molden_action)

        export_menu = self.menuBar().addMenu("Export")
        export_menu.addAction(self.choose_output_dir_action)
        export_menu.addSeparator()
        export_menu.addAction(self.report_export_action)
        export_menu.addAction(self.json_export_action)
        export_menu.addAction(self.csv_export_action)
        export_menu.addAction(self.molden_export_action)
        export_menu.addAction(self.mkl_export_action)
        export_menu.addSeparator()
        export_menu.addAction(self.export_all_action)

        toolbar = self.addToolBar("Main")
        toolbar.addAction(self.open_action)
        toolbar.addAction(self.reload_action)
        toolbar.addAction(self.import_workflow_action)
        toolbar.addAction(self.run_action)
        toolbar.addSeparator()
        toolbar.addAction(self.open_report_action)
        toolbar.addAction(self.open_molden_action)
        toolbar.addSeparator()
        toolbar.addAction(self.export_all_action)

    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_left_panel())
        splitter.addWidget(self._build_center_panel())
        splitter.addWidget(self._build_right_panel())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([340, 820, 360])
        self.setCentralWidget(splitter)
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Ready")

    def _build_left_panel(self) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)

        scroller = QScrollArea()
        self.left_panel_scroll_area = scroller
        configure_control_panel_scroll(scroller)
        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        self.left_panel_scroll_layout = scroll_layout

        input_group = QGroupBox("Input")
        input_layout = QVBoxLayout(input_group)
        path_row = QHBoxLayout()
        self.input_path_edit = QLineEdit()
        self.input_path_edit.setPlaceholderText("Select a Gaussian or ORCA output file")
        self.browse_input_button = QPushButton("Browse")
        self.reload_button = QPushButton("Reload")
        path_row.addWidget(self.input_path_edit)
        path_row.addWidget(self.browse_input_button)
        path_row.addWidget(self.reload_button)
        input_layout.addLayout(path_row)
        summary_form = QFormLayout()
        self.backend_value = QLabel("-")
        self.charge_value = QLabel("-")
        self.mult_value = QLabel("-")
        self.atom_count_value = QLabel("-")
        self.basis_count_value = QLabel("-")
        self.spin_value = QLabel("-")
        summary_form.addRow("Backend", self.backend_value)
        summary_form.addRow("Charge", self.charge_value)
        summary_form.addRow("Multiplicity", self.mult_value)
        summary_form.addRow("Atoms", self.atom_count_value)
        summary_form.addRow("Basis", self.basis_count_value)
        summary_form.addRow("Spin", self.spin_value)
        input_layout.addLayout(summary_form)
        scroll_layout.addWidget(input_group)

        self.run_group = QGroupBox("Run Setup")
        run_layout = QFormLayout(self.run_group)
        self.run_form_layout = run_layout
        self.method_combo = QComboBox()
        self.method_combo.addItem("AdNDP", "adndp")
        self.method_combo.setEnabled(False)
        self.search_mode_combo = QComboBox()
        self.search_mode_combo.addItem("LD", SearchMode.LD)
        self.search_mode_combo.addItem("FC", SearchMode.FC)
        self.search_mode_combo.addItem("LDFC", SearchMode.LDFC)
        self.max_centers_spin = QSpinBox()
        self.max_centers_spin.setRange(1, 12)
        self.max_centers_spin.setValue(4)
        self.core_cut_mode_combo = QComboBox()
        self.core_cut_mode_combo.addItem("Shell-aware (recommended)", CoreCutMode.SHELL_AWARE)
        self.core_cut_mode_combo.addItem("Legacy", CoreCutMode.LEGACY)
        self.core_cut_mode_combo.setCurrentIndex(self.core_cut_mode_combo.findData(CoreCutMode.SHELL_AWARE))
        run_layout.addRow("Method", self.method_combo)
        run_layout.addRow("Search", self.search_mode_combo)
        run_layout.addRow("Max centers", self.max_centers_spin)
        run_layout.addRow("Core cut", self.core_cut_mode_combo)
        scroll_layout.addWidget(self.run_group)

        self.threshold_group = QGroupBox("ON Thresholds")
        threshold_layout = QFormLayout(self.threshold_group)
        self.threshold_form_layout = threshold_layout
        self.min_on_spin = QDoubleSpinBox()
        self.min_on_spin.setRange(0.0, 2.2)
        self.min_on_spin.setDecimals(3)
        self.min_on_spin.setSingleStep(0.05)
        self.min_on_spin.setValue(1.80)
        self.spin_thresholds_checkbox = QCheckBox("Use separate alpha/beta thresholds")
        self.spin_thresholds_checkbox.setChecked(True)
        self.alpha_min_on_spin = QDoubleSpinBox()
        self.alpha_min_on_spin.setRange(0.0, 2.2)
        self.alpha_min_on_spin.setDecimals(3)
        self.alpha_min_on_spin.setSingleStep(0.05)
        self.alpha_min_on_spin.setValue(0.90)
        self.beta_min_on_spin = QDoubleSpinBox()
        self.beta_min_on_spin.setRange(0.0, 2.2)
        self.beta_min_on_spin.setDecimals(3)
        self.beta_min_on_spin.setSingleStep(0.05)
        self.beta_min_on_spin.setValue(0.90)
        self.advanced_thresholds_checkbox = QCheckBox("Enable separate core/direct thresholds")
        self.core_on_spin = QDoubleSpinBox()
        self.core_on_spin.setRange(0.0, 2.2)
        self.core_on_spin.setDecimals(3)
        self.core_on_spin.setSingleStep(0.05)
        self.core_on_spin.setValue(1.98)
        self.direct_on_spin = QDoubleSpinBox()
        self.direct_on_spin.setRange(0.0, 2.2)
        self.direct_on_spin.setDecimals(3)
        self.direct_on_spin.setSingleStep(0.05)
        self.direct_on_spin.setValue(1.60)
        self.alpha_core_on_spin = QDoubleSpinBox()
        self.alpha_core_on_spin.setRange(0.0, 2.2)
        self.alpha_core_on_spin.setDecimals(3)
        self.alpha_core_on_spin.setSingleStep(0.05)
        self.alpha_core_on_spin.setValue(0.99)
        self.beta_core_on_spin = QDoubleSpinBox()
        self.beta_core_on_spin.setRange(0.0, 2.2)
        self.beta_core_on_spin.setDecimals(3)
        self.beta_core_on_spin.setSingleStep(0.05)
        self.beta_core_on_spin.setValue(0.99)
        self.alpha_direct_on_spin = QDoubleSpinBox()
        self.alpha_direct_on_spin.setRange(0.0, 2.2)
        self.alpha_direct_on_spin.setDecimals(3)
        self.alpha_direct_on_spin.setSingleStep(0.05)
        self.alpha_direct_on_spin.setValue(0.90)
        self.beta_direct_on_spin = QDoubleSpinBox()
        self.beta_direct_on_spin.setRange(0.0, 2.2)
        self.beta_direct_on_spin.setDecimals(3)
        self.beta_direct_on_spin.setSingleStep(0.05)
        self.beta_direct_on_spin.setValue(0.90)
        self.per_center_on_edit = QLineEdit()
        self.per_center_on_edit.setPlaceholderText("Example: 2=1.50, 3=x, 4=1.60")
        self.distance_cutoffs_edit = QLineEdit()
        self.distance_cutoffs_edit.setPlaceholderText("Example: 2=2.20, 3=2.80")
        threshold_layout.addRow("Global min ON", self.min_on_spin)
        threshold_layout.addRow("Per-center ON", self.per_center_on_edit)
        threshold_layout.addRow("Distance cutoffs", self.distance_cutoffs_edit)
        threshold_layout.addRow("Open-shell split", self.spin_thresholds_checkbox)
        self.spin_threshold_widget = QWidget()
        spin_threshold_layout = QVBoxLayout(self.spin_threshold_widget)
        spin_threshold_layout.setContentsMargins(0, 0, 0, 0)
        self.spin_basic_threshold_widget = QWidget()
        spin_basic_layout = QFormLayout(self.spin_basic_threshold_widget)
        spin_basic_layout.setContentsMargins(0, 0, 0, 0)
        spin_basic_layout.addRow("Alpha min ON", self.alpha_min_on_spin)
        spin_basic_layout.addRow("Beta min ON", self.beta_min_on_spin)
        self.spin_advanced_threshold_widget = QWidget()
        spin_advanced_layout = QFormLayout(self.spin_advanced_threshold_widget)
        spin_advanced_layout.setContentsMargins(0, 0, 0, 0)
        spin_advanced_layout.addRow("Alpha core ON", self.alpha_core_on_spin)
        spin_advanced_layout.addRow("Beta core ON", self.beta_core_on_spin)
        spin_advanced_layout.addRow("Alpha direct ON", self.alpha_direct_on_spin)
        spin_advanced_layout.addRow("Beta direct ON", self.beta_direct_on_spin)
        spin_threshold_layout.addWidget(self.spin_basic_threshold_widget)
        spin_threshold_layout.addWidget(self.spin_advanced_threshold_widget)
        threshold_layout.addRow(self.spin_threshold_widget)
        threshold_layout.addRow("Advanced", self.advanced_thresholds_checkbox)
        self.advanced_threshold_widget = QWidget()
        advanced_layout = QFormLayout(self.advanced_threshold_widget)
        advanced_layout.setContentsMargins(0, 0, 0, 0)
        advanced_layout.addRow("Core ON", self.core_on_spin)
        advanced_layout.addRow("Direct-search ON", self.direct_on_spin)
        self.degeneracy_tolerance_spin = QDoubleSpinBox()
        self.degeneracy_tolerance_spin.setRange(0.0, 0.1)
        self.degeneracy_tolerance_spin.setDecimals(6)
        self.degeneracy_tolerance_spin.setSingleStep(0.0001)
        self.degeneracy_tolerance_spin.setValue(0.001)
        self.degeneracy_tolerance_spin.setToolTip(
            "Warn when leading fragment occupations differ by no more than this value."
        )
        self.symmetry_adapt_checkbox = QCheckBox("Symmetry-adapt planar pairs")
        self.symmetry_adapt_checkbox.setChecked(False)
        self.symmetry_adapt_checkbox.setToolTip(
            "For supported planar two-orbital near-degenerate groups, rotate into even/odd molecular-plane parity "
            "and deplete the complete density block."
        )
        advanced_layout.addRow("Near-degenerate delta ON", self.degeneracy_tolerance_spin)
        advanced_layout.addRow(self.symmetry_adapt_checkbox)
        threshold_layout.addRow(self.advanced_threshold_widget)
        scroll_layout.addWidget(self.threshold_group)

        self.run_button = QPushButton("Run Analysis")
        self.run_button.setMinimumHeight(42)
        scroll_layout.addWidget(self.run_button)

        self.fragment_group = QGroupBox("Fragment Builder")
        fragment_layout = QVBoxLayout(self.fragment_group)
        self.fragment_input_edit = QLineEdit()
        self.fragment_input_edit.setPlaceholderText("Example: 1 2 5 7")
        self.fragment_input_edit.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        fragment_layout.addWidget(self.fragment_input_edit)
        fragment_action_row = QHBoxLayout()
        self.add_fragment_button = QPushButton("Add")
        self.update_fragment_button = QPushButton("Update")
        self.update_fragment_button.setEnabled(False)
        self.remove_fragment_button = QPushButton("Remove")
        self.remove_fragment_button.setEnabled(False)
        self.clear_fragment_button = QPushButton("Clear")
        fragment_action_row.addWidget(self.add_fragment_button)
        fragment_action_row.addWidget(self.update_fragment_button)
        fragment_action_row.addWidget(self.remove_fragment_button)
        fragment_action_row.addWidget(self.clear_fragment_button)
        fragment_layout.addLayout(fragment_action_row)
        self.fragment_list = QListWidget()
        self.fragment_list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.fragment_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        fragment_layout.addWidget(self.fragment_list)
        fragment_options = QFormLayout()
        self.fragment_orbitals_spin = QSpinBox()
        self.fragment_orbitals_spin.setRange(1, 12)
        self.fragment_orbitals_spin.setValue(1)
        self.fragment_spin_combo = QComboBox()
        self.fragment_spin_combo.addItem("All available spins", "all")
        self.fragment_spin_combo.addItem("Alpha only", "alpha")
        self.fragment_spin_combo.addItem("Beta only", "beta")
        fragment_options.addRow("Orbitals / fragment", self.fragment_orbitals_spin)
        fragment_options.addRow("Spin scope", self.fragment_spin_combo)
        fragment_layout.addLayout(fragment_options)
        self.use_residual_checkbox = QCheckBox("Use residual density")
        self.use_residual_checkbox.setChecked(True)
        self.symmetric_search_checkbox = QCheckBox("Symmetry search across saved fragments")
        fragment_layout.addWidget(self.use_residual_checkbox)
        fragment_layout.addWidget(self.symmetric_search_checkbox)
        self.find_fragment_button = QPushButton("Find Bonds On Fragment(s)")
        self.cut_direct_button = QPushButton("Cut Accepted From Residual")
        self.cut_direct_button.setEnabled(False)
        self.append_direct_button = QPushButton("Append Accepted To Molden")
        self.append_direct_button.setEnabled(False)
        fragment_layout.addWidget(self.find_fragment_button)
        fragment_layout.addWidget(self.cut_direct_button)
        fragment_layout.addWidget(self.append_direct_button)
        scroll_layout.addWidget(self.fragment_group)

        self.export_group = QGroupBox("Exports")
        export_layout = QGridLayout(self.export_group)
        self.report_export_checkbox = QCheckBox("report.md")
        self.report_export_checkbox.setChecked(True)
        self.json_export_checkbox = QCheckBox("results.json")
        self.json_export_checkbox.setChecked(True)
        self.csv_export_checkbox = QCheckBox("bonds.csv")
        self.csv_export_checkbox.setChecked(True)
        self.molden_export_checkbox = QCheckBox("orbitals.molden")
        self.molden_export_checkbox.setChecked(True)
        self.mkl_export_checkbox = QCheckBox("orbitals.mkl")
        self.mkl_export_checkbox.setChecked(False)
        self._sync_export_actions_from_checkboxes()
        export_layout.addWidget(self.report_export_checkbox, 0, 0)
        export_layout.addWidget(self.json_export_checkbox, 0, 1)
        export_layout.addWidget(self.csv_export_checkbox, 1, 0)
        export_layout.addWidget(self.molden_export_checkbox, 1, 1)
        export_layout.addWidget(self.mkl_export_checkbox, 2, 0)
        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.setPlaceholderText("Optional output directory")
        self.browse_output_button = QPushButton("Browse")
        export_layout.addWidget(QLabel("Output dir"), 3, 0)
        export_layout.addWidget(self.output_dir_edit, 4, 0)
        export_layout.addWidget(self.browse_output_button, 4, 1)
        self.export_all_button = QPushButton("Export All Data")
        self.export_all_button.setEnabled(False)
        export_layout.addWidget(self.export_all_button, 5, 0, 1, 2)
        scroll_layout.addWidget(self.export_group)

        scroll_layout.addStretch(1)

        scroller.setWidget(scroll_content)
        layout.addWidget(scroller)
        return container

    def _build_center_panel(self) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)

        summary_group = QGroupBox("Summary")
        summary_layout = QGridLayout(summary_group)
        self.accepted_value = self._summary_card(summary_layout, 0, "Accepted")
        self.core_value = self._summary_card(summary_layout, 1, "Core")
        self.valence_value = self._summary_card(summary_layout, 2, "Valence")
        self.direct_value = self._summary_card(summary_layout, 3, "Direct")
        self.residual_value = self._summary_card(summary_layout, 4, "Residual")
        self.backend_summary_value = self._summary_card(summary_layout, 5, "Backend")
        layout.addWidget(summary_group)

        self.tabs = QTabWidget()
        self.localization_table = self._build_table(["Rank", "Class", "ON", "Spin", "Centers", "n-center", "Sweep", "Strategy", "Accepted"])
        localization_tab = QWidget()
        localization_layout = QVBoxLayout(localization_tab)
        localization_layout.setContentsMargins(0, 0, 0, 0)
        localization_layout.addWidget(self.localization_table)
        localization_button_row = QHBoxLayout()
        localization_button_row.addStretch(1)
        self.rebuild_residual_button = QPushButton("Rebuild Residual From Checked")
        self.rebuild_residual_button.setEnabled(False)
        localization_button_row.addWidget(self.rebuild_residual_button)
        localization_layout.addLayout(localization_button_row)
        direct_tab = QWidget()
        self.direct_tab = direct_tab
        direct_layout = QVBoxLayout(direct_tab)
        direct_layout.setContentsMargins(0, 0, 0, 0)
        direct_run_row = QHBoxLayout()
        direct_run_row.addWidget(QLabel("Search run"))
        self.direct_run_combo = QComboBox()
        self.direct_run_combo.setMinimumContentsLength(24)
        self.direct_run_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        direct_run_row.addWidget(self.direct_run_combo, 1)
        direct_layout.addLayout(direct_run_row)
        self.direct_table = self._build_table(["Fragment", "Orbital", "Spin", "ON", "Threshold", "Accepted", "Density source", "Mode", "Cut"])
        direct_layout.addWidget(self.direct_table)
        self.residual_table = self._build_table(["Atom", "Element", "Alpha", "Beta", "Total"])
        self.history_table = self._build_table(["Step", "Sweep", "Message", "Spin", "Occupancy", "Decision"])
        self.report_browser = QTextBrowser()
        self.report_browser.setOpenExternalLinks(True)
        files_tab = QWidget()
        files_layout = QVBoxLayout(files_tab)
        self.files_list = QListWidget()
        file_button_row = QHBoxLayout()
        self.open_file_button = QPushButton("Open")
        self.open_output_dir_button = QPushButton("Open Output Dir")
        file_button_row.addWidget(self.open_file_button)
        file_button_row.addWidget(self.open_output_dir_button)
        files_layout.addWidget(self.files_list)
        files_layout.addLayout(file_button_row)

        self.localization_tab_index = self.tabs.addTab(localization_tab, "Localizations")
        self.direct_tab_index = self.tabs.addTab(direct_tab, "Direct Search")
        self.residual_tab_index = self.tabs.addTab(self.residual_table, "Residual Density")
        self.history_tab_index = self.tabs.addTab(self.history_table, "History")
        self.report_tab_index = self.tabs.addTab(self.report_browser, "Report")
        self.files_tab_index = self.tabs.addTab(files_tab, "Files")
        layout.addWidget(self.tabs)
        return container

    def _build_right_panel(self) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        self.inspector_splitter = QSplitter(Qt.Orientation.Vertical)
        self.inspector_splitter.setChildrenCollapsible(False)

        selection_group = QGroupBox("Inspector")
        selection_layout = QFormLayout(selection_group)
        self.selection_type_value = QLabel("-")
        self.selection_on_value = QLabel("-")
        self.selection_spin_value = QLabel("-")
        self.selection_centers_value = QLabel("-")
        self.selection_strategy_value = QLabel("-")
        self.selection_threshold_value = QLabel("-")
        for value_label in (
            self.selection_type_value,
            self.selection_on_value,
            self.selection_spin_value,
            self.selection_centers_value,
            self.selection_strategy_value,
            self.selection_threshold_value,
        ):
            value_label.setMinimumWidth(0)
            value_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        selection_layout.addRow("Type", self.selection_type_value)
        selection_layout.addRow("ON", self.selection_on_value)
        selection_layout.addRow("Spin", self.selection_spin_value)
        selection_layout.addRow("Centers", self.selection_centers_value)
        selection_layout.addRow("Strategy", self.selection_strategy_value)
        selection_layout.addRow("Threshold", self.selection_threshold_value)
        self.inspector_splitter.addWidget(selection_group)
        top_nao_group = QGroupBox("Top NAOs")
        top_nao_group.setToolTip(
            "All significant NAO coefficients, ranked globally. Atom weights are sums of NAO weights, "
            "so equal atom weights do not necessarily imply equal numbers of NAOs."
        )
        top_nao_layout = QVBoxLayout(top_nao_group)
        self.top_nao_table = self._build_table(["Atom", "NAO", "Coeff", "Weight"], stretch_last=False)
        top_nao_layout.addWidget(self.top_nao_table)
        self.inspector_splitter.addWidget(top_nao_group)

        atom_weight_group = QGroupBox("Atom Weights")
        atom_weight_layout = QVBoxLayout(atom_weight_group)
        self.atom_weight_table = self._build_table(["Atom", "Symbol", "Weight"], stretch_last=False)
        atom_weight_layout.addWidget(self.atom_weight_table)
        self.inspector_splitter.addWidget(atom_weight_group)

        viewer_group = QGroupBox("Molecule Overview")
        viewer_layout = QVBoxLayout(viewer_group)
        viewer_controls = QHBoxLayout()
        self.show_structure_checkbox = QCheckBox("Structure")
        self.show_structure_checkbox.setChecked(True)
        self.show_atom_labels_checkbox = QCheckBox("Labels")
        self.show_atom_labels_checkbox.setChecked(True)
        self.show_residual_density_checkbox = QCheckBox("Residual density")
        self.show_residual_density_checkbox.setChecked(False)
        self.visualize_element_checkbox = QCheckBox("Visualize element")
        self.visualize_element_checkbox.setChecked(False)
        self.visualize_element_checkbox.setToolTip(
            "Experimental: evaluate and display positive/negative isosurfaces for the selected AdNDP element."
        )
        self.reset_view_button = QPushButton("Reset View")
        viewer_controls.addWidget(self.show_structure_checkbox)
        viewer_controls.addWidget(self.show_atom_labels_checkbox)
        viewer_controls.addWidget(self.show_residual_density_checkbox)
        viewer_controls.addWidget(self.visualize_element_checkbox)
        viewer_controls.addStretch(1)
        viewer_controls.addWidget(self.reset_view_button)
        surface_controls = QHBoxLayout()
        self.surface_mode_combo = QComboBox()
        self.surface_mode_combo.addItem("Percentage of enclosed density", "enclosed_density")
        self.surface_mode_combo.addItem("Percentage of maximum |psi|", "relative_amplitude")
        self.surface_mode_combo.setToolTip(
            "Choose a contour enclosing a fraction of the grid-integrated orbital density or the legacy "
            "fixed fraction of the maximum orbital amplitude."
        )
        self.surface_percentage_spin = QDoubleSpinBox()
        self.surface_percentage_spin.setRange(1.0, 99.0)
        self.surface_percentage_spin.setDecimals(1)
        self.surface_percentage_spin.setSingleStep(1.0)
        self.surface_percentage_spin.setSuffix(" %")
        self.surface_percentage_spin.setValue(self._surface_percentages[self._surface_mode_key])
        self.surface_percentage_spin.setKeyboardTracking(False)
        surface_controls.addWidget(QLabel("Isosurface"))
        surface_controls.addWidget(self.surface_mode_combo)
        surface_controls.addWidget(QLabel("Percentage"))
        surface_controls.addWidget(self.surface_percentage_spin)
        surface_controls.addStretch(1)
        self.molecule_canvas = OpenGLMoleculeCanvas()
        self.viewer_note = QLabel()
        self.viewer_note.setWordWrap(True)
        viewer_button_row = QHBoxLayout()
        self.open_molden_button = QPushButton("Open Molden")
        self.open_report_button = QPushButton("Open Report")
        viewer_button_row.addWidget(self.open_molden_button)
        viewer_button_row.addWidget(self.open_report_button)
        viewer_layout.addLayout(viewer_controls)
        viewer_layout.addLayout(surface_controls)
        viewer_layout.addWidget(self.molecule_canvas)
        viewer_layout.addWidget(self.viewer_note)
        viewer_layout.addLayout(viewer_button_row)
        self.inspector_splitter.addWidget(viewer_group)
        self.inspector_splitter.setStretchFactor(0, 0)
        self.inspector_splitter.setStretchFactor(1, 1)
        self.inspector_splitter.setStretchFactor(2, 1)
        self.inspector_splitter.setStretchFactor(3, 3)
        self.inspector_splitter.setSizes([140, 180, 150, 430])
        layout.addWidget(self.inspector_splitter)
        return container

    def _connect_signals(self) -> None:
        self.open_action.triggered.connect(self._browse_input)
        self.reload_action.triggered.connect(self._load_input_preview)
        self.import_workflow_action.triggered.connect(self._import_workflow)
        self.run_action.triggered.connect(self._run_analysis)
        self.open_report_action.triggered.connect(lambda: self._open_artifact("report.md"))
        self.open_molden_action.triggered.connect(lambda: self._open_artifact("orbitals.molden"))
        self.choose_output_dir_action.triggered.connect(self._browse_output_dir)
        self.export_all_action.triggered.connect(self._export_all_data)
        self.report_export_action.toggled.connect(self.report_export_checkbox.setChecked)
        self.json_export_action.toggled.connect(self.json_export_checkbox.setChecked)
        self.csv_export_action.toggled.connect(self.csv_export_checkbox.setChecked)
        self.molden_export_action.toggled.connect(self.molden_export_checkbox.setChecked)
        self.mkl_export_action.toggled.connect(self.mkl_export_checkbox.setChecked)
        self.report_export_checkbox.toggled.connect(self.report_export_action.setChecked)
        self.json_export_checkbox.toggled.connect(self.json_export_action.setChecked)
        self.csv_export_checkbox.toggled.connect(self.csv_export_action.setChecked)
        self.molden_export_checkbox.toggled.connect(self.molden_export_action.setChecked)
        self.mkl_export_checkbox.toggled.connect(self.mkl_export_action.setChecked)
        self.exit_action.triggered.connect(self.close)

        self.browse_input_button.clicked.connect(self._browse_input)
        self.reload_button.clicked.connect(self._load_input_preview)
        self.browse_output_button.clicked.connect(self._browse_output_dir)
        self.run_button.clicked.connect(self._run_analysis)
        self.advanced_thresholds_checkbox.toggled.connect(self._toggle_advanced_thresholds)
        self.spin_thresholds_checkbox.toggled.connect(self._update_open_shell_controls)
        self.add_fragment_button.clicked.connect(self._add_fragment)
        self.update_fragment_button.clicked.connect(self._update_selected_fragment)
        self.remove_fragment_button.clicked.connect(self._remove_selected_fragment)
        self.clear_fragment_button.clicked.connect(self._clear_fragments)
        self.find_fragment_button.clicked.connect(self._run_fragment_search)
        self.cut_direct_button.clicked.connect(self._commit_direct_results_to_residual)
        self.append_direct_button.clicked.connect(self._append_direct_results_to_molden)
        self.fragment_list.itemSelectionChanged.connect(self._load_selected_fragment)

        self.localization_table.itemSelectionChanged.connect(self._show_selected_localization)
        self.rebuild_residual_button.clicked.connect(self._rebuild_residual_from_checked_localizations)
        self.direct_run_combo.currentIndexChanged.connect(self._select_direct_search_run)
        self.direct_table.itemSelectionChanged.connect(self._show_selected_direct_result)
        self.residual_table.itemSelectionChanged.connect(self._show_selected_residual_atom)
        self.files_list.itemDoubleClicked.connect(lambda _: self._open_selected_file())
        self.open_file_button.clicked.connect(self._open_selected_file)
        self.open_output_dir_button.clicked.connect(self._open_output_directory)
        self.open_molden_button.clicked.connect(lambda: self._open_artifact("orbitals.molden"))
        self.open_report_button.clicked.connect(lambda: self._open_artifact("report.md"))
        self.export_all_button.clicked.connect(self._export_all_data)
        self.show_structure_checkbox.toggled.connect(self.molecule_canvas.set_show_structure)
        self.show_atom_labels_checkbox.toggled.connect(self.molecule_canvas.set_show_atom_labels)
        self.show_residual_density_checkbox.toggled.connect(self.molecule_canvas.set_show_residual_density)
        self.visualize_element_checkbox.toggled.connect(self._toggle_element_visualization)
        self.surface_mode_combo.currentIndexChanged.connect(self._surface_mode_changed)
        self.surface_percentage_spin.valueChanged.connect(self._surface_percentage_changed)
        self.reset_view_button.clicked.connect(self.molecule_canvas.reset_view)

    def _summary_card(self, layout: QGridLayout, column: int, title: str) -> QLabel:
        frame = QFrame()
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        card_layout = QVBoxLayout(frame)
        title_label = QLabel(title)
        value_label = QLabel("-")
        value_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        value_label.setStyleSheet("font-size: 20px; font-weight: 600;")
        card_layout.addWidget(title_label)
        card_layout.addWidget(value_label)
        layout.addWidget(frame, 0, column)
        return value_label

    def _build_table(self, headers: list[str], stretch_last: bool = True) -> QTableWidget:
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        configure_result_table(table)
        table.verticalHeader().setVisible(False)
        header = table.horizontalHeader()
        header.setStretchLastSection(stretch_last)
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        return table

    def _is_open_shell_job(self) -> bool:
        parsed_job = self._preview_job if self._preview_job is not None else (self._bundle.parsed_job if self._bundle is not None else None)
        if parsed_job is None or parsed_job.orbitals is None:
            return False
        return parsed_job.orbitals.spin_mode != SpinMode.RESTRICTED and parsed_job.orbitals.alpha is not None and parsed_job.orbitals.beta is not None

    def _toggle_advanced_thresholds(self, _enabled: bool) -> None:
        self._update_open_shell_controls()

    def _update_fragment_spin_options(self) -> None:
        current_value = self.fragment_spin_combo.currentData()
        self.fragment_spin_combo.blockSignals(True)
        self.fragment_spin_combo.clear()
        if self._is_open_shell_job():
            self.fragment_spin_combo.addItem("All available spins", "all")
            self.fragment_spin_combo.addItem("Alpha only", "alpha")
            self.fragment_spin_combo.addItem("Beta only", "beta")
            target_value = current_value if current_value in {"all", "alpha", "beta"} else "all"
        else:
            self.fragment_spin_combo.addItem("Total density", "total")
            target_value = "total"
        target_index = self.fragment_spin_combo.findData(target_value)
        if target_index < 0:
            target_index = 0
        self.fragment_spin_combo.setCurrentIndex(target_index)
        self.fragment_spin_combo.blockSignals(False)

    def _update_open_shell_controls(self) -> None:
        open_shell = self._is_open_shell_job()
        use_spin_thresholds = open_shell and self.spin_thresholds_checkbox.isChecked()

        self._set_form_row_visible(self.threshold_form_layout, self.spin_thresholds_checkbox, open_shell)
        self.spin_threshold_widget.setVisible(use_spin_thresholds)
        self.spin_advanced_threshold_widget.setVisible(use_spin_thresholds and self.advanced_thresholds_checkbox.isChecked())
        self.advanced_threshold_widget.setVisible(self.advanced_thresholds_checkbox.isChecked() and not use_spin_thresholds)
        self.fragment_spin_combo.setVisible(True)
        self._update_fragment_spin_options()

    def _set_form_row_visible(self, layout: QFormLayout, field: QWidget, visible: bool) -> None:
        label = layout.labelForField(field)
        if label is not None:
            label.setVisible(visible)
        field.setVisible(visible)

    def _set_tab_visible(self, widget: QWidget, visible: bool) -> None:
        index = self.tabs.indexOf(widget)
        if index < 0:
            return
        if hasattr(self.tabs, "setTabVisible"):
            self.tabs.setTabVisible(index, visible)
        else:  # pragma: no cover - fallback for older Qt bindings
            self.tabs.setTabEnabled(index, visible)
            widget.setVisible(visible)

    def _sync_fragment_actions(self) -> None:
        has_selection = self.fragment_list.currentItem() is not None
        self.update_fragment_button.setEnabled(has_selection)
        self.remove_fragment_button.setEnabled(has_selection)

    def _sync_export_actions_from_checkboxes(self) -> None:
        self.report_export_action.setChecked(self.report_export_checkbox.isChecked())
        self.json_export_action.setChecked(self.json_export_checkbox.isChecked())
        self.csv_export_action.setChecked(self.csv_export_checkbox.isChecked())
        self.molden_export_action.setChecked(self.molden_export_checkbox.isChecked())
        self.mkl_export_action.setChecked(self.mkl_export_checkbox.isChecked())

    def _update_viewer_note(self) -> None:
        text = (
            "Interactive 3D view. Drag to rotate, use the mouse wheel to zoom, and right-drag to pan. "
            "Residual-sphere volume is proportional to remaining electrons (1 electron = 1.0 Angstrom radius); "
            "selected centers use orange cages."
        )
        if self._viewer_element_status:
            text += " " + self._viewer_element_status
        self.viewer_note.setText(text)

    def _toggle_element_visualization(self, _checked: bool) -> None:
        self._update_element_visualization()

    def _surface_mode_changed(self, *_args) -> None:
        self._surface_percentages[self._surface_mode_key] = float(self.surface_percentage_spin.value())
        self._surface_mode_key = str(self.surface_mode_combo.currentData() or "enclosed_density")
        self.surface_percentage_spin.blockSignals(True)
        self.surface_percentage_spin.setValue(self._surface_percentages[self._surface_mode_key])
        self.surface_percentage_spin.blockSignals(False)
        self._update_element_visualization()

    def _surface_percentage_changed(self, value: float) -> None:
        self._surface_percentages[self._surface_mode_key] = float(value)
        self._update_element_visualization()

    def _set_selected_element(self, result: BondResult | FragmentSearchResult | None) -> None:
        self._selected_element_result = result
        self._update_element_visualization()

    @staticmethod
    def _element_surface_cache_key(
        result: BondResult | FragmentSearchResult,
        centers: tuple[int, ...] | list[int],
        coefficients: list[float],
        contour_mode: str = "relative_amplitude",
        contour_fraction: float = 0.12,
    ) -> tuple[str, str, float, tuple[int, ...], bytes]:
        """Identify a surface by orbital content, not a reusable Python object ID."""
        coefficient_bytes = np.ascontiguousarray(coefficients, dtype=np.float64).tobytes()
        return (
            str(result.spin_label),
            str(contour_mode),
            round(float(contour_fraction), 6),
            tuple(int(center) for center in centers),
            coefficient_bytes,
        )

    def _update_element_visualization(self) -> None:
        self.molecule_canvas.clear_orbital_surface()
        if not self.visualize_element_checkbox.isChecked():
            self._viewer_element_status = ""
            self._update_viewer_note()
            return
        if self._selected_element_result is None or self._bundle is None:
            self._viewer_element_status = "Select a bond or direct-search element to draw its isosurface."
            self._update_viewer_note()
            return

        result = self._selected_element_result
        coefficients = list(result.ao_coefficients)
        if not coefficients:
            self._viewer_element_status = "This element has no AO coefficients to visualize."
            self._update_viewer_note()
            return
        centers = result.centers if isinstance(result, BondResult) else result.fragment_atoms
        contour_mode = str(self.surface_mode_combo.currentData() or "enclosed_density")
        contour_fraction = float(self.surface_percentage_spin.value()) / 100.0
        cache_key = self._element_surface_cache_key(
            result,
            centers,
            coefficients,
            contour_mode,
            contour_fraction,
        )
        cursor_set = False
        try:
            surface = self._element_surface_cache.get(cache_key)
            if surface is None:
                from adndp.gui.orbital_surface import build_orbital_surface

                QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
                cursor_set = True
                QApplication.processEvents()
                surface = build_orbital_surface(
                    self._bundle.parsed_job.molecule,
                    self._bundle.parsed_job.basis,
                    coefficients,
                    centers,
                    contour_mode=contour_mode,
                    relative_isovalue=contour_fraction,
                    enclosed_density_fraction=contour_fraction,
                )
                self._element_surface_cache[cache_key] = surface
            self.molecule_canvas.set_orbital_surface(surface)
            if surface.enclosed_density_fraction is not None:
                self._viewer_element_status = (
                    "Element isosurface: blue positive phase, rose negative phase, "
                    f"|psi|={surface.isovalue:.3g}; {100.0 * surface.enclosed_density_fraction:.1f}% "
                    f"density enclosed (target {100.0 * surface.target_density_fraction:.1f}%), "
                    f"grid norm={surface.integrated_density:.4f}."
                )
            else:
                self._viewer_element_status = (
                    f"Element isosurface: blue positive phase, rose negative phase, |psi|={surface.isovalue:.3g} "
                    f"({100.0 * contour_fraction:.1f}% of maximum amplitude)."
                )
        except Exception as exc:
            self._viewer_element_status = f"Element isosurface unavailable: {exc}"
            self.statusBar().showMessage(self._viewer_element_status)
        finally:
            if cursor_set:
                QApplication.restoreOverrideCursor()
        self._update_viewer_note()

    def _checked_bundle_result_indices(self) -> list[int]:
        if self._bundle is None:
            return []
        if self.localization_table.rowCount() == 0:
            return list(range(len(self._bundle.results)))

        indices: list[int] = []
        seen_indices: set[int] = set()
        for row in range(self.localization_table.rowCount()):
            check_item = self.localization_table.item(row, 8)
            if check_item is None or check_item.checkState() != Qt.CheckState.Checked:
                continue
            stored_index = check_item.data(Qt.ItemDataRole.UserRole)
            if stored_index is None:
                continue
            index = int(stored_index)
            if index in seen_indices or not (0 <= index < len(self._bundle.results)):
                continue
            indices.append(index)
            seen_indices.add(index)
        if indices or self.localization_table.rowCount() > 0:
            return indices
        return list(range(len(self._bundle.results)))

    def _checked_bundle_results(self) -> list[BondResult]:
        if self._bundle is None:
            return []
        return [self._bundle.results[index] for index in self._checked_bundle_result_indices()]

    def _effective_results(self) -> list[BondResult]:
        if self._bundle is None:
            return []
        return self._checked_bundle_results() + list(self._committed_direct_results)

    def _refresh_residual_views(self) -> None:
        if self._bundle is None:
            return
        self._residual_rows = compute_residual_density_by_atom(self._bundle.parsed_job, self._effective_results())
        self._populate_residuals(self._residual_rows)
        residual_trace = sum(float(row.get("total_residual", 0.0)) for row in self._residual_rows)
        self.residual_value.setText(f"{residual_trace:.3f}")
        current_bundle = self._current_output_bundle()
        if current_bundle is not None:
            self.accepted_value.setText(str(current_bundle.summary.get("accepted_orbitals", 0)))
            self.core_value.setText(str(current_bundle.summary.get("core_orbitals", 0)))
            self.valence_value.setText(str(current_bundle.summary.get("valence_orbitals", 0)))
            self.direct_value.setText(str(current_bundle.summary.get("direct_fragment_orbitals", 0)))
        self.molecule_canvas.set_scene(self._bundle.parsed_job.molecule, self._residual_rows)

    def _spin_threshold_config_enabled(self) -> bool:
        return self._is_open_shell_job() and self.spin_thresholds_checkbox.isChecked()

    def _base_threshold_for_spin(self, spin_label: str) -> float:
        if self._spin_threshold_config_enabled():
            if spin_label == 'alpha':
                return float(self.alpha_min_on_spin.value())
            if spin_label == 'beta':
                return float(self.beta_min_on_spin.value())
        return float(self.min_on_spin.value())

    def _core_threshold_for_spin(self, spin_label: str) -> float | None:
        if not self.advanced_thresholds_checkbox.isChecked():
            return None
        if self._spin_threshold_config_enabled():
            if spin_label == 'alpha':
                return float(self.alpha_core_on_spin.value())
            if spin_label == 'beta':
                return float(self.beta_core_on_spin.value())
        return float(self.core_on_spin.value())

    def _direct_threshold_for_spin(self, spin_label: str) -> float:
        if self._spin_threshold_config_enabled():
            if self.advanced_thresholds_checkbox.isChecked():
                if spin_label == 'alpha':
                    return float(self.alpha_direct_on_spin.value())
                if spin_label == 'beta':
                    return float(self.beta_direct_on_spin.value())
            return self._base_threshold_for_spin(spin_label)
        if self.advanced_thresholds_checkbox.isChecked():
            return float(self.direct_on_spin.value())
        return float(self.min_on_spin.value())

    def _selected_fragment_spin_labels(self) -> list[str]:
        scope = str(self.fragment_spin_combo.currentData())
        if scope == 'all' and self._is_open_shell_job():
            return ['alpha', 'beta']
        if scope in {'alpha', 'beta', 'total'}:
            return [scope]
        return ['total']

    def _capture_run_state(self) -> dict[str, object]:
        search_mode = self.search_mode_combo.currentData()
        return {
            "run_mode": RunMode.RESEARCH.value,
            "search_mode": search_mode.value if isinstance(search_mode, SearchMode) else str(search_mode),
            "max_centers": int(self.max_centers_spin.value()),
            "core_cut_mode": (self.core_cut_mode_combo.currentData().value if isinstance(self.core_cut_mode_combo.currentData(), CoreCutMode) else str(self.core_cut_mode_combo.currentData() or CoreCutMode.SHELL_AWARE.value)),
            "min_on": float(self.min_on_spin.value()),
            "per_center_on": self.per_center_on_edit.text(),
            "distance_cutoffs": self.distance_cutoffs_edit.text(),
            "advanced_thresholds": self.advanced_thresholds_checkbox.isChecked(),
            "spin_thresholds_enabled": self.spin_thresholds_checkbox.isChecked(),
            "alpha_min_on": float(self.alpha_min_on_spin.value()),
            "beta_min_on": float(self.beta_min_on_spin.value()),
            "core_on": float(self.core_on_spin.value()),
            "direct_on": float(self.direct_on_spin.value()),
            "alpha_core_on": float(self.alpha_core_on_spin.value()),
            "beta_core_on": float(self.beta_core_on_spin.value()),
            "alpha_direct_on": float(self.alpha_direct_on_spin.value()),
            "beta_direct_on": float(self.beta_direct_on_spin.value()),
            "degeneracy_tolerance": float(self.degeneracy_tolerance_spin.value()),
            "symmetry_adapt_degenerate": self.symmetry_adapt_checkbox.isChecked(),
            "fragment_spin_scope": str(self.fragment_spin_combo.currentData()),
            "exports": {
                "write_report": self.report_export_checkbox.isChecked(),
                "write_json": self.json_export_checkbox.isChecked(),
                "write_csv": self.csv_export_checkbox.isChecked(),
                "write_molden": self.molden_export_checkbox.isChecked(),
                "write_mkl": self.mkl_export_checkbox.isChecked(),
            },
        }

    def _workflow_path(self) -> Path | None:
        if self._bundle is None:
            return None
        output_dir_value = self._bundle.artifacts.get("output_dir")
        if not output_dir_value:
            return None
        return Path(output_dir_value) / "workflow.json"

    def _workflow_document(self) -> dict[str, object] | None:
        if self._bundle is None:
            return None
        return {
            "version": 1,
            "input_path": self._bundle.parsed_job.source_path,
            "input_sha256": self._bundle.parsed_job.metadata.get("source_sha256"),
            "output_dir": self._bundle.artifacts.get("output_dir"),
            "gui_state": dict(self._workflow_run_state or self._capture_run_state()),
            "config": to_jsonable(self._bundle.config),
            "actions": list(self._workflow_actions),
        }

    def _write_workflow_file(self) -> None:
        workflow_path = self._workflow_path()
        workflow_document = self._workflow_document()
        if workflow_path is None or workflow_document is None:
            return
        write_text(workflow_path, json.dumps(workflow_document, indent=2) + "\n")
        if self._bundle is not None:
            self._populate_files(self._bundle)

    def _record_workflow_action(self, action_type: str, **payload: object) -> None:
        if self._bundle is None:
            return
        action: dict[str, object] = {"type": action_type}
        action.update(payload)
        self._workflow_actions.append(action)
        self._write_workflow_file()

    def _set_saved_fragments(self, fragments: list[list[int]]) -> None:
        self.fragment_list.clear()
        self.fragment_input_edit.clear()
        for fragment in fragments:
            item = QListWidgetItem(self._fragment_label(fragment))
            item.setData(Qt.ItemDataRole.UserRole, list(fragment))
            item.setToolTip(self._fragment_tooltip(fragment))
            self.fragment_list.addItem(item)
        if self.fragment_list.count() > 0:
            self.fragment_list.setCurrentRow(0)
        self._sync_fragment_actions()

    def _apply_workflow_gui_state(self, workflow_path: Path, workflow: dict[str, object]) -> None:
        gui_state = workflow.get("gui_state") if isinstance(workflow, dict) else None
        if not isinstance(gui_state, dict):
            raise ValueError("Workflow file is missing gui_state.")

        input_path = str(workflow.get("input_path") or "").strip()
        if not input_path:
            raise ValueError("Workflow file is missing input_path.")
        source = Path(input_path).expanduser()
        if not source.is_absolute():
            relative_source = workflow_path.parent / source
            source = relative_source if relative_source.is_file() else source.resolve()
        expected_hash = workflow.get("input_sha256")
        if not source.is_file() and expected_hash:
            relocated, _ = QFileDialog.getOpenFileName(
                self, "Locate the original calculation output", str(workflow_path.parent)
            )
            if relocated:
                source = Path(relocated)
        if not source.is_file():
            raise ValueError("The original output is required to replay the analysis. Open results.json in the active-space builder to use the saved orbitals.")
        if expected_hash:
            with source.open("rb") as stream:
                actual_hash = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual_hash != expected_hash:
                raise ValueError("The selected output differs from the one used to save this workflow.")
        self.input_path_edit.setText(str(source))

        search_mode_value = str(gui_state.get("search_mode", SearchMode.LD.value))
        self.search_mode_combo.setCurrentIndex(self.search_mode_combo.findData(SearchMode(search_mode_value)))
        self.max_centers_spin.setValue(int(gui_state.get("max_centers", self.max_centers_spin.value())))
        core_cut_mode_value = str(gui_state.get("core_cut_mode", CoreCutMode.SHELL_AWARE.value))
        self.core_cut_mode_combo.setCurrentIndex(self.core_cut_mode_combo.findData(CoreCutMode(core_cut_mode_value)))
        self.min_on_spin.setValue(float(gui_state.get("min_on", self.min_on_spin.value())))
        self.alpha_min_on_spin.setValue(float(gui_state.get("alpha_min_on", self.alpha_min_on_spin.value())))
        self.beta_min_on_spin.setValue(float(gui_state.get("beta_min_on", self.beta_min_on_spin.value())))
        self.per_center_on_edit.setText(str(gui_state.get("per_center_on", "")))
        self.distance_cutoffs_edit.setText(str(gui_state.get("distance_cutoffs", "")))
        advanced = bool(gui_state.get("advanced_thresholds", False))
        self.advanced_thresholds_checkbox.setChecked(advanced)
        self.spin_thresholds_checkbox.setChecked(bool(gui_state.get("spin_thresholds_enabled", True)))
        self.core_on_spin.setValue(float(gui_state.get("core_on", self.core_on_spin.value())))
        self.direct_on_spin.setValue(float(gui_state.get("direct_on", self.direct_on_spin.value())))
        self.alpha_core_on_spin.setValue(float(gui_state.get("alpha_core_on", self.alpha_core_on_spin.value())))
        self.beta_core_on_spin.setValue(float(gui_state.get("beta_core_on", self.beta_core_on_spin.value())))
        self.alpha_direct_on_spin.setValue(float(gui_state.get("alpha_direct_on", self.alpha_direct_on_spin.value())))
        self.beta_direct_on_spin.setValue(float(gui_state.get("beta_direct_on", self.beta_direct_on_spin.value())))
        self.degeneracy_tolerance_spin.setValue(float(gui_state.get("degeneracy_tolerance", self.degeneracy_tolerance_spin.value())))
        self.symmetry_adapt_checkbox.setChecked(bool(gui_state.get("symmetry_adapt_degenerate", False)))
        fragment_spin_scope = str(gui_state.get("fragment_spin_scope", self.fragment_spin_combo.currentData() or 'all'))
        exports = gui_state.get("exports", {}) if isinstance(gui_state.get("exports", {}), dict) else {}
        self.report_export_checkbox.setChecked(bool(exports.get("write_report", True)))
        self.json_export_checkbox.setChecked(bool(exports.get("write_json", True)))
        self.csv_export_checkbox.setChecked(bool(exports.get("write_csv", True)))
        self.molden_export_checkbox.setChecked(bool(exports.get("write_molden", True)))
        self.mkl_export_checkbox.setChecked(bool(exports.get("write_mkl", False)))
        spin_scope_index = self.fragment_spin_combo.findData(fragment_spin_scope)
        if spin_scope_index >= 0:
            self.fragment_spin_combo.setCurrentIndex(spin_scope_index)

        replay_output_dir = workflow_path.parent.with_name(f"{workflow_path.parent.name}_replay")
        suffix = 1
        while replay_output_dir.exists():
            replay_output_dir = workflow_path.parent.with_name(f"{workflow_path.parent.name}_replay_{suffix}")
            suffix += 1
        self.output_dir_edit.setText(str(replay_output_dir))

    def _replay_workflow_action(self, action: dict[str, object]) -> None:
        action_type = str(action.get("type", ""))
        if action_type == "run_fragment_search":
            fragments = action.get("fragments", [])
            normalized_fragments = [list(fragment) for fragment in fragments if isinstance(fragment, list)]
            self._set_saved_fragments(normalized_fragments)
            self.fragment_orbitals_spin.setValue(int(action.get("orbitals_per_fragment", self.fragment_orbitals_spin.value())))
            self.use_residual_checkbox.setChecked(bool(action.get("use_residual_density", self.use_residual_checkbox.isChecked())))
            self.symmetric_search_checkbox.setChecked(bool(action.get("symmetric_search", self.symmetric_search_checkbox.isChecked())))
            spin_scope = str(action.get("spin_scope", self.fragment_spin_combo.currentData() or "all"))
            spin_scope_index = self.fragment_spin_combo.findData(spin_scope)
            if spin_scope_index >= 0:
                self.fragment_spin_combo.setCurrentIndex(spin_scope_index)
            threshold = action.get("threshold")
            if threshold is not None:
                self.advanced_thresholds_checkbox.setChecked(True)
                self.direct_on_spin.setValue(float(threshold))
            self._run_fragment_search()
            return
        if action_type == "commit_direct_results_to_residual":
            self._commit_direct_results_to_residual()
            return
        if action_type == "append_direct_results_to_molden":
            self._append_direct_results_to_molden()
            return
        if action_type == "rebuild_residual_from_checked":
            checked_indices = {
                int(index)
                for index in action.get("checked_result_indices", [])
                if isinstance(index, (int, float))
            }
            for row in range(self.localization_table.rowCount()):
                check_item = self.localization_table.item(row, 8)
                if check_item is None:
                    continue
                stored_index = check_item.data(Qt.ItemDataRole.UserRole)
                if stored_index is None:
                    continue
                check_item.setCheckState(Qt.CheckState.Checked if int(stored_index) in checked_indices else Qt.CheckState.Unchecked)
            self._rebuild_residual_from_checked_localizations()
            return
        raise ValueError(f"Unsupported workflow action: {action_type}")

    def _import_workflow(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Import workflow file",
            self.output_dir_edit.text().strip() or str(Path.cwd()),
            "Workflow files (*.json);;All files (*.*)",
        )
        if not selected:
            return
        workflow_path = Path(selected)
        try:
            workflow = json.loads(workflow_path.read_text(encoding="utf-8"))
            self._apply_workflow_gui_state(workflow_path, workflow)
            self._load_input_preview()
            self._run_analysis()
            for action in workflow.get("actions", []):
                if not isinstance(action, dict):
                    raise ValueError("Workflow actions must be JSON objects.")
                self._replay_workflow_action(action)
        except Exception as exc:  # pragma: no cover - GUI error path
            self._show_error(f"Could not import the workflow file.\n\n{exc}")
            return
        self.statusBar().showMessage(f"Imported workflow from {workflow_path.name} and replayed its actions.")

    def _browse_input(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Open output file",
            self.input_path_edit.text().strip() or str(Path.cwd()),
            "Output files (*.out *.log *.txt);;All files (*.*)",
        )
        if not selected:
            return
        self.input_path_edit.setText(selected)
        self._load_input_preview()

    def _browse_output_dir(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self,
            "Choose output directory",
            self.output_dir_edit.text().strip() or str(Path.cwd()),
        )
        if selected:
            self.output_dir_edit.setText(selected)

    def _load_input_preview(self) -> None:
        path_text = self.input_path_edit.text().strip()
        if not path_text:
            return
        path = Path(path_text)
        if not path.exists():
            self._show_error(f"Input file not found: {path}")
            return

        try:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            preview = parse_path(path)
        except Exception as exc:  # pragma: no cover - GUI error path
            self._show_error(f"Could not parse the selected file.\n\n{exc}")
            return
        finally:
            QApplication.restoreOverrideCursor()

        self._preview_job = preview
        self._bundle = None
        self._residual_rows = []
        self._direct_results = []
        self._direct_search_runs = []
        self.direct_run_combo.clear()
        self._committed_direct_results = []
        self._appended_direct_results = []
        self._artifact_paths = []
        self._workflow_actions = []
        self._workflow_run_state = None
        self._selected_element_result = None
        self._element_surface_cache.clear()
        self.molecule_canvas.clear_orbital_surface()
        self._populate_input_summary(preview)
        self._clear_results_views()
        self.molecule_canvas.set_scene(preview.molecule, None)
        missing_nbo_reason = str(preview.metadata.get("missing_nbo_reason", "") or "")
        self.statusBar().showMessage(
            missing_nbo_reason if missing_nbo_reason else f"Loaded {path.name} ({preview.backend.value})"
        )
        if missing_nbo_reason:
            self._show_info(f"This file does not contain usable NBO analysis data.\n\n{missing_nbo_reason}")
        self._sync_artifact_actions()
        self._sync_direct_actions()

    def _populate_input_summary(self, parsed_job: ParsedJob) -> None:
        self.backend_value.setText(parsed_job.backend.value)
        self.charge_value.setText(str(parsed_job.molecule.charge if parsed_job.molecule.charge is not None else "-"))
        self.mult_value.setText(str(parsed_job.molecule.multiplicity if parsed_job.molecule.multiplicity is not None else "-"))
        self.atom_count_value.setText(str(parsed_job.molecule.n_atoms))
        self.basis_count_value.setText(str(parsed_job.basis.n_basis))
        spin_label = parsed_job.orbitals.spin_mode.value if parsed_job.orbitals is not None else "-"
        self.spin_value.setText(spin_label)
        self.backend_summary_value.setText(parsed_job.backend.value)
        self._update_open_shell_controls()

    def _clear_results_views(self) -> None:
        for table in (self.localization_table, self.direct_table, self.residual_table, self.history_table, self.top_nao_table, self.atom_weight_table):
            table.setRowCount(0)
        self.report_browser.clear()
        self.files_list.clear()
        self._direct_results = []
        self._committed_direct_results = []
        self._appended_direct_results = []
        self._workflow_actions = []
        self._workflow_run_state = None
        self._selected_element_result = None
        self._element_surface_cache.clear()
        self.molecule_canvas.clear_orbital_surface()
        self._viewer_element_status = ""
        self._update_viewer_note()
        self.rebuild_residual_button.setEnabled(False)
        self.accepted_value.setText("-")
        self.core_value.setText("-")
        self.valence_value.setText("-")
        self.direct_value.setText("-")
        self.residual_value.setText("-")
        self._set_selection_details("-", "-", "-", "-", "-", "-")
        self._sync_direct_actions()

    def _build_config(self) -> AnalysisConfig:
        min_threshold = float(self.min_on_spin.value())
        output_dir = self.output_dir_edit.text().strip() or None

        max_centers = int(self.max_centers_spin.value())
        occupancy_thresholds = build_center_thresholds(min_threshold, max_centers, self.per_center_on_edit.text())
        distance_thresholds = build_distance_thresholds(max_centers, self.distance_cutoffs_edit.text())
        use_spin_thresholds = self._spin_threshold_config_enabled()
        alpha_thresholds = build_center_thresholds(float(self.alpha_min_on_spin.value()), max_centers, self.per_center_on_edit.text()) if use_spin_thresholds else []
        beta_thresholds = build_center_thresholds(float(self.beta_min_on_spin.value()), max_centers, self.per_center_on_edit.text()) if use_spin_thresholds else []

        return AnalysisConfig(
            search_mode=self.search_mode_combo.currentData(),
            run_mode=RunMode.RESEARCH,
            max_centers=max_centers,
            occupancy_thresholds=occupancy_thresholds,
            alpha_occupancy_thresholds=alpha_thresholds,
            beta_occupancy_thresholds=beta_thresholds,
            core_cut_mode=self.core_cut_mode_combo.currentData() or CoreCutMode.SHELL_AWARE,
            core_threshold=float(self.core_on_spin.value()) if self.advanced_thresholds_checkbox.isChecked() and not use_spin_thresholds else None,
            alpha_core_threshold=self._core_threshold_for_spin('alpha') if use_spin_thresholds else None,
            beta_core_threshold=self._core_threshold_for_spin('beta') if use_spin_thresholds else None,
            direct_search_threshold=float(self.direct_on_spin.value()) if self.advanced_thresholds_checkbox.isChecked() and not use_spin_thresholds else min_threshold,
            alpha_direct_search_threshold=self._direct_threshold_for_spin('alpha') if use_spin_thresholds else None,
            beta_direct_search_threshold=self._direct_threshold_for_spin('beta') if use_spin_thresholds else None,
            distance_thresholds=distance_thresholds,
            degeneracy_tolerance=float(self.degeneracy_tolerance_spin.value()),
            symmetry_adapt_degenerate=self.symmetry_adapt_checkbox.isChecked(),
            output_dir=output_dir,
            exports=ExportConfig(
                write_report=self.report_export_checkbox.isChecked(),
                write_json=self.json_export_checkbox.isChecked(),
                write_csv=self.csv_export_checkbox.isChecked(),
                write_molden=self.molden_export_checkbox.isChecked(),
                write_mkl=self.mkl_export_checkbox.isChecked(),
            ),
        )

    def _run_analysis(self) -> None:
        path_text = self.input_path_edit.text().strip()
        if not path_text:
            self._show_error("Choose an input file first.")
            return
        path = Path(path_text)
        if not path.exists():
            self._show_error(f"Input file not found: {path}")
            return

        try:
            config = self._build_config()
        except ValueError as exc:
            self._show_error(str(exc))
            return

        try:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            bundle = analyze_path(path, config)
        except Exception as exc:  # pragma: no cover - GUI error path
            self._show_error(f"The analysis run failed.\n\n{exc}")
            return
        finally:
            QApplication.restoreOverrideCursor()

        self._bundle = bundle
        self._preview_job = bundle.parsed_job
        self._residual_rows = compute_residual_density_by_atom(bundle.parsed_job, bundle.results)
        self._direct_results = []
        self._direct_search_runs = []
        self.direct_run_combo.clear()
        self._committed_direct_results = []
        self._appended_direct_results = []
        self._workflow_actions = []
        self._workflow_run_state = self._capture_run_state()
        self._selected_element_result = None
        self._element_surface_cache.clear()
        self.molecule_canvas.clear_orbital_surface()
        self._populate_input_summary(bundle.parsed_job)
        self._populate_results(bundle)
        self._write_workflow_file()
        missing_nbo_reason = str(bundle.summary.get("missing_nbo_reason") or bundle.parsed_job.metadata.get("missing_nbo_reason") or "")
        if missing_nbo_reason:
            self.statusBar().showMessage(missing_nbo_reason)
            self._show_info(f"AdNDP could not run because no NBO analysis was present.\n\n{missing_nbo_reason}")
        else:
            near_degenerate_groups = int(bundle.summary.get("near_degenerate_groups", 0))
            symmetry_adapted_groups = int(bundle.summary.get("symmetry_adapted_groups", 0))
            warning_text = ""
            if near_degenerate_groups:
                warning_text = (
                    f" Scientific warning: {near_degenerate_groups} near-degenerate group(s); "
                    f"{symmetry_adapted_groups} symmetry-adapted."
                )
            self.statusBar().showMessage(
                f"Completed run with {bundle.summary.get('accepted_orbitals', 0)} accepted orbitals "
                f"in {bundle.parsed_job.backend.value}.{warning_text}"
            )
        if self._current_fragments():
            self._run_fragment_search()
        self._sync_artifact_actions()
        self._sync_direct_actions()

    def _populate_results(self, bundle: RunBundle) -> None:
        channels = bundle.summary.get("channels", [])
        residual_trace = sum(float(channel.get("residual_trace", 0.0)) for channel in channels)
        self.accepted_value.setText(str(bundle.summary.get("accepted_orbitals", 0)))
        self.core_value.setText(str(bundle.summary.get("core_orbitals", 0)))
        self.valence_value.setText(str(bundle.summary.get("valence_orbitals", 0)))
        self.direct_value.setText(str(bundle.summary.get("direct_fragment_orbitals", 0)))
        self.residual_value.setText(f"{residual_trace:.3f}")
        self.backend_summary_value.setText(bundle.parsed_job.backend.value)

        self._populate_localizations(bundle.results)
        self.rebuild_residual_button.setEnabled(bool(bundle.results))
        self._populate_history(bundle)
        self._populate_residuals(self._residual_rows)
        self.report_browser.setMarkdown(render_report(bundle))
        self._populate_files(bundle)
        self.molecule_canvas.set_scene(bundle.parsed_job.molecule, self._residual_rows)
        if bundle.results:
            self.localization_table.selectRow(0)

    def _localization_display_order(self, results: list[BondResult]) -> list[tuple[int, BondResult]]:
        def sweep_value(result: BondResult) -> int:
            raw_value = result.metadata.get("sweep_index")
            if raw_value in (None, ""):
                return 0
            try:
                return int(raw_value)
            except (TypeError, ValueError):
                return 0

        def sort_key(indexed_result: tuple[int, BondResult]) -> tuple[object, ...]:
            original_index, result = indexed_result
            localization_class = str(result.metadata.get("localization_class", "valence"))
            class_order = 0 if localization_class == "core" else 1
            center_size = int(result.metadata.get("center_size", len(result.centers)))
            rank_value = int(result.metadata.get("rank", original_index + 1))
            spin_order = {"alpha": 0, "beta": 1, "total": 2}
            return (
                spin_order.get(result.spin_label, 9),
                class_order,
                center_size,
                sweep_value(result),
                -float(result.occupancy),
                rank_value,
                original_index,
            )

        return sorted(enumerate(results), key=sort_key)

    def _populate_localizations(self, results: list[BondResult]) -> None:
        ordered_results = self._localization_display_order(results)
        self.localization_table.setRowCount(len(ordered_results))
        for row_index, (original_index, result) in enumerate(ordered_results):
            centers = result.metadata.get("center_labels", []) or [str(center) for center in result.centers]
            values = [
                str(result.metadata.get("rank", original_index + 1)),
                str(result.metadata.get("localization_class", "valence")),
                f"{result.occupancy:.4f}",
                result.spin_label,
                ", ".join(str(label) for label in centers),
                str(result.metadata.get("center_size", len(result.centers))),
                str(result.metadata.get("sweep_index", "")),
                str(result.metadata.get("strategy", "unknown")),
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, original_index)
                if result.metadata.get("near_degenerate"):
                    occupations = result.metadata.get("near_degenerate_occupations", [])
                    tooltip = (
                        "Near-degenerate localization subspace. Individual orbitals may be non-unique rotations. "
                        f"Detected ONs: {occupations}."
                    )
                    item.setToolTip(tooltip)
                    item.setBackground(QColor("#E4F4E8") if result.metadata.get("symmetry_adapted") else QColor("#FFF1C7"))
                self.localization_table.setItem(row_index, column, item)
            accepted_item = QTableWidgetItem()
            accepted_item.setData(Qt.ItemDataRole.UserRole, original_index)
            accepted_item.setFlags(accepted_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            accepted_item.setCheckState(Qt.CheckState.Checked)
            if result.metadata.get("near_degenerate"):
                accepted_item.setBackground(QColor("#E4F4E8") if result.metadata.get("symmetry_adapted") else QColor("#FFF1C7"))
            self.localization_table.setItem(row_index, 8, accepted_item)

    def _populate_history(self, bundle: RunBundle) -> None:
        self.history_table.setRowCount(len(bundle.trace))
        for row_index, event in enumerate(bundle.trace):
            values = [
                event.step,
                str(event.data.get("sweep_index", "")),
                event.message,
                str(event.data.get("spin_label", "")),
                str(event.data.get("occupancy", "")),
                str(event.data.get("localization_class", event.data.get("status", ""))),
            ]
            for column, value in enumerate(values):
                self.history_table.setItem(row_index, column, QTableWidgetItem(value))

    def _populate_residuals(self, residual_rows: list[dict[str, float | int | str]]) -> None:
        self.residual_table.setRowCount(len(residual_rows))
        for row_index, row in enumerate(residual_rows):
            values = [
                str(row.get("atom_index", "")),
                str(row.get("symbol", "")),
                f"{float(row.get('alpha_residual', 0.0)):.4f}" if "alpha_residual" in row else "-",
                f"{float(row.get('beta_residual', 0.0)):.4f}" if "beta_residual" in row else "-",
                f"{float(row.get('total_residual', 0.0)):.4f}",
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, row_index)
                self.residual_table.setItem(row_index, column, item)

    def _populate_files(self, bundle: RunBundle) -> None:
        self.files_list.clear()
        self._artifact_paths = []
        output_dir_value = bundle.artifacts.get("output_dir")
        if not output_dir_value:
            return
        output_dir = Path(output_dir_value)
        candidate_paths = [
            output_dir / "report.md",
            output_dir / "results.json",
            output_dir / "bonds.csv",
            output_dir / "trace.jsonl",
            output_dir / "workflow.json",
            output_dir / "visualization" / "orbitals.molden",
            output_dir / "visualization" / "orbitals.mkl",
        ]
        for path in candidate_paths:
            if not path.exists():
                continue
            self._artifact_paths.append(path)
            item = QListWidgetItem(path.name)
            item.setToolTip(str(path))
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            self.files_list.addItem(item)

    def _current_fragment(self) -> list[int]:
        text = self.fragment_input_edit.text().strip()
        if not text and self.fragment_list.currentItem() is not None:
            data = self.fragment_list.currentItem().data(Qt.ItemDataRole.UserRole)
            return list(data) if data else []
        return self._parse_fragment_text(text)

    def _current_fragments(self) -> list[list[int]]:
        fragments: list[list[int]] = []
        for row in range(self.fragment_list.count()):
            item = self.fragment_list.item(row)
            data = item.data(Qt.ItemDataRole.UserRole)
            if data:
                fragments.append(list(data))
        if fragments:
            return fragments
        fragment = self._current_fragment()
        return [fragment] if fragment else []

    def _parse_fragment_text(self, text: str) -> list[int]:
        if not text.strip():
            return []
        values: list[int] = []
        max_atom_index = self._preview_job.molecule.n_atoms if self._preview_job is not None else None
        for token in re.split(r"[\s,;]+", text.strip()):
            normalized = token.strip().lower()
            if not normalized:
                continue
            if normalized == "all":
                if max_atom_index is not None:
                    values.extend(range(1, max_atom_index + 1))
                continue
            if token.isdigit():
                values.append(int(token))
                continue
            match = re.fullmatch(r"(\d+)\s*-\s*(\d+)", token)
            if match:
                start, stop = int(match.group(1)), int(match.group(2))
                if start > stop:
                    start, stop = stop, start
                values.extend(range(start, stop + 1))
        unique_values = sorted(set(values))
        if max_atom_index is None:
            return unique_values
        return [atom for atom in unique_values if 1 <= atom <= max_atom_index]

    def _fragment_label(self, fragment_atoms: list[int]) -> str:
        prefix = f"{len(fragment_atoms)}c:"
        if self._preview_job is not None and fragment_atoms == list(range(1, self._preview_job.molecule.n_atoms + 1)):
            return f"{prefix} all atoms"
        if self._preview_job is None:
            return f"{prefix} {self._compact_atom_ranges(fragment_atoms)}".strip()
        if len(fragment_atoms) > 12:
            atom_spec = self._compact_atom_ranges(fragment_atoms)
            if len(atom_spec) > 64:
                atom_spec = f"{atom_spec[:61]}..."
            return f"{prefix} atoms {atom_spec}".strip()
        labels = [f"{self._preview_job.molecule.atoms[atom - 1].symbol}{atom}" for atom in fragment_atoms if 1 <= atom <= self._preview_job.molecule.n_atoms]
        return f"{prefix} {' '.join(labels)}".strip()

    def _compact_atom_ranges(self, fragment_atoms: list[int]) -> str:
        atoms = sorted(set(int(atom) for atom in fragment_atoms))
        if not atoms:
            return ""
        ranges: list[str] = []
        start = previous = atoms[0]
        for atom in atoms[1:]:
            if atom == previous + 1:
                previous = atom
                continue
            ranges.append(str(start) if start == previous else f"{start}-{previous}")
            start = previous = atom
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        return " ".join(ranges)

    def _fragment_input_text(self, fragment_atoms: list[int]) -> str:
        if self._preview_job is not None and fragment_atoms == list(range(1, self._preview_job.molecule.n_atoms + 1)):
            return "all"
        return self._compact_atom_ranges(fragment_atoms)

    def _fragment_tooltip(self, fragment_atoms: list[int]) -> str:
        return f"{len(fragment_atoms)} centers: {self._compact_atom_ranges(fragment_atoms)}"

    def _bond_signature(self, result: BondResult) -> tuple[object, ...]:
        return (
            tuple(int(center) for center in result.centers),
            result.spin_label,
            str(result.metadata.get("strategy", "")),
            int(result.metadata.get("orbital_index", 0)),
            round(float(result.occupancy), 8),
        )

    def _accepted_direct_bond_results(self, include_committed: bool = False) -> list[BondResult]:
        if self._bundle is None:
            return []

        bond_results: list[BondResult] = list(self._committed_direct_results) if include_committed else []
        known_signatures = {self._bond_signature(result) for result in bond_results}
        next_rank = len(self._bundle.results) + len(bond_results) + 1
        for direct_result in self._direct_results:
            if not direct_result.accepted:
                continue
            bond_result = fragment_search_result_to_bond_result(direct_result, next_rank)
            next_rank += 1
            signature = self._bond_signature(bond_result)
            if signature in known_signatures:
                continue
            bond_results.append(bond_result)
            known_signatures.add(signature)
        return bond_results

    def _rebuild_residual_from_checked_localizations(self) -> None:
        if self._bundle is None:
            self._show_error("Run a standard analysis before rebuilding the residual density matrix.")
            return
        checked_count = len(self._checked_bundle_results())
        self._refresh_residual_views()
        self._write_current_state_outputs()
        self._record_workflow_action(
            "rebuild_residual_from_checked",
            checked_result_indices=self._checked_bundle_result_indices(),
        )
        self.statusBar().showMessage(
            f"Rebuilt residual density using {checked_count} checked regular localizations and {len(self._committed_direct_results)} committed direct-search localizations."
        )

    def _current_trace_events(self) -> list[AnalysisTraceEvent]:
        if self._bundle is None:
            return []
        trace = list(self._bundle.trace)
        for result in self._committed_direct_results:
            centers = result.metadata.get("center_labels", list(result.centers))
            fragment_name = str(result.metadata.get("fragment_name", "fragment"))
            trace.append(
                AnalysisTraceEvent(
                    step="commit_direct_localization",
                    message=(
                        f"Committed direct-search localization on {centers} from {fragment_name} "
                        f"with ON={result.occupancy:.4f}."
                    ),
                    data={
                        "spin_label": result.spin_label,
                        "centers": list(result.centers),
                        "center_labels": list(centers),
                        "occupancy": result.occupancy,
                        "threshold": result.metadata.get("threshold"),
                        "localization_class": result.metadata.get("localization_class", "direct_fragment"),
                        "strategy": result.metadata.get("strategy", "direct_search_fragment"),
                        "fragment_name": fragment_name,
                        "orbital_index": result.metadata.get("orbital_index"),
                    },
                )
            )
        return trace

    def _current_output_bundle(self) -> RunBundle | None:
        if self._bundle is None:
            return None

        results = self._effective_results()
        trace = self._current_trace_events()
        summary = dict(self._bundle.summary)
        core_count = sum(1 for result in results if result.metadata.get("localization_class") == "core")
        valence_count = sum(1 for result in results if result.metadata.get("localization_class") not in {"core", "direct_fragment"})
        direct_count = sum(1 for result in results if result.metadata.get("localization_class") == "direct_fragment")
        summary["accepted_orbitals"] = len(results)
        summary["core_orbitals"] = core_count
        summary["valence_orbitals"] = valence_count
        summary["direct_fragment_orbitals"] = direct_count
        summary["near_degenerate_groups"] = len(
            {
                str(result.metadata["near_degenerate_group_id"])
                for result in results
                if result.metadata.get("near_degenerate_group_id")
            }
        )
        adapted_group_counts: dict[str, int] = {}
        adapted_group_sizes: dict[str, int] = {}
        for result in results:
            group_id = str(result.metadata.get("degenerate_group_id") or "")
            if not group_id:
                continue
            adapted_group_counts[group_id] = adapted_group_counts.get(group_id, 0) + 1
            adapted_group_sizes[group_id] = int(result.metadata.get("degenerate_group_size", 0))
        summary["symmetry_adapted_groups"] = sum(
            adapted_group_counts[group_id] == group_size
            for group_id, group_size in adapted_group_sizes.items()
            if group_size > 0
        )

        channel_lookup = {str(channel.get("spin_label", "")): dict(channel) for channel in self._bundle.summary.get("channels", [])}
        residual_matrices = compute_residual_density_matrices(self._bundle.parsed_job, results)
        if channel_lookup:
            updated_channels: list[dict[str, object]] = []
            for spin_label, channel in channel_lookup.items():
                spin_results = [result for result in results if result.spin_label == spin_label]
                residual_matrix = residual_matrices.get(spin_label)
                residual_trace = float(np.trace(residual_matrix)) if residual_matrix is not None and residual_matrix.size else float(channel.get("residual_trace", 0.0))
                initial_trace = float(channel.get("localized_trace", 0.0)) + float(channel.get("residual_trace", 0.0))
                channel["accepted_orbitals"] = len(spin_results)
                channel["core_orbitals"] = sum(1 for result in spin_results if result.metadata.get("localization_class") == "core")
                channel["valence_orbitals"] = sum(1 for result in spin_results if result.metadata.get("localization_class") not in {"core", "direct_fragment"})
                channel["direct_fragment_orbitals"] = sum(1 for result in spin_results if result.metadata.get("localization_class") == "direct_fragment")
                channel["near_degenerate_groups"] = len(
                    {
                        str(result.metadata["near_degenerate_group_id"])
                        for result in spin_results
                        if result.metadata.get("near_degenerate_group_id")
                    }
                )
                channel_group_counts: dict[str, int] = {}
                channel_group_sizes: dict[str, int] = {}
                for result in spin_results:
                    group_id = str(result.metadata.get("degenerate_group_id") or "")
                    if not group_id:
                        continue
                    channel_group_counts[group_id] = channel_group_counts.get(group_id, 0) + 1
                    channel_group_sizes[group_id] = int(result.metadata.get("degenerate_group_size", 0))
                channel["symmetry_adapted_groups"] = sum(
                    channel_group_counts[group_id] == group_size
                    for group_id, group_size in channel_group_sizes.items()
                    if group_size > 0
                )
                channel["residual_trace"] = residual_trace
                channel["localized_trace"] = max(0.0, initial_trace - residual_trace)
                updated_channels.append(channel)
            summary["channels"] = updated_channels

        return RunBundle(
            config=self._bundle.config,
            parsed_job=self._bundle.parsed_job,
            results=results,
            trace=trace,
            summary=summary,
            artifacts=dict(self._bundle.artifacts),
        )

    def _current_molden_extra_results(self, bundle: RunBundle) -> list[BondResult]:
        known_signatures = {self._bond_signature(result) for result in bundle.results}
        extra_results: list[BondResult] = []
        for result in self._appended_direct_results:
            signature = self._bond_signature(result)
            if signature in known_signatures:
                continue
            extra_results.append(result)
            known_signatures.add(signature)
        return extra_results

    def _write_current_molden_output(self, bundle: RunBundle | None = None) -> None:
        bundle = bundle or self._current_output_bundle()
        if bundle is None or not bundle.config.exports.write_molden:
            return
        output_dir_value = bundle.artifacts.get("output_dir")
        if not output_dir_value:
            return
        molden_path = Path(output_dir_value) / "visualization" / "orbitals.molden"
        export_molden(molden_path, bundle, extra_results=self._current_molden_extra_results(bundle))

    def _register_appended_direct_results(self, candidate_results: list[BondResult]) -> int:
        known_signatures = {self._bond_signature(result) for result in self._appended_direct_results}
        added_count = 0
        for bond_result in candidate_results:
            signature = self._bond_signature(bond_result)
            if signature in known_signatures:
                continue
            self._appended_direct_results.append(bond_result)
            known_signatures.add(signature)
            added_count += 1
        return added_count

    def _write_current_state_outputs(self) -> None:
        bundle = self._current_output_bundle()
        if bundle is None:
            return
        output_dir_value = bundle.artifacts.get("output_dir")
        if not output_dir_value:
            return
        output_dir = Path(output_dir_value)

        report_text = render_report(bundle)
        self.report_browser.setMarkdown(report_text)
        if bundle.config.exports.write_report:
            write_text(output_dir / "report.md", report_text)
        if bundle.config.exports.write_json:
            export_json(output_dir / "results.json", bundle)
        if bundle.config.exports.write_csv:
            export_bonds_csv(output_dir / "bonds.csv", bundle)
        if bundle.config.exports.write_molden:
            self._write_current_molden_output(bundle)
        if bundle.config.exports.write_mkl:
            export_mkl(output_dir / "visualization" / "orbitals.mkl", bundle)

        trace_lines = [json.dumps(to_jsonable(event)) for event in bundle.trace]
        write_text(output_dir / "trace.jsonl", "\n".join(trace_lines) + ("\n" if trace_lines else ""))
        self._populate_files(bundle)
        self._sync_artifact_actions()

    def _append_bond_results_to_molden(self, candidate_results: list[BondResult], show_empty_message: bool = True) -> int | None:
        if self._bundle is None:
            self._show_error("Run a standard analysis before appending direct-search orbitals.")
            return None

        output_dir_value = self._bundle.artifacts.get("output_dir")
        if not output_dir_value:
            self._show_error("No output directory is available for the current run.")
            return None

        added_count = self._register_appended_direct_results(candidate_results)
        if added_count == 0:
            if show_empty_message:
                self.statusBar().showMessage("All accepted direct-search orbitals are already appended to orbitals.molden.")
            return 0

        try:
            self._write_current_molden_output()
        except Exception as exc:  # pragma: no cover - GUI error path
            self._show_error(f"Could not append the selected direct-search orbitals to Molden.\n\n{exc}")
            return None

        current_bundle = self._current_output_bundle()
        if current_bundle is not None:
            self._populate_files(current_bundle)
        self._sync_artifact_actions()
        return added_count

    def _add_fragment(self) -> None:
        fragment = self._current_fragment()
        if not fragment:
            self._show_error("Enter at least one atom index for the fragment.")
            return
        label = self._fragment_label(fragment)
        for row in range(self.fragment_list.count()):
            item = self.fragment_list.item(row)
            if list(item.data(Qt.ItemDataRole.UserRole)) == fragment:
                self.fragment_list.setCurrentItem(item)
                self._sync_fragment_actions()
                return
        item = QListWidgetItem(label)
        item.setData(Qt.ItemDataRole.UserRole, fragment)
        item.setToolTip(self._fragment_tooltip(fragment))
        self.fragment_list.addItem(item)
        self.fragment_list.setCurrentItem(item)
        self._sync_fragment_actions()

    def _update_selected_fragment(self) -> None:
        item = self.fragment_list.currentItem()
        if item is None:
            self._show_error("Select a saved fragment to update.")
            return
        fragment = self._parse_fragment_text(self.fragment_input_edit.text())
        if not fragment:
            self._show_error("Enter at least one atom index for the fragment.")
            return
        for row in range(self.fragment_list.count()):
            other_item = self.fragment_list.item(row)
            if other_item is item:
                continue
            if list(other_item.data(Qt.ItemDataRole.UserRole) or []) == fragment:
                self.fragment_list.setCurrentItem(other_item)
                self._show_error("That fragment is already saved.")
                self._sync_fragment_actions()
                return
        item.setData(Qt.ItemDataRole.UserRole, fragment)
        item.setText(self._fragment_label(fragment))
        item.setToolTip(self._fragment_tooltip(fragment))
        self._sync_fragment_actions()

    def _remove_selected_fragment(self) -> None:
        current_row = self.fragment_list.currentRow()
        if current_row < 0:
            self._show_error("Select a saved fragment to remove.")
            return
        self.fragment_list.takeItem(current_row)
        if self.fragment_list.count() > 0:
            next_row = min(current_row, self.fragment_list.count() - 1)
            self.fragment_list.setCurrentRow(next_row)
        else:
            self.fragment_input_edit.clear()
        self._sync_direct_actions()
        self._sync_fragment_actions()

    def _clear_fragments(self) -> None:
        self.fragment_input_edit.clear()
        self.fragment_list.clearSelection()
        self._sync_direct_actions()
        self._sync_fragment_actions()

    def _load_selected_fragment(self) -> None:
        item = self.fragment_list.currentItem()
        if item is None:
            self._sync_fragment_actions()
            return
        fragment = list(item.data(Qt.ItemDataRole.UserRole) or [])
        self.fragment_input_edit.setText(self._fragment_input_text(fragment))
        self._sync_fragment_actions()

    def _direct_result_is_committed(self, result: FragmentSearchResult) -> bool:
        bond_result = fragment_search_result_to_bond_result(result, 0)
        signature = self._bond_signature(bond_result)
        return any(self._bond_signature(committed) == signature for committed in self._committed_direct_results)

    def _direct_run_label(self, run_index: int, run: dict[str, object]) -> str:
        results = list(run.get("results", []))
        fragments = list(run.get("fragments", []))
        if len(fragments) == 1:
            scope = self._fragment_label(list(fragments[0]))
        else:
            scope = f"{len(fragments)} fragments"
        accepted_count = sum(1 for result in results if isinstance(result, FragmentSearchResult) and result.accepted)
        cut_count = sum(
            1
            for result in results
            if isinstance(result, FragmentSearchResult) and result.accepted and self._direct_result_is_committed(result)
        )
        density_source = "residual" if bool(run.get("use_residual_density")) else "initial"
        spin_scope = str(run.get("spin_scope_label", "all spins"))
        return (
            f"Search {run_index + 1}: {scope} | {spin_scope} | {density_source} | "
            f"{accepted_count} accepted, {cut_count} cut"
        )

    def _refresh_direct_run_labels(self) -> None:
        for run_index, run in enumerate(self._direct_search_runs):
            self.direct_run_combo.setItemText(run_index, self._direct_run_label(run_index, run))

    def _populate_direct_results(self, direct_results: list[FragmentSearchResult]) -> None:
        selected_row = self.direct_table.currentRow()
        target_row = min(max(selected_row, 0), len(direct_results) - 1) if direct_results else -1
        self.direct_table.blockSignals(True)
        self.direct_table.clearSelection()
        self.direct_table.setRowCount(len(direct_results))
        for row_index, result in enumerate(direct_results):
            values = [
                result.fragment_name,
                str(result.orbital_index),
                result.spin_label,
                f"{result.occupancy:.4f}",
                f"{result.threshold:.4f}",
                "yes" if result.accepted else "no",
                "residual" if result.use_residual_density else "initial",
                "symmetry" if result.symmetric_search else "fragment",
                "yes" if self._direct_result_is_committed(result) else "no",
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, row_index)
                self.direct_table.setItem(row_index, column, item)
        if target_row >= 0:
            self.direct_table.selectRow(target_row)
        self.direct_table.blockSignals(False)
        if direct_results:
            self._show_selected_direct_result()
        else:
            self._set_selected_element(None)

    def _select_direct_search_run(self, combo_index: int) -> None:
        if not (0 <= combo_index < len(self._direct_search_runs)):
            self._direct_results = []
            self.direct_table.setRowCount(0)
            self._sync_direct_actions()
            return
        run = self._direct_search_runs[combo_index]
        self._direct_results = list(run.get("results", []))
        self._populate_direct_results(self._direct_results)
        self._sync_direct_actions()

    def _store_direct_search_run(
        self,
        direct_results: list[FragmentSearchResult],
        fragments: list[list[int]],
    ) -> None:
        run: dict[str, object] = {
            "results": list(direct_results),
            "fragments": [list(fragment) for fragment in fragments],
            "use_residual_density": self.use_residual_checkbox.isChecked(),
            "spin_scope_label": str(self.fragment_spin_combo.currentText()).lower(),
        }
        run_index = len(self._direct_search_runs)
        self._direct_search_runs.append(run)
        self.direct_run_combo.addItem(self._direct_run_label(run_index, run), run_index)
        fragment_details = "; ".join(self._fragment_tooltip(fragment) for fragment in fragments)
        self.direct_run_combo.setItemData(run_index, fragment_details, Qt.ItemDataRole.ToolTipRole)
        self.direct_run_combo.setCurrentIndex(run_index)

    def _run_fragment_search(self) -> None:
        if self._bundle is None:
            self._show_error("Run a standard analysis before direct fragment search.")
            return
        fragments = self._current_fragments()
        if not fragments:
            self._show_error("Choose a fragment before running direct search.")
            return

        spin_labels = self._selected_fragment_spin_labels()
        thresholds_by_spin = {spin_label: self._direct_threshold_for_spin(spin_label) for spin_label in spin_labels}
        fallback_threshold = thresholds_by_spin.get(spin_labels[0], float(self.min_on_spin.value())) if len(spin_labels) == 1 else None
        direct_results = evaluate_fragment_searches(
            self._bundle.parsed_job,
            self._effective_results(),
            fragments,
            threshold=fallback_threshold,
            use_residual_density=self.use_residual_checkbox.isChecked(),
            orbitals_per_fragment=int(self.fragment_orbitals_spin.value()),
            symmetric_search=self.symmetric_search_checkbox.isChecked(),
            spin_labels=spin_labels,
            thresholds_by_spin=thresholds_by_spin,
        )
        fragment_names = {tuple(fragment): self._fragment_label(fragment) for fragment in fragments}
        for result in direct_results:
            result.fragment_name = fragment_names.get(tuple(result.fragment_atoms), result.fragment_name)

        spin_order = {'alpha': 0, 'beta': 1, 'total': 2}
        direct_results.sort(key=lambda result: (spin_order.get(result.spin_label, 9), result.fragment_name, result.orbital_index, -result.occupancy))

        if direct_results:
            self._store_direct_search_run(direct_results, fragments)
            self._record_workflow_action(
                "run_fragment_search",
                fragments=[list(fragment) for fragment in fragments],
                threshold=fallback_threshold,
                use_residual_density=self.use_residual_checkbox.isChecked(),
                orbitals_per_fragment=int(self.fragment_orbitals_spin.value()),
                symmetric_search=self.symmetric_search_checkbox.isChecked(),
                spin_scope=str(self.fragment_spin_combo.currentData()),
            )
            self.tabs.setCurrentWidget(self.direct_tab)
            if len(fragments) == 1:
                fragment_scope = fragment_names.get(tuple(fragments[0]), self._fragment_label(fragments[0]))
            else:
                fragment_scope = f"{len(fragments)} fragments"
            spin_scope_label = str(self.fragment_spin_combo.currentText())
            self.statusBar().showMessage(
                f"Evaluated direct search on {fragment_scope} in {spin_scope_label.lower()} with {self.fragment_orbitals_spin.value()} orbital(s) per fragment."
            )
        else:
            self._show_error("No direct-search result could be generated for that fragment selection.")

    def _commit_direct_results_to_residual(self) -> None:
        if self._bundle is None:
            self._show_error("Run a standard analysis before cutting direct-search orbitals from the residual density.")
            return

        candidate_results = self._accepted_direct_bond_results(include_committed=False)
        if not candidate_results:
            self._show_error("Run direct fragment search first, then cut an accepted partition from the residual density.")
            return

        known_signatures = {self._bond_signature(result) for result in self._committed_direct_results}
        added_count = 0
        newly_committed: list[BondResult] = []
        for bond_result in candidate_results:
            signature = self._bond_signature(bond_result)
            if signature in known_signatures:
                continue
            self._committed_direct_results.append(bond_result)
            newly_committed.append(bond_result)
            known_signatures.add(signature)
            added_count += 1

        if added_count == 0:
            self.statusBar().showMessage("These accepted direct-search orbitals are already cut from the residual density.")
            return

        self._register_appended_direct_results(newly_committed)
        self._refresh_residual_views()
        self._refresh_direct_run_labels()
        self._populate_direct_results(self._direct_results)
        self._sync_direct_actions()
        self._write_current_state_outputs()
        self._record_workflow_action("commit_direct_results_to_residual")
        self.statusBar().showMessage(
            f"Cut {added_count} accepted direct-search orbital(s) from the residual density matrix and updated the exported orbital files."
        )

    def _append_direct_results_to_molden(self) -> None:
        if self._bundle is None:
            self._show_error("Run a standard analysis before appending direct-search orbitals.")
            return

        candidate_results = self._accepted_direct_bond_results(include_committed=True)
        if not candidate_results:
            self._show_error("Run direct fragment search first, then append an accepted partition to Molden.")
            return

        added_count = self._append_bond_results_to_molden(candidate_results)
        if added_count is None:
            return
        if added_count > 0:
            self._record_workflow_action("append_direct_results_to_molden")
            self.statusBar().showMessage(f"Appended {added_count} accepted direct-search orbital(s) to orbitals.molden.")

    def _export_all_data(self) -> None:
        if self._bundle is None:
            self._show_error("Run an analysis before exporting data.")
            return

        source_dir = Path(self._bundle.artifacts.get("output_dir", ""))
        if not source_dir.exists():
            self._show_error("No run output directory is available yet.")
            return

        destination_text = self.output_dir_edit.text().strip()
        destination_dir = Path(destination_text) if destination_text else None
        if destination_dir is None:
            selected = QFileDialog.getExistingDirectory(self, "Choose export directory", str(source_dir.parent))
            if not selected:
                return
            destination_dir = Path(selected)
            self.output_dir_edit.setText(str(destination_dir))

        if destination_dir.resolve() == source_dir.resolve():
            self.statusBar().showMessage("The current run data already lives in the selected output directory.")
            return

        try:
            copied_paths = copy_output_tree(source_dir, destination_dir)
        except Exception as exc:  # pragma: no cover - GUI error path
            self._show_error(f"Could not export the current run data.\n\n{exc}")
            return

        self.statusBar().showMessage(f"Exported {len(copied_paths)} file(s) to {destination_dir}.")

    def _show_selected_localization(self) -> None:
        if self._bundle is None or self.localization_table.currentRow() < 0:
            return
        index_item = self.localization_table.item(self.localization_table.currentRow(), 0)
        if index_item is None:
            return
        stored_index = index_item.data(Qt.ItemDataRole.UserRole)
        if stored_index is None:
            return
        result = self._bundle.results[int(stored_index)]
        centers = [int(center) for center in result.centers]
        strategy = str(result.metadata.get("strategy", "unknown"))
        if result.metadata.get("symmetry_adapted"):
            strategy = f"{strategy} / planar {result.metadata.get('symmetry_parity', 'adapted')}"
        elif result.metadata.get("near_degenerate"):
            strategy = f"{strategy} / near-degenerate warning"
        self._set_selection_details(
            str(result.metadata.get("localization_class", "valence")),
            f"{result.occupancy:.4f}",
            result.spin_label,
            ", ".join(str(label) for label in result.metadata.get("center_labels", result.centers)),
            strategy,
            f"{float(result.metadata.get('threshold', 0.0)):.4f}",
        )
        self._populate_detail_tables(result.metadata.get("top_naos", []), result.metadata.get("atom_weights", []))
        self.molecule_canvas.set_scene(self._bundle.parsed_job.molecule, self._residual_rows, centers)
        self._set_selected_element(result)

    def _show_selected_direct_result(self) -> None:
        if not self._direct_results or self.direct_table.currentRow() < 0:
            return
        result = self._direct_results[self.direct_table.currentRow()]
        strategy = "direct_search_symmetric" if result.symmetric_search else "direct_search_fragment"
        strategy = f"{strategy}_residual" if result.use_residual_density else f"{strategy}_initial"
        self._set_selection_details(
            "direct_fragment",
            f"{result.occupancy:.4f}",
            result.spin_label,
            ", ".join(result.center_labels),
            strategy,
            f"{result.threshold:.4f}",
        )
        self._populate_detail_tables(result.top_naos, result.atom_weights)
        if self._bundle is not None:
            self.molecule_canvas.set_scene(self._bundle.parsed_job.molecule, self._residual_rows, result.fragment_atoms)
            self._set_selected_element(result)

    def _show_selected_residual_atom(self) -> None:
        if not self._residual_rows or self.residual_table.currentRow() < 0 or self._bundle is None:
            return
        row = self._residual_rows[self.residual_table.currentRow()]
        atom_index = int(row.get("atom_index", 0))
        self._set_selection_details(
            "residual_atom",
            f"{float(row.get('total_residual', 0.0)):.4f}",
            "total",
            f"{row.get('symbol', '?')}{atom_index}",
            "residual_density",
            "-",
        )
        atom_weights = [{"atom_index": atom_index, "symbol": row.get("symbol", "?"), "weight": row.get("total_residual", 0.0)}]
        self._populate_detail_tables([], atom_weights)
        self.molecule_canvas.set_scene(self._bundle.parsed_job.molecule, self._residual_rows, [atom_index])
        self._set_selected_element(None)

    def _set_selection_details(self, selection_type: str, on_value: str, spin: str, centers: str, strategy: str, threshold: str) -> None:
        self.selection_type_value.setText(selection_type)
        self.selection_on_value.setText(on_value)
        self.selection_spin_value.setText(spin)
        self.selection_centers_value.setText(self._compact_inspector_centers(centers))
        self.selection_centers_value.setToolTip(centers if centers != "-" else "")
        self.selection_strategy_value.setText(strategy)
        self.selection_strategy_value.setToolTip(strategy if strategy != "-" else "")
        self.selection_threshold_value.setText(threshold)

    def _compact_inspector_centers(self, centers: str) -> str:
        tokens = [token.strip() for token in centers.split(",") if token.strip()]
        if len(tokens) <= 12 and len(centers) <= 80:
            return centers

        atom_indices: list[int] = []
        for token in tokens:
            match = re.search(r"(\d+)\s*$", token)
            if match is None:
                break
            atom_indices.append(int(match.group(1)))
        if len(atom_indices) == len(tokens) and atom_indices:
            atom_spec = self._fragment_input_text(sorted(set(atom_indices)))
            compact = f"{len(tokens)} centers: {atom_spec}"
        else:
            compact = centers
        if len(compact) > 80:
            compact = f"{compact[:77]}..."
        return compact

    def _populate_detail_tables(self, top_naos, atom_weights) -> None:
        self.top_nao_table.setRowCount(len(top_naos))
        for row_index, item in enumerate(top_naos):
            values = [
                f"{item.get('symbol', '?')}{item.get('atom_index', '?')}",
                str(item.get("label", "")),
                f"{float(item.get('coefficient', 0.0)):.4f}",
                f"{float(item.get('weight', 0.0)):.4f}",
            ]
            for column, value in enumerate(values):
                self.top_nao_table.setItem(row_index, column, QTableWidgetItem(value))
        self.atom_weight_table.setRowCount(len(atom_weights))
        for row_index, item in enumerate(atom_weights):
            values = [
                str(item.get("atom_index", "")),
                str(item.get("symbol", "")),
                f"{float(item.get('weight', 0.0)):.4f}",
            ]
            for column, value in enumerate(values):
                self.atom_weight_table.setItem(row_index, column, QTableWidgetItem(value))

    def _selected_file_path(self) -> Path | None:
        item = self.files_list.currentItem()
        if item is None:
            return None
        stored = item.data(Qt.ItemDataRole.UserRole)
        return Path(stored) if stored else None

    def _open_selected_file(self) -> None:
        path = self._selected_file_path()
        if path is None:
            self._show_error("Select a file from the Files tab first.")
            return
        self._open_path(path)

    def _open_output_directory(self) -> None:
        if self._bundle is None:
            self._show_error("No run output is available yet.")
            return
        output_dir = self._bundle.artifacts.get("output_dir")
        if not output_dir:
            self._show_error("No run output directory is available yet.")
            return
        self._open_path(Path(output_dir))

    def _open_artifact(self, filename: str) -> None:
        for path in self._artifact_paths:
            if path.name == filename:
                self._open_path(path)
                return
        self._show_error(f"Artifact not available yet: {filename}")

    def _open_path(self, path: Path) -> None:
        if not path.exists():
            self._show_error(f"Path not available: {path}")
            return
        try:
            if hasattr(os, 'startfile'):
                os.startfile(str(path))  # type: ignore[attr-defined]
                return
        except OSError as exc:
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
                self._show_error(f"Could not open path: {path}\n\n{exc}")
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self._show_error(f"Could not open path: {path}")

    def _sync_artifact_actions(self) -> None:
        has_report = any(path.name == "report.md" for path in self._artifact_paths)
        has_molden = any(path.name == "orbitals.molden" for path in self._artifact_paths)
        self.open_report_action.setEnabled(has_report)
        self.open_report_button.setEnabled(has_report)
        self.open_molden_action.setEnabled(has_molden)
        self.open_molden_button.setEnabled(has_molden)

    def _sync_direct_actions(self) -> None:
        has_bundle = self._bundle is not None
        has_current_accepts = any(result.accepted for result in self._direct_results)
        has_uncut_accepts = any(
            result.accepted and not self._direct_result_is_committed(result)
            for result in self._direct_results
        )
        self.find_fragment_button.setEnabled(has_bundle)
        self.cut_direct_button.setEnabled(has_bundle and has_uncut_accepts)
        self.append_direct_button.setEnabled(has_bundle and (has_current_accepts or bool(self._committed_direct_results)))
        self.export_all_button.setEnabled(has_bundle)
        self.export_all_action.setEnabled(has_bundle)

    def _show_error(self, message: str) -> None:
        QMessageBox.warning(self, "AdNDP Workbench", message)

    def _show_info(self, message: str) -> None:
        QMessageBox.information(self, "AdNDP Workbench", message)
