"""Interactive OpenGL molecule viewer used by both desktop applications."""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtGui import QColor, QFont, QVector3D
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

if TYPE_CHECKING:
    from adndp.gui.orbital_surface import OrbitalSurface

try:  # OpenGL widgets are intentionally disabled under Qt's headless test platform.
    if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
        raise ImportError("OpenGL is unavailable on the Qt offscreen platform")
    import pyqtgraph.opengl as gl
except (ImportError, RuntimeError):  # pragma: no cover - depends on the host graphics stack
    gl = None


class MoleculeCanvas(QWidget):
    """Qt-native 3D ball-and-stick viewer with residual-density highlighting."""

    _RESIDUAL_UNIT_RADIUS = 1.0

    _COVALENT_RADII = {
        "H": 0.31,
        "Li": 1.28,
        "B": 0.84,
        "C": 0.76,
        "N": 0.71,
        "O": 0.66,
        "F": 0.57,
        "Si": 1.11,
        "P": 1.07,
        "S": 1.05,
        "Cl": 1.02,
        "Mn": 1.39,
        "Fe": 1.32,
        "Cu": 1.32,
        "Br": 1.20,
        "I": 1.39,
        "Ba": 2.15,
    }

    _ATOM_COLORS = {
        "H": "#e8edf2",
        "Li": "#cc80ff",
        "B": "#ffb5b5",
        "C": "#3f4650",
        "N": "#3569d4",
        "O": "#dc3f45",
        "F": "#51b95b",
        "Si": "#d9a77a",
        "P": "#ee9835",
        "S": "#e4c441",
        "Cl": "#40b95a",
        "Mn": "#9c7ac7",
        "Fe": "#d87338",
        "Cu": "#bd7b3a",
        "Br": "#8f4b32",
        "I": "#7352a6",
        "Ba": "#43ad59",
    }

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._molecule = None
        self._residual_map: dict[int, float] = {}
        self._highlight_atoms: set[int] = set()
        self._highlight_phases: dict[int, int] = {}
        self._show_structure = True
        self._show_atom_labels = True
        self._show_residual_density = False
        self._view_mode = "3d"
        self._scene_items: list[object] = []
        self._orbital_surface: OrbitalSurface | None = None
        self._geometry_signature: tuple[tuple[object, ...], ...] | None = None
        self._camera_center = np.zeros(3, dtype=float)
        self._camera_distance = 10.0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._message = QLabel()
        self._message.setWordWrap(True)
        self._message.setStyleSheet("color: #5f6368; padding: 18px;")
        self._message.setMinimumHeight(300)
        self._message.setText("Load a result to inspect the molecule in 3D.")
        layout.addWidget(self._message)

        self._view = None
        if gl is not None:
            self._view = gl.GLViewWidget()
            self._view.setMinimumHeight(300)
            self._view.setBackgroundColor(QColor("#f8fafc"))
            self._view.hide()
            layout.addWidget(self._view, 1)
        else:
            self._message.setText(
                "Interactive 3D rendering is unavailable. Reinstall the GUI extras to add pyqtgraph and PyOpenGL."
            )

    @property
    def backend_available(self) -> bool:
        return self._view is not None

    def set_scene(
        self,
        molecule,
        residual_rows: list[dict[str, float | int | str]] | None,
        highlight_atoms: list[int] | None = None,
        highlight_phases: dict[int, int] | None = None,
    ) -> None:
        geometry_signature = self._molecule_signature(molecule)
        reset_camera = geometry_signature != self._geometry_signature
        if reset_camera:
            self._orbital_surface = None
        self._geometry_signature = geometry_signature
        self._molecule = molecule
        self._highlight_atoms = set(highlight_atoms or [])
        self._highlight_phases = {
            int(atom_index): 1 if int(phase) > 0 else (-1 if int(phase) < 0 else 0)
            for atom_index, phase in (highlight_phases or {}).items()
        }
        self._residual_map = {
            int(row.get("atom_index", 0)): float(row.get("total_residual", 0.0) or 0.0)
            for row in residual_rows or []
        }
        self._rebuild_scene(reset_camera=reset_camera)

    def set_view_mode(self, _mode: str) -> None:
        """Compatibility shim: the viewer intentionally supports only 3D."""
        self._view_mode = "3d"

    def set_show_atom_labels(self, visible: bool) -> None:
        normalized = bool(visible)
        if normalized != self._show_atom_labels:
            self._show_atom_labels = normalized
            self._rebuild_scene(reset_camera=False)

    def set_show_structure(self, visible: bool) -> None:
        normalized = bool(visible)
        if normalized != self._show_structure:
            self._show_structure = normalized
            self._rebuild_scene(reset_camera=False)

    def set_show_residual_density(self, visible: bool) -> None:
        normalized = bool(visible)
        if normalized != self._show_residual_density:
            self._show_residual_density = normalized
            self._rebuild_scene(reset_camera=False)

    def set_orbital_surface(self, surface: OrbitalSurface | None) -> None:
        self._orbital_surface = surface
        self._rebuild_scene(reset_camera=False)

    def clear_orbital_surface(self) -> None:
        if self._orbital_surface is not None:
            self._orbital_surface = None
            self._rebuild_scene(reset_camera=False)

    def reset_view(self) -> None:
        if self._view is None:
            return
        self._view.opts["center"] = QVector3D(*(float(value) for value in self._camera_center))
        self._view.setCameraPosition(distance=self._camera_distance, elevation=20.0, azimuth=35.0)

    def _rebuild_scene(self, *, reset_camera: bool = False) -> None:
        if self._view is None:
            return
        for item in self._scene_items:
            self._view.removeItem(item)
        self._scene_items.clear()

        if self._molecule is None or not self._molecule.atoms:
            self._view.hide()
            self._message.setText("Load a result to inspect the molecule in 3D.")
            self._message.show()
            return

        coordinates = np.array(
            [[atom.x, atom.y, atom.z] for atom in self._molecule.atoms],
            dtype=float,
        )
        self._camera_center = coordinates.mean(axis=0)
        extent = float(np.max(np.ptp(coordinates, axis=0))) if len(coordinates) > 1 else 1.0
        self._camera_distance = max(6.0, extent * 2.8 + 3.0)

        self._message.hide()
        self._view.show()
        if self._show_structure:
            self._add_bonds(coordinates)
            self._add_atoms(coordinates)
        if self._show_residual_density:
            self._add_residual_density(coordinates)
        self._add_orbital_surfaces()
        if reset_camera:
            self.reset_view()

    def _add_bonds(self, coordinates: np.ndarray) -> None:
        for left, right in self._bond_pairs(coordinates):
            item = gl.GLLinePlotItem(
                pos=np.array([coordinates[left], coordinates[right]], dtype=float),
                color=(0.43, 0.47, 0.52, 1.0),
                width=2.4,
                antialias=True,
                mode="lines",
            )
            self._view.addItem(item)
            self._scene_items.append(item)

    def _add_atoms(self, coordinates: np.ndarray) -> None:
        label_font = QFont("Segoe UI", 9)
        label_font.setBold(True)
        for atom_position, (atom, coordinate) in enumerate(zip(self._molecule.atoms, coordinates), start=1):
            symbol = self._normalized_symbol(atom.symbol)
            radius = self._display_radius(symbol)

            atom_item = self._sphere_item(radius, QColor(self._ATOM_COLORS.get(symbol, "#7b8794")), 1.0)
            atom_item.translate(*(float(value) for value in coordinate))
            self._view.addItem(atom_item)
            self._scene_items.append(atom_item)

            if atom_position in self._highlight_atoms:
                selection = self._selection_item(radius + 0.13, self._highlight_phases.get(atom_position))
                selection.translate(*(float(value) for value in coordinate))
                self._view.addItem(selection)
                self._scene_items.append(selection)

            if self._show_atom_labels and hasattr(gl, "GLTextItem"):
                offset = radius * 1.15
                label = gl.GLTextItem(
                    pos=np.array([coordinate[0] + offset, coordinate[1] + offset, coordinate[2] + offset]),
                    color=QColor("#111827"),
                    text=f"{symbol}{atom_position}",
                    font=label_font,
                )
                self._view.addItem(label)
                self._scene_items.append(label)

    def _add_residual_density(self, coordinates: np.ndarray) -> None:
        if not self._residual_map:
            return
        for atom_position, coordinate in enumerate(coordinates, start=1):
            residual_radius = self._residual_radius(atom_position)
            if residual_radius <= 1e-12:
                continue
            sphere = self._sphere_item(residual_radius, QColor("#2b9fb3"), 0.34)
            sphere.translate(*(float(value) for value in coordinate))
            self._view.addItem(sphere)
            self._scene_items.append(sphere)

    def _add_orbital_surfaces(self) -> None:
        if self._orbital_surface is None:
            return
        surface_specs = (
            (self._orbital_surface.positive, (0.10, 0.42, 0.95, 0.46)),
            (self._orbital_surface.negative, (0.91, 0.16, 0.29, 0.46)),
        )
        for surface, color in surface_specs:
            if surface is None:
                continue
            mesh = gl.MeshData(vertexes=surface.vertices, faces=surface.faces)
            item = gl.GLMeshItem(
                meshdata=mesh,
                smooth=True,
                color=color,
                shader="shaded",
                glOptions="translucent",
            )
            self._view.addItem(item)
            self._scene_items.append(item)

    def _sphere_item(self, radius: float, color: QColor, alpha: float):
        mesh = gl.MeshData.sphere(rows=12, cols=20, radius=radius)
        return gl.GLMeshItem(
            meshdata=mesh,
            smooth=True,
            color=(color.redF(), color.greenF(), color.blueF(), alpha),
            shader="shaded",
            glOptions="opaque" if alpha >= 1.0 else "translucent",
        )

    def _selection_item(self, radius: float, phase: int | None = None):
        phase_colors = {
            1: (0.10, 0.42, 0.95, 1.0),
            -1: (0.91, 0.16, 0.29, 1.0),
            0: (0.45, 0.48, 0.52, 1.0),
        }
        mesh = gl.MeshData.sphere(rows=8, cols=12, radius=radius)
        return gl.GLMeshItem(
            meshdata=mesh,
            smooth=False,
            drawFaces=False,
            drawEdges=True,
            edgeColor=phase_colors.get(phase, (1.0, 0.58, 0.08, 1.0)),
            glOptions="opaque",
        )

    def _bond_pairs(self, coordinates: np.ndarray) -> list[tuple[int, int]]:
        pairs: list[tuple[int, int]] = []
        for left in range(len(self._molecule.atoms)):
            left_radius = self._covalent_radius(self._molecule.atoms[left].symbol)
            for right in range(left + 1, len(self._molecule.atoms)):
                right_radius = self._covalent_radius(self._molecule.atoms[right].symbol)
                distance = float(np.linalg.norm(coordinates[left] - coordinates[right]))
                cutoff = min(2.55, 1.20 * (left_radius + right_radius))
                if distance <= cutoff:
                    pairs.append((left, right))
        return pairs

    def _residual_radius(self, atom_index: int) -> float:
        residual_electrons = max(float(self._residual_map.get(atom_index, 0.0)), 0.0)
        if residual_electrons <= 1e-12:
            return 0.0
        return self._RESIDUAL_UNIT_RADIUS * math.pow(residual_electrons, 1.0 / 3.0)

    def _display_radius(self, symbol: str) -> float:
        covalent = min(self._covalent_radius(symbol), 1.55)
        return 0.16 + 0.24 * covalent / 1.55

    def _covalent_radius(self, symbol: str) -> float:
        return float(self._COVALENT_RADII.get(self._normalized_symbol(symbol), 0.85))

    @staticmethod
    def _molecule_signature(molecule) -> tuple[tuple[object, ...], ...] | None:
        if molecule is None or not molecule.atoms:
            return None
        return tuple(
            (
                atom.symbol,
                round(float(atom.x), 10),
                round(float(atom.y), 10),
                round(float(atom.z), 10),
            )
            for atom in molecule.atoms
        )

    @staticmethod
    def _normalized_symbol(symbol: str) -> str:
        stripped = symbol.strip()
        if len(stripped) <= 1:
            return stripped.upper()
        return stripped[0].upper() + stripped[1:].lower()
