"""Regression tests for shared GUI interaction behavior."""

from __future__ import annotations

from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QScrollArea, QSizePolicy, QVBoxLayout, QWidget

from adndp.core.molecule import Atom, Molecule
from adndp.gui.active_space_window import ActiveSpaceWindow
from adndp.gui.main_window import MainWindow
from adndp.gui.molecule_viewer import MoleculeCanvas
from adndp.gui.widgets import ScrollSafeComboBox, ScrollSafeDoubleSpinBox, ScrollSafeSpinBox


class _WheelEvent:
    def __init__(self, x: int = 0, y: int = -120) -> None:
        self._angle_delta = QPoint(x, y)
        self.accepted = False

    def pixelDelta(self) -> QPoint:  # noqa: N802
        return QPoint()

    def angleDelta(self) -> QPoint:  # noqa: N802
        return self._angle_delta

    def accept(self) -> None:
        self.accepted = True


def test_wheel_over_inputs_scrolls_parent_without_changing_values(qapp):
    scroller = QScrollArea()
    content = QWidget()
    layout = QVBoxLayout(content)
    combo = ScrollSafeComboBox()
    combo.addItems(["one", "two"])
    spin = ScrollSafeSpinBox()
    spin.setValue(4)
    double_spin = ScrollSafeDoubleSpinBox()
    double_spin.setValue(1.8)
    layout.addWidget(combo)
    layout.addWidget(spin)
    layout.addWidget(double_spin)
    scroller.setWidget(content)

    bar = scroller.verticalScrollBar()
    bar.setRange(0, 100)
    bar.setValue(40)
    event = _WheelEvent(y=-120)

    combo.wheelEvent(event)
    spin.wheelEvent(_WheelEvent(y=-120))
    double_spin.wheelEvent(_WheelEvent(y=-120))

    assert combo.currentIndex() == 0
    assert spin.value() == 4
    assert double_spin.value() == 1.8
    assert bar.value() > 40
    assert event.accepted is True


def test_result_tables_use_borderless_row_selection(qapp):
    window = MainWindow()

    assert window.localization_table.focusPolicy() == Qt.FocusPolicy.NoFocus
    assert "QTableWidget::item:focus" in window.localization_table.styleSheet()
    assert "border: 0" in window.localization_table.styleSheet()


def test_both_applications_expose_only_the_3d_viewer(qapp):
    main_window = MainWindow()
    active_window = ActiveSpaceWindow()

    assert not hasattr(main_window, "viewer_mode_combo")
    assert not hasattr(active_window, "viewer_mode_combo")
    assert main_window.molecule_canvas._view_mode == "3d"
    assert active_window.molecule_canvas._view_mode == "3d"

    canvas = MoleculeCanvas()
    canvas.set_view_mode("2d")
    assert canvas._view_mode == "3d"


def test_inspector_sections_are_vertically_resizable(qapp):
    window = MainWindow()

    assert window.inspector_splitter.orientation() == Qt.Orientation.Vertical
    assert window.inspector_splitter.count() == 4
    assert window.inspector_splitter.childrenCollapsible() is False
    assert window.top_nao_table.columnCount() == 4
    assert "equal atom weights" in window.inspector_splitter.widget(1).toolTip().lower()


def test_residual_density_overlay_is_off_by_default(qapp):
    window = MainWindow()

    assert window.show_structure_checkbox.isChecked() is True
    assert window.show_residual_density_checkbox.isChecked() is False
    assert window.visualize_element_checkbox.isChecked() is False
    assert window.molecule_canvas._show_residual_density is False
    assert "powered by" not in window.viewer_note.text().lower()


def test_export_controls_are_available_from_main_menu(qapp):
    window = MainWindow()

    top_level_menus = [action.text() for action in window.menuBar().actions()]
    assert "Export" in top_level_menus
    assert window.export_all_action.text() == "Export All Data..."
    assert window.export_all_action.isEnabled() is False

    window.report_export_action.setChecked(False)
    assert window.report_export_checkbox.isChecked() is False

    window.mkl_export_checkbox.setChecked(True)
    assert window.mkl_export_action.isChecked() is True
    window.close()


def test_long_left_panels_use_explicit_vertical_scrollbars(qapp):
    main_window = MainWindow()
    active_window = ActiveSpaceWindow()

    assert main_window.left_panel_scroll_area.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOn
    assert active_window.left_panel_scroll_area.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOn
    main_window.close()
    active_window.close()


def test_run_analysis_button_is_immediately_below_thresholds(qapp):
    window = MainWindow()
    layout = window.left_panel_scroll_layout

    assert layout.indexOf(window.run_button) == layout.indexOf(window.threshold_group) + 1
    assert layout.indexOf(window.run_button) < layout.indexOf(window.fragment_group)
    window.close()


def test_large_fragments_use_compact_text_without_widening_left_panel(qapp):
    window = MainWindow()
    window._preview_job = type(
        "Preview",
        (),
        {"molecule": Molecule(atoms=[Atom(index=index, symbol="C", x=float(index), y=0.0, z=0.0) for index in range(100)])},
    )()
    all_atoms = list(range(1, 101))

    window._set_saved_fragments([all_atoms])

    assert window.fragment_list.item(0).text() == "100c: all atoms"
    assert window.fragment_list.item(0).toolTip() == "100 centers: 1-100"
    assert window.fragment_input_edit.text() == "all"
    assert window._fragment_input_text(list(range(2, 11)) + [14, 15]) == "2-10 14-15"
    assert window.fragment_input_edit.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Ignored
    assert window.fragment_list.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    window.close()


def test_large_inspector_center_lists_are_compact_and_do_not_set_panel_width(qapp):
    window = MainWindow()
    full_centers = ", ".join(f"C{index}" for index in range(1, 101))

    window._set_selection_details("direct_fragment", "1.9000", "total", full_centers, "direct_search_fragment", "1.8000")

    assert window.selection_centers_value.text() == "100 centers: 1-100"
    assert window.selection_centers_value.toolTip() == full_centers
    assert window.selection_centers_value.minimumWidth() == 0
    assert window.selection_centers_value.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Ignored
    window.close()


def test_residual_density_sphere_volume_is_proportional_to_electron_count(qapp):
    canvas = MoleculeCanvas()
    canvas._residual_map = {1: 0.0, 2: 0.125, 3: 1.0, 4: 8.0}

    assert canvas._residual_radius(1) == 0.0
    assert canvas._residual_radius(2) == 0.5
    assert canvas._residual_radius(3) == 1.0
    assert canvas._residual_radius(4) == 2.0
    assert canvas._residual_radius(4) ** 3 / canvas._residual_radius(3) ** 3 == 8.0


def test_scene_overlay_changes_preserve_camera(qapp, monkeypatch):
    class _FakeView:
        def removeItem(self, _item) -> None:  # noqa: N802
            return None

        def hide(self) -> None:
            return None

        def show(self) -> None:
            return None

    molecule = Molecule(
        atoms=[
            Atom(index=0, symbol="C", x=0.0, y=0.0, z=0.0),
            Atom(index=1, symbol="H", x=1.0, y=0.0, z=0.0),
        ]
    )
    changed_molecule = Molecule(
        atoms=[
            Atom(index=0, symbol="C", x=0.0, y=0.0, z=0.0),
            Atom(index=1, symbol="H", x=1.1, y=0.0, z=0.0),
        ]
    )
    canvas = MoleculeCanvas()
    canvas._view = _FakeView()
    monkeypatch.setattr(canvas, "_add_bonds", lambda _coordinates: None)
    monkeypatch.setattr(canvas, "_add_atoms", lambda _coordinates: None)
    monkeypatch.setattr(canvas, "_add_residual_density", lambda _coordinates: None)
    reset_calls: list[bool] = []
    monkeypatch.setattr(canvas, "reset_view", lambda: reset_calls.append(True))

    canvas.set_scene(molecule, [{"atom_index": 1, "total_residual": 0.5}], [1])
    canvas.set_scene(molecule, [{"atom_index": 1, "total_residual": 0.2}], [2])
    canvas.set_show_atom_labels(False)
    canvas.set_show_residual_density(True)
    canvas.set_show_structure(False)

    assert len(reset_calls) == 1

    canvas.set_scene(changed_molecule, None)
    assert len(reset_calls) == 2
