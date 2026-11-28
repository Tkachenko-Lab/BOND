"""Active-space builder window."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from adndp.api import orthogonalize_results
from adndp.core.enums import OrthogonalizationMode
from adndp.core.results import BondResult
from adndp.gui.molecule_viewer import MoleculeCanvas
from adndp.gui.widgets import (
    ScrollSafeComboBox as QComboBox,
    ScrollSafeDoubleSpinBox as QDoubleSpinBox,
    configure_control_panel_scroll,
    configure_result_table,
    resize_window_to_available_screen,
)
from adndp.methods.orthogonalization import (
    ActiveSpaceResult,
    LocalVirtualRequest,
    OrthogonalizedOrbital,
    build_phase_pattern_preview,
    single_bond_complement_patterns,
)
from adndp.services.active_space_export import export_active_space_bundle, export_active_space_mkl_set, export_active_space_molden_set
from adndp.services.active_space_io import ActiveSpaceRunData, load_active_space_run


class ActiveSpaceWindow(QMainWindow):
    """Window for turning curated AdNDP bonds into orthogonalized active-space guesses."""

    def __init__(self, initial_path: str | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._run_data: ActiveSpaceRunData | None = None
        self._active_space_result: ActiveSpaceResult | None = None
        self._phase_patterns: dict[int, list[list[int]]] = {}
        self._phase_drafts: dict[int, list[int]] = {}
        self._local_virtual_requests: list[LocalVirtualRequest] = []
        self._last_build_result_indices: list[int] = []
        self._last_build_phase_patterns: dict[int, list[list[int]]] = {}
        self._last_build_local_virtual_requests: list[dict[str, object]] = []
        self._selected_surface_object: BondResult | OrthogonalizedOrbital | None = None
        self._orbital_surface_cache: dict[tuple[str, str, str, float, tuple[int, ...], bytes], object] = {}
        self._surface_percentages = {'enclosed_density': 90.0, 'relative_amplitude': 12.0}
        self._surface_mode_key = 'enclosed_density'
        self._viewer_surface_status = ''
        self._suspend_surface_updates = False

        self.setWindowTitle('AdNDP Active Space Builder')
        resize_window_to_available_screen(self, 1580, 940)
        self._build_actions()
        self._build_ui()
        self._connect_signals()
        self.statusBar().showMessage('Load a workflow.json or run directory to begin.')

        if initial_path:
            self.run_path_edit.setText(initial_path)
            self._load_run()

    def _build_actions(self) -> None:
        self.open_action = QAction('Open Workflow/Run', self)
        self.build_action = QAction('Build Active Space', self)
        self.export_molden_action = QAction('Export Molden Set', self)
        self.export_mkl_action = QAction('Export MKL Set', self)
        self.export_bundle_action = QAction('Export Orbital Bundle', self)
        self.exit_action = QAction('Exit', self)

        file_menu = self.menuBar().addMenu('File')
        file_menu.addAction(self.open_action)
        file_menu.addSeparator()
        file_menu.addAction(self.export_molden_action)
        file_menu.addAction(self.export_mkl_action)
        file_menu.addAction(self.export_bundle_action)
        file_menu.addSeparator()
        file_menu.addAction(self.exit_action)

        run_menu = self.menuBar().addMenu('Run')
        run_menu.addAction(self.build_action)

        export_menu = self.menuBar().addMenu('Export')
        export_menu.addAction(self.export_molden_action)
        export_menu.addAction(self.export_mkl_action)
        export_menu.addAction(self.export_bundle_action)

        toolbar = self.addToolBar('Main')
        toolbar.addAction(self.open_action)
        toolbar.addAction(self.build_action)
        toolbar.addAction(self.export_molden_action)
        toolbar.addAction(self.export_mkl_action)
        toolbar.addAction(self.export_bundle_action)

    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_left_panel())
        splitter.addWidget(self._build_center_panel())
        splitter.addWidget(self._build_right_panel())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([360, 860, 360])
        self.setCentralWidget(splitter)
        self.setStatusBar(QStatusBar())

    def _build_left_panel(self) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)

        scroller = QScrollArea()
        self.left_panel_scroll_area = scroller
        configure_control_panel_scroll(scroller)
        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)

        input_group = QGroupBox('Run Input')
        input_layout = QVBoxLayout(input_group)
        path_row = QHBoxLayout()
        self.run_path_edit = QLineEdit()
        self.run_path_edit.setPlaceholderText('Select workflow.json, results.json, or a run folder')
        self.browse_run_button = QPushButton('Browse')
        self.load_run_button = QPushButton('Load')
        path_row.addWidget(self.run_path_edit)
        path_row.addWidget(self.browse_run_button)
        path_row.addWidget(self.load_run_button)
        input_layout.addLayout(path_row)
        summary_layout = QFormLayout()
        self.run_dir_value = QLabel('-')
        self.input_file_value = QLabel('-')
        self.backend_value = QLabel('-')
        self.results_count_value = QLabel('-')
        self.workflow_action_count_value = QLabel('-')
        summary_layout.addRow('Run dir', self.run_dir_value)
        summary_layout.addRow('Input file', self.input_file_value)
        summary_layout.addRow('Backend', self.backend_value)
        summary_layout.addRow('Bond results', self.results_count_value)
        summary_layout.addRow('Workflow actions', self.workflow_action_count_value)
        input_layout.addLayout(summary_layout)
        scroll_layout.addWidget(input_group)

        controls_group = QGroupBox('Orthogonalization')
        controls_layout = QFormLayout(controls_group)
        self.mode_combo = QComboBox()
        self.mode_combo.addItem('Lowdin', OrthogonalizationMode.LOWDIN)
        self.mode_combo.addItem('Gram-Schmidt', OrthogonalizationMode.GRAM_SCHMIDT)
        self.recommended_only_checkbox = QCheckBox('Recommend 2c valence bonds')
        self.recommended_only_checkbox.setChecked(True)
        self.select_recommended_button = QPushButton('Select Recommended')
        self.select_all_button = QPushButton('Select All')
        self.clear_selection_button = QPushButton('Clear Selection')
        self.build_button = QPushButton('Build Active Space')
        controls_layout.addRow('Mode', self.mode_combo)
        controls_layout.addRow(self.recommended_only_checkbox)
        controls_layout.addRow(self.select_recommended_button)
        controls_layout.addRow(self.select_all_button)
        controls_layout.addRow(self.clear_selection_button)
        controls_layout.addRow(self.build_button)
        scroll_layout.addWidget(controls_group)

        local_virtual_group = QGroupBox('Local Virtual Builder')
        local_virtual_layout = QVBoxLayout(local_virtual_group)
        self.local_virtual_note = QLabel(
            'Add atom/shell/spin-selected nonbonding virtuals, such as Mn beta 3d orbitals. '
            'These are projected into the chosen spin-channel virtual space and promoted into the active set.'
        )
        self.local_virtual_note.setWordWrap(True)
        local_virtual_layout.addWidget(self.local_virtual_note)
        local_virtual_form = QFormLayout()
        self.local_virtual_atoms_edit = QLineEdit()
        self.local_virtual_atoms_edit.setPlaceholderText('Example: 1 3-4 all')
        self.local_virtual_shell_edit = QLineEdit()
        self.local_virtual_shell_edit.setPlaceholderText('Example: 3d')
        self.local_virtual_spin_combo = QComboBox()
        self.local_virtual_spin_combo.addItem('Total', 'total')
        self.remove_local_virtual_button = QPushButton('Remove')
        self.remove_local_virtual_button.setEnabled(False)
        self.clear_local_virtual_button = QPushButton('Clear')
        self.clear_local_virtual_button.setEnabled(False)
        local_virtual_form.addRow('Atoms', self.local_virtual_atoms_edit)
        local_virtual_form.addRow('Shell', self.local_virtual_shell_edit)
        local_virtual_form.addRow('Spin', self.local_virtual_spin_combo)
        local_virtual_layout.addLayout(local_virtual_form)
        local_virtual_button_row = QHBoxLayout()
        self.add_local_virtual_button = QPushButton('Add')
        local_virtual_button_row.addWidget(self.add_local_virtual_button)
        local_virtual_button_row.addWidget(self.remove_local_virtual_button)
        local_virtual_button_row.addWidget(self.clear_local_virtual_button)
        local_virtual_layout.addLayout(local_virtual_button_row)
        self.local_virtual_list = QListWidget()
        local_virtual_layout.addWidget(self.local_virtual_list)
        scroll_layout.addWidget(local_virtual_group)

        export_group = QGroupBox('Exports')
        export_layout = QVBoxLayout(export_group)
        self.export_molden_button = QPushButton('Export Molden Set')
        self.export_mkl_button = QPushButton('Export MKL Set')
        self.export_bundle_button = QPushButton('Export Orbital Bundle')
        export_note = QLabel(
            'Exported Molden and MKL files now come in three stages: reference, orthogonalized, and projected. '
            'The JSON bundle contains the full projected occupied+virtual orbital set, including promoted manual local virtuals, plus leak diagnostics.'
        )
        export_note.setWordWrap(True)
        export_layout.addWidget(self.export_molden_button)
        export_layout.addWidget(self.export_mkl_button)
        export_layout.addWidget(self.export_bundle_button)
        export_layout.addWidget(export_note)
        scroll_layout.addWidget(export_group)

        phase_group = QGroupBox('Multicenter Phase Designer')
        phase_layout = QVBoxLayout(phase_group)
        self.phase_note = QLabel(
            'For 2-center bonds the builder uses the automatic balanced antibond. '
            'For multicenter bonds, click the phase column to cycle + / - / 0 (omit), then save as many patterns as you want for the selected bond.'
        )
        self.phase_note.setWordWrap(True)
        phase_layout.addWidget(self.phase_note)
        self.phase_table = self._build_table(['Atom', 'Phase'], stretch_last=True)
        self.phase_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        phase_layout.addWidget(self.phase_table)
        phase_button_row = QHBoxLayout()
        self.alternate_phase_button = QPushButton('Alternate')
        self.reset_phase_button = QPushButton('Reset Draft')
        phase_button_row.addWidget(self.alternate_phase_button)
        phase_button_row.addWidget(self.reset_phase_button)
        phase_layout.addLayout(phase_button_row)
        self.preview_phase_pattern_checkbox = QCheckBox('Preview trial isosurface')
        self.preview_phase_pattern_checkbox.setChecked(False)
        self.preview_phase_pattern_checkbox.setToolTip(
            'Draw the bond-orthogonal trial generated by the current + / - / 0 pattern. '
            'Blue cages mark + centers, rose cages mark - centers, and gray cages mark omitted centers.'
        )
        phase_layout.addWidget(self.preview_phase_pattern_checkbox)
        self.phase_pattern_list = QListWidget()
        phase_layout.addWidget(self.phase_pattern_list)
        phase_save_row = QHBoxLayout()
        self.save_phase_pattern_button = QPushButton('Save Current')
        self.remove_phase_pattern_button = QPushButton('Remove Saved')
        self.clear_phase_patterns_button = QPushButton('Clear Saved')
        phase_save_row.addWidget(self.save_phase_pattern_button)
        phase_save_row.addWidget(self.remove_phase_pattern_button)
        phase_save_row.addWidget(self.clear_phase_patterns_button)
        phase_layout.addLayout(phase_save_row)
        self.complement_patterns_button = QPushButton('Fill Single-Bond Complement')
        self.complement_patterns_button.setToolTip(
            'Save n−1 phase patterns for one bond on n centers. Check the retained rank after projection.'
        )
        phase_layout.addWidget(self.complement_patterns_button)
        scroll_layout.addWidget(phase_group)

        scroll_layout.addStretch(1)
        scroller.setWidget(scroll_content)
        layout.addWidget(scroller)
        return container

    def _build_center_panel(self) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)

        summary_group = QGroupBox('Summary')
        summary_layout = QGridLayout(summary_group)
        self.selected_count_value = self._summary_card(summary_layout, 0, 'Selected')
        self.bonding_count_value = self._summary_card(summary_layout, 1, 'Bonding')
        self.antibonding_count_value = self._summary_card(summary_layout, 2, 'Antibonding')
        self.local_virtual_count_value = self._summary_card(summary_layout, 3, 'Local Virtuals')
        self.mode_value = self._summary_card(summary_layout, 4, 'Mode')
        layout.addWidget(summary_group)

        self.tabs = QTabWidget()
        self.selection_table = self._build_table(['Use', 'Rank', 'Class', 'ON', 'Spin', 'Centers', 'n-center'])
        self.bonding_table = self._build_table(
            ['Label', 'Source', 'Ref ON', 'Orthog ON', 'Projected ON', 'Ref leak', 'Orthog leak', 'Projected leak']
        )
        self.antibonding_table = self._build_table(
            ['Label', 'Source', 'Ref ON', 'Orthog ON', 'Projected ON', 'Ref leak', 'Orthog leak', 'Projected leak']
        )
        self.local_virtual_table = self._build_table(
            ['Label', 'Shell', 'Spin', 'Ref ON', 'Orthog ON', 'Projected ON', 'Ref leak', 'Orthog leak', 'Projected leak']
        )
        self.occupations_table = self._build_table(
            [
                'Label',
                'Role',
                'Spin',
                'Source',
                'Centers',
                'Ref ON',
                'Orthog ON',
                'Projected ON',
                'Delta(O-R)',
                'Ref leak',
                'Orthog leak',
                'Projected leak',
                'Phase',
            ]
        )
        self.diagnostics_browser = QTextBrowser()
        self.workflow_browser = QTextBrowser()
        self.tabs.addTab(self.selection_table, 'Bond Selection')
        self.tabs.addTab(self.bonding_table, 'Bonding')
        self.tabs.addTab(self.antibonding_table, 'Antibonding')
        self.tabs.addTab(self.local_virtual_table, 'Local Virtuals')
        self.tabs.addTab(self.occupations_table, 'Occupations')
        self.tabs.addTab(self.diagnostics_browser, 'Diagnostics')
        self.tabs.addTab(self.workflow_browser, 'Workflow')
        layout.addWidget(self.tabs)
        return container
    def _build_right_panel(self) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)

        inspector_group = QGroupBox('Inspector')
        inspector_layout = QFormLayout(inspector_group)
        self.selection_type_value = QLabel('-')
        self.selection_spin_value = QLabel('-')
        self.selection_centers_value = QLabel('-')
        self.selection_on_value = QLabel('-')
        self.selection_note_value = QLabel('-')
        self.selection_note_value.setWordWrap(True)
        inspector_layout.addRow('Type', self.selection_type_value)
        inspector_layout.addRow('Spin', self.selection_spin_value)
        inspector_layout.addRow('Centers', self.selection_centers_value)
        inspector_layout.addRow('ON / Occ', self.selection_on_value)
        inspector_layout.addRow('Note', self.selection_note_value)
        layout.addWidget(inspector_group)

        viewer_group = QGroupBox('Molecule Overview')
        viewer_layout = QVBoxLayout(viewer_group)
        viewer_controls = QHBoxLayout()
        self.show_labels_checkbox = QCheckBox('Labels')
        self.show_labels_checkbox.setChecked(True)
        self.visualize_orbital_checkbox = QCheckBox('Visualize orbital')
        self.visualize_orbital_checkbox.setChecked(False)
        self.visualize_orbital_checkbox.setToolTip(
            'Draw an experimental positive/negative isosurface for the selected orbital.'
        )
        self.surface_stage_combo = QComboBox()
        self.surface_stage_combo.addItem('Reference', 'reference')
        self.surface_stage_combo.addItem('Orthogonalized', 'orthogonalized')
        self.surface_stage_combo.addItem('Projected', 'projected')
        self.surface_stage_combo.setCurrentIndex(2)
        self.surface_stage_combo.setEnabled(False)
        self.surface_stage_combo.setToolTip('Choose which active-space construction stage to visualize.')
        self.reset_view_button = QPushButton('Reset View')
        viewer_controls.addWidget(self.show_labels_checkbox)
        viewer_controls.addWidget(self.visualize_orbital_checkbox)
        viewer_controls.addWidget(self.surface_stage_combo)
        viewer_controls.addStretch(1)
        viewer_controls.addWidget(self.reset_view_button)
        surface_controls = QHBoxLayout()
        self.surface_mode_combo = QComboBox()
        self.surface_mode_combo.addItem('Percentage of enclosed density', 'enclosed_density')
        self.surface_mode_combo.addItem('Percentage of maximum |psi|', 'relative_amplitude')
        self.surface_percentage_spin = QDoubleSpinBox()
        self.surface_percentage_spin.setRange(1.0, 99.0)
        self.surface_percentage_spin.setDecimals(1)
        self.surface_percentage_spin.setSingleStep(1.0)
        self.surface_percentage_spin.setSuffix(' %')
        self.surface_percentage_spin.setValue(self._surface_percentages[self._surface_mode_key])
        self.surface_percentage_spin.setKeyboardTracking(False)
        surface_controls.addWidget(QLabel('Isosurface'))
        surface_controls.addWidget(self.surface_mode_combo)
        surface_controls.addWidget(QLabel('Percentage'))
        surface_controls.addWidget(self.surface_percentage_spin)
        surface_controls.addStretch(1)
        viewer_layout.addLayout(viewer_controls)
        viewer_layout.addLayout(surface_controls)
        self.viewer_note = QLabel('Select a bond result or orthogonalized orbital to inspect its centers.')
        self.viewer_note.setWordWrap(True)
        viewer_layout.addWidget(self.viewer_note)
        self.molecule_canvas = MoleculeCanvas()
        viewer_layout.addWidget(self.molecule_canvas, 1)
        layout.addWidget(viewer_group, 1)
        return container

    def _connect_signals(self) -> None:
        self.open_action.triggered.connect(self._browse_run)
        self.build_action.triggered.connect(self._build_active_space)
        self.export_molden_action.triggered.connect(self._export_molden)
        self.export_mkl_action.triggered.connect(self._export_mkl)
        self.export_bundle_action.triggered.connect(self._export_bundle)
        self.exit_action.triggered.connect(self.close)
        self.browse_run_button.clicked.connect(self._browse_run)
        self.load_run_button.clicked.connect(self._load_run)
        self.select_recommended_button.clicked.connect(self._select_recommended_results)
        self.select_all_button.clicked.connect(self._select_all_results)
        self.clear_selection_button.clicked.connect(self._clear_result_selection)
        self.build_button.clicked.connect(self._build_active_space)
        self.add_local_virtual_button.clicked.connect(self._add_local_virtual_requests)
        self.remove_local_virtual_button.clicked.connect(self._remove_selected_local_virtual_request)
        self.clear_local_virtual_button.clicked.connect(self._clear_local_virtual_requests)
        self.export_molden_button.clicked.connect(self._export_molden)
        self.export_mkl_button.clicked.connect(self._export_mkl)
        self.export_bundle_button.clicked.connect(self._export_bundle)
        self.local_virtual_list.itemSelectionChanged.connect(self._sync_local_virtual_actions)
        self.selection_table.itemChanged.connect(self._selection_table_item_changed)
        self.selection_table.itemSelectionChanged.connect(self._show_selected_bond)
        self.bonding_table.itemSelectionChanged.connect(self._show_selected_bonding_orbital)
        self.antibonding_table.itemSelectionChanged.connect(self._show_selected_antibonding_orbital)
        self.local_virtual_table.itemSelectionChanged.connect(self._show_selected_local_virtual_orbital)
        self.occupations_table.itemSelectionChanged.connect(self._show_selected_occupation_orbital)
        self.show_labels_checkbox.toggled.connect(self.molecule_canvas.set_show_atom_labels)
        self.visualize_orbital_checkbox.toggled.connect(self._update_orbital_surface)
        self.surface_stage_combo.currentIndexChanged.connect(self._update_orbital_surface)
        self.surface_mode_combo.currentIndexChanged.connect(self._surface_mode_changed)
        self.surface_percentage_spin.valueChanged.connect(self._surface_percentage_changed)
        self.reset_view_button.clicked.connect(self.molecule_canvas.reset_view)
        self.alternate_phase_button.clicked.connect(self._alternate_phase_pattern)
        self.reset_phase_button.clicked.connect(self._reset_phase_pattern)
        self.save_phase_pattern_button.clicked.connect(self._save_current_phase_pattern)
        self.remove_phase_pattern_button.clicked.connect(self._remove_selected_phase_pattern)
        self.clear_phase_patterns_button.clicked.connect(self._clear_saved_phase_patterns)
        self.complement_patterns_button.clicked.connect(self._fill_complement_patterns)
        self.phase_pattern_list.itemSelectionChanged.connect(self._load_selected_saved_phase_pattern)
        self.phase_table.cellClicked.connect(self._toggle_phase_cell)
        self.preview_phase_pattern_checkbox.toggled.connect(self._toggle_phase_pattern_preview)

    def _build_table(self, headers: list[str], stretch_last: bool = True) -> QTableWidget:
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        configure_result_table(table)
        table.verticalHeader().setVisible(False)
        table.setAlternatingRowColors(True)
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        if stretch_last and headers:
            header.setStretchLastSection(True)
        return table

    def _summary_card(self, layout: QGridLayout, column: int, title: str) -> QLabel:
        card = QGroupBox(title)
        card_layout = QVBoxLayout(card)
        value = QLabel('-')
        value.setAlignment(Qt.AlignmentFlag.AlignCenter)
        value.setStyleSheet('font-size: 20px; font-weight: 600;')
        card_layout.addWidget(value)
        layout.addWidget(card, 0, column)
        return value

    def _browse_run(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            'Open workflow or results file',
            self.run_path_edit.text().strip() or str(Path.cwd()),
            'Workflow or run files (workflow.json results.json);;All files (*.*)',
        )
        if not selected:
            selected = QFileDialog.getExistingDirectory(
                self,
                'Open run directory',
                self.run_path_edit.text().strip() or str(Path.cwd()),
            )
        if not selected:
            return
        self.run_path_edit.setText(str(selected))
        self._load_run()

    def _load_run(self) -> None:
        path_text = self.run_path_edit.text().strip()
        if not path_text:
            self._show_error('Choose a workflow.json, results.json, or run folder first.')
            return
        try:
            run_data = load_active_space_run(path_text)
        except Exception as exc:
            self._show_error(f'Could not load the selected run.\n\n{exc}')
            return

        self._run_data = run_data
        self._active_space_result = None
        self._phase_patterns = {}
        self._phase_drafts = {}
        self._local_virtual_requests = []
        self._last_build_result_indices = []
        self._last_build_phase_patterns = {}
        self._last_build_local_virtual_requests = []
        self._selected_surface_object = None
        self._orbital_surface_cache.clear()
        self._viewer_surface_status = ''
        self.molecule_canvas.clear_orbital_surface()
        self._suspend_surface_updates = True
        self._update_local_virtual_spin_options()
        self._refresh_local_virtual_request_list()
        self._populate_run_summary(run_data)
        self._populate_selection_table(run_data.results)
        self._populate_workflow(run_data)
        self._clear_active_space_outputs()
        self._select_recommended_results()
        self.molecule_canvas.set_scene(run_data.parsed_job.molecule, None)
        self._suspend_surface_updates = False
        if run_data.results:
            self._show_selected_bond()
        self.statusBar().showMessage(f'Loaded active-space source from {run_data.run_dir.name}.')

    def _populate_run_summary(self, run_data: ActiveSpaceRunData) -> None:
        self.run_dir_value.setText(str(run_data.run_dir))
        self.input_file_value.setText(str(run_data.input_path) if run_data.input_path else '-')
        self.backend_value.setText(run_data.parsed_job.backend.value if run_data.parsed_job is not None else '-')
        self.results_count_value.setText(str(len(run_data.results)))
        actions = run_data.workflow.get('actions', []) if isinstance(run_data.workflow.get('actions', []), list) else []
        self.workflow_action_count_value.setText(str(len(actions)))

    def _populate_selection_table(self, results: list[BondResult]) -> None:
        self.selection_table.blockSignals(True)
        self.selection_table.setRowCount(len(results))
        for row_index, result in enumerate(results):
            values = [
                '',
                str(int(result.metadata.get('rank', row_index + 1) or (row_index + 1))),
                str(result.metadata.get('localization_class', 'unknown')),
                f'{result.occupancy:.4f}',
                result.spin_label,
                ', '.join(result.metadata.get('center_labels', [str(center) for center in result.centers])),
                str(len(result.centers)),
            ]
            for column_index, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, row_index)
                if column_index == 0:
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    item.setCheckState(Qt.CheckState.Unchecked)
                self.selection_table.setItem(row_index, column_index, item)
        self.selection_table.blockSignals(False)
        if results:
            self.selection_table.selectRow(0)
        self._update_selected_count()

    def _populate_workflow(self, run_data: ActiveSpaceRunData) -> None:
        actions = run_data.workflow.get('actions', []) if isinstance(run_data.workflow.get('actions', []), list) else []
        lines = ['# Workflow Replay Summary', '', f'- Run dir: `{run_data.run_dir}`']
        if run_data.workflow_path is not None:
            lines.append(f'- Workflow file: `{run_data.workflow_path}`')
        lines.append(f'- Actions recorded: `{len(actions)}`')
        lines.append('')
        if actions:
            lines.append('## Actions')
            for index, action in enumerate(actions, start=1):
                action_type = str(action.get('type', 'unknown')) if isinstance(action, dict) else 'unknown'
                lines.append(f'{index}. `{action_type}`')
        else:
            lines.append('No post-run GUI actions were recorded in this workflow.')
        self.workflow_browser.setMarkdown('\n'.join(lines))

    def _clear_active_space_outputs(self) -> None:
        self.bonding_table.setRowCount(0)
        self.antibonding_table.setRowCount(0)
        self.local_virtual_table.setRowCount(0)
        self.occupations_table.setRowCount(0)
        self.diagnostics_browser.clear()
        self.bonding_count_value.setText('-')
        self.antibonding_count_value.setText('-')
        self.local_virtual_count_value.setText('-')
        self.mode_value.setText('-')
        self.selection_type_value.setText('-')
        self.selection_spin_value.setText('-')
        self.selection_centers_value.setText('-')
        self.selection_on_value.setText('-')
        self.selection_note_value.setText('-')
        self.phase_table.setRowCount(0)
        self.phase_pattern_list.clear()
        self._sync_phase_pattern_actions()
        self.viewer_note.setText('Select a bond result or orthogonalized orbital to inspect its centers.')

    def _recommended_result_indices(self) -> list[int]:
        if self._run_data is None:
            return []
        return [
            index
            for index, result in enumerate(self._run_data.results)
            if result.metadata.get('localization_class') == 'valence' and len(result.centers) == 2
        ]

    def _selected_result_indices(self) -> list[int]:
        indices: list[int] = []
        for row in range(self.selection_table.rowCount()):
            item = self.selection_table.item(row, 0)
            if item is None or item.checkState() != Qt.CheckState.Checked:
                continue
            stored_index = item.data(Qt.ItemDataRole.UserRole)
            if stored_index is None:
                continue
            indices.append(int(stored_index))
        return indices

    def _checked_results(self) -> list[BondResult]:
        if self._run_data is None:
            return []
        return [self._run_data.results[index] for index in self._selected_result_indices()]

    def _set_checked_rows(self, indices: list[int]) -> None:
        self.selection_table.blockSignals(True)
        selected = set(indices)
        for row in range(self.selection_table.rowCount()):
            item = self.selection_table.item(row, 0)
            if item is None:
                continue
            stored_value = item.data(Qt.ItemDataRole.UserRole)
            stored_index = -1 if stored_value is None else int(stored_value)
            item.setCheckState(Qt.CheckState.Checked if stored_index in selected else Qt.CheckState.Unchecked)
        self.selection_table.blockSignals(False)
        self._update_selected_count()

    def _select_recommended_results(self) -> None:
        if self.recommended_only_checkbox.isChecked():
            indices = self._recommended_result_indices()
        else:
            indices = [int(self.selection_table.item(row, 0).data(Qt.ItemDataRole.UserRole)) for row in range(self.selection_table.rowCount())]
        self._set_checked_rows(indices)

    def _select_all_results(self) -> None:
        self._set_checked_rows([int(self.selection_table.item(row, 0).data(Qt.ItemDataRole.UserRole)) for row in range(self.selection_table.rowCount())])

    def _clear_result_selection(self) -> None:
        self._set_checked_rows([])

    def _selection_table_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() == 0:
            self._update_selected_count()

    def _update_selected_count(self) -> None:
        self.selected_count_value.setText(str(len(self._selected_result_indices())))

    def _is_open_shell_run(self) -> bool:
        return bool(
            self._run_data is not None
            and self._run_data.parsed_job is not None
            and self._run_data.parsed_job.orbitals is not None
            and self._run_data.parsed_job.orbitals.spin_mode.value == 'unrestricted'
        )

    def _update_local_virtual_spin_options(self) -> None:
        current_value = self.local_virtual_spin_combo.currentData()
        self.local_virtual_spin_combo.blockSignals(True)
        self.local_virtual_spin_combo.clear()
        if self._is_open_shell_run():
            self.local_virtual_spin_combo.addItem('Alpha', 'alpha')
            self.local_virtual_spin_combo.addItem('Beta', 'beta')
            target_value = current_value if current_value in {'alpha', 'beta'} else 'beta'
        else:
            self.local_virtual_spin_combo.addItem('Total', 'total')
            target_value = 'total'
        index = self.local_virtual_spin_combo.findData(target_value)
        self.local_virtual_spin_combo.setCurrentIndex(max(index, 0))
        self.local_virtual_spin_combo.blockSignals(False)

    def _parse_local_virtual_atoms(self, text: str) -> list[int]:
        raw_text = str(text).strip()
        if not raw_text:
            return []
        max_atom_index = self._run_data.parsed_job.molecule.n_atoms if self._run_data and self._run_data.parsed_job else None
        values: list[int] = []
        for token in raw_text.replace(',', ' ').split():
            normalized = token.strip().lower()
            if not normalized:
                continue
            if normalized == 'all':
                if max_atom_index is not None:
                    values.extend(range(1, max_atom_index + 1))
                continue
            if normalized.isdigit():
                values.append(int(normalized))
                continue
            if '-' in normalized:
                left, right = normalized.split('-', 1)
                if left.isdigit() and right.isdigit():
                    start = int(left)
                    stop = int(right)
                    if start > stop:
                        start, stop = stop, start
                    values.extend(range(start, stop + 1))
                    continue
            raise ValueError(f"Could not parse atom token '{token}'. Use values like 1 3-5 or all.")
        unique_values = sorted(set(values))
        if max_atom_index is not None:
            unique_values = [value for value in unique_values if 1 <= value <= max_atom_index]
        return unique_values

    def _local_virtual_request_label(self, request: LocalVirtualRequest) -> str:
        atom_label = f'Atom {request.atom_index}'
        if self._run_data is not None and self._run_data.parsed_job is not None:
            if 1 <= int(request.atom_index) <= self._run_data.parsed_job.molecule.n_atoms:
                atom = self._run_data.parsed_job.molecule.atoms[int(request.atom_index) - 1]
                atom_label = f'{atom.symbol}{int(request.atom_index)}'
        return f"{request.spin_label} | {atom_label} | {request.shell_label}"

    def _refresh_local_virtual_request_list(self) -> None:
        self.local_virtual_list.clear()
        for request in self._local_virtual_requests:
            item = QListWidgetItem(self._local_virtual_request_label(request))
            item.setData(Qt.ItemDataRole.UserRole, request)
            self.local_virtual_list.addItem(item)
        if self.local_virtual_list.count() > 0:
            self.local_virtual_list.setCurrentRow(0)
        self._sync_local_virtual_actions()

    def _sync_local_virtual_actions(self) -> None:
        has_selection = self.local_virtual_list.currentItem() is not None
        self.remove_local_virtual_button.setEnabled(has_selection)
        self.clear_local_virtual_button.setEnabled(self.local_virtual_list.count() > 0)

    def _serialize_local_virtual_requests(self) -> list[dict[str, object]]:
        return [
            {
                'atom_index': int(request.atom_index),
                'shell_label': str(request.shell_label),
                'spin_label': str(request.spin_label),
            }
            for request in self._local_virtual_requests
        ]

    def _add_local_virtual_requests(self) -> None:
        if self._run_data is None or self._run_data.parsed_job is None:
            self._show_error('Load a workflow-backed run before adding local virtual requests.')
            return
        try:
            atom_indices = self._parse_local_virtual_atoms(self.local_virtual_atoms_edit.text())
        except ValueError as exc:
            self._show_error(str(exc))
            return
        if not atom_indices:
            self._show_error('Choose at least one atom for the local virtual request.')
            return
        shell_label = self.local_virtual_shell_edit.text().strip()
        if not shell_label:
            self._show_error('Enter a shell label such as 3d or 2p.')
            return
        spin_label = str(self.local_virtual_spin_combo.currentData() or 'total')
        known = {(int(request.atom_index), str(request.shell_label).lower(), str(request.spin_label)) for request in self._local_virtual_requests}
        added = 0
        for atom_index in atom_indices:
            key = (int(atom_index), shell_label.lower(), spin_label)
            if key in known:
                continue
            self._local_virtual_requests.append(
                LocalVirtualRequest(atom_index=int(atom_index), shell_label=shell_label, spin_label=spin_label)
            )
            known.add(key)
            added += 1
        self._refresh_local_virtual_request_list()
        if added == 0:
            self.statusBar().showMessage('Those local virtual requests are already listed.')
        else:
            self.statusBar().showMessage(f'Added {added} local virtual request(s).')

    def _remove_selected_local_virtual_request(self) -> None:
        current_item = self.local_virtual_list.currentItem()
        if current_item is None:
            self._show_error('Select a local virtual request to remove.')
            return
        request = current_item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(request, LocalVirtualRequest):
            return
        self._local_virtual_requests = [existing for existing in self._local_virtual_requests if existing != request]
        self._refresh_local_virtual_request_list()
        self.statusBar().showMessage('Removed the selected local virtual request.')

    def _clear_local_virtual_requests(self) -> None:
        self._local_virtual_requests = []
        self._refresh_local_virtual_request_list()
        self.statusBar().showMessage('Cleared local virtual requests.')
    def _default_phase_pattern(self, center_count: int) -> list[int]:
        if center_count <= 1:
            return [1]
        if center_count == 2:
            return [1, -1]
        return [1 if index % 2 == 0 else -1 for index in range(center_count)]

    def _phase_symbol(self, value: int) -> str:
        if int(value) > 0:
            return '+'
        if int(value) < 0:
            return '-'
        return '0'

    def _format_phase_pattern(self, pattern: list[int]) -> str:
        return ' '.join(self._phase_symbol(value) for value in pattern)

    def _saved_phase_patterns_for_result(self, result_index: int, result: BondResult) -> list[list[int]]:
        stored = self._phase_patterns.get(result_index, [])
        return [list(pattern) for pattern in stored if len(pattern) == len(result.centers)]

    def _phase_draft_for_result(self, result_index: int, result: BondResult, *, persist: bool) -> list[int]:
        stored_draft = self._phase_drafts.get(result_index)
        if stored_draft is not None and len(stored_draft) == len(result.centers):
            return list(stored_draft)
        saved_patterns = self._saved_phase_patterns_for_result(result_index, result)
        if saved_patterns:
            draft = list(saved_patterns[0])
        else:
            draft = self._default_phase_pattern(len(result.centers))
        if persist:
            self._phase_drafts[result_index] = list(draft)
        return draft

    def _refresh_phase_pattern_list(self) -> None:
        previous_row = self.phase_pattern_list.currentRow()
        self.phase_pattern_list.blockSignals(True)
        self.phase_pattern_list.clear()
        current_result_index = self._current_phase_result_index()
        if current_result_index is not None and self._run_data is not None:
            result = self._run_data.results[current_result_index]
            for pattern_index, pattern in enumerate(self._saved_phase_patterns_for_result(current_result_index, result), start=1):
                item = QListWidgetItem(f'Pattern {pattern_index}: {self._format_phase_pattern(pattern)}')
                item.setData(Qt.ItemDataRole.UserRole, pattern_index - 1)
                self.phase_pattern_list.addItem(item)
        if self.phase_pattern_list.count() > 0:
            target_row = min(max(previous_row, 0), self.phase_pattern_list.count() - 1)
            self.phase_pattern_list.setCurrentRow(target_row)
        self.phase_pattern_list.blockSignals(False)
        self._sync_phase_pattern_actions()

    def _sync_phase_pattern_actions(self) -> None:
        has_result = self._current_phase_result_index() is not None and self._run_data is not None
        has_saved = self.phase_pattern_list.count() > 0
        has_selection = self.phase_pattern_list.currentItem() is not None
        self.save_phase_pattern_button.setEnabled(has_result)
        self.remove_phase_pattern_button.setEnabled(has_result and has_selection)
        self.clear_phase_patterns_button.setEnabled(has_result and has_saved)
        self.preview_phase_pattern_checkbox.setEnabled(has_result)
        current_index = self._current_phase_result_index()
        self.complement_patterns_button.setEnabled(
            self._run_data is not None and current_index is not None
            and len(self._run_data.results[current_index].centers) > 2 and not has_saved
        )

    def _selected_phase_patterns_for_build(self, selected_indices: list[int]) -> dict[int, list[list[int]]]:
        if self._run_data is None:
            return {}
        patterns: dict[int, list[list[int]]] = {}
        for result_index in selected_indices:
            result = self._run_data.results[result_index]
            saved_patterns = self._saved_phase_patterns_for_result(result_index, result)
            if saved_patterns:
                patterns[result_index] = [list(pattern) for pattern in saved_patterns]
                continue
            draft = self._phase_draft_for_result(result_index, result, persist=False)
            if len(result.centers) > 2:
                patterns[result_index] = [list(draft)]
            elif result_index in self._phase_drafts and len(result.centers) <= 2:
                patterns[result_index] = [list(draft)]
        return patterns

    def _build_active_space(self) -> None:
        if self._run_data is None or self._run_data.parsed_job is None:
            self._show_error('Load a completed workflow-backed run first.')
            return
        selected_indices = self._selected_result_indices()
        selected_results = self._checked_results()
        local_virtual_requests = list(self._local_virtual_requests)
        if not selected_results and not local_virtual_requests:
            self._show_error('Select at least one bond result or add at least one local virtual request.')
            return
        phase_patterns = self._selected_phase_patterns_for_build(selected_indices)
        try:
            result = orthogonalize_results(
                self._run_data.parsed_job,
                selected_results,
                mode=self.mode_combo.currentData(),
                phase_patterns=phase_patterns,
                source_indices=selected_indices,
                local_virtual_requests=local_virtual_requests,
            )
        except Exception as exc:
            self._show_error(f'Could not build the active space.\n\n{exc}')
            return
        self._active_space_result = result
        self._last_build_result_indices = list(selected_indices)
        self._last_build_phase_patterns = {key: [list(pattern) for pattern in values] for key, values in phase_patterns.items()}
        self._last_build_local_virtual_requests = self._serialize_local_virtual_requests()
        self._orbital_surface_cache.clear()
        self.molecule_canvas.clear_orbital_surface()
        self._populate_active_space(result)
        self.tabs.setCurrentWidget(self.bonding_table)
        if self.bonding_table.rowCount() > 0:
            self.bonding_table.selectRow(0)
            self._show_selected_bonding_orbital()
        if any(channel.diagnostics['multicenter_trials'] for channel in result.channels):
            self.statusBar().showMessage('Check retained virtual partners for each multicenter bond in Diagnostics.')
        else:
            self.statusBar().showMessage('Built the active space and its orbital complements.')
        rank_warnings = result.metadata.get('warnings', [])
        if isinstance(rank_warnings, list) and rank_warnings:
            details = '\n'.join(
                f"{entry.get('spin_label', '?')} / {entry.get('stage', '?')}: "
                f"rank {entry.get('output_rank', '?')} from {entry.get('input_count', '?')} inputs"
                for entry in rank_warnings
                if isinstance(entry, dict)
            )
            QMessageBox.warning(
                self,
                'Active-space rank warning',
                'Linear dependence removed one or more selected trial orbitals. '
                'Review the Diagnostics tab before using this active space.\n\n' + details,
            )

    def _populate_active_space(self, result: ActiveSpaceResult) -> None:
        bonding_rows: list[OrthogonalizedOrbital] = []
        antibonding_rows: list[OrthogonalizedOrbital] = []
        local_virtual_rows: list[OrthogonalizedOrbital] = []
        for channel in result.channels:
            bonding_rows.extend(channel.bonding_orbitals)
            antibonding_rows.extend(channel.antibonding_orbitals)
            local_virtual_rows.extend(channel.manual_virtual_orbitals)
        self._suspend_surface_updates = True
        try:
            self._populate_orthogonal_table(self.bonding_table, bonding_rows)
            self._populate_orthogonal_table(self.antibonding_table, antibonding_rows)
            self._populate_local_virtual_table(local_virtual_rows)
            self._populate_occupations_table(bonding_rows, antibonding_rows, local_virtual_rows)
        finally:
            self._suspend_surface_updates = False
        self.bonding_count_value.setText(str(len(bonding_rows)))
        self.antibonding_count_value.setText(str(len(antibonding_rows)))
        self.local_virtual_count_value.setText(str(len(local_virtual_rows)))
        self.mode_value.setText(result.mode.value)
        self.diagnostics_browser.setMarkdown(self._render_diagnostics(result))

    def _populate_orthogonal_table(self, table: QTableWidget, rows: list[OrthogonalizedOrbital]) -> None:
        table.setRowCount(len(rows))
        for row_index, orbital in enumerate(rows):
            labels = orbital.metadata.get('center_labels', []) if isinstance(orbital.metadata.get('center_labels', []), list) else []
            orthog_value = '-' if orbital.orthogonalized_occupation is None else f'{orbital.orthogonalized_occupation:.4f}'
            values = [
                orbital.label,
                ', '.join(labels) if labels else ', '.join(str(center) for center in orbital.centers),
                f'{orbital.reference_occupation:.4f}',
                orthog_value,
                f'{orbital.occupation:.4f}',
                '-' if orbital.reference_leakage is None else f'{orbital.reference_leakage:.3e}',
                '-' if orbital.orthogonalized_leakage is None else f'{orbital.orthogonalized_leakage:.3e}',
                '-' if orbital.projected_leakage is None else f'{orbital.projected_leakage:.3e}',
            ]
            for column_index, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, orbital)
                table.setItem(row_index, column_index, item)
        if rows:
            table.selectRow(0)

    def _populate_local_virtual_table(self, rows: list[OrthogonalizedOrbital]) -> None:
        self.local_virtual_table.setRowCount(len(rows))
        for row_index, orbital in enumerate(rows):
            values = [
                orbital.label,
                str(orbital.metadata.get('shell_label', '-')),
                orbital.spin_label,
                f'{orbital.reference_occupation:.4f}',
                '-' if orbital.orthogonalized_occupation is None else f'{orbital.orthogonalized_occupation:.4f}',
                f'{orbital.occupation:.4f}',
                '-' if orbital.reference_leakage is None else f'{orbital.reference_leakage:.3e}',
                '-' if orbital.orthogonalized_leakage is None else f'{orbital.orthogonalized_leakage:.3e}',
                '-' if orbital.projected_leakage is None else f'{orbital.projected_leakage:.3e}',
            ]
            for column_index, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, orbital)
                self.local_virtual_table.setItem(row_index, column_index, item)
        if rows:
            self.local_virtual_table.selectRow(0)

    def _populate_occupations_table(self, bonding_rows: list[OrthogonalizedOrbital], antibonding_rows: list[OrthogonalizedOrbital], local_virtual_rows: list[OrthogonalizedOrbital]) -> None:
        rows = [*bonding_rows, *antibonding_rows, *local_virtual_rows]
        self.occupations_table.setRowCount(len(rows))
        for row_index, orbital in enumerate(rows):
            labels = orbital.metadata.get('center_labels', []) if isinstance(orbital.metadata.get('center_labels', []), list) else []
            centers_text = ', '.join(labels) if labels else ', '.join(str(center) for center in orbital.centers)
            phase_pattern = orbital.metadata.get('phase_pattern', [])
            if isinstance(phase_pattern, list) and phase_pattern:
                phase_text = self._format_phase_pattern([int(value) for value in phase_pattern])
            else:
                phase_text = 'auto' if orbital.role == 'bonding' else '-'
            orthog_value = orbital.orthogonalized_occupation
            orthog_text = '-' if orthog_value is None else f'{orthog_value:.4f}'
            delta = 0.0 if orthog_value is None else orthog_value - orbital.reference_occupation
            values = [
                orbital.label,
                orbital.role,
                orbital.spin_label,
                str(orbital.source_result_index) if orbital.source_result_index is not None else '-',
                centers_text,
                f'{orbital.reference_occupation:.4f}',
                orthog_text,
                f'{orbital.occupation:.4f}',
                f'{delta:+.4f}',
                '-' if orbital.reference_leakage is None else f'{orbital.reference_leakage:.3e}',
                '-' if orbital.orthogonalized_leakage is None else f'{orbital.orthogonalized_leakage:.3e}',
                '-' if orbital.projected_leakage is None else f'{orbital.projected_leakage:.3e}',
                phase_text,
            ]
            for column_index, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, orbital)
                self.occupations_table.setItem(row_index, column_index, item)
        if rows:
            self.occupations_table.selectRow(0)

    def _render_diagnostics(self, result: ActiveSpaceResult) -> str:
        lines = ['# Orthogonalization Diagnostics', '', f'- Mode: `{result.mode.value}`']
        if result.metadata:
            lines.append(f"- Input bond count: `{result.metadata.get('input_bond_count', 0)}`")
            lines.append(f"- Supported 2c bonds: `{result.metadata.get('supported_two_center_bonds', 0)}`")
            lines.append(f"- Multicenter bonds: `{result.metadata.get('multicenter_bonds', 0)}`")
        lines.append('')
        for channel in result.channels:
            diagnostics = channel.diagnostics
            lines.append(f'## {channel.spin_label.capitalize()} channel')
            lines.append(f"- Selected bonds: `{diagnostics.get('selected_bond_count', 0)}`")
            lines.append(f"- Bonding orbitals: `{diagnostics.get('bonding_count', 0)}`")
            lines.append(f"- Antibonding orbitals: `{diagnostics.get('antibonding_count', 0)}`")
            lines.append(f"- Manual local virtuals: `{diagnostics.get('manual_virtual_count', 0)}`")
            lines.append(f"- Requested local virtuals: `{diagnostics.get('requested_local_virtual_count', 0)}`")
            lines.append(f"- Occupied complement orbitals: `{diagnostics.get('occupied_complement_count', 0)}`")
            lines.append(f"- Virtual complement orbitals: `{diagnostics.get('virtual_complement_count', 0)}`")
            lines.append(f"- Full exported orbitals: `{diagnostics.get('full_space_count', 0)}`")
            trials = diagnostics.get('multicenter_trials', [])
            if trials:
                lines.append('- **Multicenter virtual partners:**')
                for trial in trials:
                    lines.append(
                        f"  - Result `{trial['source_result_index']}` on {len(trial['centers'])} centers: "
                        f"{trial['retained_partners']} virtual partner(s) retained."
                    )
                lines.append('  - Check the total against the intended local orbital space. The default generates one trial per bond.')
            warnings = diagnostics.get('warnings', [])
            if warnings:
                lines.append('- **Rank warnings:**')
                for warning in warnings:
                    if not isinstance(warning, dict):
                        continue
                    lines.append(
                        f"  - `{warning.get('stage', 'unknown')}` retained rank "
                        f"`{warning.get('output_rank', '?')}` from `{warning.get('input_count', '?')}` inputs: "
                        f"{warning.get('message', '')}"
                    )
            skipped = diagnostics.get('skipped_bonds', [])
            if skipped:
                lines.append('- Skipped bonds:')
                for skipped_entry in skipped:
                    if not isinstance(skipped_entry, dict):
                        continue
                    extra = ''
                    pattern = skipped_entry.get('phase_pattern', [])
                    if isinstance(pattern, list) and pattern:
                        extra = f" (phase `{self._format_phase_pattern([int(value) for value in pattern])}`)"
                    lines.append(
                        f"  - result `{skipped_entry.get('source_result_index', '?')}`: "
                        f"`{skipped_entry.get('reason', 'unknown')}`{extra}"
                    )
            skipped_local_virtuals = diagnostics.get('skipped_local_virtuals', [])
            if skipped_local_virtuals:
                lines.append('- Skipped local virtuals:')
                for skipped_entry in skipped_local_virtuals:
                    if not isinstance(skipped_entry, dict):
                        continue
                    lines.append(
                        f"  - atom `{skipped_entry.get('atom_index', '?')}` shell `{skipped_entry.get('shell_label', '?')}`: "
                        f"`{skipped_entry.get('reason', 'unknown')}`"
                    )
            lines.append('')
        return '\n'.join(lines).strip()
    def _show_selected_bond(self) -> None:
        if self._run_data is None or self.selection_table.currentRow() < 0:
            return
        item = self.selection_table.item(self.selection_table.currentRow(), 0)
        if item is None:
            return
        result_index = item.data(Qt.ItemDataRole.UserRole)
        if result_index is None:
            return
        result = self._run_data.results[int(result_index)]
        centers_text = ', '.join(result.metadata.get('center_labels', [str(center) for center in result.centers]))
        if len(result.centers) <= 2:
            note = '2-center bonds use the automatic balanced antibond unless you save explicit phase patterns for them.'
        else:
            note = ('The default gives one trial per bond. Click the phase column to cycle + / - / 0, '
                    'then save each pattern needed for the local space.')
        self._set_selection_details(
            selection_type='bond_result',
            spin=result.spin_label,
            centers=centers_text,
            on_value=f'{result.occupancy:.4f}',
            note=note,
        )
        self._populate_phase_table(int(result_index), result)
        self._set_selected_surface_object(result)

    def _show_selected_bonding_orbital(self) -> None:
        self._show_selected_orthogonal_orbital(self.bonding_table, 'bonding_orbital')

    def _show_selected_antibonding_orbital(self) -> None:
        self._show_selected_orthogonal_orbital(self.antibonding_table, 'antibonding_orbital')

    def _show_selected_local_virtual_orbital(self) -> None:
        self._show_selected_orthogonal_orbital(self.local_virtual_table, 'local_virtual_orbital')

    def _show_selected_occupation_orbital(self) -> None:
        self._show_selected_orthogonal_orbital(self.occupations_table, 'occupation_row')

    def _show_selected_orthogonal_orbital(self, table: QTableWidget, selection_type: str) -> None:
        if table.currentRow() < 0:
            return
        item = table.item(table.currentRow(), 0)
        if item is None:
            return
        orbital = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(orbital, OrthogonalizedOrbital):
            return
        labels = orbital.metadata.get('center_labels', []) if isinstance(orbital.metadata.get('center_labels', []), list) else []
        centers_text = ', '.join(labels) if labels else ', '.join(str(center) for center in orbital.centers)
        orthog_text = '-' if orbital.orthogonalized_occupation is None else f'{orbital.orthogonalized_occupation:.4f}'
        note = (
            f'Ref {orbital.reference_occupation:.4f}; orthog {orthog_text}; projected {orbital.occupation:.4f}; '
            f'ref leak {("-" if orbital.reference_leakage is None else f"{orbital.reference_leakage:.3e}")}; '
            f'orthog leak {("-" if orbital.orthogonalized_leakage is None else f"{orbital.orthogonalized_leakage:.3e}")}; '
            f'projected leak {("-" if orbital.projected_leakage is None else f"{orbital.projected_leakage:.3e}")}'
        )
        self._set_selection_details(
            selection_type=selection_type,
            spin=orbital.spin_label,
            centers=centers_text,
            on_value=(f'{orthog_text} -> {orbital.occupation:.4f}' if orbital.orthogonalized_occupation is not None else f'{orbital.occupation:.4f}'),
            note=note,
        )
        self._highlight_centers(orbital.centers)
        self._set_selected_surface_object(orbital)

    def _populate_phase_table(self, result_index: int, result: BondResult) -> None:
        if self._run_data is None:
            return
        centers = [int(center) for center in result.centers]
        pattern = self._phase_draft_for_result(result_index, result, persist=True)
        self.phase_table.setRowCount(len(centers))
        for row_index, (center, phase_value) in enumerate(zip(centers, pattern)):
            atom = self._run_data.parsed_job.molecule.atoms[center - 1]
            atom_item = QTableWidgetItem(f'{atom.symbol}{center}')
            phase_item = QTableWidgetItem(self._phase_symbol(int(phase_value)))
            phase_item.setData(Qt.ItemDataRole.UserRole, row_index)
            self.phase_table.setItem(row_index, 0, atom_item)
            self.phase_table.setItem(row_index, 1, phase_item)
        self._refresh_phase_pattern_list()
        self._highlight_centers(centers, pattern)

    def _toggle_phase_cell(self, row: int, column: int) -> None:
        if column not in (0, 1) or self._run_data is None:
            return
        current_result_index = self._current_phase_result_index()
        if current_result_index is None:
            return
        result = self._run_data.results[current_result_index]
        pattern = self._phase_draft_for_result(current_result_index, result, persist=True)
        if not (0 <= row < len(pattern)):
            return
        if len(result.centers) > 2:
            next_values = {1: -1, -1: 0, 0: 1}
            pattern[row] = next_values.get(int(pattern[row]), 1)
        else:
            pattern[row] = -1 if int(pattern[row]) >= 0 else 1
        self._phase_drafts[current_result_index] = list(pattern)
        self._refresh_current_phase_table()
        self._refresh_phase_pattern_surface()

    def _alternate_phase_pattern(self) -> None:
        current_result_index = self._current_phase_result_index()
        if current_result_index is None or self._run_data is None:
            return
        result = self._run_data.results[current_result_index]
        self._phase_drafts[current_result_index] = self._default_phase_pattern(len(result.centers))
        self._refresh_current_phase_table()
        self._refresh_phase_pattern_surface()

    def _reset_phase_pattern(self) -> None:
        current_result_index = self._current_phase_result_index()
        if current_result_index is None or self._run_data is None:
            return
        result = self._run_data.results[current_result_index]
        self._phase_drafts[current_result_index] = self._default_phase_pattern(len(result.centers))
        self._refresh_current_phase_table()
        self._refresh_phase_pattern_surface()

    def _save_current_phase_pattern(self) -> None:
        current_result_index = self._current_phase_result_index()
        if current_result_index is None or self._run_data is None:
            self._show_error('Select a bond result before saving a phase pattern.')
            return
        result = self._run_data.results[current_result_index]
        pattern = self._phase_draft_for_result(current_result_index, result, persist=True)
        saved_patterns = self._saved_phase_patterns_for_result(current_result_index, result)
        if list(pattern) not in saved_patterns:
            saved_patterns.append(list(pattern))
        self._phase_patterns[current_result_index] = [list(saved) for saved in saved_patterns]
        self._refresh_phase_pattern_list()
        if self.phase_pattern_list.count() > 0:
            target_row = saved_patterns.index(list(pattern))
            self.phase_pattern_list.setCurrentRow(target_row)
        self.statusBar().showMessage('Saved the current phase pattern.')

    def _fill_complement_patterns(self) -> None:
        index = self._current_phase_result_index()
        if index is None or self._run_data is None:
            return
        bond = self._run_data.results[index]
        if len(bond.centers) <= 2 or self._saved_phase_patterns_for_result(index, bond):
            return
        patterns = single_bond_complement_patterns(len(bond.centers))
        self._phase_patterns[index] = patterns
        self._phase_drafts[index] = patterns[0].copy()
        self._refresh_current_phase_table()
        self._refresh_phase_pattern_list()
        self._refresh_phase_pattern_surface()
        self.statusBar().showMessage(f'Saved {len(patterns)} trials. Check the retained rank after building.')

    def _load_selected_saved_phase_pattern(self) -> None:
        current_result_index = self._current_phase_result_index()
        current_item = self.phase_pattern_list.currentItem()
        if current_result_index is None or self._run_data is None or current_item is None:
            self._sync_phase_pattern_actions()
            return
        pattern_row = current_item.data(Qt.ItemDataRole.UserRole)
        if pattern_row is None:
            self._sync_phase_pattern_actions()
            return
        result = self._run_data.results[current_result_index]
        saved_patterns = self._saved_phase_patterns_for_result(current_result_index, result)
        if 0 <= int(pattern_row) < len(saved_patterns):
            self._phase_drafts[current_result_index] = list(saved_patterns[int(pattern_row)])
            self._populate_phase_table(current_result_index, result)
            self._refresh_phase_pattern_surface()
        self._sync_phase_pattern_actions()

    def _remove_selected_phase_pattern(self) -> None:
        current_result_index = self._current_phase_result_index()
        current_item = self.phase_pattern_list.currentItem()
        if current_result_index is None or self._run_data is None or current_item is None:
            self._show_error('Select a saved phase pattern to remove.')
            return
        pattern_row = current_item.data(Qt.ItemDataRole.UserRole)
        if pattern_row is None:
            return
        result = self._run_data.results[current_result_index]
        saved_patterns = self._saved_phase_patterns_for_result(current_result_index, result)
        if 0 <= int(pattern_row) < len(saved_patterns):
            del saved_patterns[int(pattern_row)]
        if saved_patterns:
            self._phase_patterns[current_result_index] = [list(pattern) for pattern in saved_patterns]
        else:
            self._phase_patterns.pop(current_result_index, None)
        self._refresh_phase_pattern_list()
        self.statusBar().showMessage('Removed the selected saved phase pattern.')

    def _clear_saved_phase_patterns(self) -> None:
        current_result_index = self._current_phase_result_index()
        if current_result_index is None:
            self._show_error('Select a bond result before clearing saved phase patterns.')
            return
        self._phase_patterns.pop(current_result_index, None)
        self._refresh_phase_pattern_list()
        self.statusBar().showMessage('Cleared saved phase patterns for the selected bond.')

    def _current_phase_result_index(self) -> int | None:
        if self.selection_table.currentRow() < 0:
            return None
        item = self.selection_table.item(self.selection_table.currentRow(), 0)
        if item is None:
            return None
        stored = item.data(Qt.ItemDataRole.UserRole)
        return int(stored) if stored is not None else None

    def _refresh_current_phase_table(self) -> None:
        current_result_index = self._current_phase_result_index()
        if current_result_index is None or self._run_data is None:
            return
        self._populate_phase_table(current_result_index, self._run_data.results[current_result_index])

    def _highlight_centers(
        self,
        centers: tuple[int, ...] | list[int],
        phase_pattern: list[int] | None = None,
    ) -> None:
        if self._run_data is None or self._run_data.parsed_job is None:
            return
        normalized_centers = [int(center) for center in centers]
        phase_map = {
            center: int(phase)
            for center, phase in zip(normalized_centers, phase_pattern or [])
        }
        self.molecule_canvas.set_scene(
            self._run_data.parsed_job.molecule,
            None,
            normalized_centers,
            phase_map,
        )
        self._update_viewer_note()

    def _toggle_phase_pattern_preview(self, checked: bool) -> None:
        if checked:
            current_result_index = self._current_phase_result_index()
            if current_result_index is not None and self._run_data is not None:
                self._selected_surface_object = self._run_data.results[current_result_index]
                self.surface_stage_combo.setEnabled(False)
                if not self.visualize_orbital_checkbox.isChecked():
                    self.visualize_orbital_checkbox.setChecked(True)
                    return
        self._update_orbital_surface()

    def _refresh_phase_pattern_surface(self) -> None:
        if not self.preview_phase_pattern_checkbox.isChecked():
            return
        current_result_index = self._current_phase_result_index()
        if current_result_index is None or self._run_data is None:
            return
        self._selected_surface_object = self._run_data.results[current_result_index]
        self.surface_stage_combo.setEnabled(False)
        self._update_orbital_surface()

    def _set_selected_surface_object(self, selected: BondResult | OrthogonalizedOrbital | None) -> None:
        self._selected_surface_object = selected
        self.surface_stage_combo.setEnabled(isinstance(selected, OrthogonalizedOrbital))
        if not self._suspend_surface_updates:
            self._update_orbital_surface()

    def _surface_vector_for(
        self,
        selected: BondResult | OrthogonalizedOrbital,
    ) -> tuple[list[float], str]:
        if isinstance(selected, BondResult):
            if self.preview_phase_pattern_checkbox.isChecked() and self._run_data is not None:
                result_index = self._current_phase_result_index()
                if result_index is not None:
                    result = self._run_data.results[result_index]
                    pattern = self._phase_draft_for_result(result_index, result, persist=True)
                    _nao_coefficients, ao_coefficients, normalized_pattern, status = build_phase_pattern_preview(
                        self._run_data.parsed_job,
                        result,
                        pattern,
                    )
                    if not ao_coefficients:
                        reason = status.replace('_', ' ')
                        raise ValueError(f'The current phase pattern cannot form an antibonding trial: {reason}.')
                    return ao_coefficients, f'phase preview {self._format_phase_pattern(normalized_pattern)}'
            return list(selected.ao_coefficients), 'AdNDP reference'

        stage = str(self.surface_stage_combo.currentData() or 'projected')
        if stage == 'reference':
            return list(selected.reference_ao_coefficients), 'reference'
        if stage == 'orthogonalized':
            return list(selected.orthogonalized_ao_coefficients), 'orthogonalized'
        return list(selected.ao_coefficients), 'projected'

    @staticmethod
    def _orbital_surface_cache_key(
        selected: BondResult | OrthogonalizedOrbital,
        stage_label: str,
        centers: list[int],
        coefficients: list[float],
        contour_mode: str = 'relative_amplitude',
        contour_fraction: float = 0.12,
    ) -> tuple[str, str, str, float, tuple[int, ...], bytes]:
        coefficient_bytes = np.ascontiguousarray(coefficients, dtype=np.float64).tobytes()
        return (
            str(selected.spin_label),
            stage_label,
            str(contour_mode),
            round(float(contour_fraction), 6),
            tuple(int(center) for center in centers),
            coefficient_bytes,
        )

    def _surface_mode_changed(self, *_args) -> None:
        self._surface_percentages[self._surface_mode_key] = float(self.surface_percentage_spin.value())
        self._surface_mode_key = str(self.surface_mode_combo.currentData() or 'enclosed_density')
        self.surface_percentage_spin.blockSignals(True)
        self.surface_percentage_spin.setValue(self._surface_percentages[self._surface_mode_key])
        self.surface_percentage_spin.blockSignals(False)
        self._update_orbital_surface()

    def _surface_percentage_changed(self, value: float) -> None:
        self._surface_percentages[self._surface_mode_key] = float(value)
        self._update_orbital_surface()

    def _update_orbital_surface(self, *_args) -> None:
        self.molecule_canvas.clear_orbital_surface()
        if not self.visualize_orbital_checkbox.isChecked():
            self._viewer_surface_status = ''
            self._update_viewer_note()
            return
        if self._selected_surface_object is None or self._run_data is None:
            self._viewer_surface_status = 'Select a bond or active-space orbital to draw its isosurface.'
            self._update_viewer_note()
            return

        selected = self._selected_surface_object
        coefficients, stage_label = self._surface_vector_for(selected)
        if not coefficients:
            self._viewer_surface_status = f'The selected orbital has no {stage_label} AO vector.'
            self._update_viewer_note()
            return

        centers = list(selected.centers)
        if not centers:
            centers = list(range(1, self._run_data.parsed_job.molecule.n_atoms + 1))
        contour_mode = str(self.surface_mode_combo.currentData() or 'enclosed_density')
        contour_fraction = float(self.surface_percentage_spin.value()) / 100.0
        cache_key = self._orbital_surface_cache_key(
            selected,
            stage_label,
            centers,
            coefficients,
            contour_mode,
            contour_fraction,
        )
        cursor_set = False
        try:
            surface = self._orbital_surface_cache.get(cache_key)
            if surface is None:
                from adndp.gui.orbital_surface import build_orbital_surface

                QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
                cursor_set = True
                QApplication.processEvents()
                surface = build_orbital_surface(
                    self._run_data.parsed_job.molecule,
                    self._run_data.parsed_job.basis,
                    coefficients,
                    centers,
                    contour_mode=contour_mode,
                    relative_isovalue=contour_fraction,
                    enclosed_density_fraction=contour_fraction,
                )
                self._orbital_surface_cache[cache_key] = surface
            self.molecule_canvas.set_orbital_surface(surface)
            if surface.enclosed_density_fraction is not None:
                self._viewer_surface_status = (
                    f'{stage_label.capitalize()} isosurface: blue positive phase, rose negative phase, '
                    f'|psi|={surface.isovalue:.3g}; {100.0 * surface.enclosed_density_fraction:.1f}% '
                    f'density enclosed (target {100.0 * surface.target_density_fraction:.1f}%), '
                    f'grid norm={surface.integrated_density:.4f}.'
                )
            else:
                self._viewer_surface_status = (
                    f'{stage_label.capitalize()} isosurface: blue positive phase, rose negative phase, '
                    f'|psi|={surface.isovalue:.3g} ({100.0 * contour_fraction:.1f}% of maximum amplitude).'
                )
        except Exception as exc:
            self._viewer_surface_status = f'Orbital isosurface unavailable: {exc}'
            self.statusBar().showMessage(self._viewer_surface_status)
        finally:
            if cursor_set:
                QApplication.restoreOverrideCursor()
        self._update_viewer_note()

    def _update_viewer_note(self) -> None:
        text = (
            'Selected centers use orange cages; phase patterns use blue (+), rose (-), and gray (0) cages. '
            'Drag to rotate, use the mouse wheel to zoom, and right-drag to pan.'
        )
        if self._viewer_surface_status:
            text += ' ' + self._viewer_surface_status
        self.viewer_note.setText(text)

    def _set_selection_details(self, selection_type: str, spin: str, centers: str, on_value: str, note: str) -> None:
        self.selection_type_value.setText(selection_type)
        self.selection_spin_value.setText(spin)
        self.selection_centers_value.setText(centers)
        self.selection_on_value.setText(on_value)
        self.selection_note_value.setText(note)

    def _default_export_dir(self) -> Path:
        if self._run_data is None:
            return Path.cwd()
        return self._run_data.run_dir / 'active_space'

    def _export_molden(self) -> None:
        if self._run_data is None or self._active_space_result is None:
            self._show_error('Build an active space before exporting the Molden set.')
            return
        export_dir = self._default_export_dir()
        export_dir.mkdir(parents=True, exist_ok=True)
        selected_dir = QFileDialog.getExistingDirectory(
            self,
            'Export reference/orthogonalized/projected Moldens',
            str(export_dir),
        )
        if not selected_dir:
            return
        try:
            export_paths = export_active_space_molden_set(selected_dir, self._run_data, self._active_space_result)
        except Exception as exc:
            self._show_error(f'Could not export the Molden set.\n\n{exc}')
            return
        self.statusBar().showMessage(
            'Wrote Molden set to ' + ', '.join(f'{stage}={path.name}' for stage, path in export_paths.items()) + '.'
        )

    def _export_mkl(self) -> None:
        if self._run_data is None or self._active_space_result is None:
            self._show_error('Build an active space before exporting the MKL set.')
            return
        export_dir = self._default_export_dir()
        export_dir.mkdir(parents=True, exist_ok=True)
        selected_dir = QFileDialog.getExistingDirectory(
            self,
            'Export reference/orthogonalized/projected MKLs',
            str(export_dir),
        )
        if not selected_dir:
            return
        try:
            export_paths = export_active_space_mkl_set(selected_dir, self._run_data, self._active_space_result)
        except Exception as exc:
            self._show_error(f'Could not export the MKL set.\n\n{exc}')
            return
        self.statusBar().showMessage(
            'Wrote MKL set to ' + ', '.join(f'{stage}={path.name}' for stage, path in export_paths.items()) + '.'
        )

    def _export_bundle(self) -> None:
        if self._run_data is None or self._active_space_result is None:
            self._show_error('Build an active space before exporting the orbital bundle.')
            return
        export_dir = self._default_export_dir()
        export_dir.mkdir(parents=True, exist_ok=True)
        default_path = export_dir / 'active_space_orbitals.json'
        selected_path, _ = QFileDialog.getSaveFileName(
            self,
            'Export active-space orbital bundle',
            str(default_path),
            'JSON files (*.json);;All files (*.*)',
        )
        if not selected_path:
            return
        try:
            export_path = export_active_space_bundle(
                selected_path,
                self._run_data,
                self._active_space_result,
                selected_result_indices=self._last_build_result_indices,
                phase_patterns=self._last_build_phase_patterns,
                local_virtual_requests=self._last_build_local_virtual_requests,
            )
        except Exception as exc:
            self._show_error(f'Could not export the orbital bundle.\n\n{exc}')
            return
        self.statusBar().showMessage(f'Wrote orbital bundle to {export_path}.')

    def _show_error(self, message: str) -> None:
        QMessageBox.warning(self, 'AdNDP Active Space Builder', message)
