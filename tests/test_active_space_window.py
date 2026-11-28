"""GUI tests for the active-space builder."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from PySide6.QtCore import Qt

from adndp.config.defaults import default_analysis_config
from adndp.core.basis import BasisPrimitive, BasisSetInfo, BasisShell
from adndp.core.density import DensityChannel, NboData
from adndp.core.enums import BackendKind, SpinMode
from adndp.core.molecule import Atom, Molecule
from adndp.core.orbitals import OrbitalChannel, OrbitalSet
from adndp.core.results import BondResult, ParsedJob
from adndp.gui.active_space_window import ActiveSpaceWindow
from adndp.methods.orthogonalization import OrthogonalizedOrbital
from adndp.services.active_space_io import ActiveSpaceRunData
from adndp.services.project_io import write_text
from adndp.services.run_analysis import run_analysis


def _prepare_workflow_backed_run(input_path: Path, output_dir: Path) -> Path:
    run_analysis(input_path, default_analysis_config(output_dir=str(output_dir)))
    workflow_payload = {
        'version': 1,
        'input_path': str(input_path),
        'output_dir': str(output_dir),
        'gui_state': {
            'run_mode': 'research',
            'search_mode': 'ld',
            'max_centers': 6,
            'min_on': 1.8,
            'per_center_on': '',
            'distance_cutoffs': '',
            'advanced_thresholds': False,
            'core_on': 1.98,
            'direct_on': 1.8,
            'exports': {
                'write_report': True,
                'write_json': True,
                'write_csv': True,
                'write_molden': True,
                'write_mkl': False,
            },
        },
        'actions': [],
    }
    workflow_path = output_dir / 'workflow.json'
    write_text(workflow_path, json.dumps(workflow_payload, indent=2) + '\n')
    return workflow_path


def _synthetic_local_virtual_run_data(tmp_path: Path) -> ActiveSpaceRunData:
    parsed = ParsedJob(
        source_path='synthetic_local_virtual_window',
        backend=BackendKind.GAUSSIAN_NBO,
        molecule=Molecule(
            atoms=[
                Atom(index=1, symbol='Mn', x=0.0, y=0.0, z=0.0),
                Atom(index=2, symbol='O', x=1.7, y=0.0, z=0.0),
            ],
            distances=[[0.0, 1.7], [1.7, 0.0]],
        ),
        basis=BasisSetInfo(
            n_basis=4,
            basis_per_atom=[2, 2],
            ao_labels=['Mn1_d1', 'Mn1_d2', 'O2_p1', 'O2_p2'],
            nao_labels=['Mn1 (3d)', 'Mn1 (3d)', 'O2 (2p)', 'O2 (2p)'],
            shells=[
                BasisShell(atom_index=0, angular_momentum='d', primitives=[BasisPrimitive(1.0, 1.0)]),
                BasisShell(atom_index=0, angular_momentum='d', primitives=[BasisPrimitive(0.5, 1.0)]),
                BasisShell(atom_index=1, angular_momentum='p', primitives=[BasisPrimitive(1.0, 1.0)]),
                BasisShell(atom_index=1, angular_momentum='p', primitives=[BasisPrimitive(0.5, 1.0)]),
            ],
        ),
        orbitals=OrbitalSet(
            spin_mode=SpinMode.RESTRICTED,
            restricted=OrbitalChannel(
                labels=['1', '2', '3', '4'],
                energies=[0.4, 0.6, -1.2, -0.8],
                occupations=[0.0, 0.0, 2.0, 2.0],
                coefficients=np.eye(4).tolist(),
            ),
        ),
        nbo=NboData(
            nao_labels=['Mn1 (3d)', 'Mn1 (3d)', 'O2 (2p)', 'O2 (2p)'],
            ao_to_nao=np.eye(4).tolist(),
            total_density=DensityChannel(matrix=np.diag([0.0, 0.0, 2.0, 2.0]).tolist()),
            population_summary={'Core': 0.0, 'Valence': 4.0},
        ),
    )
    return ActiveSpaceRunData(
        run_dir=tmp_path / 'synthetic_active_space_run',
        results_path=tmp_path / 'synthetic_active_space_run' / 'results.json',
        input_path=None,
        parsed_job=parsed,
        results=[],
        workflow={},
        results_payload={},
        summary={},
    )


def _synthetic_multicenter_run_data(tmp_path: Path) -> ActiveSpaceRunData:
    symmetric = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=float) / np.sqrt(3.0)
    aux_occ_one = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    aux_occ_two = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=float)
    virt_one = np.array([1.0, 0.0, -1.0, 0.0, 0.0, 0.0], dtype=float) / np.sqrt(2.0)
    virt_two = np.array([1.0, 0.0, 1.0, 0.0, -2.0, 0.0], dtype=float) / np.sqrt(6.0)
    virt_three = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=float)

    parsed = ParsedJob(
        source_path='synthetic_multicenter_window',
        backend=BackendKind.GAUSSIAN_NBO,
        molecule=Molecule(
            atoms=[
                Atom(index=1, symbol='C', x=0.0, y=0.0, z=0.0),
                Atom(index=2, symbol='N', x=1.0, y=0.0, z=0.0),
                Atom(index=3, symbol='O', x=2.0, y=0.0, z=0.0),
            ],
            distances=[[0.0, 1.0, 2.0], [1.0, 0.0, 1.0], [2.0, 1.0, 0.0]],
        ),
        basis=BasisSetInfo(
            n_basis=6,
            basis_per_atom=[2, 2, 2],
            ao_labels=['C1_h1', 'C1_h2', 'N2_h1', 'N2_h2', 'O3_h1', 'O3_h2'],
            nao_labels=['C1_h1', 'C1_h2', 'N2_h1', 'N2_h2', 'O3_h1', 'O3_h2'],
        ),
        orbitals=OrbitalSet(
            spin_mode=SpinMode.RESTRICTED,
            restricted=OrbitalChannel(
                labels=['1', '2', '3', '4', '5', '6'],
                energies=[-1.1, -0.7, -0.6, 0.2, 0.5, 0.8],
                occupations=[2.0, 2.0, 2.0, 0.0, 0.0, 0.0],
                coefficients=np.column_stack([symmetric, aux_occ_one, aux_occ_two, virt_one, virt_two, virt_three]).tolist(),
            ),
        ),
        nbo=NboData(
            nao_labels=['C1_h1', 'C1_h2', 'N2_h1', 'N2_h2', 'O3_h1', 'O3_h2'],
            ao_to_nao=np.eye(6).tolist(),
            total_density=DensityChannel(
                matrix=(
                    2.0 * np.outer(symmetric, symmetric)
                    + 2.0 * np.outer(aux_occ_one, aux_occ_one)
                    + 2.0 * np.outer(aux_occ_two, aux_occ_two)
                ).tolist()
            ),
            population_summary={'Core': 0.0, 'Valence': 6.0},
        ),
    )
    result = BondResult(
        centers=(1, 2, 3),
        occupancy=2.0,
        spin_label='total',
        nao_coefficients=symmetric.tolist(),
        metadata={'center_labels': ['C1', 'N2', 'O3'], 'rank': 1, 'localization_class': 'valence'},
    )
    return ActiveSpaceRunData(
        run_dir=tmp_path / 'synthetic_multicenter_run',
        results_path=tmp_path / 'synthetic_multicenter_run' / 'results.json',
        input_path=None,
        parsed_job=parsed,
        results=[result],
        workflow={},
        results_payload={},
        summary={},
    )




def test_active_space_window_loads_workflow_backed_run(qapp, orca_closed_path, tmp_path: Path):
    workflow_path = _prepare_workflow_backed_run(orca_closed_path, tmp_path / 'active_space_run')

    window = ActiveSpaceWindow(initial_path=str(workflow_path))
    qapp.processEvents()

    assert window._run_data is not None
    assert window.results_count_value.text() == str(len(window._run_data.results))
    assert window.selection_table.rowCount() == len(window._run_data.results)
    assert int(window.selected_count_value.text()) >= 1
    assert 'Workflow Replay Summary' in window.workflow_browser.toPlainText()
    assert window.export_molden_button.text() == 'Export Molden Set'
    assert window.export_mkl_button.text() == 'Export MKL Set'
    assert window.export_bundle_button.text() == 'Export Orbital Bundle'
    assert window.visualize_orbital_checkbox.isChecked() is False
    assert window.preview_phase_pattern_checkbox.isChecked() is False
    assert window.surface_stage_combo.currentData() == 'projected'
    assert window.surface_mode_combo.currentData() == 'enclosed_density'
    assert window.surface_mode_combo.currentText() == 'Percentage of enclosed density'
    assert window.surface_percentage_spin.minimum() == 1.0
    assert window.surface_percentage_spin.maximum() == 99.0
    assert window.surface_percentage_spin.value() == 90.0
    window.close()


def test_active_space_surface_stage_selects_the_matching_ao_vector(qapp):
    window = ActiveSpaceWindow()
    orbital = OrthogonalizedOrbital(
        label='test orbital',
        role='bonding',
        spin_label='total',
        reference_ao_coefficients=[1.0, 0.0],
        orthogonalized_ao_coefficients=[0.0, 1.0],
        ao_coefficients=[0.5, 0.5],
    )

    coefficients, stage = window._surface_vector_for(orbital)
    assert coefficients == [0.5, 0.5]
    assert stage == 'projected'

    window.surface_stage_combo.setCurrentIndex(window.surface_stage_combo.findData('reference'))
    coefficients, stage = window._surface_vector_for(orbital)
    assert coefficients == [1.0, 0.0]
    assert stage == 'reference'

    window.surface_stage_combo.setCurrentIndex(window.surface_stage_combo.findData('orthogonalized'))
    coefficients, stage = window._surface_vector_for(orbital)
    assert coefficients == [0.0, 1.0]
    assert stage == 'orthogonalized'

    bond = BondResult(ao_coefficients=[0.25, -0.25])
    coefficients, stage = window._surface_vector_for(bond)
    assert coefficients == [0.25, -0.25]
    assert stage == 'AdNDP reference'
    window.close()


def test_active_space_window_builds_bonding_antibonding_and_occupation_rows(qapp, orca_closed_path, tmp_path: Path):
    workflow_path = _prepare_workflow_backed_run(orca_closed_path, tmp_path / 'active_space_build_run')

    window = ActiveSpaceWindow(initial_path=str(workflow_path))
    qapp.processEvents()
    window._build_active_space()
    qapp.processEvents()

    assert window._active_space_result is not None
    assert window.bonding_table.rowCount() >= 1
    assert window.antibonding_table.rowCount() >= 1
    assert window.occupations_table.rowCount() == window.bonding_table.rowCount() + window.antibonding_table.rowCount()
    assert window.bonding_table.columnCount() == 8
    assert window.antibonding_table.columnCount() == 8
    assert window.occupations_table.columnCount() == 13
    assert window.bonding_table.horizontalHeaderItem(5).text() == 'Ref leak'
    assert window.bonding_table.horizontalHeaderItem(6).text() == 'Orthog leak'
    assert window.bonding_table.horizontalHeaderItem(7).text() == 'Projected leak'
    assert window.mode_value.text() == 'lowdin'
    assert 'Orthogonalization Diagnostics' in window.diagnostics_browser.toPlainText()
    window.close()


def test_active_space_window_select_all_includes_first_row(qapp, orca_closed_path, tmp_path: Path):
    workflow_path = _prepare_workflow_backed_run(orca_closed_path, tmp_path / 'active_space_select_all_run')

    window = ActiveSpaceWindow(initial_path=str(workflow_path))
    qapp.processEvents()
    window._clear_result_selection()
    window._select_all_results()
    qapp.processEvents()

    assert window.selection_table.item(0, 0).checkState().value == 2
    assert int(window.selected_count_value.text()) == window.selection_table.rowCount()
    window.close()


def test_active_space_window_saves_multiple_multicenter_phase_patterns_with_omit(qapp, tmp_path: Path):
    window = ActiveSpaceWindow()
    run_data = _synthetic_multicenter_run_data(tmp_path)
    window._run_data = run_data
    window._update_local_virtual_spin_options()
    window._refresh_local_virtual_request_list()
    window._populate_run_summary(run_data)
    window._populate_selection_table(run_data.results)
    window._populate_workflow(run_data)
    window._clear_active_space_outputs()
    window.molecule_canvas.set_scene(run_data.parsed_job.molecule, None)
    window.selection_table.selectRow(0)
    window.selection_table.item(0, 0).setCheckState(Qt.CheckState.Checked)
    window._show_selected_bond()
    assert window.molecule_canvas._highlight_phases == {1: 1, 2: -1, 3: 1}

    window._toggle_phase_cell(2, 1)
    window._toggle_phase_cell(2, 1)
    qapp.processEvents()
    assert window.phase_table.item(2, 1).text() == '0'
    assert window.molecule_canvas._highlight_phases == {1: 1, 2: -1, 3: 0}
    window.preview_phase_pattern_checkbox.setChecked(True)
    coefficients, stage = window._surface_vector_for(run_data.results[0])
    assert coefficients
    assert stage == 'phase preview + - 0'
    window._save_current_phase_pattern()

    window._reset_phase_pattern()
    window._toggle_phase_cell(1, 1)
    window._toggle_phase_cell(2, 1)
    qapp.processEvents()
    assert window.phase_table.item(1, 1).text() == '0'
    window._save_current_phase_pattern()

    assert window.phase_pattern_list.count() == 2

    window._build_active_space()
    qapp.processEvents()

    assert window._active_space_result is not None
    assert window.antibonding_table.rowCount() == 2
    phases = [window.occupations_table.item(row, 12).text() for row in range(window.occupations_table.rowCount()) if window.occupations_table.item(row, 1).text() == 'antibonding']
    assert phases == ['+ - 0', '+ 0 -']
    window.close()


def test_active_space_window_builds_local_virtuals_without_selected_bonds(qapp, tmp_path: Path):
    window = ActiveSpaceWindow()
    run_data = _synthetic_local_virtual_run_data(tmp_path)
    window._run_data = run_data
    window._update_local_virtual_spin_options()
    window._refresh_local_virtual_request_list()
    window._populate_run_summary(run_data)
    window._populate_selection_table(run_data.results)
    window._populate_workflow(run_data)
    window._clear_active_space_outputs()
    window.molecule_canvas.set_scene(run_data.parsed_job.molecule, None)

    window.local_virtual_atoms_edit.setText('1')
    window.local_virtual_shell_edit.setText('3d')
    window._add_local_virtual_requests()
    qapp.processEvents()

    assert window.local_virtual_list.count() == 1

    window._build_active_space()
    qapp.processEvents()

    assert window._active_space_result is not None
    assert window.local_virtual_table.rowCount() == 2
    assert window.occupations_table.rowCount() == 2
    assert window.local_virtual_count_value.text() == '2'
    assert 'Manual local virtuals' in window.diagnostics_browser.toPlainText()
    window.close()
