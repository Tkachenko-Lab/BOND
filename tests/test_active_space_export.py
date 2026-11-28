"""Tests for active-space export helpers."""

from __future__ import annotations

import json
import numpy as np
from pathlib import Path

import pytest

from adndp.api import orthogonalize_results
from adndp.core.basis import BasisPrimitive, BasisSetInfo, BasisShell
from adndp.core.density import DensityChannel, NboData
from adndp.core.enums import BackendKind, SpinMode
from adndp.core.molecule import Atom, Molecule
from adndp.core.orbitals import OrbitalChannel, OrbitalSet
from adndp.core.results import ParsedJob
from adndp.methods.orthogonalization import LocalVirtualRequest
from adndp.config.defaults import default_analysis_config
from adndp.services.active_space_export import (
    export_active_space_bundle,
    export_active_space_mkl_set,
    export_active_space_molden,
    export_active_space_molden_set,
)
from adndp.services.active_space_io import ActiveSpaceRunData
from adndp.services.run_analysis import run_analysis


def _synthetic_local_virtual_case() -> ParsedJob:
    return ParsedJob(
        source_path='synthetic_local_virtual_export',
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


def test_active_space_export_writes_projected_bundle_and_molden(orca_closed_path: Path, tmp_path: Path):
    output_dir = tmp_path / 'active_space_export_run'
    bundle = run_analysis(orca_closed_path, default_analysis_config(output_dir=str(output_dir)))

    selected_indices = [
        index
        for index, result in enumerate(bundle.results)
        if result.metadata.get('localization_class') == 'valence' and len(result.centers) == 2
    ][:2]
    assert selected_indices

    active_result = orthogonalize_results(
        bundle.parsed_job,
        [bundle.results[index] for index in selected_indices],
        source_indices=selected_indices,
    )
    run_data = ActiveSpaceRunData(
        run_dir=output_dir,
        results_path=output_dir / 'results.json',
        input_path=orca_closed_path,
        parsed_job=bundle.parsed_job,
        results=bundle.results,
        summary=bundle.summary,
    )

    bundle_path = export_active_space_bundle(
        tmp_path / 'active_space_orbitals.json',
        run_data,
        active_result,
        selected_result_indices=selected_indices,
        phase_patterns={3: [[1, -1, 0], [1, 0, -1]]},
    )
    molden_path = export_active_space_molden(tmp_path / 'projected_orbitals.molden', run_data, active_result)
    molden_set = export_active_space_molden_set(tmp_path / 'molden_set', run_data, active_result)
    mkl_set = export_active_space_mkl_set(tmp_path / 'mkl_set', run_data, active_result)

    payload = json.loads(bundle_path.read_text(encoding='utf-8'))
    assert payload['version'] == 7
    assert payload['molecule']['atoms']
    assert payload['basis']['n_basis'] == bundle.parsed_job.basis.n_basis
    assert payload['basis']['nao_to_ao_coefficient_matrix']
    assert payload['basis']['ao_overlap_matrix']
    assert payload['basis']['coefficient_convention']['matrix_layout'] == 'rows_are_basis_functions_columns_are_orbitals'
    assert payload['electrons']['total_electrons'] is not None
    overlap = np.array(payload['basis']['ao_overlap_matrix'], dtype=float)
    for exported_channel in payload['channels']:
        coefficients = np.array(exported_channel['ao_coefficient_matrix'], dtype=float)
        assert coefficients.T @ overlap @ coefficients == pytest.approx(np.eye(coefficients.shape[1]), abs=1e-10)
    assert payload['format'] == 'projected_active_space_orbitals'
    assert payload['selected_result_indices'] == selected_indices
    assert payload['phase_patterns'] == {'3': [[1, -1, 0], [1, 0, -1]]}
    assert payload['local_virtual_requests'] == []
    assert payload['basis_size'] == bundle.parsed_job.basis.n_basis
    assert payload['channels']
    channel = payload['channels'][0]
    assert channel['orbital_count'] == bundle.parsed_job.basis.n_basis
    assert len(channel['occupations']) == channel['orbital_count']
    assert len(channel['roles']) == channel['orbital_count']
    assert len(channel['labels']) == channel['orbital_count']
    assert len(channel['orbitals']) == channel['orbital_count']
    assert len(channel['ao_coefficient_matrix']) == bundle.parsed_job.basis.n_basis
    assert len(channel['nao_coefficient_matrix']) == bundle.parsed_job.basis.n_basis
    assert 'reference_occupation' not in channel['orbitals'][0]
    assert 'reference_leakage' in channel['orbitals'][0]
    assert 'orthogonalized_leakage' in channel['orbitals'][0]
    assert 'projected_leakage' in channel['orbitals'][0]

    complement_orbital = next(orbital for orbital in channel['orbitals'] if orbital['role'] in {'occupied_complement', 'virtual_complement'})
    assert complement_orbital['fully_delocalized'] is True
    assert complement_orbital['centers'] == list(range(1, bundle.parsed_job.molecule.n_atoms + 1))
    assert len(complement_orbital['center_labels']) == bundle.parsed_job.molecule.n_atoms

    bonding_orbital = next(orbital for orbital in channel['orbitals'] if orbital['role'] == 'bonding')
    assert bonding_orbital['fully_delocalized'] is False
    assert len(bonding_orbital['centers']) == 2

    molden_text = molden_path.read_text(encoding='utf-8')
    assert '[Molden Format]' in molden_text
    assert '[MO]' in molden_text
    assert set(molden_set) == {'reference', 'orthogonalized', 'projected'}
    assert all(path.exists() for path in molden_set.values())
    assert set(mkl_set) == {'reference', 'orthogonalized', 'projected'}
    assert all(path.exists() for path in mkl_set.values())
    assert '$MKL' in mkl_set['projected'].read_text(encoding='utf-8')


def test_active_space_export_includes_manual_virtuals_in_projected_bundle(tmp_path: Path):
    parsed = _synthetic_local_virtual_case()
    active_result = orthogonalize_results(
        parsed,
        [],
        local_virtual_requests=[LocalVirtualRequest(atom_index=1, shell_label='3d', spin_label='total')],
    )
    run_data = ActiveSpaceRunData(
        run_dir=tmp_path,
        results_path=tmp_path / 'results.json',
        parsed_job=parsed,
        results=[],
        summary={},
    )

    bundle_path = export_active_space_bundle(
        tmp_path / 'local_virtual_active_space_orbitals.json',
        run_data,
        active_result,
        selected_result_indices=[],
        phase_patterns={},
        local_virtual_requests=[{'atom_index': 1, 'shell_label': '3d', 'spin_label': 'total'}],
    )

    payload = json.loads(bundle_path.read_text(encoding='utf-8'))
    assert payload['version'] == 7
    assert payload['local_virtual_requests'] == [{'atom_index': 1, 'shell_label': '3d', 'spin_label': 'total'}]
    channel = payload['channels'][0]
    assert channel['diagnostics']['manual_virtual_count'] == 2
    manual_virtuals = [orbital for orbital in channel['orbitals'] if orbital['role'] == 'manual_virtual']
    assert len(manual_virtuals) == 2
    assert all(orbital['centers'] == [1] for orbital in manual_virtuals)
