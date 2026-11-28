"""Tests for the orthogonalization backend."""

from __future__ import annotations

import numpy as np
import pytest

from adndp.api import orthogonalize_bundle, orthogonalize_results
from adndp.config.defaults import default_analysis_config
from adndp.core.basis import BasisPrimitive, BasisSetInfo, BasisShell
from adndp.core.density import DensityChannel, NboData
from adndp.core.enums import BackendKind, OrthogonalizationMode, SpinMode
from adndp.core.molecule import Atom, Molecule
from adndp.core.orbitals import OrbitalChannel, OrbitalSet
from adndp.core.results import BondResult, ParsedJob
from adndp.methods.adndp import AdNDPMethod
from adndp.methods.orthogonalization import (
    LocalVirtualRequest,
    build_active_space_from_bonds,
    build_phase_pattern_preview,
)
from adndp.parsers.orca_nbo import OrcaNboParser


def _synthetic_active_space_case() -> tuple[ParsedJob, list[BondResult]]:
    root_half = 1.0 / np.sqrt(2.0)
    bonding_one = [root_half, 0.0, root_half, 0.0]
    bonding_two = [0.0, root_half, 0.0, root_half]
    antibond_one = [root_half, 0.0, -root_half, 0.0]
    antibond_two = [0.0, root_half, 0.0, -root_half]

    coefficients = [
        [bonding_one[0], bonding_two[0], antibond_one[0], antibond_two[0]],
        [bonding_one[1], bonding_two[1], antibond_one[1], antibond_two[1]],
        [bonding_one[2], bonding_two[2], antibond_one[2], antibond_two[2]],
        [bonding_one[3], bonding_two[3], antibond_one[3], antibond_two[3]],
    ]
    total_density = [
        [1.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 1.0],
        [1.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 1.0],
    ]

    parsed = ParsedJob(
        source_path='synthetic_active_space',
        backend=BackendKind.GAUSSIAN_NBO,
        molecule=Molecule(
            atoms=[
                Atom(index=1, symbol='C', x=0.0, y=0.0, z=0.0),
                Atom(index=2, symbol='O', x=1.0, y=0.0, z=0.0),
            ],
            distances=[
                [0.0, 1.0],
                [1.0, 0.0],
            ],
        ),
        basis=BasisSetInfo(
            n_basis=4,
            basis_per_atom=[2, 2],
            ao_labels=['C1_s1', 'C1_s2', 'O2_s1', 'O2_s2'],
            nao_labels=['C1_s1', 'C1_s2', 'O2_s1', 'O2_s2'],
            shells=[
                BasisShell(atom_index=0, angular_momentum='s', primitives=[BasisPrimitive(1.0, 1.0)]),
                BasisShell(atom_index=0, angular_momentum='s', primitives=[BasisPrimitive(0.5, 1.0)]),
                BasisShell(atom_index=1, angular_momentum='s', primitives=[BasisPrimitive(1.0, 1.0)]),
                BasisShell(atom_index=1, angular_momentum='s', primitives=[BasisPrimitive(0.5, 1.0)]),
            ],
        ),
        orbitals=OrbitalSet(
            spin_mode=SpinMode.RESTRICTED,
            restricted=OrbitalChannel(
                labels=['1', '2', '3', '4'],
                energies=[-1.0, -0.8, 0.4, 0.7],
                occupations=[2.0, 2.0, 0.0, 0.0],
                coefficients=coefficients,
            ),
        ),
        nbo=NboData(
            nao_labels=['C1_s1', 'C1_s2', 'O2_s1', 'O2_s2'],
            ao_to_nao=np.eye(4).tolist(),
            total_density=DensityChannel(matrix=total_density),
            population_summary={'Core': 0.0, 'Valence': 4.0},
        ),
    )
    bonds = [
        BondResult(
            centers=(1, 2),
            occupancy=2.0,
            spin_label='total',
            nao_coefficients=bonding_one,
            metadata={'center_labels': ['C1', 'O2']},
        ),
        BondResult(
            centers=(1, 2),
            occupancy=2.0,
            spin_label='total',
            nao_coefficients=bonding_two,
            metadata={'center_labels': ['C1', 'O2']},
        ),
    ]
    return parsed, bonds


def _synthetic_multicenter_case() -> tuple[ParsedJob, list[BondResult]]:
    symmetric = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=float) / np.sqrt(3.0)
    aux_occ_one = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    aux_occ_two = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=float)
    virt_one = np.array([1.0, 0.0, -1.0, 0.0, 0.0, 0.0], dtype=float) / np.sqrt(2.0)
    virt_two = np.array([1.0, 0.0, 1.0, 0.0, -2.0, 0.0], dtype=float) / np.sqrt(6.0)
    virt_three = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=float)

    orbitals = [symmetric, aux_occ_one, aux_occ_two, virt_one, virt_two, virt_three]
    coefficients = np.column_stack(orbitals).tolist()
    density = (2.0 * np.outer(symmetric, symmetric) + 2.0 * np.outer(aux_occ_one, aux_occ_one) + 2.0 * np.outer(aux_occ_two, aux_occ_two)).tolist()

    parsed = ParsedJob(
        source_path='synthetic_multicenter',
        backend=BackendKind.GAUSSIAN_NBO,
        molecule=Molecule(
            atoms=[
                Atom(index=1, symbol='C', x=0.0, y=0.0, z=0.0),
                Atom(index=2, symbol='N', x=1.0, y=0.0, z=0.0),
                Atom(index=3, symbol='O', x=2.0, y=0.0, z=0.0),
            ],
            distances=[
                [0.0, 1.0, 2.0],
                [1.0, 0.0, 1.0],
                [2.0, 1.0, 0.0],
            ],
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
                coefficients=coefficients,
            ),
        ),
        nbo=NboData(
            nao_labels=['C1_h1', 'C1_h2', 'N2_h1', 'N2_h2', 'O3_h1', 'O3_h2'],
            ao_to_nao=np.eye(6).tolist(),
            total_density=DensityChannel(matrix=density),
            population_summary={'Core': 0.0, 'Valence': 6.0},
        ),
    )
    bonds = [
        BondResult(
            centers=(1, 2, 3),
            occupancy=2.0,
            spin_label='total',
            nao_coefficients=symmetric.tolist(),
            metadata={'center_labels': ['C1', 'N2', 'O3']},
        )
    ]
    return parsed, bonds


def _synthetic_four_center_dependent_phase_case() -> tuple[ParsedJob, list[BondResult]]:
    bonding = np.array([1.0, 1.0, 1.0, 1.0], dtype=float) / 2.0
    virt_one = np.array([1.0, -1.0, 1.0, -1.0], dtype=float) / 2.0
    virt_two = np.array([1.0, 1.0, -1.0, -1.0], dtype=float) / 2.0
    virt_three = np.array([1.0, -1.0, -1.0, 1.0], dtype=float) / 2.0

    parsed = ParsedJob(
        source_path='synthetic_four_center_dependent_phase',
        backend=BackendKind.GAUSSIAN_NBO,
        molecule=Molecule(
            atoms=[
                Atom(index=1, symbol='C', x=0.0, y=0.0, z=0.0),
                Atom(index=2, symbol='C', x=1.0, y=0.0, z=0.0),
                Atom(index=3, symbol='C', x=2.0, y=0.0, z=0.0),
                Atom(index=4, symbol='C', x=3.0, y=0.0, z=0.0),
            ],
            distances=[
                [0.0, 1.0, 2.0, 3.0],
                [1.0, 0.0, 1.0, 2.0],
                [2.0, 1.0, 0.0, 1.0],
                [3.0, 2.0, 1.0, 0.0],
            ],
        ),
        basis=BasisSetInfo(
            n_basis=4,
            basis_per_atom=[1, 1, 1, 1],
            ao_labels=['C1_h', 'C2_h', 'C3_h', 'C4_h'],
            nao_labels=['C1_h', 'C2_h', 'C3_h', 'C4_h'],
        ),
        orbitals=OrbitalSet(
            spin_mode=SpinMode.RESTRICTED,
            restricted=OrbitalChannel(
                labels=['1', '2', '3', '4'],
                energies=[-1.0, 0.2, 0.5, 0.8],
                occupations=[2.0, 0.0, 0.0, 0.0],
                coefficients=np.column_stack([bonding, virt_one, virt_two, virt_three]).tolist(),
            ),
        ),
        nbo=NboData(
            nao_labels=['C1_h', 'C2_h', 'C3_h', 'C4_h'],
            ao_to_nao=np.eye(4).tolist(),
            total_density=DensityChannel(matrix=(2.0 * np.outer(bonding, bonding)).tolist()),
            population_summary={'Core': 0.0, 'Valence': 2.0},
        ),
    )
    bonds = [
        BondResult(
            centers=(1, 2, 3, 4),
            occupancy=2.0,
            spin_label='total',
            nao_coefficients=bonding.tolist(),
            metadata={'center_labels': ['C1', 'C2', 'C3', 'C4']},
        )
    ]
    return parsed, bonds


def _synthetic_local_virtual_case() -> ParsedJob:
    coefficients = np.eye(4).tolist()
    density = np.diag([0.0, 0.0, 2.0, 2.0]).tolist()

    return ParsedJob(
        source_path='synthetic_local_virtual',
        backend=BackendKind.GAUSSIAN_NBO,
        molecule=Molecule(
            atoms=[
                Atom(index=1, symbol='Mn', x=0.0, y=0.0, z=0.0),
                Atom(index=2, symbol='O', x=1.7, y=0.0, z=0.0),
            ],
            distances=[
                [0.0, 1.7],
                [1.7, 0.0],
            ],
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
                coefficients=coefficients,
            ),
        ),
        nbo=NboData(
            nao_labels=['Mn1 (3d)', 'Mn1 (3d)', 'O2 (2p)', 'O2 (2p)'],
            ao_to_nao=np.eye(4).tolist(),
            total_density=DensityChannel(matrix=density),
            population_summary={'Core': 0.0, 'Valence': 4.0},
        ),
    )


def test_lowdin_active_space_builds_balanced_two_center_antibonds():
    parsed, bonds = _synthetic_active_space_case()

    result = build_active_space_from_bonds(parsed, bonds, mode=OrthogonalizationMode.LOWDIN)

    assert result.mode == OrthogonalizationMode.LOWDIN
    assert len(result.channels) == 1
    channel = result.channels[0]
    assert channel.spin_label == 'total'
    assert len(channel.bonding_orbitals) == 2
    assert len(channel.antibonding_orbitals) == 2
    assert len(channel.occupied_complement_orbitals) == 0
    assert len(channel.virtual_complement_orbitals) == 0

    bond_occupations = [orbital.occupation for orbital in channel.bonding_orbitals]
    antibond_occupations = [orbital.occupation for orbital in channel.antibonding_orbitals]
    assert bond_occupations == pytest.approx([2.0, 2.0], abs=1e-13)
    assert antibond_occupations == pytest.approx([0.0, 0.0], abs=1e-13)
    assert [orbital.virtual_leakage for orbital in channel.bonding_orbitals] == pytest.approx([0.0, 0.0], abs=1e-13)
    assert [orbital.occupied_leakage for orbital in channel.antibonding_orbitals] == pytest.approx([0.0, 0.0], abs=1e-13)
    assert channel.diagnostics['projector_closure_error'] <= 1e-13
    assert all(orbital.reference_leakage is not None for orbital in channel.bonding_orbitals)
    assert all(orbital.orthogonalized_leakage is not None for orbital in channel.bonding_orbitals)
    assert all(orbital.projected_leakage is not None for orbital in channel.bonding_orbitals)
    assert all(orbital.reference_leakage is not None for orbital in channel.antibonding_orbitals)
    assert all(orbital.orthogonalized_leakage is not None for orbital in channel.antibonding_orbitals)
    assert all(orbital.projected_leakage is not None for orbital in channel.antibonding_orbitals)

    first_antibond = np.array(channel.antibonding_orbitals[0].nao_coefficients, dtype=float)
    expected = np.array([1.0 / np.sqrt(2.0), 0.0, -1.0 / np.sqrt(2.0), 0.0], dtype=float)
    assert np.abs(np.dot(first_antibond, expected)) == pytest.approx(1.0, abs=1e-8)

    overlap = np.array(channel.diagnostics['bond_antibond_overlap_matrix'], dtype=float)
    assert np.max(np.abs(overlap)) <= 1e-8


def test_gram_schmidt_mode_produces_orthonormal_sets():
    parsed, bonds = _synthetic_active_space_case()

    result = orthogonalize_results(parsed, bonds, mode=OrthogonalizationMode.GRAM_SCHMIDT)
    channel = result.channels[0]

    bonding = np.column_stack([np.array(orbital.nao_coefficients, dtype=float) for orbital in channel.bonding_orbitals])
    antibonding = np.column_stack([np.array(orbital.nao_coefficients, dtype=float) for orbital in channel.antibonding_orbitals])

    assert np.array(bonding.T @ bonding, dtype=float) == pytest.approx(np.eye(2), abs=1e-8)
    assert np.array(antibonding.T @ antibonding, dtype=float) == pytest.approx(np.eye(2), abs=1e-8)


def test_multicenter_phase_pattern_builds_projected_antibond():
    parsed, bonds = _synthetic_multicenter_case()

    result = build_active_space_from_bonds(
        parsed,
        bonds,
        mode=OrthogonalizationMode.LOWDIN,
        phase_patterns={7: [1, 1, -1]},
        source_indices=[7],
    )

    channel = result.channels[0]
    assert len(channel.bonding_orbitals) == 1
    assert len(channel.antibonding_orbitals) == 1
    antibond = channel.antibonding_orbitals[0]
    assert antibond.source_result_index == 7
    assert antibond.metadata['phase_pattern'] == [1, 1, -1]
    assert antibond.metadata['construction_method'] == 'phased_fragment'
    assert antibond.orthogonalized_occupation is not None
    assert antibond.reference_occupation >= 0.0
    assert antibond.occupation == pytest.approx(0.0, abs=1e-13)
    assert antibond.occupied_leakage <= 1e-13
    assert channel.diagnostics['projector_closure_error'] <= 1e-13
    assert len(channel.occupied_complement_orbitals) + len(channel.virtual_complement_orbitals) >= 1


def test_phase_pattern_preview_uses_the_active_space_trial_construction():
    parsed, bonds = _synthetic_multicenter_case()

    nao_coefficients, ao_coefficients, pattern, status = build_phase_pattern_preview(
        parsed,
        bonds[0],
        [1, -1, 0],
    )

    assert pattern == [1, -1, 0]
    assert status == 'phased_fragment'
    assert ao_coefficients == pytest.approx(nao_coefficients)
    assert np.linalg.norm(nao_coefficients) == pytest.approx(1.0)
    assert np.dot(nao_coefficients, bonds[0].nao_coefficients) == pytest.approx(0.0, abs=1e-13)


def test_multicenter_multiple_phase_patterns_with_omitted_center_builds_multiple_antibonds():
    parsed, bonds = _synthetic_multicenter_case()

    result = build_active_space_from_bonds(
        parsed,
        bonds,
        mode=OrthogonalizationMode.LOWDIN,
        phase_patterns={7: [[1, -1, 0], [1, 0, -1]]},
        source_indices=[7],
    )

    channel = result.channels[0]
    assert len(channel.bonding_orbitals) == 1
    assert len(channel.antibonding_orbitals) == 2
    phase_patterns = [orbital.metadata['phase_pattern'] for orbital in channel.antibonding_orbitals]
    assert phase_patterns == [[1, -1, 0], [1, 0, -1]]
    assert [orbital.metadata['phase_pattern_index'] for orbital in channel.antibonding_orbitals] == [1, 2]
    assert all(orbital.occupation == pytest.approx(0.0, abs=1e-13) for orbital in channel.antibonding_orbitals)
    assert all(orbital.occupied_leakage <= 1e-13 for orbital in channel.antibonding_orbitals)
    assert channel.antibonding_orbitals[0].orthogonalized_nao_coefficients != channel.antibonding_orbitals[1].orthogonalized_nao_coefficients
    assert channel.antibonding_orbitals[0].nao_coefficients != channel.antibonding_orbitals[1].nao_coefficients
    antibonding = np.column_stack([np.array(orbital.nao_coefficients, dtype=float) for orbital in channel.antibonding_orbitals])
    assert np.array(antibonding.T @ antibonding, dtype=float) == pytest.approx(np.eye(2), abs=1e-8)


def test_multicenter_all_zero_phase_pattern_builds_no_antibond():
    parsed, bonds = _synthetic_multicenter_case()

    result = build_active_space_from_bonds(
        parsed,
        bonds,
        mode=OrthogonalizationMode.LOWDIN,
        phase_patterns={7: [[0, 0, 0]]},
        source_indices=[7],
    )

    channel = result.channels[0]
    assert len(channel.bonding_orbitals) == 1
    assert len(channel.antibonding_orbitals) == 0
    skipped = channel.diagnostics['skipped_bonds']
    assert any(entry.get('reason') == 'all_centers_omitted' for entry in skipped)


def test_dependent_multicenter_phase_patterns_reduce_to_one_antibond():
    parsed, bonds = _synthetic_four_center_dependent_phase_case()

    result = build_active_space_from_bonds(
        parsed,
        bonds,
        mode=OrthogonalizationMode.LOWDIN,
        phase_patterns={5: [[1, -1, 1, -1], [1, 0, 1, 0]]},
        source_indices=[5],
    )

    channel = result.channels[0]
    assert len(channel.bonding_orbitals) == 1
    assert len(channel.antibonding_orbitals) == 1
    assert channel.diagnostics['full_space_count'] == parsed.basis.n_basis
    assert any(warning.get('stage') == 'reference_antibond_orthogonalization' for warning in channel.diagnostics['warnings'])
    assert any(entry.get('reason') == 'linear_dependence_in_antibonding_references' for entry in channel.diagnostics['skipped_bonds'])
    antibond = np.array(channel.antibonding_orbitals[0].nao_coefficients, dtype=float)
    expected = np.array([1.0, -1.0, 1.0, -1.0], dtype=float) / 2.0
    assert np.abs(np.dot(antibond, expected)) == pytest.approx(1.0, abs=1e-8)


def test_unrestricted_beta_only_selection_still_builds_both_complete_spin_spaces():
    parsed, bonds = _synthetic_active_space_case()
    restricted = parsed.orbitals.restricted
    assert restricted is not None
    spin_channel = OrbitalChannel(
        labels=list(restricted.labels),
        energies=list(restricted.energies),
        occupations=[1.0, 1.0, 0.0, 0.0],
        coefficients=[list(row) for row in restricted.coefficients],
    )
    parsed.orbitals = OrbitalSet(
        spin_mode=SpinMode.UNRESTRICTED,
        alpha=spin_channel,
        beta=OrbitalChannel(
            labels=list(spin_channel.labels),
            energies=list(spin_channel.energies),
            occupations=list(spin_channel.occupations),
            coefficients=[list(row) for row in spin_channel.coefficients],
        ),
    )
    spin_density = (0.5 * np.array(parsed.nbo.total_density.matrix, dtype=float)).tolist()
    parsed.nbo.alpha_density = DensityChannel(matrix=spin_density)
    parsed.nbo.beta_density = DensityChannel(matrix=spin_density)
    beta_bond = bonds[0]
    beta_bond.spin_label = 'beta'
    beta_bond.occupancy = 1.0

    result = build_active_space_from_bonds(parsed, [beta_bond])

    assert [channel.spin_label for channel in result.channels] == ['alpha', 'beta']
    assert all(channel.diagnostics['full_space_count'] == parsed.basis.n_basis for channel in result.channels)
    alpha_channel, beta_channel = result.channels
    assert not alpha_channel.bonding_orbitals
    assert len(alpha_channel.occupied_complement_orbitals) == 2
    assert len(alpha_channel.virtual_complement_orbitals) == 2
    assert len(beta_channel.bonding_orbitals) == 1


def test_active_space_rejects_parser_flagged_incomplete_occupied_space():
    parsed, bonds = _synthetic_active_space_case()
    parsed.metadata['has_complete_occupied_space'] = False

    with pytest.raises(ValueError, match='incomplete printed occupied MO space'):
        build_active_space_from_bonds(parsed, bonds[:1])


def test_local_virtual_requests_build_manual_virtuals_without_selected_bonds():
    parsed = _synthetic_local_virtual_case()

    result = build_active_space_from_bonds(
        parsed,
        [],
        mode=OrthogonalizationMode.LOWDIN,
        local_virtual_requests=[LocalVirtualRequest(atom_index=1, shell_label='3d', spin_label='total')],
    )

    assert len(result.channels) == 1
    channel = result.channels[0]
    assert len(channel.bonding_orbitals) == 0
    assert len(channel.antibonding_orbitals) == 0
    assert len(channel.manual_virtual_orbitals) == 2
    assert len(channel.occupied_complement_orbitals) == 2
    assert len(channel.virtual_complement_orbitals) == 0
    assert channel.diagnostics['requested_local_virtual_count'] == 1
    assert channel.diagnostics['manual_virtual_count'] == 2
    assert channel.diagnostics['projector_closure_error'] <= 1e-13
    for orbital in channel.manual_virtual_orbitals:
        assert orbital.role == 'manual_virtual'
        assert orbital.metadata['shell_label'] == '3d'
        assert orbital.occupation == pytest.approx(0.0, abs=1e-13)
        assert orbital.projected_leakage == pytest.approx(0.0, abs=1e-13)


def test_orthogonalize_bundle_smoke_test_on_real_orca(orca_closed_path):
    parsed = OrcaNboParser.parse(orca_closed_path)
    bundle = AdNDPMethod().run(parsed, default_analysis_config())
    two_center_indices = [
        index
        for index, result in enumerate(bundle.results)
        if result.metadata.get('localization_class') == 'valence' and len(result.centers) == 2
    ]
    if not two_center_indices:
        pytest.skip('No 2-center valence bonds were found in the ORCA reference system.')

    result = orthogonalize_bundle(bundle, result_indices=two_center_indices[:2], mode=OrthogonalizationMode.LOWDIN)

    assert result.channels
    assert result.metadata['bundle_result_indices'] == two_center_indices[:2]
    assert sum(len(channel.bonding_orbitals) for channel in result.channels) >= 1
    assert all('skipped_bonds' in channel.diagnostics for channel in result.channels)
    for channel in result.channels:
        assert channel.diagnostics['projector_closure_error'] <= 1e-12
        for orbital in channel.bonding_orbitals:
            assert orbital.occupation == pytest.approx(2.0, abs=1e-12)
            assert orbital.projected_leakage == pytest.approx(0.0, abs=1e-12)
        for orbital in channel.antibonding_orbitals:
            assert orbital.occupation == pytest.approx(0.0, abs=1e-12)
            assert orbital.projected_leakage == pytest.approx(0.0, abs=1e-12)
