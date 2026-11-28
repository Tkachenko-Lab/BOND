"""Export helpers for orthogonalized active-space orbitals."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from adndp._version import __version__
from adndp.config.defaults import default_analysis_config
from adndp.core.results import BondResult, RunBundle
from adndp.exporters.mkl_export import export_mkl
from adndp.exporters.molden_export import export_molden
from adndp.methods.orthogonalization import ActiveSpaceResult, OrthogonalizationChannelResult, OrthogonalizedOrbital
from adndp.services.active_space_io import ActiveSpaceRunData
from adndp.services.project_io import write_json


def _center_labels(run_data: ActiveSpaceRunData, centers: tuple[int, ...]) -> list[str]:
    if run_data.parsed_job is None:
        return [str(center) for center in centers]
    labels: list[str] = []
    for center in centers:
        if 1 <= int(center) <= run_data.parsed_job.molecule.n_atoms:
            atom = run_data.parsed_job.molecule.atoms[int(center) - 1]
            labels.append(f'{atom.symbol}{int(center)}')
        else:
            labels.append(str(center))
    return labels


def _localization_centers(run_data: ActiveSpaceRunData, orbital: OrthogonalizedOrbital) -> tuple[int, ...]:
    if orbital.centers:
        return tuple(int(center) for center in orbital.centers)
    if run_data.parsed_job is None:
        return ()
    return tuple(range(1, run_data.parsed_job.molecule.n_atoms + 1))


def _channel_orbitals(channel: OrthogonalizationChannelResult, stage: str) -> list[OrthogonalizedOrbital]:
    base_orbitals = [*channel.bonding_orbitals, *channel.antibonding_orbitals, *channel.manual_virtual_orbitals]
    if stage == 'projected':
        return [*base_orbitals, *channel.occupied_complement_orbitals, *channel.virtual_complement_orbitals]
    return base_orbitals


def _stage_vectors(orbital: OrthogonalizedOrbital, stage: str) -> tuple[list[float], list[float], float]:
    if stage == 'reference':
        return list(orbital.reference_nao_coefficients), list(orbital.reference_ao_coefficients), float(orbital.reference_occupation)
    if stage == 'orthogonalized':
        occupation = orbital.orthogonalized_occupation if orbital.orthogonalized_occupation is not None else orbital.occupation
        return list(orbital.orthogonalized_nao_coefficients), list(orbital.orthogonalized_ao_coefficients), float(occupation)
    return list(orbital.nao_coefficients), list(orbital.ao_coefficients), float(orbital.occupation)


def _as_bond_result(run_data: ActiveSpaceRunData, orbital: OrthogonalizedOrbital, rank: int, *, stage: str) -> BondResult | None:
    nao_coefficients, ao_coefficients, occupation = _stage_vectors(orbital, stage)
    if not nao_coefficients or not ao_coefficients:
        return None
    metadata = dict(orbital.metadata)
    metadata.setdefault('rank', rank)
    metadata.setdefault('center_labels', _center_labels(run_data, orbital.centers))
    metadata['localization_class'] = orbital.role
    metadata['orthogonalized_role'] = orbital.role
    metadata['export_stage'] = stage
    metadata['reference_occupation'] = float(orbital.reference_occupation)
    metadata['orthogonalized_occupation'] = orbital.orthogonalized_occupation
    return BondResult(
        centers=tuple(int(center) for center in orbital.centers),
        occupancy=occupation,
        spin_label=orbital.spin_label,
        nao_coefficients=nao_coefficients,
        ao_coefficients=ao_coefficients,
        metadata=metadata,
    )


def active_space_to_bond_results(run_data: ActiveSpaceRunData, result: ActiveSpaceResult, *, stage: str = 'projected') -> list[BondResult]:
    """Convert one active-space stage into the common orbital export model."""
    converted: list[BondResult] = []
    rank = 1
    for channel in result.channels:
        for orbital in _channel_orbitals(channel, stage):
            converted_orbital = _as_bond_result(run_data, orbital, rank, stage=stage)
            if converted_orbital is None:
                continue
            converted.append(converted_orbital)
            rank += 1
    return converted


def _orbital_payload(run_data: ActiveSpaceRunData, orbital: OrthogonalizedOrbital) -> dict[str, object]:
    localization_centers = _localization_centers(run_data, orbital)
    return {
        'label': orbital.label,
        'role': orbital.role,
        'spin_label': orbital.spin_label,
        'centers': list(localization_centers),
        'center_labels': _center_labels(run_data, localization_centers),
        'source_result_index': orbital.source_result_index,
        'occupation': orbital.occupation,
        'reference_leakage': orbital.reference_leakage,
        'orthogonalized_leakage': orbital.orthogonalized_leakage,
        'projected_leakage': orbital.projected_leakage,
        'phase_pattern_index': orbital.metadata.get('phase_pattern_index'),
        'phase_pattern': orbital.metadata.get('phase_pattern'),
        'fully_delocalized': not bool(orbital.centers),
        'ao_coefficients': list(orbital.ao_coefficients),
        'nao_coefficients': list(orbital.nao_coefficients),
    }


def _serialize_phase_patterns(phase_patterns: dict[int, list[int] | list[list[int]]] | None) -> dict[str, object]:
    serialized: dict[str, object] = {}
    for key, values in (phase_patterns or {}).items():
        if isinstance(values, list) and values and isinstance(values[0], (list, tuple)):
            serialized[str(key)] = [[int(component) for component in pattern] for pattern in values]
        else:
            serialized[str(key)] = [int(component) for component in values] if isinstance(values, list) else []
    return serialized


def _projected_channel_payload(run_data: ActiveSpaceRunData, channel: OrthogonalizationChannelResult) -> dict[str, object]:
    orbitals = _channel_orbitals(channel, 'projected')
    ao_matrix = np.array([orbital.ao_coefficients for orbital in orbitals], dtype=float).T if orbitals else np.zeros((0, 0), dtype=float)
    nao_matrix = np.array([orbital.nao_coefficients for orbital in orbitals], dtype=float).T if orbitals else np.zeros((0, 0), dtype=float)
    return {
        'spin_label': channel.spin_label,
        'orbital_count': len(orbitals),
        'occupations': [float(orbital.occupation) for orbital in orbitals],
        'labels': [orbital.label for orbital in orbitals],
        'roles': [orbital.role for orbital in orbitals],
        'ao_coefficient_matrix': ao_matrix.tolist(),
        'nao_coefficient_matrix': nao_matrix.tolist(),
        'orbitals': [_orbital_payload(run_data, orbital) for orbital in orbitals],
        'diagnostics': {
            'bonding_count': channel.diagnostics.get('bonding_count', 0),
            'antibonding_count': channel.diagnostics.get('antibonding_count', 0),
            'manual_virtual_count': channel.diagnostics.get('manual_virtual_count', 0),
            'occupied_complement_count': channel.diagnostics.get('occupied_complement_count', 0),
            'virtual_complement_count': channel.diagnostics.get('virtual_complement_count', 0),
            'full_space_count': channel.diagnostics.get('full_space_count', 0),
            'occupied_rank': channel.diagnostics.get('occupied_rank', 0),
            'virtual_rank': channel.diagnostics.get('virtual_rank', 0),
            'warnings': list(channel.diagnostics.get('warnings', [])),
            'skipped_bonds': list(channel.diagnostics.get('skipped_bonds', [])),
            'multicenter_trials': list(channel.diagnostics.get('multicenter_trials', [])),
            'skipped_local_virtuals': list(channel.diagnostics.get('skipped_local_virtuals', [])),
        },
    }


def _basis_context(run_data: ActiveSpaceRunData) -> dict[str, object]:
    parsed_job = run_data.parsed_job
    if parsed_job is None:
        return {}

    basis = parsed_job.basis
    transform = np.array(parsed_job.nbo.ao_to_nao, dtype=float) if parsed_job.nbo is not None and parsed_job.nbo.ao_to_nao else np.zeros((0, 0), dtype=float)
    overlap: list[list[float]] | None = None
    overlap_source: str | None = None
    transform_condition: float | None = None
    if transform.shape == (basis.n_basis, basis.n_basis):
        inverse_transform = np.linalg.pinv(transform)
        overlap_matrix = np.array(inverse_transform.T @ inverse_transform, dtype=float)
        overlap_matrix = 0.5 * (overlap_matrix + overlap_matrix.T)
        overlap = overlap_matrix.tolist()
        overlap_source = 'reconstructed_from_printed_nao_to_ao_transform'
        transform_condition = float(np.linalg.cond(transform))

    return {
        'n_basis': int(basis.n_basis),
        'basis_per_atom': [int(value) for value in basis.basis_per_atom],
        'ao_labels': list(basis.ao_labels),
        'nao_labels': list(parsed_job.nbo.nao_labels if parsed_job.nbo is not None and parsed_job.nbo.nao_labels else basis.nao_labels),
        'spherical_d': basis.spherical_d,
        'spherical_f': basis.spherical_f,
        'functions': [
            {
                'atom_index': int(function.atom_index),
                'label': function.label,
                'shell': function.shell,
                'backend_label': function.backend_label,
            }
            for function in basis.functions
        ],
        'shells': [
            {
                'atom_index': int(shell.atom_index),
                'angular_momentum': shell.angular_momentum,
                'scale_factor': float(shell.scale_factor),
                'primitives': [
                    {'exponent': float(primitive.exponent), 'coefficient': float(primitive.coefficient)}
                    for primitive in shell.primitives
                ],
            }
            for shell in basis.shells
        ],
        'nao_to_ao_coefficient_matrix': transform.tolist(),
        'ao_overlap_matrix': overlap,
        'ao_overlap_source': overlap_source,
        'nao_to_ao_condition_number': transform_condition,
        'coefficient_convention': {
            'matrix_layout': 'rows_are_basis_functions_columns_are_orbitals',
            'nao_metric': 'orthonormal',
            'ao_row_order': 'backend_native_printed_order',
            'conversion': 'C_AO = C_NAO_to_AO @ C_NAO',
            'overlap_note': 'The AO overlap is reconstructed from the printed NAO transform and inherits its printed precision.',
        },
    }


def _molecule_context(run_data: ActiveSpaceRunData) -> dict[str, object]:
    parsed_job = run_data.parsed_job
    if parsed_job is None:
        return {}
    molecule = parsed_job.molecule
    return {
        'charge': molecule.charge if molecule.charge is not None else parsed_job.metadata.get('charge'),
        'multiplicity': molecule.multiplicity if molecule.multiplicity is not None else parsed_job.metadata.get('multiplicity'),
        'atoms': [
            {
                'index': int(atom.index),
                'symbol': atom.symbol,
                'x_angstrom': float(atom.x),
                'y_angstrom': float(atom.y),
                'z_angstrom': float(atom.z),
            }
            for atom in molecule.atoms
        ],
    }


def _electron_context(run_data: ActiveSpaceRunData) -> dict[str, object]:
    parsed_job = run_data.parsed_job
    if parsed_job is None:
        return {}
    alpha = parsed_job.metadata.get('alpha_electrons')
    beta = parsed_job.metadata.get('beta_electrons')
    if alpha is None or beta is None:
        orbitals = parsed_job.orbitals
        if orbitals is not None:
            if orbitals.alpha is not None and orbitals.beta is not None:
                alpha = int(round(sum(float(value) for value in orbitals.alpha.occupations)))
                beta = int(round(sum(float(value) for value in orbitals.beta.occupations)))
            elif orbitals.restricted is not None:
                total = int(round(sum(float(value) for value in orbitals.restricted.occupations)))
                alpha = total // 2
                beta = total - alpha
    return {
        'alpha_electrons': alpha,
        'beta_electrons': beta,
        'total_electrons': None if alpha is None or beta is None else int(alpha) + int(beta),
    }


def build_active_space_payload(
    run_data: ActiveSpaceRunData,
    result: ActiveSpaceResult,
    *,
    selected_result_indices: list[int],
    phase_patterns: dict[int, list[int] | list[list[int]]] | None = None,
    local_virtual_requests: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    """Build the complete projected-orbital JSON payload."""
    return {
        'version': 7,
        'software_version': __version__,
        'format': 'projected_active_space_orbitals',
        'source_run_dir': str(run_data.run_dir),
        'source_results_path': str(run_data.results_path),
        'input_path': str(run_data.input_path) if run_data.input_path is not None else None,
        'mode': result.mode.value,
        'selected_result_indices': list(selected_result_indices),
        'phase_patterns': _serialize_phase_patterns(phase_patterns),
        'local_virtual_requests': list(local_virtual_requests or []),
        'basis_size': int(run_data.parsed_job.basis.n_basis) if run_data.parsed_job is not None else 0,
        'backend': run_data.parsed_job.backend.value if run_data.parsed_job is not None else None,
        'molecule': _molecule_context(run_data),
        'electrons': _electron_context(run_data),
        'basis': _basis_context(run_data),
        'full_orbital_count': int(result.metadata.get('full_orbital_count', 0)),
        'warnings': list(result.metadata.get('warnings', [])),
        'channels': [_projected_channel_payload(run_data, channel) for channel in result.channels],
    }


def export_active_space_molden(path: str | Path, run_data: ActiveSpaceRunData, result: ActiveSpaceResult, *, stage: str = 'projected') -> Path:
    """Export one active-space construction stage as a Molden file."""
    if run_data.parsed_job is None:
        raise ValueError('A parsed job is required to export orthogonalized orbitals.')
    export_path = Path(path)
    bundle = RunBundle(
        config=default_analysis_config(),
        parsed_job=run_data.parsed_job,
        results=active_space_to_bond_results(run_data, result, stage=stage),
    )
    export_molden(export_path, bundle)
    return export_path


def export_active_space_mkl(path: str | Path, run_data: ActiveSpaceRunData, result: ActiveSpaceResult, *, stage: str = 'projected') -> Path:
    """Export one active-space construction stage as an ORCA MKL file."""
    if run_data.parsed_job is None:
        raise ValueError('A parsed job is required to export orthogonalized orbitals.')
    export_path = Path(path)
    bundle = RunBundle(
        config=default_analysis_config(),
        parsed_job=run_data.parsed_job,
        results=active_space_to_bond_results(run_data, result, stage=stage),
    )
    export_mkl(export_path, bundle)
    return export_path


def export_active_space_molden_set(directory: str | Path, run_data: ActiveSpaceRunData, result: ActiveSpaceResult) -> dict[str, Path]:
    """Export reference, orthogonalized, and projected Molden files."""
    output_dir = Path(directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        'reference': output_dir / 'reference_orbitals.molden',
        'orthogonalized': output_dir / 'orthogonalized_orbitals.molden',
        'projected': output_dir / 'projected_orbitals.molden',
    }
    for stage, path in paths.items():
        export_active_space_molden(path, run_data, result, stage=stage)
    return paths


def export_active_space_mkl_set(directory: str | Path, run_data: ActiveSpaceRunData, result: ActiveSpaceResult) -> dict[str, Path]:
    """Export reference, orthogonalized, and projected ORCA MKL files."""
    output_dir = Path(directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        'reference': output_dir / 'reference_orbitals.mkl',
        'orthogonalized': output_dir / 'orthogonalized_orbitals.mkl',
        'projected': output_dir / 'projected_orbitals.mkl',
    }
    for stage, path in paths.items():
        export_active_space_mkl(path, run_data, result, stage=stage)
    return paths


def export_active_space_bundle(
    path: str | Path,
    run_data: ActiveSpaceRunData,
    result: ActiveSpaceResult,
    *,
    selected_result_indices: list[int],
    phase_patterns: dict[int, list[int] | list[list[int]]] | None = None,
    local_virtual_requests: list[dict[str, object]] | None = None,
) -> Path:
    """Write the full projected active-space orbital bundle as JSON."""
    export_path = Path(path)
    payload = build_active_space_payload(
        run_data,
        result,
        selected_result_indices=selected_result_indices,
        phase_patterns=phase_patterns,
        local_virtual_requests=local_virtual_requests,
    )
    write_json(export_path, payload)
    return export_path
