"""Orthogonalization and active-space construction helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import re

import numpy as np

from adndp.core.enums import OrthogonalizationMode, SpinMode
from adndp.core.results import BondResult, ParsedJob, RunBundle

_EPSILON = 1e-10


@dataclass(slots=True)
class OrthogonalizedOrbital:
    """One occupied or antibonding orbital after orthogonalization/projection."""

    label: str
    role: str
    spin_label: str
    centers: tuple[int, ...] = ()
    source_result_index: int | None = None
    nao_coefficients: list[float] = field(default_factory=list)
    ao_coefficients: list[float] = field(default_factory=list)
    occupation: float = 0.0
    reference_occupation: float = 0.0
    orthogonalized_occupation: float | None = None
    reference_nao_coefficients: list[float] = field(default_factory=list)
    reference_ao_coefficients: list[float] = field(default_factory=list)
    orthogonalized_nao_coefficients: list[float] = field(default_factory=list)
    orthogonalized_ao_coefficients: list[float] = field(default_factory=list)
    reference_leakage: float | None = None
    orthogonalized_leakage: float | None = None
    projected_leakage: float | None = None
    occupied_leakage: float = 0.0
    virtual_leakage: float = 0.0
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class OrthogonalizationChannelResult:
    """Orthogonalization output for one spin channel."""

    spin_label: str
    mode: OrthogonalizationMode
    bonding_orbitals: list[OrthogonalizedOrbital] = field(default_factory=list)
    antibonding_orbitals: list[OrthogonalizedOrbital] = field(default_factory=list)
    manual_virtual_orbitals: list[OrthogonalizedOrbital] = field(default_factory=list)
    occupied_complement_orbitals: list[OrthogonalizedOrbital] = field(default_factory=list)
    virtual_complement_orbitals: list[OrthogonalizedOrbital] = field(default_factory=list)
    diagnostics: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class ActiveSpaceResult:
    """Top-level active-space construction output."""

    mode: OrthogonalizationMode
    channels: list[OrthogonalizationChannelResult] = field(default_factory=list)
    metadata: dict[str, object] = field(default_factory=dict)


class OrthogonalizationStrategy(ABC):
    """Base class for orthogonalization workflows."""

    mode: OrthogonalizationMode

    @abstractmethod
    def orthogonalize(self, matrix: np.ndarray) -> np.ndarray:
        """Return orthonormal column vectors."""


class LowdinOrthogonalizer(OrthogonalizationStrategy):
    """Symmetric Lowdin orthogonalization."""

    mode = OrthogonalizationMode.LOWDIN

    def orthogonalize(self, matrix: np.ndarray) -> np.ndarray:
        """Symmetrically orthogonalize independent columns and discard null modes."""
        if matrix.size == 0:
            return np.zeros_like(matrix)
        overlap = np.array(matrix.T @ matrix, dtype=float)
        eigenvalues, eigenvectors = np.linalg.eigh(overlap)
        keep_mask = eigenvalues > _EPSILON
        if not np.any(keep_mask):
            return np.zeros((matrix.shape[0], 0), dtype=float)
        kept_values = eigenvalues[keep_mask]
        kept_vectors = eigenvectors[:, keep_mask]
        transform = kept_vectors @ np.diag(1.0 / np.sqrt(kept_values)) @ kept_vectors.T
        orthogonalized = np.array(matrix @ transform, dtype=float)
        # The pseudoinverse leaves dependent columns when the input loses rank.
        return GramSchmidtOrthogonalizer().orthogonalize(orthogonalized)


class GramSchmidtOrthogonalizer(OrthogonalizationStrategy):
    """Modified Gram-Schmidt with linear-dependence filtering."""

    mode = OrthogonalizationMode.GRAM_SCHMIDT

    def orthogonalize(self, matrix: np.ndarray) -> np.ndarray:
        """Orthogonalize columns in input order and discard dependent vectors."""
        if matrix.size == 0:
            return np.zeros_like(matrix)
        vectors: list[np.ndarray] = []
        for column_index in range(matrix.shape[1]):
            vector = np.array(matrix[:, column_index], dtype=float, copy=True)
            for basis_vector in vectors:
                vector -= float(np.dot(basis_vector, vector)) * basis_vector
            norm = float(np.linalg.norm(vector))
            if norm <= _EPSILON:
                continue
            vectors.append(vector / norm)
        if not vectors:
            return np.zeros((matrix.shape[0], 0), dtype=float)
        return np.column_stack(vectors)


_STRATEGIES: dict[OrthogonalizationMode, OrthogonalizationStrategy] = {
    OrthogonalizationMode.LOWDIN: LowdinOrthogonalizer(),
    OrthogonalizationMode.GRAM_SCHMIDT: GramSchmidtOrthogonalizer(),
}


@dataclass(slots=True)
class _AntibondGuess:
    vector: np.ndarray
    phase_pattern: list[int]
    method: str
    pattern_index: int = 1


@dataclass(slots=True)
class LocalVirtualRequest:
    """Request virtual orbitals localized on one atomic shell and spin channel."""

    atom_index: int
    shell_label: str
    spin_label: str


_LOCAL_VIRTUAL_SHELL_PATTERN = re.compile(r"\s*(\d+)\s*([A-Za-z])\s*")
_NAO_SHELL_PATTERN = re.compile(r"\(\s*(\d+)\s*([A-Za-z])")


def _normalize_columns(matrix: np.ndarray) -> np.ndarray:
    normalized = np.array(matrix, dtype=float, copy=True)
    if normalized.ndim != 2:
        raise ValueError('Expected a 2D matrix of orbital columns.')
    for column_index in range(normalized.shape[1]):
        norm = float(np.linalg.norm(normalized[:, column_index]))
        if norm <= _EPSILON:
            normalized[:, column_index] = 0.0
            continue
        normalized[:, column_index] /= norm
        pivot_index = int(np.argmax(np.abs(normalized[:, column_index])))
        if normalized[pivot_index, column_index] < 0.0:
            normalized[:, column_index] *= -1.0
    return normalized


def _trim_zero_columns(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return np.zeros_like(matrix)
    keep_indices = [index for index in range(matrix.shape[1]) if float(np.linalg.norm(matrix[:, index])) > _EPSILON]
    if not keep_indices:
        return np.zeros((matrix.shape[0], 0), dtype=float)
    return np.array(matrix[:, keep_indices], dtype=float)


def _bond_matrix(vectors: list[np.ndarray], dimension: int) -> np.ndarray:
    if not vectors:
        return np.zeros((dimension, 0), dtype=float)
    return np.column_stack(vectors)


def _orthogonalize_trials(
    matrix: np.ndarray, strategy: OrthogonalizationStrategy,
) -> tuple[np.ndarray, list[int]]:
    """Return orthonormal trials and the input anchors for their labels."""
    orthogonalized = _trim_zero_columns(strategy.orthogonalize(matrix))
    if orthogonalized.shape[1] == matrix.shape[1]:
        return orthogonalized, list(range(matrix.shape[1]))

    # Select independent original columns before mixing them, so a dropped
    # trial cannot take the label of a later column.
    retained: list[int] = []
    for index in range(matrix.shape[1]):
        trial_indices = [*retained, index]
        trial = _trim_zero_columns(strategy.orthogonalize(matrix[:, trial_indices]))
        if trial.shape[1] == len(trial_indices):
            retained.append(index)
    reduced = _trim_zero_columns(strategy.orthogonalize(matrix[:, retained]))
    if reduced.shape[1] != orthogonalized.shape[1]:
        raise ValueError('Nearly dependent trials have ambiguous numerical rank. Revise the bond or phase-pattern selection.')
    return reduced, retained


def _atom_slices(parsed_job: ParsedJob) -> list[tuple[int, int]]:
    slices: list[tuple[int, int]] = []
    start = 0
    for count in parsed_job.basis.basis_per_atom:
        stop = min(start + int(count), parsed_job.basis.n_basis)
        slices.append((start, stop))
        start = stop
    if slices and start < parsed_job.basis.n_basis:
        slices[-1] = (slices[-1][0], parsed_job.basis.n_basis)
    return slices


def _require_nao_transform(parsed_job: ParsedJob) -> np.ndarray:
    if parsed_job.nbo is None or not parsed_job.nbo.ao_to_nao:
        raise ValueError('AO->NAO data is required for orthogonalization.')
    transform = np.array(parsed_job.nbo.ao_to_nao, dtype=float)
    n_basis = parsed_job.basis.n_basis
    if transform.shape != (n_basis, n_basis) or not np.isfinite(transform).all():
        raise ValueError('AO->NAO transform has inconsistent dimensions.')
    return transform


def _ao_vector_from_nao(parsed_job: ParsedJob, nao_vector: np.ndarray) -> np.ndarray:
    return np.array(_require_nao_transform(parsed_job) @ nao_vector, dtype=float)


def _orbital_channel(parsed_job: ParsedJob, spin_label: str):
    if parsed_job.orbitals is None:
        raise ValueError('Canonical orbital data is required for orthogonalization.')
    orbitals = parsed_job.orbitals
    if spin_label == 'total':
        if orbitals.restricted is not None:
            return orbitals.restricted
        if orbitals.alpha is not None:
            return orbitals.alpha
    if spin_label == 'alpha' and orbitals.alpha is not None:
        return orbitals.alpha
    if spin_label == 'beta' and orbitals.beta is not None:
        return orbitals.beta
    raise ValueError(f"Could not find a canonical orbital channel for spin '{spin_label}'.")


def _density_matrix(parsed_job: ParsedJob, spin_label: str) -> np.ndarray:
    if parsed_job.nbo is None:
        raise ValueError('NBO density data is required for orthogonalization.')
    if spin_label == 'total' and parsed_job.nbo.total_density is not None:
        return np.array(parsed_job.nbo.total_density.matrix, dtype=float)
    if spin_label == 'alpha' and parsed_job.nbo.alpha_density is not None:
        return np.array(parsed_job.nbo.alpha_density.matrix, dtype=float)
    if spin_label == 'beta' and parsed_job.nbo.beta_density is not None:
        return np.array(parsed_job.nbo.beta_density.matrix, dtype=float)
    raise ValueError(f"Could not find an NAO density matrix for spin '{spin_label}'.")


def _basis_from_projector(projector: np.ndarray) -> np.ndarray:
    if projector.size == 0:
        return np.zeros((0, 0), dtype=float)
    eigenvalues, eigenvectors = np.linalg.eigh(projector)
    keep_mask = eigenvalues > 0.5
    if not np.any(keep_mask):
        return np.zeros((projector.shape[0], 0), dtype=float)
    basis = np.array(eigenvectors[:, keep_mask], dtype=float)
    return _normalize_columns(basis)


def _canonical_subspaces_in_nao(parsed_job: ParsedJob, spin_label: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    if parsed_job.metadata.get('has_complete_occupied_space') is False:
        raise ValueError(
            'The parser detected an incomplete printed occupied MO space. '
            'Active-space projection is unsafe; rerun the calculation with all occupied MO coefficients printed.'
        )
    channel = _orbital_channel(parsed_job, spin_label)
    coefficients_ao = np.array(channel.coefficients, dtype=float)
    if coefficients_ao.ndim != 2 or coefficients_ao.shape[0] != parsed_job.basis.n_basis or not np.isfinite(coefficients_ao).all():
        raise ValueError('Canonical MO coefficient dimensions do not match the parsed basis size.')
    ao_to_nao = _require_nao_transform(parsed_job)
    try:
        coefficients_nao = np.linalg.solve(ao_to_nao, coefficients_ao)
    except np.linalg.LinAlgError as exc:
        raise ValueError('The printed NAO-to-AO transformation is singular.') from exc

    occupations = np.array(channel.occupations, dtype=float)
    if occupations.shape != (coefficients_nao.shape[1],):
        raise ValueError('The MO occupations do not match the coefficient columns.')
    occupancy_limit = 1.0 if spin_label in {'alpha', 'beta'} else 2.0
    occupied_mask = np.isclose(occupations, occupancy_limit, rtol=0.0, atol=1e-8)
    if not np.all(occupied_mask | np.isclose(occupations, 0.0, rtol=0.0, atol=1e-8)):
        raise ValueError('ROHF and fractional orbital occupations are unsupported. Use a closed-shell or unrestricted reference with integer spin occupations.')
    if spin_label == 'total' and parsed_job.molecule.multiplicity not in (1, None):
        raise ValueError('Restricted open-shell references are unsupported. Use an unrestricted reference.')
    occupied_coefficients = coefficients_nao[:, occupied_mask]
    density = _density_matrix(parsed_job, spin_label)
    if density.shape != ao_to_nao.shape or not np.isfinite(density).all():
        raise ValueError('The NAO density has an invalid shape or nonfinite entries.')
    expected_occupied_rank = max(0, int(round(float(np.trace(density)) / occupancy_limit)))
    printed_occupied_rank = int(np.count_nonzero(occupied_mask))
    if printed_occupied_rank != expected_occupied_rank:
        raise ValueError(
            f"The {spin_label} canonical MO block contains {printed_occupied_rank} occupied orbitals, "
            f"but the NAO density trace requires approximately {expected_occupied_rank}. "
            'Check that the canonical orbitals and NAO density come from the same reference.'
        )
    occupied_basis = LowdinOrthogonalizer().orthogonalize(occupied_coefficients)
    if occupied_basis.shape[1] != expected_occupied_rank:
        raise ValueError(
            f"The {spin_label} occupied canonical space has numerical rank {occupied_basis.shape[1]}, "
            f"below the expected rank {expected_occupied_rank}."
        )
    occupied_projector = np.array(occupied_basis @ occupied_basis.T, dtype=float)
    occupied_projector = 0.5 * (occupied_projector + occupied_projector.T)

    identity = np.eye(occupied_projector.shape[0], dtype=float)
    virtual_projector = np.array(identity - occupied_projector, dtype=float)
    virtual_projector = 0.5 * (virtual_projector + virtual_projector.T)
    virtual_basis = _basis_from_projector(virtual_projector)

    occupied_occupation = occupancy_limit if printed_occupied_rank else 0.0
    canonical_density = np.array(occupied_occupation * occupied_projector, dtype=float)
    return coefficients_nao, occupied_basis, virtual_basis, occupied_projector, virtual_projector, canonical_density, occupied_occupation


def _project(vector: np.ndarray, projector: np.ndarray) -> np.ndarray:
    return np.array(projector @ vector, dtype=float)


def _occupation(vector: np.ndarray, density: np.ndarray) -> float:
    if vector.size == 0:
        return 0.0
    return float(vector.T @ density @ vector)


def _leakage(vector: np.ndarray, projector: np.ndarray) -> float:
    if vector.size == 0:
        return 0.0
    return float(np.linalg.norm(projector @ vector))


def _role_specific_leakage(role: str, vector: np.ndarray, occupied_projector: np.ndarray, virtual_projector: np.ndarray) -> float:
    occupied_like_roles = {'bonding', 'occupied_complement'}
    projector = virtual_projector if role in occupied_like_roles else occupied_projector
    return _leakage(vector, projector)


def _complete_subspace(parent_basis: np.ndarray, selected_basis: np.ndarray, strategy: OrthogonalizationStrategy) -> np.ndarray:
    """Complete selected vectors inside an orthonormal occupied/virtual parent space."""
    if parent_basis.size == 0:
        return np.zeros_like(parent_basis)
    if selected_basis.size == 0 or selected_basis.shape[1] == 0:
        return _trim_zero_columns(strategy.orthogonalize(parent_basis))

    # The unit eigenvalues of the residual projector span the complement.
    selected_coordinates = parent_basis.T @ selected_basis
    selected_overlap = selected_coordinates.T @ selected_coordinates
    if selected_overlap.size == 0:
        return _trim_zero_columns(strategy.orthogonalize(parent_basis))
    eigenvalues, eigenvectors = np.linalg.eigh(selected_overlap)
    keep_mask = eigenvalues > _EPSILON
    if not np.any(keep_mask):
        return _trim_zero_columns(strategy.orthogonalize(parent_basis))
    selected_coordinates = selected_coordinates @ (eigenvectors[:, keep_mask] @ np.diag(1.0 / np.sqrt(eigenvalues[keep_mask])))

    parent_dimension = parent_basis.shape[1]
    residual_projector = np.eye(parent_dimension, dtype=float) - selected_coordinates @ selected_coordinates.T
    residual_values, residual_vectors = np.linalg.eigh(residual_projector)
    keep_residual = residual_values > 1e-8
    if not np.any(keep_residual):
        return np.zeros((parent_basis.shape[0], 0), dtype=float)
    complement = parent_basis @ residual_vectors[:, keep_residual]
    return _trim_zero_columns(strategy.orthogonalize(complement))


def _balanced_two_center_antibond(parsed_job: ParsedJob, bond: BondResult, atom_slices: list[tuple[int, int]]) -> np.ndarray | None:
    """Build the coefficient-swapped partner orthogonal to a two-center bond."""
    if len(bond.centers) != 2:
        return None
    vector = np.array(bond.nao_coefficients, dtype=float)
    if vector.size != parsed_job.basis.n_basis:
        raise ValueError('BondResult NAO coefficient vector has inconsistent dimensions.')

    left_center = int(bond.centers[0]) - 1
    right_center = int(bond.centers[1]) - 1
    left_slice = atom_slices[left_center]
    right_slice = atom_slices[right_center]

    left_vector = np.zeros_like(vector)
    right_vector = np.zeros_like(vector)
    left_vector[left_slice[0] : left_slice[1]] = vector[left_slice[0] : left_slice[1]]
    right_vector[right_slice[0] : right_slice[1]] = vector[right_slice[0] : right_slice[1]]

    left_weight = float(np.dot(left_vector, left_vector))
    right_weight = float(np.dot(right_vector, right_vector))
    if left_weight <= _EPSILON or right_weight <= _EPSILON:
        return None

    left_hybrid = left_vector / np.sqrt(left_weight)
    right_hybrid = right_vector / np.sqrt(right_weight)
    antibond = np.sqrt(right_weight) * left_hybrid - np.sqrt(left_weight) * right_hybrid
    norm = float(np.linalg.norm(antibond))
    if norm <= _EPSILON:
        return None
    antibond /= norm
    pivot_index = int(np.argmax(np.abs(antibond)))
    if antibond[pivot_index] < 0.0:
        antibond *= -1.0
    return antibond


def _default_phase_pattern(center_count: int) -> list[int]:
    if center_count <= 1:
        return [1]
    if center_count == 2:
        return [1, -1]
    return [1 if index % 2 == 0 else -1 for index in range(center_count)]


def single_bond_complement_patterns(center_count: int) -> list[list[int]]:
    """Span the bond-orthogonal trials for one atomic contribution per center."""
    if center_count < 2:
        raise ValueError('A phase-pattern complement requires at least two centers.')
    # Flipping one center at a time spans the complement after removing b.
    return [
        [-1 if center == flipped else 1 for center in range(center_count)]
        for flipped in range(center_count - 1)
    ]


def _normalize_phase_value(value: int | float) -> int:
    integer = int(value)
    if integer > 0:
        return 1
    if integer < 0:
        return -1
    return 0


def _normalize_phase_pattern(pattern: list[int] | None, center_count: int) -> list[int]:
    if not pattern:
        return _default_phase_pattern(center_count)
    default_pattern = _default_phase_pattern(center_count)
    normalized: list[int] = []
    for value in pattern[:center_count]:
        normalized.append(_normalize_phase_value(value))
    while len(normalized) < center_count:
        normalized.append(default_pattern[len(normalized)])
    return normalized


def _normalize_phase_patterns(phase_patterns: list[int] | list[list[int]] | None, center_count: int) -> list[list[int]]:
    if not phase_patterns:
        return []
    if isinstance(phase_patterns, list) and phase_patterns and not isinstance(phase_patterns[0], (list, tuple)):
        return [_normalize_phase_pattern(phase_patterns, center_count)]

    normalized_patterns: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for pattern in phase_patterns:  # type: ignore[assignment]
        if not isinstance(pattern, (list, tuple)):
            continue
        normalized = _normalize_phase_pattern(list(pattern), center_count)
        key = tuple(int(value) for value in normalized)
        if key in seen:
            continue
        seen.add(key)
        normalized_patterns.append(normalized)
    return normalized_patterns


def _multicenter_phase_antibond(
    parsed_job: ParsedJob,
    bond: BondResult,
    atom_slices: list[tuple[int, int]],
    phase_pattern: list[int] | None,
) -> tuple[np.ndarray | None, list[int], str]:
    """Build a phase-pattern trial and remove its component along the source bond."""
    vector = np.array(bond.nao_coefficients, dtype=float)
    if vector.size != parsed_job.basis.n_basis:
        raise ValueError('BondResult NAO coefficient vector has inconsistent dimensions.')

    normalized_pattern = _normalize_phase_pattern(phase_pattern, len(bond.centers))
    active_values = [int(value) for value in normalized_pattern if int(value) != 0]
    if not active_values:
        return None, normalized_pattern, 'all_centers_omitted'
    if len(set(active_values)) == 1 and len(active_values) == len(normalized_pattern):
        return None, normalized_pattern, 'uniform_phase_pattern'

    trial = np.zeros_like(vector)
    center_weights: list[float] = []
    for phase_value, center in zip(normalized_pattern, bond.centers):
        if int(phase_value) == 0:
            continue
        center_index = int(center) - 1
        start, stop = atom_slices[center_index]
        center_vector = np.zeros_like(vector)
        center_vector[start:stop] = vector[start:stop]
        center_weight = float(np.dot(center_vector, center_vector))
        center_weights.append(center_weight)
        trial += float(phase_value) * center_vector

    if max(center_weights, default=0.0) <= _EPSILON:
        return None, normalized_pattern, 'missing_center_weight'

    bond_norm = float(np.linalg.norm(vector))
    if bond_norm <= _EPSILON:
        return None, normalized_pattern, 'zero_bond_norm'
    bond_unit = vector / bond_norm
    trial -= float(np.dot(bond_unit, trial)) * bond_unit

    norm = float(np.linalg.norm(trial))
    if norm <= _EPSILON:
        return None, normalized_pattern, 'degenerate_phase_pattern'
    trial /= norm
    pivot_index = int(np.argmax(np.abs(trial)))
    if trial[pivot_index] < 0.0:
        trial *= -1.0
    return trial, normalized_pattern, 'phased_fragment'


def build_phase_pattern_preview(
    parsed_job: ParsedJob,
    bond: BondResult,
    phase_pattern: list[int] | None,
) -> tuple[list[float], list[float], list[int], str]:
    """Build the same bond-orthogonal phase trial used for antibond generation."""
    trial, normalized_pattern, status = _multicenter_phase_antibond(
        parsed_job,
        bond,
        _atom_slices(parsed_job),
        phase_pattern,
    )
    if trial is None:
        return [], [], normalized_pattern, status
    ao_trial = _ao_vector_from_nao(parsed_job, trial)
    return trial.tolist(), ao_trial.tolist(), normalized_pattern, status


def _antibond_guesses(
    parsed_job: ParsedJob,
    bond: BondResult,
    atom_slices: list[tuple[int, int]],
    phase_patterns: list[int] | list[list[int]] | None,
) -> tuple[list[_AntibondGuess], list[dict[str, object]]]:
    if len(bond.centers) == 2 and phase_patterns is None:
        vector = _balanced_two_center_antibond(parsed_job, bond, atom_slices)
        if vector is None:
            return [], [{'reason': 'invalid_two_center_partition', 'phase_pattern': [1, -1], 'phase_pattern_index': 1}]
        return [_AntibondGuess(vector=vector, phase_pattern=[1, -1], method='balanced_two_center', pattern_index=1)], []

    normalized_patterns = _normalize_phase_patterns(phase_patterns, len(bond.centers))
    if not normalized_patterns:
        if len(bond.centers) == 1:
            normalized_patterns = [[1]]
        elif len(bond.centers) > 2:
            normalized_patterns = [_default_phase_pattern(len(bond.centers))]

    guesses: list[_AntibondGuess] = []
    skipped: list[dict[str, object]] = []
    for pattern_index, pattern in enumerate(normalized_patterns, start=1):
        vector, normalized_pattern, status = _multicenter_phase_antibond(parsed_job, bond, atom_slices, pattern)
        if vector is None:
            skipped.append({
                'reason': status,
                'phase_pattern': list(normalized_pattern),
                'phase_pattern_index': pattern_index,
            })
            continue
        guesses.append(
            _AntibondGuess(
                vector=vector,
                phase_pattern=list(normalized_pattern),
                method=status,
                pattern_index=pattern_index,
            )
        )
    return guesses, skipped




def _normalize_shell_label(shell_label: str) -> str:
    match = _LOCAL_VIRTUAL_SHELL_PATTERN.fullmatch(str(shell_label).strip())
    if match is None:
        raise ValueError(f"Invalid shell label '{shell_label}'. Use labels like 2p or 3d.")
    return f"{int(match.group(1))}{match.group(2).lower()}"



def _parse_nao_shell_label(label: str) -> str | None:
    match = _NAO_SHELL_PATTERN.search(str(label))
    if match is None:
        return None
    return f"{int(match.group(1))}{match.group(2).lower()}"



def _local_virtual_shell_indices(parsed_job: ParsedJob, atom_slices: list[tuple[int, int]], atom_index: int, shell_label: str) -> list[int]:
    if parsed_job.nbo is None:
        return []
    normalized_shell = _normalize_shell_label(shell_label)
    atom_position = int(atom_index) - 1
    if not (0 <= atom_position < len(atom_slices)):
        return []
    labels = parsed_job.nbo.nao_labels or parsed_job.basis.nao_labels
    start, stop = atom_slices[atom_position]
    indices: list[int] = []
    for basis_index in range(start, min(stop, len(labels))):
        if _parse_nao_shell_label(labels[basis_index]) == normalized_shell:
            indices.append(basis_index)
    return indices



def _group_build_inputs(
    indexed_bonds: list[tuple[int, BondResult]],
    local_virtual_requests: list[LocalVirtualRequest],
    parsed_job: ParsedJob,
) -> list[tuple[str, list[tuple[int, BondResult]], list[LocalVirtualRequest]]]:
    grouped_bonds: dict[str, list[tuple[int, BondResult]]] = {}
    for result_index, bond in indexed_bonds:
        grouped_bonds.setdefault(bond.spin_label, []).append((result_index, bond))

    grouped_requests: dict[str, list[LocalVirtualRequest]] = {}
    for request in local_virtual_requests:
        grouped_requests.setdefault(request.spin_label, []).append(request)

    unrestricted = parsed_job.orbitals is not None and parsed_job.orbitals.spin_mode == SpinMode.UNRESTRICTED
    if unrestricted:
        if 'total' in grouped_bonds or 'total' in grouped_requests:
            raise ValueError(
                "Unrestricted active-space construction requires spin-resolved alpha or beta inputs; "
                "a total-density orbital cannot be assigned safely to one spin space."
            )
        ordered_labels: list[str] = ['alpha', 'beta']
    else:
        ordered_labels = ['total'] if ('total' in grouped_bonds or 'total' in grouped_requests) else []
    for label in grouped_bonds:
        if label not in ordered_labels:
            ordered_labels.append(label)
    for label in grouped_requests:
        if label not in ordered_labels:
            ordered_labels.append(label)

    if not ordered_labels:
        ordered_labels = ['alpha', 'beta'] if unrestricted else ['total']

    return [
        (label, grouped_bonds.get(label, []), grouped_requests.get(label, []))
        for label in ordered_labels
    ]


def _strategy(mode: OrthogonalizationMode | str) -> OrthogonalizationStrategy:
    normalized_mode = mode if isinstance(mode, OrthogonalizationMode) else OrthogonalizationMode(mode)
    return _STRATEGIES[normalized_mode]


def _build_channel_orbitals(
    parsed_job: ParsedJob,
    projected_density: np.ndarray,
    occupied_projector: np.ndarray,
    virtual_projector: np.ndarray,
    orbitals: list[tuple[str, str, int | None, tuple[int, ...], np.ndarray, float, float | None, np.ndarray | None, np.ndarray | None, dict[str, object]]],
) -> list[OrthogonalizedOrbital]:
    built: list[OrthogonalizedOrbital] = []
    for label, role, source_index, centers, vector, reference_occupation, orthogonalized_occupation, reference_vector, orthogonalized_vector, metadata in orbitals:
        built.append(
            OrthogonalizedOrbital(
                label=label,
                role=role,
                spin_label=str(metadata.get('spin_label', 'total')),
                centers=centers,
                source_result_index=source_index,
                nao_coefficients=vector.tolist(),
                ao_coefficients=_ao_vector_from_nao(parsed_job, vector).tolist(),
                occupation=_occupation(vector, projected_density),
                reference_occupation=reference_occupation,
                orthogonalized_occupation=orthogonalized_occupation,
                reference_nao_coefficients=[] if reference_vector is None else np.array(reference_vector, dtype=float).tolist(),
                reference_ao_coefficients=[] if reference_vector is None else _ao_vector_from_nao(parsed_job, np.array(reference_vector, dtype=float)).tolist(),
                orthogonalized_nao_coefficients=[] if orthogonalized_vector is None else np.array(orthogonalized_vector, dtype=float).tolist(),
                orthogonalized_ao_coefficients=[] if orthogonalized_vector is None else _ao_vector_from_nao(parsed_job, np.array(orthogonalized_vector, dtype=float)).tolist(),
                reference_leakage=None if reference_vector is None else _role_specific_leakage(role, np.array(reference_vector, dtype=float), occupied_projector, virtual_projector),
                orthogonalized_leakage=None if orthogonalized_vector is None else _role_specific_leakage(role, np.array(orthogonalized_vector, dtype=float), occupied_projector, virtual_projector),
                projected_leakage=_role_specific_leakage(role, np.array(vector, dtype=float), occupied_projector, virtual_projector),
                occupied_leakage=_leakage(vector, occupied_projector),
                virtual_leakage=_leakage(vector, virtual_projector),
                metadata=dict(metadata),
            )
        )
    return built


def build_active_space_from_bonds(
    parsed_job: ParsedJob,
    bond_results: list[BondResult],
    *,
    mode: OrthogonalizationMode | str = OrthogonalizationMode.LOWDIN,
    phase_patterns: dict[int, list[int] | list[list[int]]] | None = None,
    source_indices: list[int] | None = None,
    local_virtual_requests: list[LocalVirtualRequest] | None = None,
) -> ActiveSpaceResult:
    """Orthogonalize selected AdNDP bonds, then project them into the reference occupied and virtual subspaces."""

    resolved_mode = mode if isinstance(mode, OrthogonalizationMode) else OrthogonalizationMode(mode)
    strategy = _strategy(resolved_mode)
    atom_slices = _atom_slices(parsed_job)
    channel_results: list[OrthogonalizationChannelResult] = []
    phase_patterns = phase_patterns or {}
    local_virtual_requests = list(local_virtual_requests or [])
    if source_indices is None:
        indexed_bonds = list(enumerate(bond_results))
    else:
        if len(source_indices) != len(bond_results):
            raise ValueError('source_indices must match the selected bond count.')
        indexed_bonds = list(zip(source_indices, bond_results))

    for spin_label, grouped_bonds, grouped_requests in _group_build_inputs(indexed_bonds, local_virtual_requests, parsed_job):
        density = _density_matrix(parsed_job, spin_label)
        _coefficients_nao, occupied_basis, virtual_basis, occupied_projector, virtual_projector, canonical_density, occupied_occupation = _canonical_subspaces_in_nao(parsed_job, spin_label)

        raw_bond_vectors = [np.array(bond.nao_coefficients, dtype=float) for _, bond in grouped_bonds]
        for vector in raw_bond_vectors:
            if vector.size != parsed_job.basis.n_basis:
                raise ValueError('BondResult NAO coefficient vector has inconsistent dimensions.')
        orthogonal_bond_inputs, retained_bonds = _orthogonalize_trials(
            _bond_matrix(raw_bond_vectors, parsed_job.basis.n_basis), strategy,
        )

        bonding_inputs: list[np.ndarray] = []
        bonding_metadata: list[tuple[int, BondResult, float, float, np.ndarray, np.ndarray]] = []
        skipped_bonds: list[dict[str, object]] = []
        skipped_local_virtuals: list[dict[str, object]] = []
        rank_warnings: list[dict[str, object]] = []
        if orthogonal_bond_inputs.shape[1] < len(raw_bond_vectors):
            rank_warnings.append({
                'stage': 'reference_bond_orthogonalization',
                'input_count': len(raw_bond_vectors),
                'output_rank': int(orthogonal_bond_inputs.shape[1]),
                'message': 'Dependent bonding references were removed before orthogonalization.',
            })
        for index, (source_index, bond) in enumerate(grouped_bonds):
            if index in retained_bonds:
                continue
            skipped_bonds.append({
                'source_result_index': source_index,
                'reason': 'linear_dependence_in_bonding_references',
                'centers': list(bond.centers),
            })
        for column_index, input_index in enumerate(retained_bonds):
            source_index, bond = grouped_bonds[input_index]
            reference_vector = raw_bond_vectors[input_index]
            vector = orthogonal_bond_inputs[:, column_index]
            orthogonalized_occupation = _occupation(vector, density)
            occupied_projection = _project(vector, occupied_projector)
            occupied_norm = float(np.linalg.norm(occupied_projection))
            if occupied_norm <= _EPSILON:
                skipped_bonds.append({
                    'source_result_index': source_index,
                    'reason': 'negligible_occupied_projection',
                    'centers': list(bond.centers),
                })
                continue
            bonding_inputs.append(occupied_projection / occupied_norm)
            bonding_metadata.append((source_index, bond, orthogonalized_occupation, occupied_norm, np.array(reference_vector, dtype=float), np.array(vector, dtype=float)))

        orthogonal_bonding, retained_projected_bonds = _orthogonalize_trials(
            _bond_matrix(bonding_inputs, parsed_job.basis.n_basis), strategy,
        )
        if orthogonal_bonding.shape[1] < len(bonding_inputs):
            rank_warnings.append({
                'stage': 'occupied_projection',
                'input_count': len(bonding_inputs),
                'output_rank': int(orthogonal_bonding.shape[1]),
                'message': 'Occupied projection made selected bonding orbitals linearly dependent.',
            })

        for index, (source_index, bond, *_unused) in enumerate(bonding_metadata):
            if index not in retained_projected_bonds:
                skipped_bonds.append({
                    'source_result_index': source_index,
                    'reason': 'linear_dependence_after_occupied_projection',
                    'centers': list(bond.centers),
                })
        bonding_metadata = [bonding_metadata[index] for index in retained_projected_bonds]

        raw_antibond_vectors: list[np.ndarray] = []
        raw_antibond_metadata: list[tuple[int, BondResult, int, list[int], str, float, np.ndarray]] = []
        for source_index, bond, *_unused in bonding_metadata:
            guesses, skipped_entries = _antibond_guesses(parsed_job, bond, atom_slices, phase_patterns.get(source_index))
            for skipped_entry in skipped_entries:
                skipped_bonds.append({
                    'source_result_index': source_index,
                    'reason': skipped_entry.get('reason', 'unknown'),
                    'centers': list(bond.centers),
                    'phase_pattern': list(skipped_entry.get('phase_pattern', [])),
                    'phase_pattern_index': int(skipped_entry.get('phase_pattern_index', 0) or 0),
                })
            for guess in guesses:
                raw_antibond_vectors.append(guess.vector)
                raw_antibond_metadata.append((
                    source_index,
                    bond,
                    int(guess.pattern_index),
                    list(guess.phase_pattern),
                    guess.method,
                    _occupation(guess.vector, density),
                    np.array(guess.vector, dtype=float),
                ))

        antibond_inputs: list[np.ndarray] = []
        antibond_metadata: list[tuple[int, BondResult, int, float, list[int], str, float, float, np.ndarray, np.ndarray]] = []
        orthogonal_antibond_inputs, retained_antibonds = _orthogonalize_trials(
            _bond_matrix(raw_antibond_vectors, parsed_job.basis.n_basis), strategy,
        )
        if len(retained_antibonds) < len(raw_antibond_metadata):
            rank_warnings.append({
                'stage': 'reference_antibond_orthogonalization',
                'input_count': len(raw_antibond_metadata),
                'output_rank': int(orthogonal_antibond_inputs.shape[1]),
                'message': 'One or more antibonding phase patterns are linearly dependent and were removed.',
            })
        for index, antibond_entry in enumerate(raw_antibond_metadata):
            if index in retained_antibonds:
                continue
            source_index, bond, pattern_index, phase_pattern, _method, _reference_occupation, _reference_vector = antibond_entry
            skipped_bonds.append({
                'source_result_index': source_index,
                'reason': 'linear_dependence_in_antibonding_references',
                'centers': list(bond.centers),
                'phase_pattern': list(phase_pattern),
                'phase_pattern_index': pattern_index,
            })
        for column_index, input_index in enumerate(retained_antibonds):
            antibond_entry = raw_antibond_metadata[input_index]
            source_index, bond, pattern_index, phase_pattern, method, reference_occupation, reference_vector = antibond_entry
            vector = orthogonal_antibond_inputs[:, column_index]
            orthogonalized_occupation = _occupation(vector, density)
            virtual_projection = _project(vector, virtual_projector)
            projection_norm = float(np.linalg.norm(virtual_projection))
            if projection_norm <= _EPSILON:
                skipped_bonds.append({
                    'source_result_index': source_index,
                    'reason': 'negligible_virtual_projection',
                    'centers': list(bond.centers),
                    'phase_pattern': list(phase_pattern),
                    'phase_pattern_index': pattern_index,
                })
                continue
            antibond_inputs.append(virtual_projection / projection_norm)
            antibond_metadata.append((
                source_index,
                bond,
                pattern_index,
                orthogonalized_occupation,
                phase_pattern,
                method,
                projection_norm,
                reference_occupation,
                np.array(reference_vector, dtype=float),
                np.array(vector, dtype=float),
            ))

        orthogonal_antibonding, retained_projected_antibonds = _orthogonalize_trials(
            _bond_matrix(antibond_inputs, parsed_job.basis.n_basis), strategy,
        )
        if orthogonal_antibonding.shape[1] < len(antibond_inputs):
            rank_warnings.append({
                'stage': 'virtual_projection',
                'input_count': len(antibond_inputs),
                'output_rank': int(orthogonal_antibonding.shape[1]),
                'message': 'Virtual projection made selected antibonding orbitals linearly dependent.',
            })

        for index, (source_index, bond, pattern_index, _, pattern, *_unused) in enumerate(antibond_metadata):
            if index not in retained_projected_antibonds:
                skipped_bonds.append({
                    'source_result_index': source_index,
                    'reason': 'linear_dependence_after_virtual_projection',
                    'centers': list(bond.centers),
                    'phase_pattern_index': pattern_index,
                    'phase_pattern': list(pattern),
                })
        antibond_metadata = [antibond_metadata[index] for index in retained_projected_antibonds]

        manual_virtual_payloads: list[tuple[str, str, int | None, tuple[int, ...], np.ndarray, float, float | None, np.ndarray | None, np.ndarray | None, dict[str, object]]] = []
        manual_virtual_basis_columns: list[np.ndarray] = []
        local_request_counter = 0
        for request in grouped_requests:
            try:
                normalized_shell = _normalize_shell_label(request.shell_label)
            except ValueError as exc:
                skipped_local_virtuals.append({
                    'atom_index': request.atom_index,
                    'spin_label': request.spin_label,
                    'shell_label': request.shell_label,
                    'reason': str(exc),
                })
                continue
            shell_indices = _local_virtual_shell_indices(parsed_job, atom_slices, request.atom_index, normalized_shell)
            if not shell_indices:
                skipped_local_virtuals.append({
                    'atom_index': request.atom_index,
                    'spin_label': request.spin_label,
                    'shell_label': normalized_shell,
                    'reason': 'shell_not_found',
                })
                continue
            raw_request_matrix = np.zeros((parsed_job.basis.n_basis, len(shell_indices)), dtype=float)
            request_metadata: list[tuple[int, np.ndarray, float, str]] = []
            for column_index, basis_index in enumerate(shell_indices):
                raw_request_matrix[basis_index, column_index] = 1.0
                reference_vector = np.array(raw_request_matrix[:, column_index], dtype=float)
                request_metadata.append((
                    basis_index,
                    reference_vector,
                    _occupation(reference_vector, density),
                    parsed_job.nbo.nao_labels[basis_index] if parsed_job.nbo is not None and basis_index < len(parsed_job.nbo.nao_labels) else str(basis_index + 1),
                ))
            orthogonalized_request_matrix = _trim_zero_columns(strategy.orthogonalize(raw_request_matrix))
            projected_request_matrix = _project(orthogonalized_request_matrix, virtual_projector)
            fixed_virtual_basis = orthogonal_antibonding if not manual_virtual_basis_columns else (
                np.column_stack([orthogonal_antibonding, *manual_virtual_basis_columns])
                if orthogonal_antibonding.size or manual_virtual_basis_columns
                else np.zeros((parsed_job.basis.n_basis, 0), dtype=float)
            )
            if fixed_virtual_basis.size:
                projected_request_matrix -= fixed_virtual_basis @ (fixed_virtual_basis.T @ projected_request_matrix)
            projected_request_matrix, retained_naos = _orthogonalize_trials(projected_request_matrix, strategy)
            if 0 < len(retained_naos) < len(shell_indices):
                rank_warnings.append({
                    'stage': 'local_virtual_projection',
                    'input_count': len(shell_indices),
                    'output_rank': len(retained_naos),
                    'message': f'Projection removed trial NAOs for atom {request.atom_index}, shell {normalized_shell}.',
                })
            if projected_request_matrix.size == 0 or projected_request_matrix.shape[1] == 0:
                skipped_local_virtuals.append({
                    'atom_index': request.atom_index,
                    'spin_label': request.spin_label,
                    'shell_label': normalized_shell,
                    'reason': 'negligible_virtual_projection',
                })
                continue
            atom = parsed_job.molecule.atoms[int(request.atom_index) - 1]
            for column_index, input_index in enumerate(retained_naos):
                vector = projected_request_matrix[:, column_index]
                manual_virtual_basis_columns.append(vector)
                _, reference_vector, reference_occupation, nao_label = request_metadata[input_index]
                orthogonalized_vector = orthogonalized_request_matrix[:, input_index]
                projection_norm = float(np.linalg.norm(_project(orthogonalized_vector, virtual_projector)))
                local_request_counter += 1
                manual_virtual_payloads.append((
                    f'local_virtual_{spin_label}_{local_request_counter}',
                    'manual_virtual',
                    None,
                    (int(request.atom_index),),
                    vector,
                    reference_occupation,
                    _occupation(orthogonalized_vector, density),
                    reference_vector,
                    orthogonalized_vector,
                    {
                        'spin_label': spin_label,
                        'center_labels': [f'{atom.symbol}{int(request.atom_index)}'],
                        'shell_label': normalized_shell,
                        'construction_method': 'local_virtual_shell',
                        'projection_norm': projection_norm,
                        'source_nao_label': nao_label,
                    },
                ))

        orthogonal_manual_virtuals = _bond_matrix(manual_virtual_basis_columns, parsed_job.basis.n_basis)

        bonding_payloads: list[tuple[str, str, int | None, tuple[int, ...], np.ndarray, float, float | None, np.ndarray | None, np.ndarray | None, dict[str, object]]] = []
        for column_index in range(len(bonding_metadata)):
            source_index, bond, orthogonalized_occupation, projection_norm, reference_vector, orthogonalized_vector = bonding_metadata[column_index]
            vector = orthogonal_bonding[:, column_index]
            bonding_payloads.append((
                f'bonding_{spin_label}_{column_index + 1}',
                'bonding',
                source_index,
                tuple(int(center) for center in bond.centers),
                vector,
                float(bond.occupancy),
                orthogonalized_occupation,
                reference_vector,
                orthogonalized_vector,
                {
                    'spin_label': spin_label,
                    'source_centers': list(bond.centers),
                    'source_occupancy': float(bond.occupancy),
                    'projection_norm': projection_norm,
                    'center_labels': list(bond.metadata.get('center_labels', [])),
                },
            ))

        antibond_payloads: list[tuple[str, str, int | None, tuple[int, ...], np.ndarray, float, float | None, np.ndarray | None, np.ndarray | None, dict[str, object]]] = []
        for column_index in range(len(antibond_metadata)):
            source_index, bond, pattern_index, orthogonalized_occupation, phase_pattern, method, projection_norm, reference_occupation, reference_vector, orthogonalized_vector = antibond_metadata[column_index]
            vector = orthogonal_antibonding[:, column_index]
            antibond_payloads.append((
                f'antibonding_{spin_label}_{column_index + 1}',
                'antibonding',
                source_index,
                tuple(int(center) for center in bond.centers),
                vector,
                reference_occupation,
                orthogonalized_occupation,
                reference_vector,
                orthogonalized_vector,
                {
                    'spin_label': spin_label,
                    'source_centers': list(bond.centers),
                    'source_occupancy': float(bond.occupancy),
                    'projection_norm': projection_norm,
                    'center_labels': list(bond.metadata.get('center_labels', [])),
                    'phase_pattern': list(phase_pattern),
                    'phase_pattern_index': int(pattern_index),
                    'construction_method': method,
                },
            ))

        selected_virtual_basis = _trim_zero_columns(_bond_matrix([
            *([orthogonal_antibonding[:, index] for index in range(orthogonal_antibonding.shape[1])] if orthogonal_antibonding.size else []),
            *([orthogonal_manual_virtuals[:, index] for index in range(orthogonal_manual_virtuals.shape[1])] if orthogonal_manual_virtuals.size else []),
        ], parsed_job.basis.n_basis))
        occupied_complement = _trim_zero_columns(_complete_subspace(occupied_basis, orthogonal_bonding, strategy))
        virtual_complement = _trim_zero_columns(_complete_subspace(virtual_basis, selected_virtual_basis, strategy))
        occupied_complement_payloads = [
            (
                f'occupied_complement_{spin_label}_{column_index + 1}',
                'occupied_complement',
                None,
                (),
                occupied_complement[:, column_index],
                occupied_occupation,
                None,
                None,
                None,
                {'spin_label': spin_label, 'construction_method': 'occupied_complement'},
            )
            for column_index in range(occupied_complement.shape[1])
        ]
        virtual_complement_payloads = [
            (
                f'virtual_complement_{spin_label}_{column_index + 1}',
                'virtual_complement',
                None,
                (),
                virtual_complement[:, column_index],
                0.0,
                None,
                None,
                None,
                {'spin_label': spin_label, 'construction_method': 'virtual_complement'},
            )
            for column_index in range(virtual_complement.shape[1])
        ]

        bonding_orbitals = _build_channel_orbitals(
            parsed_job,
            canonical_density,
            occupied_projector,
            virtual_projector,
            bonding_payloads,
        )
        antibonding_orbitals = _build_channel_orbitals(
            parsed_job,
            canonical_density,
            occupied_projector,
            virtual_projector,
            antibond_payloads,
        )
        manual_virtual_orbitals = _build_channel_orbitals(
            parsed_job,
            canonical_density,
            occupied_projector,
            virtual_projector,
            manual_virtual_payloads,
        )
        occupied_complement_orbitals = _build_channel_orbitals(
            parsed_job,
            canonical_density,
            occupied_projector,
            virtual_projector,
            occupied_complement_payloads,
        )
        virtual_complement_orbitals = _build_channel_orbitals(
            parsed_job,
            canonical_density,
            occupied_projector,
            virtual_projector,
            virtual_complement_payloads,
        )

        multicenter_trials = []
        for source_index, bond, *_unused in bonding_metadata:
            if len(bond.centers) <= 2:
                continue
            partners = [orbital for orbital in antibonding_orbitals if orbital.source_result_index == source_index]
            multicenter_trials.append({
                'source_result_index': source_index,
                'centers': list(bond.centers),
                'explicit_patterns': bool(phase_patterns.get(source_index)),
                'retained_partners': len(partners),
                'retained_patterns': [orbital.metadata['phase_pattern'] for orbital in partners],
            })

        diagnostics = {
            'multicenter_trials': multicenter_trials,
            'selected_bond_count': len(grouped_bonds),
            'requested_local_virtual_count': len(grouped_requests),
            'bonding_count': len(bonding_orbitals),
            'antibonding_count': len(antibonding_orbitals),
            'manual_virtual_count': len(manual_virtual_orbitals),
            'occupied_complement_count': len(occupied_complement_orbitals),
            'virtual_complement_count': len(virtual_complement_orbitals),
            'occupied_rank': int(occupied_basis.shape[1]),
            'virtual_rank': int(virtual_basis.shape[1]),
            'bonding_overlap_matrix': np.array(orthogonal_bonding.T @ orthogonal_bonding, dtype=float).tolist(),
            'antibonding_overlap_matrix': np.array(orthogonal_antibonding.T @ orthogonal_antibonding, dtype=float).tolist(),
            'manual_virtual_overlap_matrix': np.array(orthogonal_manual_virtuals.T @ orthogonal_manual_virtuals, dtype=float).tolist() if orthogonal_manual_virtuals.size else [],
            'bond_antibond_overlap_matrix': np.array(orthogonal_bonding.T @ orthogonal_antibonding, dtype=float).tolist() if orthogonal_bonding.size and orthogonal_antibonding.size else [],
            'antibond_manual_virtual_overlap_matrix': np.array(orthogonal_antibonding.T @ orthogonal_manual_virtuals, dtype=float).tolist() if orthogonal_antibonding.size and orthogonal_manual_virtuals.size else [],
            'projector_closure_error': float(np.max(np.abs(occupied_projector + virtual_projector - np.eye(occupied_projector.shape[0], dtype=float)))),
            'full_space_count': len(bonding_orbitals)
            + len(antibonding_orbitals)
            + len(manual_virtual_orbitals)
            + len(occupied_complement_orbitals)
            + len(virtual_complement_orbitals),
            'skipped_bonds': skipped_bonds,
            'skipped_local_virtuals': skipped_local_virtuals,
            'warnings': rank_warnings,
        }
        channel_results.append(
            OrthogonalizationChannelResult(
                spin_label=spin_label,
                mode=resolved_mode,
                bonding_orbitals=bonding_orbitals,
                antibonding_orbitals=antibonding_orbitals,
                manual_virtual_orbitals=manual_virtual_orbitals,
                occupied_complement_orbitals=occupied_complement_orbitals,
                virtual_complement_orbitals=virtual_complement_orbitals,
                diagnostics=diagnostics,
            )
        )

    metadata = {
        'input_bond_count': len(bond_results),
        'requested_local_virtual_count': len(local_virtual_requests),
        'supported_two_center_bonds': sum(1 for bond in bond_results if len(bond.centers) == 2),
        'multicenter_bonds': sum(1 for bond in bond_results if len(bond.centers) > 2),
        'spin_mode': parsed_job.orbitals.spin_mode.value if parsed_job.orbitals is not None else SpinMode.RESTRICTED.value,
        'full_orbital_count': sum(
            len(channel.bonding_orbitals)
            + len(channel.antibonding_orbitals)
            + len(channel.manual_virtual_orbitals)
            + len(channel.occupied_complement_orbitals)
            + len(channel.virtual_complement_orbitals)
            for channel in channel_results
        ),
        'warnings': [
            {'spin_label': channel.spin_label, **warning}
            for channel in channel_results
            for warning in channel.diagnostics.get('warnings', [])
            if isinstance(warning, dict)
        ],
    }
    return ActiveSpaceResult(mode=resolved_mode, channels=channel_results, metadata=metadata)


def build_active_space_from_bundle(
    bundle: RunBundle,
    *,
    result_indices: list[int] | None = None,
    mode: OrthogonalizationMode | str = OrthogonalizationMode.LOWDIN,
    phase_patterns: dict[int, list[int] | list[list[int]]] | None = None,
    local_virtual_requests: list[LocalVirtualRequest] | None = None,
) -> ActiveSpaceResult:
    """Convenience wrapper around a run bundle and selected result indices."""

    selected_indices = result_indices if result_indices is not None else list(range(len(bundle.results)))
    selected_results = [bundle.results[index] for index in selected_indices]
    result = build_active_space_from_bonds(
        bundle.parsed_job,
        selected_results,
        mode=mode,
        phase_patterns=phase_patterns,
        source_indices=selected_indices,
        local_virtual_requests=local_virtual_requests,
    )
    result.metadata['bundle_result_indices'] = list(selected_indices)
    return result
