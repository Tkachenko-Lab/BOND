"""Symmetry adaptation for near-degenerate planar AdNDP subspaces."""

from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np


_CARTESIAN_P_PATTERN = re.compile(r"\(\s*(\d+)\s*p([xyz])\s*\)", re.IGNORECASE)
_S_SHELL_PATTERN = re.compile(r"\(\s*\d+\s*s\s*\)", re.IGNORECASE)


@dataclass(slots=True)
class PlanarSymmetryAdaptation:
    """A symmetry-adapted representation of one two-orbital density block."""

    original_occupations: np.ndarray
    local_vectors: np.ndarray
    occupation_matrix: np.ndarray
    symmetry_eigenvalues: np.ndarray
    supported_weights: np.ndarray
    plane_normal: np.ndarray
    density_contribution: np.ndarray
    max_density_offdiagonal: float


def descending_eigensystem(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return real eigenvalues and eigenvectors ordered from largest to smallest."""
    if matrix.size == 0:
        return np.zeros(0, dtype=float), np.zeros((0, 0), dtype=float)
    symmetric = 0.5 * (np.asarray(matrix, dtype=float) + np.asarray(matrix, dtype=float).T)
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    order = np.argsort(eigenvalues)[::-1]
    values = np.real(np.asarray(eigenvalues[order], dtype=float))
    vectors = np.real(np.asarray(eigenvectors[:, order], dtype=float))
    for column in range(vectors.shape[1]):
        phase_index = int(np.argmax(np.abs(vectors[:, column])))
        if vectors[phase_index, column] < 0.0:
            vectors[:, column] *= -1.0
    return values, vectors


def near_degenerate_occupations(
    eigenvalues: np.ndarray,
    threshold: float,
    tolerance: float,
    *,
    include_threshold_margin: bool = False,
) -> np.ndarray:
    """Return the leading contiguous eigenvalue cluster within the ON tolerance."""
    values = np.asarray(eigenvalues, dtype=float)
    if values.size < 2:
        return np.zeros(0, dtype=float)
    minimum = float(threshold) - (float(tolerance) if include_threshold_margin else 0.0)
    if values[0] < float(threshold):
        return np.zeros(0, dtype=float)
    count = 1
    for value in values[1:]:
        if values[0] - value > float(tolerance) or value < minimum:
            break
        count += 1
    if count < 2:
        return np.zeros(0, dtype=float)
    return np.array(values[:count], dtype=float, copy=True)


def molecular_plane_normal(atoms, tolerance: float = 1e-3) -> tuple[np.ndarray | None, str]:
    """Find a reliable best-fit molecular plane for a non-linear planar geometry."""
    if len(atoms) < 3:
        return None, "at least three atoms are required to define a molecular plane"
    coordinates = np.array([[atom.x, atom.y, atom.z] for atom in atoms], dtype=float)
    centered = coordinates - np.mean(coordinates, axis=0)
    _left, singular_values, right = np.linalg.svd(centered, full_matrices=False)
    if singular_values.size < 2 or singular_values[1] <= 1e-8:
        return None, "the molecular geometry is linear or does not define a unique plane"
    normal = np.asarray(right[-1], dtype=float)
    normal_norm = float(np.linalg.norm(normal))
    if normal_norm <= 1e-12:
        return None, "the molecular plane normal is numerically undefined"
    normal /= normal_norm
    maximum_distance = float(np.max(np.abs(centered @ normal)))
    if maximum_distance > float(tolerance):
        return None, f"the best-fit molecular plane has a {maximum_distance:.3e} Angstrom maximum deviation"
    phase_index = int(np.argmax(np.abs(normal)))
    if normal[phase_index] < 0.0:
        normal *= -1.0
    return normal, ""


def _planar_sp_reflection(
    nao_labels: list[str],
    basis_indices: list[int],
    atom_slices: list[tuple[int, int]],
    plane_normal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Represent molecular-plane reflection on supported Cartesian s/p NAOs."""
    local_size = len(basis_indices)
    reflection = np.zeros((local_size, local_size), dtype=float)
    supported = np.zeros(local_size, dtype=bool)
    local_positions = {basis_index: position for position, basis_index in enumerate(basis_indices)}
    cartesian_p_reflection = np.eye(3, dtype=float) - 2.0 * np.outer(plane_normal, plane_normal)
    axis_order = {"x": 0, "y": 1, "z": 2}

    for start, stop in atom_slices:
        p_groups: dict[int, dict[str, int]] = {}
        for basis_index in range(start, min(stop, len(nao_labels))):
            local_index = local_positions.get(basis_index)
            if local_index is None:
                continue
            label = str(nao_labels[basis_index])
            if _S_SHELL_PATTERN.search(label):
                reflection[local_index, local_index] = 1.0
                supported[local_index] = True
            p_match = _CARTESIAN_P_PATTERN.search(label)
            if p_match:
                principal = int(p_match.group(1))
                p_groups.setdefault(principal, {})[p_match.group(2).lower()] = local_index
        for components in p_groups.values():
            if set(components) != {"x", "y", "z"}:
                continue
            positions = [components[axis] for axis in ("x", "y", "z")]
            reflection[np.ix_(positions, positions)] = cartesian_p_reflection
            supported[positions] = True
    return reflection, supported


def adapt_planar_two_orbital_subspace(
    partition: np.ndarray,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    nao_labels: list[str],
    basis_indices: list[int],
    atom_slices: list[tuple[int, int]],
    atoms,
    *,
    planarity_tolerance: float = 1e-3,
    minimum_supported_weight: float = 0.7,
    minimum_parity_separation: float = 0.5,
    minimum_parity_magnitude: float = 0.75,
) -> tuple[PlanarSymmetryAdaptation | None, str]:
    """Rotate a two-orbital cluster into even and odd molecular-plane parity."""
    values = np.asarray(eigenvalues, dtype=float)
    vectors = np.asarray(eigenvectors, dtype=float)
    if values.size != 2 or vectors.ndim != 2 or vectors.shape[1] != 2:
        return None, "only two-orbital near-degenerate groups are currently symmetry-adapted"

    plane_normal, reason = molecular_plane_normal(atoms, tolerance=planarity_tolerance)
    if plane_normal is None:
        return None, reason
    reflection, supported = _planar_sp_reflection(nao_labels, basis_indices, atom_slices, plane_normal)
    if not np.any(supported):
        return None, "no complete Cartesian s/p NAO blocks were available for planar reflection"

    input_supported_weights = np.sum(vectors[supported, :] ** 2, axis=0)
    if float(np.min(input_supported_weights)) < float(minimum_supported_weight):
        return None, "the near-degenerate orbitals do not have enough supported Cartesian s/p NAO weight"

    restricted_reflection = 0.5 * (vectors.T @ reflection @ vectors + (vectors.T @ reflection @ vectors).T)
    symmetry_values, rotation = np.linalg.eigh(restricted_reflection)
    order = np.argsort(symmetry_values)[::-1]
    symmetry_values = np.asarray(symmetry_values[order], dtype=float)
    rotation = np.asarray(rotation[:, order], dtype=float)
    if symmetry_values[0] - symmetry_values[1] < float(minimum_parity_separation):
        return None, "molecular-plane reflection does not resolve the near-degenerate pair into distinct parities"
    if symmetry_values[0] <= 0.0 or symmetry_values[1] >= 0.0:
        return None, "the near-degenerate pair does not contain both even and odd planar components"
    if float(np.min(np.abs(symmetry_values))) < float(minimum_parity_magnitude):
        return None, "the even/odd planar parity scores are too weak for a reliable symmetry assignment"

    local_vectors = vectors @ rotation
    for column in range(local_vectors.shape[1]):
        phase_index = int(np.argmax(np.abs(local_vectors[:, column])))
        if local_vectors[phase_index, column] < 0.0:
            local_vectors[:, column] *= -1.0
            rotation[:, column] *= -1.0

    occupation_matrix = rotation.T @ np.diag(values) @ rotation
    density_contribution = vectors @ np.diag(values) @ vectors.T
    supported_weights = np.sum(local_vectors[supported, :] ** 2, axis=0)
    offdiagonal = occupation_matrix - np.diag(np.diag(occupation_matrix))
    maximum_offdiagonal = float(np.max(np.abs(offdiagonal))) if offdiagonal.size else 0.0

    # The block identity is the key invariant used during depletion.
    reconstructed = local_vectors @ occupation_matrix @ local_vectors.T
    if not np.allclose(reconstructed, density_contribution, atol=1e-10, rtol=1e-10):
        return None, "the symmetry rotation failed the density-block invariance check"
    if partition.shape != density_contribution.shape:
        return None, "the symmetry-adapted density block has an inconsistent shape"

    return PlanarSymmetryAdaptation(
        original_occupations=np.array(values, copy=True),
        local_vectors=local_vectors,
        occupation_matrix=occupation_matrix,
        symmetry_eigenvalues=symmetry_values,
        supported_weights=supported_weights,
        plane_normal=plane_normal,
        density_contribution=density_contribution,
        max_density_offdiagonal=maximum_offdiagonal,
    ), ""
