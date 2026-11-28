"""Math helpers for geometry-derived quantities."""

from __future__ import annotations

from math import sqrt

from adndp.core.molecule import Atom


def compute_distance_matrix(atoms: list[Atom]) -> list[list[float]]:
    """Compute a full Cartesian distance matrix from atom coordinates."""
    matrix: list[list[float]] = []
    for atom_i in atoms:
        row: list[float] = []
        for atom_j in atoms:
            dx = atom_i.x - atom_j.x
            dy = atom_i.y - atom_j.y
            dz = atom_i.z - atom_j.z
            row.append(sqrt(dx * dx + dy * dy + dz * dz))
        matrix.append(row)
    return matrix
