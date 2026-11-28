"""Molecular geometry models."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class Atom:
    """Single atom in Cartesian space."""

    index: int
    symbol: str
    x: float
    y: float
    z: float


@dataclass(slots=True)
class Molecule:
    """Molecule metadata and Cartesian geometry."""

    atoms: list[Atom] = field(default_factory=list)
    charge: int | None = None
    multiplicity: int | None = None
    declared_atom_count: int | None = None
    distances: list[list[float]] = field(default_factory=list)

    @property
    def n_atoms(self) -> int:
        """Return the parsed atom count, or the declared count as a fallback."""
        if self.atoms:
            return len(self.atoms)
        return self.declared_atom_count or 0
