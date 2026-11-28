"""Basis metadata models."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class BasisPrimitive:
    """One primitive Gaussian inside a contracted shell."""

    exponent: float
    coefficient: float


@dataclass(slots=True)
class BasisShell:
    """One contracted shell assigned to a specific atom."""

    atom_index: int
    angular_momentum: str
    primitives: list[BasisPrimitive] = field(default_factory=list)
    scale_factor: float = 1.0


@dataclass(slots=True)
class BasisFunction:
    """Single AO-like basis label."""

    atom_index: int
    label: str
    shell: str = ""
    backend_label: str = ""


@dataclass(slots=True)
class BasisSetInfo:
    """Basis metadata extracted from an input backend."""

    n_basis: int = 0
    functions: list[BasisFunction] = field(default_factory=list)
    basis_per_atom: list[int] = field(default_factory=list)
    ao_labels: list[str] = field(default_factory=list)
    nao_labels: list[str] = field(default_factory=list)
    shells: list[BasisShell] = field(default_factory=list)
    spherical_d: bool | None = None
    spherical_f: bool | None = None
