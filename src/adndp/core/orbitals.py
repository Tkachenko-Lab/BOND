"""Orbital coefficient and occupation models."""

from __future__ import annotations

from dataclasses import dataclass, field

from adndp.core.enums import SpinMode


@dataclass(slots=True)
class OrbitalChannel:
    """One spin channel worth of orbital data."""

    labels: list[str] = field(default_factory=list)
    energies: list[float] = field(default_factory=list)
    occupations: list[float] = field(default_factory=list)
    coefficients: list[list[float]] = field(default_factory=list)


@dataclass(slots=True)
class OrbitalSet:
    """Spin-aware container for MO information."""

    spin_mode: SpinMode = SpinMode.RESTRICTED
    restricted: OrbitalChannel | None = None
    alpha: OrbitalChannel | None = None
    beta: OrbitalChannel | None = None
