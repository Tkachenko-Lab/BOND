"""Normalized run and result models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from adndp.core.basis import BasisSetInfo
from adndp.core.density import NboData
from adndp.core.enums import BackendKind
from adndp.core.molecule import Molecule
from adndp.core.orbitals import OrbitalSet

if TYPE_CHECKING:
    from adndp.config.models import AnalysisConfig


@dataclass(slots=True)
class ParsedJob:
    """Backend-independent parsed representation of one input file."""

    source_path: str
    backend: BackendKind
    molecule: Molecule
    basis: BasisSetInfo
    orbitals: OrbitalSet | None = None
    nbo: NboData | None = None
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class BondResult:
    """Result of one localized orbital/bond."""

    centers: tuple[int, ...] = ()
    occupancy: float = 0.0
    spin_label: str = "total"
    nao_coefficients: list[float] = field(default_factory=list)
    ao_coefficients: list[float] = field(default_factory=list)
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class AnalysisTraceEvent:
    """Trace record for one engine decision or milestone."""

    step: str
    message: str
    data: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class RunBundle:
    """Top-level result bundle for one parsed and analyzed calculation."""

    config: "AnalysisConfig"
    parsed_job: ParsedJob
    results: list[BondResult] = field(default_factory=list)
    trace: list[AnalysisTraceEvent] = field(default_factory=list)
    summary: dict[str, object] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
