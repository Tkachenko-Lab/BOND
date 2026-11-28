"""Density and NBO-derived models."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class DensityChannel:
    """One density matrix channel."""

    matrix: list[list[float]] = field(default_factory=list)


@dataclass(slots=True)
class NboData:
    """NBO-derived matrices and metadata."""

    nao_labels: list[str] = field(default_factory=list)
    # Historical serialized name. The printed matrix has AO rows and NAO
    # columns, so multiplying it by NAO coefficients produces AO coefficients.
    ao_to_nao: list[list[float]] = field(default_factory=list)
    total_density: DensityChannel | None = None
    alpha_density: DensityChannel | None = None
    beta_density: DensityChannel | None = None
    population_summary: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def nao_to_ao(self) -> list[list[float]]:
        """Return the NAO-in-AO coefficient matrix under its physical name."""
        return self.ao_to_nao
