"""Configuration models for analysis runs."""

from __future__ import annotations

from dataclasses import dataclass, field

from adndp.core.enums import CoreCutMode, RunMode, SearchMode


@dataclass(slots=True)
class ExportConfig:
    """Controls which artifact types should be emitted."""

    write_report: bool = True
    write_json: bool = True
    write_csv: bool = True
    write_molden: bool = True
    write_mkl: bool = False


@dataclass(slots=True)
class AnalysisConfig:
    """Top-level configuration for a single run."""

    search_mode: SearchMode = SearchMode.LD
    run_mode: RunMode = RunMode.RESEARCH
    max_centers: int | None = None
    occupancy_thresholds: list[float | None] = field(default_factory=list)
    alpha_occupancy_thresholds: list[float | None] = field(default_factory=list)
    beta_occupancy_thresholds: list[float | None] = field(default_factory=list)
    core_threshold: float | None = None
    alpha_core_threshold: float | None = None
    beta_core_threshold: float | None = None
    core_cut_mode: CoreCutMode = CoreCutMode.LEGACY
    direct_search_threshold: float | None = None
    alpha_direct_search_threshold: float | None = None
    beta_direct_search_threshold: float | None = None
    distance_thresholds: list[float | None] = field(default_factory=list)
    degeneracy_tolerance: float = 1e-3
    symmetry_adapt_degenerate: bool = False
    output_dir: str | None = None
    exports: ExportConfig = field(default_factory=ExportConfig)
    notes: str = ""

    def __post_init__(self) -> None:
        """Normalize GUI/CLI string inputs into framework enums."""
        if isinstance(self.search_mode, str):
            self.search_mode = SearchMode(self.search_mode)
        if isinstance(self.run_mode, str):
            self.run_mode = RunMode(self.run_mode)
        if isinstance(self.core_cut_mode, str):
            self.core_cut_mode = CoreCutMode(self.core_cut_mode)
        self.degeneracy_tolerance = max(float(self.degeneracy_tolerance), 0.0)
