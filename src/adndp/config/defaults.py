"""Default configuration presets."""

from __future__ import annotations

from adndp.config.models import AnalysisConfig
from adndp.core.enums import CoreCutMode, RunMode, SearchMode


def default_analysis_config(
    output_dir: str | None = None,
    *,
    max_centers: int | None = None,
) -> AnalysisConfig:
    """Return the base research-mode configuration."""
    return AnalysisConfig(
        search_mode=SearchMode.LD,
        run_mode=RunMode.RESEARCH,
        max_centers=max_centers,
        output_dir=output_dir,
        core_cut_mode=CoreCutMode.SHELL_AWARE,
    )
