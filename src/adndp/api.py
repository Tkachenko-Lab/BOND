"""Public API for the AdNDP framework."""

from __future__ import annotations

from pathlib import Path

from adndp.config.defaults import default_analysis_config
from adndp.config.models import AnalysisConfig
from adndp.core.enums import BackendKind
from adndp.core.results import ParsedJob, RunBundle
from adndp.methods.orthogonalization import (
    ActiveSpaceResult,
    LocalVirtualRequest,
    build_active_space_from_bonds,
    build_active_space_from_bundle,
)
from adndp.parsers.autodetect import detect_backend as detect_backend_for_path
from adndp.parsers.autodetect import get_parser
from adndp.services.run_analysis import run_analysis


def detect_backend(path: str | Path) -> BackendKind:
    """Detect the backend/parser that should handle a file."""
    return detect_backend_for_path(Path(path))


def parse_path(path: str | Path) -> ParsedJob:
    """Parse a Gaussian, ORCA, or Q-Chem NBO output into the normalized job model."""
    resolved_path = Path(path)
    parser_cls = get_parser(resolved_path)
    return parser_cls.parse(resolved_path)


def analyze_path(path: str | Path, config: AnalysisConfig | None = None) -> RunBundle:
    """Run the AdNDP analysis flow for a single input path."""
    resolved_config = config or default_analysis_config()
    return run_analysis(Path(path), resolved_config)


def orthogonalize_results(
    parsed_job: ParsedJob,
    bond_results,
    mode="lowdin",
    *,
    phase_patterns: dict[int, list[int] | list[list[int]]] | None = None,
    source_indices: list[int] | None = None,
    local_virtual_requests: list[LocalVirtualRequest] | None = None,
) -> ActiveSpaceResult:
    """Project selected AdNDP bond results into orthogonal occupied/virtual NAO subspaces."""
    return build_active_space_from_bonds(
        parsed_job,
        list(bond_results),
        mode=mode,
        phase_patterns=phase_patterns,
        source_indices=source_indices,
        local_virtual_requests=local_virtual_requests,
    )


def orthogonalize_bundle(
    bundle: RunBundle,
    result_indices: list[int] | None = None,
    mode="lowdin",
    *,
    phase_patterns: dict[int, list[int] | list[list[int]]] | None = None,
    local_virtual_requests: list[LocalVirtualRequest] | None = None,
) -> ActiveSpaceResult:
    """Orthogonalize selected run-bundle results into a small active-space model."""
    return build_active_space_from_bundle(
        bundle,
        result_indices=result_indices,
        mode=mode,
        phase_patterns=phase_patterns,
        local_virtual_requests=local_virtual_requests,
    )
