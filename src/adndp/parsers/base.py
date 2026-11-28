"""Parser base classes and shared exceptions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
import re

from adndp.core.enums import BackendKind
from adndp.core.results import ParsedJob
from adndp.utils.text import read_text


class ParseError(RuntimeError):
    """Raised when a file cannot be parsed by any supported backend."""


def require_single_point(
    lines: list[str], *, geometry_marker: str, job_marker: str,
    alternate_geometry_marker: str | None = None,
) -> None:
    """Require a single calculation with one geometry and one NAO basis."""
    geometry_blocks = sum(line.strip() == geometry_marker for line in lines)
    alternate_blocks = (
        sum(line.strip() == alternate_geometry_marker for line in lines)
        if alternate_geometry_marker else 0
    )
    job_blocks = sum(bool(re.search(job_marker, line, re.IGNORECASE)) for line in lines)
    nao_blocks = sum(line.strip() == "NAOs in the AO basis:" for line in lines)
    if max(geometry_blocks, alternate_blocks, job_blocks, nao_blocks) > 1:
        raise ParseError(
            "Multiple calculation steps were found. Run a separate single-point NBO "
            "calculation at the geometry you want to analyze."
        )


class BaseParser(ABC):
    """Abstract base class for backend-specific parsers."""

    backend: BackendKind
    markers: tuple[str, ...] = ()

    @classmethod
    def can_parse(cls, path: Path, text: str | None = None) -> bool:
        """Return whether all backend-identifying markers occur in the file."""
        sample = text if text is not None else read_text(path)
        return all(marker in sample for marker in cls.markers)

    @classmethod
    @abstractmethod
    def parse(cls, path: Path) -> ParsedJob:
        """Parse a backend-specific file into a normalized ParsedJob."""
