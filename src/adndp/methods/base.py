"""Base interfaces for localization methods."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from adndp.core.results import ParsedJob, RunBundle

if TYPE_CHECKING:
    from adndp.config.models import AnalysisConfig


class LocalizationMethod(ABC):
    """Abstract method interface for localization and related workflows."""

    name: str

    @abstractmethod
    def run(self, parsed_job: ParsedJob, config: "AnalysisConfig") -> RunBundle:
        """Execute the method against a parsed input."""
