"""Enum definitions used across the framework."""

from __future__ import annotations

from enum import Enum


class BackendKind(str, Enum):
    GAUSSIAN_NBO = "gaussian_nbo"
    ORCA_NBO = "orca_nbo"
    QCHEM_NBO = "qchem_nbo"


class SpinMode(str, Enum):
    RESTRICTED = "restricted"
    UNRESTRICTED = "unrestricted"


class SearchMode(str, Enum):
    LD = "ld"
    FC = "fc"
    LDFC = "ldfc"


class RunMode(str, Enum):
    RESEARCH = "research"
    BATCH = "batch"
    DIRECT_SEARCH = "direct_search"


class CoreCutMode(str, Enum):
    LEGACY = "legacy"
    SHELL_AWARE = "shell_aware"


class OrthogonalizationMode(str, Enum):
    LOWDIN = "lowdin"
    GRAM_SCHMIDT = "gram_schmidt"
    NONE = "none"
