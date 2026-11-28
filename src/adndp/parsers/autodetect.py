"""Backend autodetection helpers."""

from __future__ import annotations

from pathlib import Path

from adndp.core.enums import BackendKind
from adndp.parsers.base import BaseParser, ParseError
from adndp.parsers.gaussian_nbo import GaussianNboParser
from adndp.parsers.orca_nbo import OrcaNboParser
from adndp.parsers.qchem_nbo import QchemNboParser
from adndp.utils.text import read_text

PARSERS: tuple[type[BaseParser], ...] = (OrcaNboParser, GaussianNboParser, QchemNboParser)


def get_parser(path: Path) -> type[BaseParser]:
    """Return the parser class that should handle a given file."""
    text = read_text(path)
    for parser_cls in PARSERS:
        if parser_cls.can_parse(path, text=text):
            return parser_cls
    raise ParseError(f"Could not detect a supported backend for: {path}")


def detect_backend(path: Path) -> BackendKind:
    """Return the backend enum for a given file."""
    return get_parser(path).backend
