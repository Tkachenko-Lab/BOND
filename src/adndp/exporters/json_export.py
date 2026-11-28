"""JSON exporter."""

from __future__ import annotations

from pathlib import Path

from adndp._version import __version__
from adndp.core.results import RunBundle
from adndp.services.project_io import to_jsonable, write_json


def export_json(path: Path, bundle: RunBundle) -> None:
    """Write a run bundle to JSON."""
    write_json(path, {**to_jsonable(bundle), "software_version": __version__})
