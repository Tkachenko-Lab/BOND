"""Helpers for writing project outputs and serializing dataclasses."""

from __future__ import annotations

import json
import shutil
from dataclasses import fields, is_dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path


def to_jsonable(value):
    """Recursively convert dataclasses and framework objects into JSON-safe values."""
    if is_dataclass(value):
        return {field.name: to_jsonable(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


def ensure_output_dir(input_path: Path, requested_output_dir: str | None = None) -> Path:
    """Create and return the output directory for a run."""
    if requested_output_dir:
        output_dir = Path(requested_output_dir)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = input_path.resolve().parent.parent / "runs" / f"{input_path.stem}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def copy_output_tree(source_dir: Path, destination_dir: Path) -> list[Path]:
    """Copy a run output tree into another directory and return copied file paths."""
    source_dir = Path(source_dir).resolve()
    destination_dir = Path(destination_dir).resolve()
    try:
        destination_dir.relative_to(source_dir)
    except ValueError:
        pass
    else:
        raise ValueError("Choose an export directory outside the current run output folder.")

    destination_dir.mkdir(parents=True, exist_ok=True)

    copied_paths: list[Path] = []
    for source_path in source_dir.rglob("*"):
        if not source_path.is_file():
            continue
        relative_path = source_path.relative_to(source_dir)
        target_path = destination_dir / relative_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if source_path != target_path:
            shutil.copy2(source_path, target_path)
        copied_paths.append(target_path)
    return copied_paths


def write_text(path: Path, text: str) -> None:
    """Write plain text to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, payload) -> None:
    """Write a JSON payload to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(payload), indent=2), encoding="utf-8")
