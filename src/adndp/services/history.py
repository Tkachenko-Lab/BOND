"""History helpers for run manifests."""

from __future__ import annotations

import json
from pathlib import Path

from adndp.core.results import RunBundle
from adndp.services.project_io import to_jsonable


def append_history(bundle: RunBundle, output_dir: Path) -> Path:
    """Append a one-line history record near the run output directory."""
    history_path = output_dir.parent / "history.jsonl"
    record = {
        "source_path": bundle.parsed_job.source_path,
        "backend": bundle.parsed_job.backend.value,
        "status": bundle.summary.get("status", "unknown"),
        "output_dir": str(output_dir),
    }
    with history_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(to_jsonable(record)) + "\n")
    return history_path


def load_history(history_path: Path) -> list[dict]:
    """Load a history file if it exists."""
    if not history_path.exists():
        return []
    return [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line.strip()]
