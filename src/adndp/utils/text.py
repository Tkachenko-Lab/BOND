"""Text parsing helpers."""

from __future__ import annotations

import re
from pathlib import Path


def read_text(path: Path) -> str:
    """Read text while tolerating minor encoding issues."""
    return path.read_text(encoding="utf-8", errors="replace")


def extract_first_int(text: str, pattern: str) -> int | None:
    """Extract the first integer matching a regex pattern."""
    match = re.search(pattern, text)
    if not match:
        return None
    return int(match.group(1))
