"""Helpers for parsing center-specific occupancy and distance thresholds."""

from __future__ import annotations

import re

_SKIP_MARKERS = {"x", "skip", "none"}



def _parse_override_items(
    overrides_text: str,
    *,
    min_center: int,
    max_center: int,
    value_hint: str,
) -> list[tuple[int, float | None]]:
    items: list[tuple[int, float | None]] = []
    for chunk in re.split(r"[;,]+", overrides_text.strip()):
        item = chunk.strip()
        if not item:
            continue
        if "=" in item:
            center_text, value_text = item.split("=", 1)
        elif ":" in item:
            center_text, value_text = item.split(":", 1)
        else:
            raise ValueError(value_hint)

        center_count = int(center_text.strip())
        if center_count < min_center or center_count > max_center:
            raise ValueError(f"Center count {center_count} is outside the current search range {min_center}-{max_center}.")

        normalized_value = value_text.strip().lower()
        value: float | None
        if normalized_value in _SKIP_MARKERS:
            value = None
        else:
            value = float(value_text.strip())
        items.append((center_count, value))
    return items



def build_center_thresholds(global_threshold: float, max_centers: int, overrides_text: str = "") -> list[float | None]:
    """Expand a global threshold into per-center thresholds with optional overrides."""
    if max_centers <= 0:
        return []

    thresholds: list[float | None] = [float(global_threshold) for _ in range(max_centers)]
    if not overrides_text.strip():
        return thresholds

    items = _parse_override_items(
        overrides_text,
        min_center=1,
        max_center=max_centers,
        value_hint="Use center-specific thresholds like `2=1.85, 3=1.70` or `3=x` to skip 3-center bonds.",
    )
    for center_count, value in items:
        thresholds[center_count - 1] = value
    return thresholds



def build_distance_thresholds(max_centers: int, overrides_text: str = "") -> list[float | None]:
    """Parse center-specific distance cutoffs for 2c, 3c, ... searches."""
    if max_centers <= 1:
        return []

    thresholds: list[float | None] = [None for _ in range(max_centers - 1)]
    if not overrides_text.strip():
        return thresholds

    items = _parse_override_items(
        overrides_text,
        min_center=2,
        max_center=max_centers,
        value_hint="Use distance criteria like `2=2.20, 3=2.80`.",
    )
    for center_count, value in items:
        thresholds[center_count - 2] = value
    return thresholds
