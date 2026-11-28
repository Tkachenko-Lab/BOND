"""Search strategy metadata for AdNDP modes."""

from __future__ import annotations

from adndp.core.enums import SearchMode

SEARCH_MODE_DESCRIPTIONS: dict[SearchMode, str] = {
    SearchMode.LD: "Sweep all candidates for a center size, then deplete the accepted set together before rescanning.",
    SearchMode.FC: "Sweep all candidates in order and cut each accepted localization immediately before continuing.",
    SearchMode.LDFC: "Legacy hybrid: one ranked seed pass per center size followed by repeated cuts on each accepted fragment.",
}


def describe_search_mode(mode: SearchMode) -> str:
    """Return a human-readable description for a configured search mode."""
    return SEARCH_MODE_DESCRIPTIONS[mode]
