"""CSV exporter for localized bond results."""

from __future__ import annotations

from pathlib import Path

from adndp.core.results import RunBundle
from adndp.services.project_io import write_text



def export_bonds_csv(path: Path, bundle: RunBundle) -> None:
    """Write a flat CSV of localized orbital results."""
    lines = [
        "rank,class,spin_label,centers,center_labels,center_size,occupancy,score,strategy,"
        "fragment_name,orbital_index,near_degenerate,degeneracy_gap,symmetry_adapted,symmetry_parity,degenerate_group_id"
    ]
    for result in bundle.results:
        centers = " ".join(str(center) for center in result.centers)
        center_labels = " ".join(str(label) for label in result.metadata.get("center_labels", []))
        score = result.metadata.get("score", result.occupancy)
        center_size = result.metadata.get("center_size", len(result.centers))
        rank = result.metadata.get("rank", "")
        localization_class = result.metadata.get("localization_class", "valence")
        strategy = result.metadata.get("strategy", "unknown")
        fragment_name = str(result.metadata.get("fragment_name", ""))
        orbital_index = result.metadata.get("orbital_index", "")
        near_degenerate = bool(result.metadata.get("near_degenerate"))
        degeneracy_gap = result.metadata.get("degeneracy_gap", "")
        symmetry_adapted = bool(result.metadata.get("symmetry_adapted"))
        symmetry_parity = result.metadata.get("symmetry_parity", "")
        group_id = result.metadata.get("degenerate_group_id", "")
        lines.append(
            f"{rank},{localization_class},{result.spin_label},{centers},{center_labels},{center_size},{result.occupancy},"
            f"{score},{strategy},{fragment_name},{orbital_index},{near_degenerate},{degeneracy_gap},"
            f"{symmetry_adapted},{symmetry_parity},{group_id}"
        )
    write_text(path, "\n".join(lines) + "\n")
