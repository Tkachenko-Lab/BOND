"""Markdown report exporter."""

from __future__ import annotations

from adndp.core.results import RunBundle



def _format_result_line(result) -> list[str]:
    localization_class = result.metadata.get("localization_class", "valence")
    center_labels = result.metadata.get("center_labels", [])
    centers = ", ".join(center_labels) if center_labels else ", ".join(str(center) for center in result.centers)
    core_subspace_label = result.metadata.get("core_subspace_label")
    if core_subspace_label:
        centers = f"{centers} / {core_subspace_label}"
    sweep_index = result.metadata.get("sweep_index")
    sweep_text = f", sweep `{sweep_index}`" if sweep_index not in (None, "") else ""
    symmetry_text = ""
    if result.metadata.get("symmetry_adapted"):
        symmetry_text = f", symmetry `{result.metadata.get('symmetry_parity', 'adapted')}`"
    elif result.metadata.get("near_degenerate"):
        symmetry_text = ", near-degenerate warning"

    lines = [
        "- "
        f"`{localization_class}` `{result.spin_label}` `{centers}`: "
        f"ON `{result.occupancy:.4f}` "
        f"(size `{result.metadata.get('center_size', len(result.centers))}`, "
        f"strategy `{result.metadata.get('strategy', 'unknown')}`{sweep_text}{symmetry_text})"
    ]
    atom_weights = result.metadata.get("atom_weights", [])
    if atom_weights:
        lines.append(
            "  weights: "
            + ", ".join(
                f"{item.get('symbol', '?')}{item.get('atom_index', '?')}={item.get('weight', 0.0):.3f}"
                for item in atom_weights[:4]
            )
        )
    top_naos = result.metadata.get("top_naos", [])
    if top_naos:
        lines.append(
            "  top NAOs: "
            + ", ".join(
                f"{item.get('label', '?')}={item.get('coefficient', 0.0):.3f}" for item in top_naos[:4]
            )
        )
    return lines



def _append_grouped_results(lines: list[str], results, empty_message: str) -> None:
    if not results:
        lines.append(empty_message)
        lines.append("")
        return

    spin_order = {"alpha": 0, "beta": 1, "total": 2}
    grouped: dict[str, list[object]] = {}
    for result in results:
        grouped.setdefault(result.spin_label, []).append(result)

    for spin_label in sorted(grouped, key=lambda label: spin_order.get(label, 9)):
        lines.append(f"### {spin_label.capitalize()}")
        lines.append("")
        for result in grouped[spin_label]:
            lines.extend(_format_result_line(result))
        lines.append("")



def render_report(bundle: RunBundle) -> str:
    """Render a Markdown summary for a run bundle."""
    missing_nbo_reason = str(bundle.summary.get("missing_nbo_reason") or bundle.parsed_job.metadata.get("missing_nbo_reason") or "")

    lines = [
        "# AdNDP Run Report",
        "",
        f"- Source: `{bundle.parsed_job.source_path}`",
        f"- Backend: `{bundle.parsed_job.backend.value}`",
        f"- Status: `{bundle.summary.get('status', 'unknown')}`",
        f"- Engine stage: `{bundle.summary.get('engine_stage', 'unknown')}`",
        f"- Search mode: `{bundle.config.search_mode.value}`",
        f"- Run mode: `{bundle.config.run_mode.value}`",
        f"- Core cut mode: `{bundle.config.core_cut_mode.value}`",
        f"- Near-degeneracy tolerance: `{bundle.config.degeneracy_tolerance:.6g}`",
        f"- Symmetry-adapt near-degenerate planar pairs: `{bundle.config.symmetry_adapt_degenerate}`",
        f"- Atoms: `{bundle.parsed_job.molecule.n_atoms}`",
        f"- Basis functions: `{bundle.parsed_job.basis.n_basis}`",
        f"- Accepted localizations: `{bundle.summary.get('accepted_orbitals', len(bundle.results))}`",
        f"- Core orbitals: `{bundle.summary.get('core_orbitals', 0)}`",
        f"- Valence orbitals: `{bundle.summary.get('valence_orbitals', 0)}`",
        f"- Direct fragment localizations: `{bundle.summary.get('direct_fragment_orbitals', 0)}`",
        "",
        "## Summary",
        "",
        "This run used the normalized AdNDP engine with the selected core-cut mode followed by legacy-style `LD`, `FC`, or `LDFC` depletion order. Use `legacy` when you need reproducibility with the old script and `shell_aware` when you need safer treatment of transition-metal and open-shell valence shells.",
        "",
    ]
    if missing_nbo_reason:
        lines.extend([
            "## NBO Status",
            "",
            f"- {missing_nbo_reason}",
            "",
        ])

    channels = bundle.summary.get("channels", [])
    if channels:
        lines.extend(["## Channels", ""])
        for channel in channels:
            lines.append(
                "- "
                f"`{channel.get('spin_label', 'unknown')}`: "
                f"core `{channel.get('core_orbitals', 0)}`, "
                f"valence `{channel.get('valence_orbitals', 0)}`, "
                f"core cut `{channel.get('core_cut_mode', bundle.config.core_cut_mode.value)}`, "
                f"localized trace `{channel.get('localized_trace', 0.0):.4f}`, "
                f"residual trace `{channel.get('residual_trace', 0.0):.4f}`"
                f", near-degenerate groups `{channel.get('near_degenerate_groups', 0)}`"
                f", symmetry-adapted groups `{channel.get('symmetry_adapted_groups', 0)}`"
            )
        lines.append("")

    scientific_warnings = [event for event in bundle.trace if event.step == "near_degeneracy_warning"]
    if scientific_warnings:
        lines.extend(["## Scientific Warnings", ""])
        for event in scientific_warnings:
            lines.append(f"- {event.message}")
        lines.append("")

    core_results = [result for result in bundle.results if result.metadata.get("localization_class") == "core"]
    direct_results = [result for result in bundle.results if result.metadata.get("localization_class") == "direct_fragment"]
    valence_results = [
        result
        for result in bundle.results
        if result.metadata.get("localization_class") not in {"core", "direct_fragment"}
    ]

    lines.extend(["## Core Orbitals", ""])
    _append_grouped_results(lines, core_results, "- No core orbitals were accepted.")

    lines.extend(["## Valence Localizations", ""])
    _append_grouped_results(lines, valence_results, "- No valence localizations were accepted above threshold.")

    lines.extend(["## Direct Fragment Localizations", ""])
    _append_grouped_results(lines, direct_results, "- No direct fragment localizations were committed from residual direct search.")

    lines.extend(["## Trace", ""])
    for event in bundle.trace:
        sweep_index = event.data.get("sweep_index")
        sweep_prefix = f"[sweep {sweep_index}] " if sweep_index not in (None, "") else ""
        lines.append(f"- `{event.step}`: {sweep_prefix}{event.message}")
    return "\n".join(lines) + "\n"
