"""Inspection helpers for residual density and fragment-directed searches."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from adndp.core.results import BondResult, ParsedJob

_EPSILON = 1e-8
_NAO_DISPLAY_COEFFICIENT_CUTOFF = 1e-2


@dataclass(slots=True)
class FragmentSearchResult:
    """One direct-search evaluation over a user-defined fragment."""

    fragment_atoms: list[int]
    fragment_name: str
    orbital_index: int
    spin_label: str
    occupancy: float
    threshold: float
    accepted: bool
    center_labels: list[str]
    atom_weights: list[dict[str, float | int | str]]
    top_naos: list[dict[str, float | int | str]]
    nao_coefficients: list[float]
    ao_coefficients: list[float]
    use_residual_density: bool
    symmetric_search: bool



def _as_matrix(matrix: list[list[float]]) -> np.ndarray:
    return np.array(matrix, dtype=float, copy=True)



def _build_atom_slices(basis_per_atom: list[int], total_basis: int) -> list[tuple[int, int]]:
    slices: list[tuple[int, int]] = []
    start = 0
    for count in basis_per_atom:
        stop = min(start + count, total_basis)
        slices.append((start, stop))
        start = stop
    if slices and start < total_basis:
        slices[-1] = (slices[-1][0], total_basis)
    return slices



def _leading_eigenpair(matrix: np.ndarray) -> tuple[float, np.ndarray]:
    if matrix.size == 0:
        return 0.0, np.zeros(0, dtype=float)
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    index = int(np.argmax(np.real(eigenvalues)))
    occupancy = max(float(np.real(eigenvalues[index])), 0.0)
    vector = np.real(np.array(eigenvectors[:, index], dtype=float))
    if vector.size:
        phase_index = int(np.argmax(np.abs(vector)))
        if vector[phase_index] < 0.0:
            vector = -vector
    return occupancy, vector



def _collect_top_contributors(
    vector: np.ndarray,
    labels: list[str],
    atom_slices: list[tuple[int, int]],
    atoms,
) -> list[dict[str, float | int | str]]:
    contributions: list[dict[str, float | int | str]] = []
    basis_atoms: list[int] = [0] * vector.size
    for atom_index, (start, stop) in enumerate(atom_slices):
        for basis_index in range(start, min(stop, vector.size)):
            basis_atoms[basis_index] = atom_index
    for index, coefficient in enumerate(vector.tolist()):
        if abs(coefficient) <= _NAO_DISPLAY_COEFFICIENT_CUTOFF:
            continue
        label = labels[index] if index < len(labels) else str(index + 1)
        atom_index = basis_atoms[index] if index < len(basis_atoms) else 0
        symbol = atoms[atom_index].symbol if 0 <= atom_index < len(atoms) else "?"
        contributions.append(
            {
                "atom_index": atom_index + 1,
                "symbol": symbol,
                "label": label,
                "coefficient": coefficient,
                "weight": coefficient * coefficient,
            }
        )
    contributions.sort(key=lambda item: abs(float(item["coefficient"])), reverse=True)
    return contributions



def _atom_weights(vector: np.ndarray, atom_slices: list[tuple[int, int]], atoms) -> list[dict[str, float | int | str]]:
    weights: list[dict[str, float | int | str]] = []
    for atom_index, (start, stop) in enumerate(atom_slices):
        weight = float(np.sum(vector[start:stop] ** 2))
        if weight <= 1e-4:
            continue
        weights.append(
            {
                "atom_index": atom_index + 1,
                "symbol": atoms[atom_index].symbol,
                "weight": weight,
            }
        )
    weights.sort(key=lambda item: float(item["weight"]), reverse=True)
    return weights



def _initial_density_channels(parsed_job: ParsedJob) -> dict[str, np.ndarray]:
    if parsed_job.nbo is None:
        return {}

    channels: dict[str, np.ndarray] = {}
    if parsed_job.nbo.alpha_density is not None:
        channels["alpha"] = _as_matrix(parsed_job.nbo.alpha_density.matrix)
    if parsed_job.nbo.beta_density is not None:
        channels["beta"] = _as_matrix(parsed_job.nbo.beta_density.matrix)
    if parsed_job.nbo.total_density is not None and not channels:
        channels["total"] = _as_matrix(parsed_job.nbo.total_density.matrix)
    if "alpha" in channels and "beta" in channels:
        channels["total"] = channels["alpha"] + channels["beta"]
    return channels



def compute_residual_density_matrices(parsed_job: ParsedJob, results: list[BondResult]) -> dict[str, np.ndarray]:
    """Return residual NAO density matrices after subtracting accepted localizations."""
    channels = _initial_density_channels(parsed_job)
    if not channels:
        return channels

    grouped_results: dict[str, list[BondResult]] = {}
    for result in results:
        group_id = result.metadata.get("degenerate_group_id")
        if group_id:
            grouped_results.setdefault(str(group_id), []).append(result)

    processed_groups: set[str] = set()
    for result in results:
        group_id = str(result.metadata.get("degenerate_group_id") or "")
        if group_id and group_id not in processed_groups:
            members = sorted(
                grouped_results.get(group_id, []),
                key=lambda item: int(item.metadata.get("degenerate_group_member", 0)),
            )
            group_size = int(result.metadata.get("degenerate_group_size", 0))
            occupation_matrix = np.asarray(result.metadata.get("degenerate_group_occupancy_matrix", []), dtype=float)
            if (
                group_size > 1
                and len(members) == group_size
                and occupation_matrix.shape == (group_size, group_size)
                and all(len(member.nao_coefficients) == parsed_job.basis.n_basis for member in members)
            ):
                coefficients = np.column_stack([np.asarray(member.nao_coefficients, dtype=float) for member in members])
                depletion = coefficients @ occupation_matrix @ coefficients.T
                if result.spin_label in channels:
                    channels[result.spin_label] = channels[result.spin_label] - depletion
                elif result.spin_label == "total" and "total" in channels:
                    channels["total"] = channels["total"] - depletion
                processed_groups.add(group_id)
                continue
        if group_id in processed_groups:
            continue
        vector = np.array(result.nao_coefficients, dtype=float)
        if vector.size == 0:
            continue
        depletion = float(result.occupancy) * np.outer(vector, vector)
        if result.spin_label in channels:
            channels[result.spin_label] = channels[result.spin_label] - depletion
        elif result.spin_label == "total" and "total" in channels:
            channels["total"] = channels["total"] - depletion

    if "alpha" in channels and "beta" in channels:
        channels["total"] = channels["alpha"] + channels["beta"]
    return channels



def compute_residual_density_by_atom(parsed_job: ParsedJob, results: list[BondResult]) -> list[dict[str, float | int | str]]:
    """Project residual density traces onto atom partitions for GUI diagnostics."""
    residuals = compute_residual_density_matrices(parsed_job, results)
    atom_slices = _build_atom_slices(parsed_job.basis.basis_per_atom, parsed_job.basis.n_basis)

    rows: list[dict[str, float | int | str]] = []
    for atom_index, atom in enumerate(parsed_job.molecule.atoms):
        start, stop = atom_slices[atom_index]
        row: dict[str, float | int | str] = {
            "atom_index": atom.index + 1,
            "symbol": atom.symbol,
        }
        total = 0.0
        for label in ("alpha", "beta", "total"):
            matrix = residuals.get(label)
            if matrix is None or matrix.size == 0:
                continue
            value = float(np.trace(matrix[start:stop, start:stop]))
            row[f"{label}_residual"] = value
            if label == "total":
                total = value
        if "total_residual" not in row:
            total = float(row.get("alpha_residual", 0.0)) + float(row.get("beta_residual", 0.0))
            row["total_residual"] = total
        rows.append(row)
    return rows



def _default_direct_threshold(parsed_job: ParsedJob) -> float:
    if parsed_job.orbitals is not None and parsed_job.orbitals.alpha is not None and parsed_job.orbitals.beta is not None:
        return 0.9
    return 1.75



def _fragment_indices(fragment_atoms: list[int], atom_slices: list[tuple[int, int]]) -> list[int]:
    indices: list[int] = []
    for atom_index in fragment_atoms:
        start, stop = atom_slices[atom_index - 1]
        indices.extend(range(start, stop))
    return indices



def _normalize_fragments(parsed_job: ParsedJob, fragments: list[list[int]]) -> list[list[int]]:
    normalized: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for fragment in fragments:
        valid_fragment = tuple(sorted({atom for atom in fragment if 1 <= atom <= parsed_job.molecule.n_atoms}))
        if not valid_fragment or valid_fragment in seen:
            continue
        seen.add(valid_fragment)
        normalized.append(list(valid_fragment))
    return normalized



def _ao_vector_from_nao(parsed_job: ParsedJob, nao_vector: np.ndarray) -> np.ndarray:
    if parsed_job.nbo is None or not parsed_job.nbo.ao_to_nao:
        return np.array(nao_vector, dtype=float, copy=True)
    ao_to_nao = _as_matrix(parsed_job.nbo.ao_to_nao)
    if ao_to_nao.size == 0:
        return np.array(nao_vector, dtype=float, copy=True)
    return np.dot(ao_to_nao, nao_vector)



def _evaluate_fragment_density(
    parsed_job: ParsedJob,
    residual_density: np.ndarray,
    fragment_atoms: list[int],
    atom_slices: list[tuple[int, int]],
) -> dict[str, object]:
    indices = _fragment_indices(fragment_atoms, atom_slices)
    partition = np.array(residual_density[np.ix_(indices, indices)], dtype=float, copy=True)
    occupancy, local_vector = _leading_eigenpair(partition)
    nao_vector = np.zeros(parsed_job.basis.n_basis, dtype=float)
    if local_vector.size:
        nao_vector[np.array(indices, dtype=int)] = local_vector
    ao_vector = _ao_vector_from_nao(parsed_job, nao_vector)
    return {
        "indices": indices,
        "occupancy": occupancy,
        "local_vector": local_vector,
        "nao_vector": nao_vector,
        "ao_vector": ao_vector,
        "center_labels": [f"{parsed_job.molecule.atoms[atom - 1].symbol}{atom}" for atom in fragment_atoms],
        "atom_weights": _atom_weights(nao_vector, atom_slices, parsed_job.molecule.atoms),
        "top_naos": _collect_top_contributors(
            nao_vector,
            parsed_job.nbo.nao_labels if parsed_job.nbo is not None else [],
            atom_slices,
            parsed_job.molecule.atoms,
        ),
    }



def _deplete_fragment_density(residual_density: np.ndarray, evaluation: dict[str, object]) -> None:
    occupancy = float(evaluation["occupancy"])
    local_vector = np.asarray(evaluation["local_vector"], dtype=float)
    indices = list(evaluation["indices"])
    if occupancy <= _EPSILON or local_vector.size == 0 or not indices:
        return
    partition = np.array(residual_density[np.ix_(indices, indices)], dtype=float, copy=True)
    partition -= occupancy * np.outer(local_vector, local_vector)
    residual_density[np.ix_(indices, indices)] = partition



def _build_fragment_result(
    parsed_job: ParsedJob,
    fragment_atoms: list[int],
    fragment_name: str,
    orbital_index: int,
    spin_label: str,
    threshold: float,
    use_residual_density: bool,
    symmetric_search: bool,
    evaluation: dict[str, object],
) -> FragmentSearchResult:
    return FragmentSearchResult(
        fragment_atoms=list(fragment_atoms),
        fragment_name=fragment_name,
        orbital_index=orbital_index,
        spin_label=spin_label,
        occupancy=float(evaluation["occupancy"]),
        threshold=threshold,
        accepted=float(evaluation["occupancy"]) + _EPSILON >= threshold,
        center_labels=list(evaluation["center_labels"]),
        atom_weights=list(evaluation["atom_weights"]),
        top_naos=list(evaluation["top_naos"]),
        nao_coefficients=list(np.asarray(evaluation["nao_vector"], dtype=float)),
        ao_coefficients=list(np.asarray(evaluation["ao_vector"], dtype=float)),
        use_residual_density=use_residual_density,
        symmetric_search=symmetric_search,
    )



def evaluate_fragment_searches(
    parsed_job: ParsedJob,
    results: list[BondResult],
    fragments: list[list[int]],
    threshold: float | None = None,
    use_residual_density: bool = True,
    orbitals_per_fragment: int = 1,
    symmetric_search: bool = False,
    spin_labels: list[str] | None = None,
    thresholds_by_spin: dict[str, float] | None = None,
) -> list[FragmentSearchResult]:
    """Evaluate direct-search occupancies on one or more user-defined fragments."""
    if parsed_job.nbo is None:
        return []

    normalized_fragments = _normalize_fragments(parsed_job, fragments)
    if not normalized_fragments:
        return []

    atom_slices = _build_atom_slices(parsed_job.basis.basis_per_atom, parsed_job.basis.n_basis)
    channels = compute_residual_density_matrices(parsed_job, results) if use_residual_density else _initial_density_channels(parsed_job)
    if not channels:
        return []

    effective_threshold = threshold if threshold is not None else _default_direct_threshold(parsed_job)
    thresholds_by_spin = {str(key): float(value) for key, value in (thresholds_by_spin or {}).items()}
    selected_spins = {str(label).lower() for label in (spin_labels or []) if str(label).strip()}
    output: list[FragmentSearchResult] = []

    for spin_label, density in channels.items():
        if selected_spins and spin_label.lower() not in selected_spins:
            continue
        residual_density = np.array(density, dtype=float, copy=True)
        spin_threshold = float(thresholds_by_spin.get(spin_label, effective_threshold))
        if symmetric_search and len(normalized_fragments) > 1:
            for orbital_index in range(1, max(1, orbitals_per_fragment) + 1):
                evaluations: list[tuple[int, list[int], dict[str, object]]] = []
                for fragment_index, fragment_atoms in enumerate(normalized_fragments):
                    evaluation = _evaluate_fragment_density(parsed_job, residual_density, fragment_atoms, atom_slices)
                    evaluations.append((fragment_index, fragment_atoms, evaluation))
                evaluations.sort(key=lambda item: (-float(item[2]["occupancy"]), item[0]))
                for fragment_index, fragment_atoms, evaluation in evaluations:
                    output.append(
                        _build_fragment_result(
                            parsed_job,
                            fragment_atoms,
                            f"Fragment {fragment_index + 1}",
                            orbital_index,
                            spin_label,
                            spin_threshold,
                            use_residual_density,
                            True,
                            evaluation,
                        )
                    )
                    _deplete_fragment_density(residual_density, evaluation)
            continue

        for fragment_index, fragment_atoms in enumerate(normalized_fragments):
            for orbital_index in range(1, max(1, orbitals_per_fragment) + 1):
                evaluation = _evaluate_fragment_density(parsed_job, residual_density, fragment_atoms, atom_slices)
                output.append(
                    _build_fragment_result(
                        parsed_job,
                        fragment_atoms,
                        f"Fragment {fragment_index + 1}",
                        orbital_index,
                        spin_label,
                        spin_threshold,
                        use_residual_density,
                        False,
                        evaluation,
                    )
                )
                _deplete_fragment_density(residual_density, evaluation)
    return output



def evaluate_fragment_search(
    parsed_job: ParsedJob,
    results: list[BondResult],
    fragment_atoms: list[int],
    threshold: float | None = None,
    use_residual_density: bool = True,
) -> list[FragmentSearchResult]:
    """Evaluate direct-search occupancies on a single fragment for compatibility."""
    return evaluate_fragment_searches(
        parsed_job,
        results,
        [fragment_atoms],
        threshold=threshold,
        use_residual_density=use_residual_density,
        orbitals_per_fragment=1,
        symmetric_search=False,
    )



def fragment_search_result_to_bond_result(result: FragmentSearchResult, rank: int) -> BondResult:
    """Convert a direct-search result into a bond result suitable for export."""
    strategy = "direct_search_symmetric" if result.symmetric_search else "direct_search_fragment"
    return BondResult(
        centers=tuple(result.fragment_atoms),
        occupancy=result.occupancy,
        spin_label=result.spin_label,
        nao_coefficients=list(result.nao_coefficients),
        ao_coefficients=list(result.ao_coefficients),
        metadata={
            "rank": rank,
            "threshold": result.threshold,
            "score": result.occupancy,
            "center_size": len(result.fragment_atoms),
            "center_labels": list(result.center_labels),
            "atom_weights": list(result.atom_weights),
            "top_naos": list(result.top_naos),
            "localization_class": "direct_fragment",
            "strategy": strategy,
            "fragment_name": result.fragment_name,
            "orbital_index": result.orbital_index,
        },
    )
