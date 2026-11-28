"""AdNDP engine with core cut and legacy-style LD/FC/LDFC search order."""

from __future__ import annotations

from itertools import combinations
import re

import numpy as np

from adndp.core.enums import CoreCutMode, SearchMode, SpinMode
from adndp.core.results import AnalysisTraceEvent, BondResult, ParsedJob, RunBundle
from adndp.methods.base import LocalizationMethod
from adndp.methods.search_strategies import describe_search_mode
from adndp.methods.symmetry_adaptation import (
    PlanarSymmetryAdaptation,
    adapt_planar_two_orbital_subspace,
    descending_eigensystem,
    near_degenerate_occupations,
)

_EPSILON = 1e-8
_NAO_DISPLAY_COEFFICIENT_CUTOFF = 1e-2
_ANGULAR_ORDER = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4, "h": 5}
_ELEMENT_SYMBOLS = [
    "",
    "H", "He",
    "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
    "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
]
_ELEMENT_TO_Z = {symbol: index for index, symbol in enumerate(_ELEMENT_SYMBOLS) if symbol}
_S_BLOCK_ATOMIC_NUMBERS = {1, 2, 3, 4, 11, 12, 19, 20, 37, 38, 55, 56, 87, 88}
_NAO_SHELL_PATTERN = re.compile(r"\(\s*(\d+)\s*([A-Za-z])")



def _as_matrix(matrix: list[list[float]]) -> np.ndarray:
    return np.array(matrix, dtype=float, copy=True)



def _trace(matrix: np.ndarray) -> float:
    if matrix.size == 0:
        return 0.0
    return float(np.trace(matrix))


def _normalized_symbol(symbol: str) -> str:
    stripped = str(symbol).strip()
    if not stripped:
        return stripped
    if len(stripped) == 1:
        return stripped.upper()
    return stripped[0].upper() + stripped[1:].lower()



def _atomic_number(symbol: str) -> int | None:
    return _ELEMENT_TO_Z.get(_normalized_symbol(symbol))



def _period_for_atomic_number(atomic_number: int) -> int:
    if atomic_number <= 2:
        return 1
    if atomic_number <= 10:
        return 2
    if atomic_number <= 18:
        return 3
    if atomic_number <= 36:
        return 4
    if atomic_number <= 54:
        return 5
    if atomic_number <= 86:
        return 6
    return 7



def _block_for_atomic_number(atomic_number: int) -> str:
    if 57 <= atomic_number <= 71 or 89 <= atomic_number <= 103:
        return "f"
    if 21 <= atomic_number <= 30 or 39 <= atomic_number <= 48 or 72 <= atomic_number <= 80 or 104 <= atomic_number <= 112:
        return "d"
    if atomic_number in _S_BLOCK_ATOMIC_NUMBERS:
        return "s"
    return "p"



def _parse_nao_shell(label: str) -> tuple[int, str] | None:
    match = _NAO_SHELL_PATTERN.search(str(label))
    if not match:
        return None
    return int(match.group(1)), match.group(2).lower()



def _is_core_eligible_shell(symbol: str, principal: int, angular: str) -> bool:
    atomic_number = _atomic_number(symbol)
    if atomic_number is None:
        return False
    period = _period_for_atomic_number(atomic_number)
    block = _block_for_atomic_number(atomic_number)

    if angular in {"s", "p"}:
        return principal < period
    if angular == "d":
        if block in {"d", "f"}:
            return principal < max(period - 1, 1)
        return principal < period
    if angular == "f":
        if block == "f":
            return principal < max(period - 2, 1)
        return principal < period
    return principal < period



def _build_shell_aware_core_candidates(parsed_job: ParsedJob, atom_slices: list[tuple[int, int]]) -> list[dict[str, object]]:
    if parsed_job.nbo is None or not parsed_job.nbo.nao_labels:
        return []

    grouped: dict[tuple[int, int, str], list[int]] = {}
    labels = parsed_job.nbo.nao_labels
    for atom_index, (start, stop) in enumerate(atom_slices):
        symbol = parsed_job.molecule.atoms[atom_index].symbol
        for basis_index in range(start, min(stop, len(labels))):
            shell_info = _parse_nao_shell(labels[basis_index])
            if shell_info is None:
                continue
            principal, angular = shell_info
            if not _is_core_eligible_shell(symbol, principal, angular):
                continue
            grouped.setdefault((atom_index, principal, angular), []).append(basis_index)

    candidates: list[dict[str, object]] = []
    for (atom_index, principal, angular), basis_indices in sorted(
        grouped.items(),
        key=lambda item: (item[0][0], item[0][1], _ANGULAR_ORDER.get(item[0][2], 99)),
    ):
        candidates.append(
            {
                "centers": (atom_index,),
                "size": 1,
                "basis_indices": basis_indices,
                "center_labels": _center_labels(parsed_job, (atom_index,)),
                "core_shell_label": f"{principal}{angular}",
            }
        )
    return candidates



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



def _candidate_indices(atom_slices: list[tuple[int, int]], centers: tuple[int, ...]) -> list[int]:
    indices: list[int] = []
    for atom_index in centers:
        start, stop = atom_slices[atom_index]
        indices.extend(range(start, stop))
    return indices



def _resolve_distance_cutoff(config, center_size: int, distances: list[list[float]]) -> float | None:
    if center_size <= 1:
        return None
    if config.distance_thresholds:
        threshold_index = center_size - 2
        if 0 <= threshold_index < len(config.distance_thresholds):
            threshold = config.distance_thresholds[threshold_index]
            if threshold is not None:
                return float(threshold)
    return None



def _candidate_is_connected(centers: tuple[int, ...], distances: list[list[float]], cutoff: float | None) -> bool:
    """Require the farthest atom pair in a candidate to satisfy the cutoff."""
    if len(centers) <= 1 or cutoff is None:
        return True

    for left_index, left in enumerate(centers):
        for right in centers[left_index + 1:]:
            if distances[left][right] > cutoff + _EPSILON:
                return False
    return True



def _center_labels(parsed_job: ParsedJob, centers: tuple[int, ...]) -> list[str]:
    return [f"{parsed_job.molecule.atoms[atom_index].symbol}{atom_index + 1}" for atom_index in centers]



def _build_candidate_groups(parsed_job: ParsedJob, config, atom_slices: list[tuple[int, int]]) -> dict[int, list[dict[str, object]]]:
    max_centers = config.max_centers or min(parsed_job.molecule.n_atoms, 3)
    max_centers = max(1, min(max_centers, parsed_job.molecule.n_atoms))
    distances = parsed_job.molecule.distances

    groups: dict[int, list[dict[str, object]]] = {}
    for center_size in range(1, max_centers + 1):
        cutoff = _resolve_distance_cutoff(config, center_size, distances)
        candidates: list[dict[str, object]] = []
        for centers in combinations(range(parsed_job.molecule.n_atoms), center_size):
            if not _candidate_is_connected(centers, distances, cutoff):
                continue
            candidates.append(
                {
                    "centers": centers,
                    "size": center_size,
                    "basis_indices": _candidate_indices(atom_slices, centers),
                    "center_labels": _center_labels(parsed_job, centers),
                }
            )
        groups[center_size] = candidates
    return groups



def _leading_eigenpair(matrix: np.ndarray) -> tuple[float, np.ndarray]:
    """Return the largest occupation and orbital in an orthonormal NAO subspace."""
    eigenvalues, eigenvectors = descending_eigensystem(matrix)
    if eigenvalues.size == 0:
        return 0.0, np.zeros(0, dtype=float)
    # NBO NAOs are orthonormal. Nonorthogonal backends would require a
    # generalized eigenproblem with the corresponding overlap block.
    return max(float(eigenvalues[0]), 0.0), np.array(eigenvectors[:, 0], copy=True)



def _spin_thresholds(config, spin_label: str) -> list[float | None]:
    if spin_label == 'alpha' and config.alpha_occupancy_thresholds:
        return list(config.alpha_occupancy_thresholds)
    if spin_label == 'beta' and config.beta_occupancy_thresholds:
        return list(config.beta_occupancy_thresholds)
    return list(config.occupancy_thresholds)



def _resolve_valence_threshold(config, center_size: int, occupancy_limit: float, spin_label: str) -> float | None:
    thresholds = _spin_thresholds(config, spin_label)
    if thresholds:
        threshold_index = min(center_size - 1, len(thresholds) - 1)
        threshold = thresholds[threshold_index]
        if threshold is None:
            return None
        return float(threshold)

    if occupancy_limit <= 1.5:
        return 0.9

    allowances = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
    allowance = allowances[min(center_size - 1, len(allowances) - 1)]
    return max(0.0, occupancy_limit - (allowance + 0.05))



def _core_threshold(config, occupancy_limit: float, spin_label: str) -> float:
    if spin_label == 'alpha' and config.alpha_core_threshold is not None:
        return float(config.alpha_core_threshold)
    if spin_label == 'beta' and config.beta_core_threshold is not None:
        return float(config.beta_core_threshold)
    if config.core_threshold is not None:
        return float(config.core_threshold)
    return 1.98 if occupancy_limit > 1.5 else 0.99



def _resolve_core_target(parsed_job: ParsedJob) -> int:
    if parsed_job.nbo is None:
        return 0
    core_electrons = float(parsed_job.nbo.population_summary.get("Core", 0.0) or 0.0)
    return max(0, int(round(core_electrons / 2.0)))



def _extract_submatrix(density: np.ndarray, indices: list[int]) -> np.ndarray:
    if not indices:
        return np.zeros((0, 0), dtype=float)
    return np.array(density[np.ix_(indices, indices)], dtype=float, copy=True)



def _evaluate_candidate(
    candidate: dict[str, object],
    residual_density: np.ndarray,
    ao_to_nao: np.ndarray | None,
    nao_labels: list[str],
    atom_slices: list[tuple[int, int]],
    atoms,
) -> dict[str, object]:
    basis_indices = list(candidate["basis_indices"])
    partition = _extract_submatrix(residual_density, basis_indices)
    eigenvalues, eigenvectors = descending_eigensystem(partition)
    if eigenvalues.size:
        occupancy = max(float(eigenvalues[0]), 0.0)
        local_vector = np.array(eigenvectors[:, 0], copy=True)
    else:
        occupancy = 0.0
        local_vector = np.zeros(0, dtype=float)
    nao_vector = np.zeros(residual_density.shape[0], dtype=float)
    if basis_indices and local_vector.size:
        nao_vector[np.array(basis_indices, dtype=int)] = local_vector
    ao_vector = np.dot(ao_to_nao, nao_vector) if ao_to_nao is not None and ao_to_nao.size else np.array(nao_vector, copy=True)
    return {
        "candidate": candidate,
        "partition": partition,
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "occupancy": occupancy,
        "local_vector": local_vector,
        "nao_vector": nao_vector,
        "ao_vector": ao_vector,
        "top_naos": _collect_top_contributors(nao_vector, nao_labels, atom_slices, atoms),
        "atom_weights": _atom_weights(nao_vector, atom_slices, atoms),
    }



def _deplete_candidate(candidate: dict[str, object], residual_density: np.ndarray, occupancy: float, local_vector: np.ndarray) -> None:
    """Subtract one accepted rank-one density contribution in its subspace."""
    basis_indices = list(candidate["basis_indices"])
    if not basis_indices or local_vector.size == 0:
        return
    partition = _extract_submatrix(residual_density, basis_indices)
    partition -= occupancy * np.outer(local_vector, local_vector)
    residual_density[np.ix_(basis_indices, basis_indices)] = partition


def _deplete_candidate_block(
    candidate: dict[str, object],
    residual_density: np.ndarray,
    density_contribution: np.ndarray,
) -> None:
    """Subtract a complete near-degenerate density block from one fragment."""
    basis_indices = list(candidate["basis_indices"])
    contribution = np.asarray(density_contribution, dtype=float)
    if not basis_indices or contribution.shape != (len(basis_indices), len(basis_indices)):
        return
    partition = _extract_submatrix(residual_density, basis_indices) - contribution
    residual_density[np.ix_(basis_indices, basis_indices)] = 0.5 * (partition + partition.T)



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



def _channel_specs(parsed_job: ParsedJob) -> list[dict[str, object]]:
    if parsed_job.nbo is None:
        return []

    channels: list[dict[str, object]] = []
    if parsed_job.nbo.alpha_density is not None and parsed_job.nbo.beta_density is not None:
        channels.append({"label": "alpha", "density": _as_matrix(parsed_job.nbo.alpha_density.matrix), "occupancy_limit": 1.0})
        channels.append({"label": "beta", "density": _as_matrix(parsed_job.nbo.beta_density.matrix), "occupancy_limit": 1.0})
        return channels
    if parsed_job.nbo.total_density is not None:
        occupancy_limit = 2.0 if parsed_job.orbitals is None or parsed_job.orbitals.spin_mode == SpinMode.RESTRICTED else 1.0
        channels.append({"label": "total", "density": _as_matrix(parsed_job.nbo.total_density.matrix), "occupancy_limit": occupancy_limit})
    return channels



def _sort_ranked(evaluations: list[dict[str, object]]) -> list[dict[str, object]]:
    return sorted(
        evaluations,
        key=lambda item: (
            -float(item["occupancy"]),
            int(item["candidate"]["size"]),
            tuple(int(center) for center in item["candidate"]["centers"]),
        ),
    )



def _legacy_residual_allows(residual_density: np.ndarray, occupancy: float, *, inclusive: bool = False) -> bool:
    margin = _trace(residual_density) - float(occupancy)
    if inclusive:
        return margin >= -_EPSILON
    return margin > _EPSILON



def _make_result(
    evaluation: dict[str, object],
    spin_label: str,
    threshold: float,
    order_index: int,
    localization_class: str,
    strategy: str,
) -> BondResult:
    candidate = evaluation["candidate"]
    centers = tuple(int(center) + 1 for center in candidate["centers"])
    return BondResult(
        centers=centers,
        occupancy=float(evaluation["occupancy"]),
        spin_label=spin_label,
        nao_coefficients=list(np.asarray(evaluation["nao_vector"], dtype=float)),
        ao_coefficients=list(np.asarray(evaluation["ao_vector"], dtype=float)),
        metadata={
            "rank": order_index,
            "threshold": threshold,
            "score": float(evaluation["occupancy"]),
            "center_size": int(candidate["size"]),
            "center_labels": list(candidate["center_labels"]),
            "atom_weights": list(evaluation["atom_weights"]),
            "top_naos": list(evaluation["top_naos"]),
            "localization_class": localization_class,
            "strategy": strategy,
        },
    )


def _evaluation_from_local_vector(
    base_evaluation: dict[str, object],
    local_vector: np.ndarray,
    occupancy: float,
    ao_to_nao: np.ndarray | None,
    nao_labels: list[str],
    atom_slices: list[tuple[int, int]],
    atoms,
) -> dict[str, object]:
    """Build normal result diagnostics for a rotated fragment-local vector."""
    candidate = base_evaluation["candidate"]
    basis_indices = list(candidate["basis_indices"])
    full_size = int(np.asarray(base_evaluation["nao_vector"]).size)
    nao_vector = np.zeros(full_size, dtype=float)
    if basis_indices and local_vector.size:
        nao_vector[np.asarray(basis_indices, dtype=int)] = local_vector
    ao_vector = np.dot(ao_to_nao, nao_vector) if ao_to_nao is not None and ao_to_nao.size else np.array(nao_vector, copy=True)
    return {
        "candidate": candidate,
        "occupancy": float(occupancy),
        "local_vector": np.asarray(local_vector, dtype=float),
        "nao_vector": nao_vector,
        "ao_vector": ao_vector,
        "top_naos": _collect_top_contributors(nao_vector, nao_labels, atom_slices, atoms),
        "atom_weights": _atom_weights(nao_vector, atom_slices, atoms),
    }


def _prepare_near_degeneracy(
    evaluation: dict[str, object],
    parsed_job: ParsedJob,
    config,
    threshold: float,
    nao_labels: list[str],
    atom_slices: list[tuple[int, int]],
) -> dict[str, object] | None:
    """Inspect and optionally symmetry-adapt one accepted valence candidate."""
    cached = evaluation.get("near_degeneracy")
    if isinstance(cached, dict):
        return cached
    candidate = evaluation["candidate"]
    if int(candidate["size"]) < 2:
        return None

    tolerance = max(float(config.degeneracy_tolerance), 0.0)
    warning_values = near_degenerate_occupations(
        np.asarray(evaluation["eigenvalues"], dtype=float),
        threshold,
        tolerance,
        include_threshold_margin=True,
    )
    if warning_values.size < 2:
        return None

    info: dict[str, object] = {
        "occupations": warning_values,
        "gap": float(warning_values[0] - warning_values[1]),
        "tolerance": tolerance,
        "adaptation": None,
        "adaptation_reason": "symmetry adaptation was not requested",
    }
    if bool(config.symmetry_adapt_degenerate):
        adaptable_values = near_degenerate_occupations(
            np.asarray(evaluation["eigenvalues"], dtype=float),
            threshold,
            tolerance,
        )
        if adaptable_values.size == 2:
            adaptation, reason = adapt_planar_two_orbital_subspace(
                np.asarray(evaluation["partition"], dtype=float),
                adaptable_values,
                np.asarray(evaluation["eigenvectors"], dtype=float)[:, :2],
                nao_labels,
                list(candidate["basis_indices"]),
                atom_slices,
                parsed_job.molecule.atoms,
            )
            info["adaptation"] = adaptation
            info["adaptation_reason"] = reason
        elif adaptable_values.size > 2:
            info["adaptation_reason"] = "planar reflection cannot uniquely resolve a group containing more than two orbitals"
        else:
            info["adaptation_reason"] = "not every near-degenerate orbital is above the configured acceptance threshold"
    evaluation["near_degeneracy"] = info
    return info


def _acceptance_occupancy_cost(
    evaluation: dict[str, object],
    parsed_job: ParsedJob,
    config,
    threshold: float,
    nao_labels: list[str],
    atom_slices: list[tuple[int, int]],
) -> float:
    """Return the residual-trace budget needed by an optional block acceptance."""
    info = _prepare_near_degeneracy(evaluation, parsed_job, config, threshold, nao_labels, atom_slices)
    if info is not None and isinstance(info.get("adaptation"), PlanarSymmetryAdaptation):
        return float(np.sum(info["adaptation"].original_occupations))
    return float(evaluation["occupancy"])


def _accept_valence_candidate(
    evaluation: dict[str, object],
    residual_density: np.ndarray,
    parsed_job: ParsedJob,
    config,
    spin_label: str,
    threshold: float,
    order_index: int,
    strategy: str,
    atom_slices: list[tuple[int, int]],
    ao_to_nao: np.ndarray | None,
    nao_labels: list[str],
    trace: list[AnalysisTraceEvent],
    extra_metadata: dict[str, object] | None = None,
) -> list[BondResult]:
    """Accept one natural vector or one invariant symmetry-adapted pair."""
    candidate = evaluation["candidate"]
    info = _prepare_near_degeneracy(evaluation, parsed_job, config, threshold, nao_labels, atom_slices)
    warning_metadata: dict[str, object] = {}
    if info is not None:
        occupations = np.asarray(info["occupations"], dtype=float)
        warning_group_id = f"{spin_label}:{'-'.join(str(int(center) + 1) for center in candidate['centers'])}:{order_index}"
        warning_metadata = {
            "near_degenerate": True,
            "near_degenerate_group_id": warning_group_id,
            "near_degenerate_occupations": occupations.tolist(),
            "degeneracy_gap": float(info["gap"]),
            "degeneracy_tolerance": float(info["tolerance"]),
        }
        labels = list(candidate["center_labels"])
        trace.append(
            AnalysisTraceEvent(
                step="near_degeneracy_warning",
                message=(
                    f"Near-degenerate {spin_label} localization subspace on {labels}: "
                    f"ONs {', '.join(f'{value:.8f}' for value in occupations)} "
                    f"(leading gap {float(info['gap']):.3e}). Individual orbitals may be non-unique rotations."
                ),
                data={
                    "spin_label": spin_label,
                    "centers": [int(center) + 1 for center in candidate["centers"]],
                    "center_labels": labels,
                    "center_size": int(candidate["size"]),
                    "occupations": occupations.tolist(),
                    "degeneracy_gap": float(info["gap"]),
                    "degeneracy_tolerance": float(info["tolerance"]),
                },
            )
        )

    adaptation = info.get("adaptation") if info is not None else None
    if isinstance(adaptation, PlanarSymmetryAdaptation):
        _deplete_candidate_block(candidate, residual_density, adaptation.density_contribution)
        group_id = str(warning_metadata["near_degenerate_group_id"])
        common_metadata: dict[str, object] = {
            **warning_metadata,
            "symmetry_adapted": True,
            "symmetry_operation": "molecular_plane_reflection_sp",
            "degenerate_group_id": group_id,
            "degenerate_group_size": 2,
            "degenerate_group_occupancy_matrix": adaptation.occupation_matrix.tolist(),
            "degenerate_group_original_occupations": adaptation.original_occupations.tolist(),
            "symmetry_density_offdiagonal": adaptation.max_density_offdiagonal,
            "symmetry_plane_normal": adaptation.plane_normal.tolist(),
        }
        if extra_metadata:
            common_metadata.update(extra_metadata)

        results: list[BondResult] = []
        for member_index in range(2):
            rotated_evaluation = _evaluation_from_local_vector(
                evaluation,
                adaptation.local_vectors[:, member_index],
                float(adaptation.occupation_matrix[member_index, member_index]),
                ao_to_nao,
                nao_labels,
                atom_slices,
                parsed_job.molecule.atoms,
            )
            result = _make_result(
                rotated_evaluation,
                spin_label,
                threshold,
                order_index + member_index,
                "valence",
                strategy,
            )
            parity = "even" if adaptation.symmetry_eigenvalues[member_index] >= 0.0 else "odd"
            result.metadata.update(common_metadata)
            result.metadata.update(
                {
                    "degenerate_group_member": member_index + 1,
                    "symmetry_parity": parity,
                    "symmetry_eigenvalue": float(adaptation.symmetry_eigenvalues[member_index]),
                    "symmetry_supported_weight": float(adaptation.supported_weights[member_index]),
                }
            )
            results.append(result)
        trace.append(
            AnalysisTraceEvent(
                step="symmetry_adaptation",
                message=(
                    f"Rotated the near-degenerate {spin_label} pair on {list(candidate['center_labels'])} "
                    f"into even/odd molecular-plane parity while preserving its complete density block."
                ),
                data={
                    "spin_label": spin_label,
                    "centers": [int(center) + 1 for center in candidate["centers"]],
                    "center_labels": list(candidate["center_labels"]),
                    "group_id": group_id,
                    "original_occupations": adaptation.original_occupations.tolist(),
                    "adapted_occupations": np.diag(adaptation.occupation_matrix).tolist(),
                    "symmetry_eigenvalues": adaptation.symmetry_eigenvalues.tolist(),
                    "maximum_density_offdiagonal": adaptation.max_density_offdiagonal,
                },
            )
        )
        return results

    result = _accept(
        evaluation,
        residual_density,
        spin_label,
        threshold,
        order_index,
        "valence",
        strategy,
        extra_metadata=extra_metadata,
    )
    if warning_metadata:
        result.metadata.update(warning_metadata)
        if bool(config.symmetry_adapt_degenerate):
            reason = str(info.get("adaptation_reason", "no reliable symmetry adaptation was available"))
            result.metadata["symmetry_adaptation_skipped"] = reason
            trace.append(
                AnalysisTraceEvent(
                    step="symmetry_adaptation_skipped",
                    message=f"Kept the natural near-degenerate vectors on {list(candidate['center_labels'])}: {reason}.",
                    data={
                        "spin_label": spin_label,
                        "centers": [int(center) + 1 for center in candidate["centers"]],
                        "reason": reason,
                    },
                )
            )
    return [result]



def _accept(
    evaluation: dict[str, object],
    residual_density: np.ndarray,
    spin_label: str,
    threshold: float,
    order_index: int,
    localization_class: str,
    strategy: str,
    extra_metadata: dict[str, object] | None = None,
) -> BondResult:
    _deplete_candidate(
        evaluation["candidate"],
        residual_density,
        float(evaluation["occupancy"]),
        np.asarray(evaluation["local_vector"], dtype=float),
    )
    result = _make_result(evaluation, spin_label, threshold, order_index, localization_class, strategy)
    if extra_metadata:
        result.metadata.update(extra_metadata)
    return result



def _run_core_cut(
    parsed_job: ParsedJob,
    residual_density: np.ndarray,
    spin_label: str,
    occupancy_limit: float,
    config,
    candidate_groups: dict[int, list[dict[str, object]]],
    atom_slices: list[tuple[int, int]],
    ao_to_nao: np.ndarray | None,
    nao_labels: list[str],
    trace: list[AnalysisTraceEvent],
    order_offset: int,
) -> list[BondResult]:
    requested_mode = config.core_cut_mode
    active_mode = requested_mode
    reference_core_target = _resolve_core_target(parsed_job)
    if requested_mode == CoreCutMode.SHELL_AWARE:
        core_candidates = _build_shell_aware_core_candidates(parsed_job, atom_slices)
        core_target = sum(len(candidate["basis_indices"]) for candidate in core_candidates)
        if not core_candidates:
            core_candidates = candidate_groups.get(1, [])
            core_target = reference_core_target
            active_mode = CoreCutMode.LEGACY
            trace.append(
                AnalysisTraceEvent(
                    step="core_cut_setup",
                    message=f"Shell-aware core cut could not determine shell subspaces for {spin_label}; falling back to legacy atom-block core cut.",
                    data={"spin_label": spin_label, "requested_mode": requested_mode.value, "active_mode": active_mode.value},
                )
            )
    else:
        core_candidates = candidate_groups.get(1, [])
        core_target = reference_core_target

    if core_target <= 0 or not core_candidates:
        return []

    threshold = _core_threshold(config, occupancy_limit, spin_label)
    trace.append(
        AnalysisTraceEvent(
            step="core_cut_setup",
            message=f"Using {active_mode.value} core cut for {spin_label} with threshold {threshold:.4f} and target {core_target}.",
            data={
                "spin_label": spin_label,
                "requested_mode": requested_mode.value,
                "active_mode": active_mode.value,
                "threshold": threshold,
                "target_core_orbitals": core_target,
                "reference_nbo_core_target": reference_core_target,
                "candidate_count": len(core_candidates),
            },
        )
    )

    accepted: list[BondResult] = []
    while len(accepted) < core_target:
        progress = False
        for candidate in core_candidates:
            evaluation = _evaluate_candidate(candidate, residual_density, ao_to_nao, nao_labels, atom_slices, parsed_job.molecule.atoms)
            residual_trace = _trace(residual_density)
            if float(evaluation["occupancy"]) < threshold or residual_trace - float(evaluation["occupancy"]) < -_EPSILON:
                continue
            extra_metadata = {"core_cut_mode": active_mode.value}
            core_subspace_label = candidate.get("core_shell_label")
            if core_subspace_label:
                extra_metadata["core_subspace_label"] = core_subspace_label
            bond = _accept(
                evaluation,
                residual_density,
                spin_label,
                threshold,
                order_offset + len(accepted) + 1,
                "core",
                "shell_aware_core_cut" if active_mode == CoreCutMode.SHELL_AWARE else "core_cut",
                extra_metadata=extra_metadata,
            )
            accepted.append(bond)
            progress = True
            subspace_note = f" in shell `{core_subspace_label}`" if core_subspace_label else ""
            trace.append(
                AnalysisTraceEvent(
                    step="core_cut",
                    message=f"Accepted a core 1c localization on {bond.metadata.get('center_labels', bond.centers)}{subspace_note} with ON={bond.occupancy:.4f}.",
                    data={
                        "spin_label": spin_label,
                        "centers": list(bond.centers),
                        "occupancy": bond.occupancy,
                        "threshold": threshold,
                        "accepted_core_orbitals": len(accepted),
                        "target_core_orbitals": core_target,
                        "core_cut_mode": active_mode.value,
                        "core_subspace_label": core_subspace_label,
                    },
                )
            )
            if len(accepted) >= core_target:
                break
        if not progress:
            trace.append(
                AnalysisTraceEvent(
                    step="core_cut_warning",
                    message=f"Stopped {active_mode.value} core cut for {spin_label} after finding {len(accepted)} of {core_target} expected core orbitals.",
                    data={
                        "spin_label": spin_label,
                        "found_core_orbitals": len(accepted),
                        "target_core_orbitals": core_target,
                        "threshold": threshold,
                        "core_cut_mode": active_mode.value,
                        "reference_nbo_core_target": reference_core_target,
                    },
                )
            )
            break
    return accepted



def _run_ld_search(
    candidate_groups: dict[int, list[dict[str, object]]],
    residual_density: np.ndarray,
    parsed_job: ParsedJob,
    config,
    spin_label: str,
    occupancy_limit: float,
    atom_slices: list[tuple[int, int]],
    ao_to_nao: np.ndarray | None,
    nao_labels: list[str],
    trace: list[AnalysisTraceEvent],
    order_offset: int,
) -> list[BondResult]:
    accepted: list[BondResult] = []

    for center_size in sorted(candidate_groups):
        candidates = candidate_groups[center_size]
        threshold = _resolve_valence_threshold(config, center_size, occupancy_limit, spin_label)
        if threshold is None:
            trace.append(
                AnalysisTraceEvent(
                    step="candidate_skip",
                    message=f"Skipped {center_size}-center {spin_label} candidates due to the configured ON overrides.",
                    data={
                        "spin_label": spin_label,
                        "center_size": center_size,
                        "reason": "threshold_override_skip",
                    },
                )
            )
            continue
        trace.append(
            AnalysisTraceEvent(
                step="candidate_scan",
                message=f"Prepared {len(candidates)} {center_size}-center candidates for late-depleting {spin_label} sweep search.",
                data={
                    "spin_label": spin_label,
                    "center_size": center_size,
                    "candidate_count": len(candidates),
                    "threshold": threshold,
                },
            )
        )
        sweep_index = 0
        while True:
            sweep_index += 1
            pending: list[dict[str, object]] = []
            sweep_budget = _trace(residual_density)
            for candidate in candidates:
                evaluation = _evaluate_candidate(candidate, residual_density, ao_to_nao, nao_labels, atom_slices, parsed_job.molecule.atoms)
                occupancy = float(evaluation["occupancy"])
                occupancy_cost = _acceptance_occupancy_cost(
                    evaluation,
                    parsed_job,
                    config,
                    threshold,
                    nao_labels,
                    atom_slices,
                )
                if occupancy <= _EPSILON or occupancy < threshold or sweep_budget - occupancy_cost < -_EPSILON:
                    continue
                pending.append(evaluation)
                sweep_budget -= occupancy_cost
            if not pending:
                break
            for evaluation in pending:
                bonds = _accept_valence_candidate(
                    evaluation,
                    residual_density,
                    parsed_job,
                    config,
                    spin_label,
                    threshold,
                    order_offset + len(accepted) + 1,
                    SearchMode.LD.value,
                    atom_slices,
                    ao_to_nao,
                    nao_labels,
                    trace,
                    extra_metadata={"sweep_index": sweep_index},
                )
                for bond in bonds:
                    accepted.append(bond)
                    trace.append(
                        AnalysisTraceEvent(
                            step="accept_localization",
                            message=f"LD accepted a {center_size}-center {spin_label} localization with ON={bond.occupancy:.4f} during sweep {sweep_index}.",
                            data={
                                "spin_label": spin_label,
                                "centers": list(bond.centers),
                                "occupancy": bond.occupancy,
                                "threshold": threshold,
                                "center_size": center_size,
                                "localization_class": "valence",
                                "sweep_index": sweep_index,
                                "symmetry_adapted": bool(bond.metadata.get("symmetry_adapted")),
                                "symmetry_parity": bond.metadata.get("symmetry_parity"),
                            },
                        )
                    )
    return accepted


def _run_fc_search(
    candidate_groups: dict[int, list[dict[str, object]]],
    residual_density: np.ndarray,
    parsed_job: ParsedJob,
    config,
    spin_label: str,
    occupancy_limit: float,
    atom_slices: list[tuple[int, int]],
    ao_to_nao: np.ndarray | None,
    nao_labels: list[str],
    trace: list[AnalysisTraceEvent],
    order_offset: int,
) -> list[BondResult]:
    accepted: list[BondResult] = []

    for center_size in sorted(candidate_groups):
        candidates = candidate_groups[center_size]
        threshold = _resolve_valence_threshold(config, center_size, occupancy_limit, spin_label)
        if threshold is None:
            trace.append(
                AnalysisTraceEvent(
                    step="candidate_skip",
                    message=f"Skipped {center_size}-center {spin_label} candidates due to the configured ON overrides.",
                    data={
                        "spin_label": spin_label,
                        "center_size": center_size,
                        "reason": "threshold_override_skip",
                    },
                )
            )
            continue
        trace.append(
            AnalysisTraceEvent(
                step="candidate_scan",
                message=f"Prepared {len(candidates)} {center_size}-center candidates for found-cut {spin_label} sweep search.",
                data={
                    "spin_label": spin_label,
                    "center_size": center_size,
                    "candidate_count": len(candidates),
                    "threshold": threshold,
                },
            )
        )
        sweep_index = 0
        while True:
            sweep_index += 1
            accepted_this_sweep = 0
            for candidate in candidates:
                evaluation = _evaluate_candidate(candidate, residual_density, ao_to_nao, nao_labels, atom_slices, parsed_job.molecule.atoms)
                occupancy = float(evaluation["occupancy"])
                occupancy_cost = _acceptance_occupancy_cost(
                    evaluation,
                    parsed_job,
                    config,
                    threshold,
                    nao_labels,
                    atom_slices,
                )
                if occupancy <= _EPSILON or occupancy < threshold or _trace(residual_density) - occupancy_cost < -_EPSILON:
                    continue
                bonds = _accept_valence_candidate(
                    evaluation,
                    residual_density,
                    parsed_job,
                    config,
                    spin_label,
                    threshold,
                    order_offset + len(accepted) + 1,
                    SearchMode.FC.value,
                    atom_slices,
                    ao_to_nao,
                    nao_labels,
                    trace,
                    extra_metadata={"sweep_index": sweep_index},
                )
                for bond in bonds:
                    accepted.append(bond)
                    accepted_this_sweep += 1
                    trace.append(
                        AnalysisTraceEvent(
                            step="accept_localization",
                            message=f"FC accepted a {center_size}-center {spin_label} localization with ON={bond.occupancy:.4f} during sweep {sweep_index}.",
                            data={
                                "spin_label": spin_label,
                                "centers": list(bond.centers),
                                "occupancy": bond.occupancy,
                                "threshold": threshold,
                                "center_size": center_size,
                                "localization_class": "valence",
                                "sweep_index": sweep_index,
                                "symmetry_adapted": bool(bond.metadata.get("symmetry_adapted")),
                                "symmetry_parity": bond.metadata.get("symmetry_parity"),
                            },
                        )
                    )
            if accepted_this_sweep == 0:
                break
    return accepted


def _run_ldfc_search(
    candidate_groups: dict[int, list[dict[str, object]]],
    residual_density: np.ndarray,
    parsed_job: ParsedJob,
    config,
    spin_label: str,
    occupancy_limit: float,
    atom_slices: list[tuple[int, int]],
    ao_to_nao: np.ndarray | None,
    nao_labels: list[str],
    trace: list[AnalysisTraceEvent],
    order_offset: int,
) -> list[BondResult]:
    accepted: list[BondResult] = []

    for center_size in sorted(candidate_groups):
        candidates = candidate_groups[center_size]
        threshold = _resolve_valence_threshold(config, center_size, occupancy_limit, spin_label)
        if threshold is None:
            trace.append(
                AnalysisTraceEvent(
                    step="candidate_skip",
                    message=f"Skipped {center_size}-center {spin_label} candidates due to the configured ON overrides.",
                    data={
                        "spin_label": spin_label,
                        "center_size": center_size,
                        "reason": "threshold_override_skip",
                    },
                )
            )
            continue
        ranked = _sort_ranked(
            [
                _evaluate_candidate(candidate, residual_density, ao_to_nao, nao_labels, atom_slices, parsed_job.molecule.atoms)
                for candidate in candidates
            ]
        )
        trace.append(
            AnalysisTraceEvent(
                step="candidate_scan",
                message=f"Ranked {len(ranked)} {center_size}-center candidates for hybrid late-depleting/found-cut {spin_label} search.",
                data={
                    "spin_label": spin_label,
                    "center_size": center_size,
                    "candidate_count": len(ranked),
                    "threshold": threshold,
                },
            )
        )
        for ranked_candidate in ranked:
            initial_occupancy = float(ranked_candidate["occupancy"])
            initial_cost = _acceptance_occupancy_cost(
                ranked_candidate,
                parsed_job,
                config,
                threshold,
                nao_labels,
                atom_slices,
            )
            if initial_occupancy <= _EPSILON or initial_occupancy < threshold or not _legacy_residual_allows(residual_density, initial_cost):
                continue
            bonds = _accept_valence_candidate(
                ranked_candidate,
                residual_density,
                parsed_job,
                config,
                spin_label,
                threshold,
                order_offset + len(accepted) + 1,
                SearchMode.LDFC.value,
                atom_slices,
                ao_to_nao,
                nao_labels,
                trace,
            )
            for bond in bonds:
                accepted.append(bond)
                trace.append(
                    AnalysisTraceEvent(
                        step="accept_localization",
                        message=f"LDFC accepted an initial {center_size}-center {spin_label} localization with ON={bond.occupancy:.4f}.",
                        data={
                            "spin_label": spin_label,
                            "centers": list(bond.centers),
                            "occupancy": bond.occupancy,
                            "threshold": threshold,
                            "center_size": center_size,
                            "localization_class": "valence",
                            "ranked_seed_occupancy": initial_occupancy,
                            "symmetry_adapted": bool(bond.metadata.get("symmetry_adapted")),
                            "symmetry_parity": bond.metadata.get("symmetry_parity"),
                        },
                    )
                )
            last_accepted_occupancy = max((bond.occupancy for bond in bonds), default=0.0)
            while last_accepted_occupancy > _EPSILON and _legacy_residual_allows(
                residual_density,
                last_accepted_occupancy,
            ):
                evaluation = _evaluate_candidate(ranked_candidate["candidate"], residual_density, ao_to_nao, nao_labels, atom_slices, parsed_job.molecule.atoms)
                occupancy_cost = _acceptance_occupancy_cost(
                    evaluation,
                    parsed_job,
                    config,
                    threshold,
                    nao_labels,
                    atom_slices,
                )
                if float(evaluation["occupancy"]) <= _EPSILON or float(evaluation["occupancy"]) < threshold or _trace(residual_density) - occupancy_cost < -_EPSILON:
                    break
                last_accepted_occupancy = float(evaluation["occupancy"])
                bonds = _accept_valence_candidate(
                    evaluation,
                    residual_density,
                    parsed_job,
                    config,
                    spin_label,
                    threshold,
                    order_offset + len(accepted) + 1,
                    SearchMode.LDFC.value,
                    atom_slices,
                    ao_to_nao,
                    nao_labels,
                    trace,
                )
                for bond in bonds:
                    accepted.append(bond)
                    trace.append(
                        AnalysisTraceEvent(
                            step="accept_localization",
                            message=f"LDFC accepted an additional {center_size}-center {spin_label} localization with ON={bond.occupancy:.4f}.",
                            data={
                                "spin_label": spin_label,
                                "centers": list(bond.centers),
                                "occupancy": bond.occupancy,
                                "threshold": threshold,
                                "center_size": center_size,
                                "localization_class": "valence",
                                "symmetry_adapted": bool(bond.metadata.get("symmetry_adapted")),
                                "symmetry_parity": bond.metadata.get("symmetry_parity"),
                            },
                        )
                    )
                last_accepted_occupancy = max((bond.occupancy for bond in bonds), default=0.0)
    return accepted


class AdNDPMethod(LocalizationMethod):
    """Localize the NAO density using the selected depletion order."""

    name = "adndp"

    def run(self, parsed_job: ParsedJob, config) -> RunBundle:
        """Localize core and valence orbitals independently in each spin channel."""
        trace = [
            AnalysisTraceEvent(
                step="initialize",
                message="Initialized the AdNDP engine on normalized NBO data.",
                data={
                    "backend": parsed_job.backend.value,
                    "run_mode": config.run_mode.value,
                    "search_mode": config.search_mode.value,
                    "core_cut_mode": config.core_cut_mode.value,
                },
            ),
            AnalysisTraceEvent(
                step="search_strategy",
                message=describe_search_mode(config.search_mode),
                data={"run_mode": config.run_mode.value},
            ),
        ]

        if parsed_job.nbo is None:
            missing_nbo_reason = str(parsed_job.metadata.get("missing_nbo_reason", "") or "No NBO payload was available for localization.")
            trace.append(
                AnalysisTraceEvent(
                    step="unsupported",
                    message=missing_nbo_reason,
                    data={"status": "missing_nbo", "missing_nbo_reason": missing_nbo_reason},
                )
            )
            summary = {
                "status": "unsupported",
                "engine_stage": "standard_adndp_v1",
                "method": self.name,
                "backend": parsed_job.backend.value,
                "n_atoms": parsed_job.molecule.n_atoms,
                "n_basis": parsed_job.basis.n_basis,
                "missing_nbo_reason": missing_nbo_reason,
            }
            return RunBundle(config=config, parsed_job=parsed_job, trace=trace, summary=summary)

        atom_slices = _build_atom_slices(parsed_job.basis.basis_per_atom, parsed_job.basis.n_basis)
        candidate_groups = _build_candidate_groups(parsed_job, config, atom_slices)
        ao_to_nao = _as_matrix(parsed_job.nbo.ao_to_nao) if parsed_job.nbo.ao_to_nao else None
        nao_labels = parsed_job.nbo.nao_labels
        trace.append(
            AnalysisTraceEvent(
                step="candidate_generation",
                message="Generated atom-center candidates from geometry and basis partitions.",
                data={
                    "candidate_counts": {str(size): len(group) for size, group in candidate_groups.items()},
                    "max_centers": max(candidate_groups) if candidate_groups else 0,
                    "core_cut_mode": config.core_cut_mode.value,
                },
            )
        )

        all_results: list[BondResult] = []
        channel_summaries: list[dict[str, object]] = []
        for channel in _channel_specs(parsed_job):
            spin_label = str(channel["label"])
            occupancy_limit = float(channel["occupancy_limit"])
            residual_density = np.array(channel["density"], dtype=float, copy=True)
            initial_trace = _trace(residual_density)
            trace.append(
                AnalysisTraceEvent(
                    step="channel_start",
                    message=f"Starting {spin_label} AdNDP localization over a density trace of {initial_trace:.4f}.",
                    data={
                        "spin_label": spin_label,
                        "initial_trace": initial_trace,
                        "occupancy_limit": occupancy_limit,
                    },
                )
            )

            core_results = _run_core_cut(
                parsed_job,
                residual_density,
                spin_label,
                occupancy_limit,
                config,
                candidate_groups,
                atom_slices,
                ao_to_nao,
                nao_labels,
                trace,
                len(all_results),
            )
            if config.search_mode == SearchMode.FC:
                valence_results = _run_fc_search(
                    candidate_groups,
                    residual_density,
                    parsed_job,
                    config,
                    spin_label,
                    occupancy_limit,
                    atom_slices,
                    ao_to_nao,
                    nao_labels,
                    trace,
                    len(all_results) + len(core_results),
                )
            elif config.search_mode == SearchMode.LDFC:
                valence_results = _run_ldfc_search(
                    candidate_groups,
                    residual_density,
                    parsed_job,
                    config,
                    spin_label,
                    occupancy_limit,
                    atom_slices,
                    ao_to_nao,
                    nao_labels,
                    trace,
                    len(all_results) + len(core_results),
                )
            else:
                valence_results = _run_ld_search(
                    candidate_groups,
                    residual_density,
                    parsed_job,
                    config,
                    spin_label,
                    occupancy_limit,
                    atom_slices,
                    ao_to_nao,
                    nao_labels,
                    trace,
                    len(all_results) + len(core_results),
                )

            channel_results = core_results + valence_results
            near_degenerate_groups = {
                str(result.metadata["near_degenerate_group_id"])
                for result in channel_results
                if result.metadata.get("near_degenerate_group_id")
            }
            symmetry_adapted_groups = {
                str(result.metadata["degenerate_group_id"])
                for result in channel_results
                if result.metadata.get("symmetry_adapted") and result.metadata.get("degenerate_group_id")
            }
            residual_trace = _trace(residual_density)
            localized_trace = initial_trace - residual_trace
            channel_summary = {
                "spin_label": spin_label,
                "accepted_orbitals": len(channel_results),
                "core_orbitals": len(core_results),
                "valence_orbitals": len(valence_results),
                "initial_trace": initial_trace,
                "localized_trace": localized_trace,
                "residual_trace": residual_trace,
                "core_cut_mode": config.core_cut_mode.value,
                "near_degenerate_groups": len(near_degenerate_groups),
                "symmetry_adapted_groups": len(symmetry_adapted_groups),
            }
            channel_summaries.append(channel_summary)
            trace.append(
                AnalysisTraceEvent(
                    step="channel_complete",
                    message=f"Completed {spin_label} AdNDP localization with {len(core_results)} core and {len(valence_results)} valence orbitals.",
                    data=channel_summary,
                )
            )
            all_results.extend(channel_results)

        summary = {
            "status": "completed",
            "engine_stage": "standard_adndp_v1",
            "method": self.name,
            "backend": parsed_job.backend.value,
            "n_atoms": parsed_job.molecule.n_atoms,
            "n_basis": parsed_job.basis.n_basis,
            "core_cut_mode": config.core_cut_mode.value,
            "accepted_orbitals": len(all_results),
            "core_orbitals": sum(channel["core_orbitals"] for channel in channel_summaries),
            "valence_orbitals": sum(channel["valence_orbitals"] for channel in channel_summaries),
            "near_degenerate_groups": sum(channel["near_degenerate_groups"] for channel in channel_summaries),
            "symmetry_adapted_groups": sum(channel["symmetry_adapted_groups"] for channel in channel_summaries),
            "channels": channel_summaries,
        }
        trace.append(
            AnalysisTraceEvent(
                step="finalize",
                message=f"Finished AdNDP localization with {summary['core_orbitals']} core and {summary['valence_orbitals']} valence orbitals.",
                data={
                    "accepted_orbitals": len(all_results),
                    "core_orbitals": summary["core_orbitals"],
                    "valence_orbitals": summary["valence_orbitals"],
                },
            )
        )
        return RunBundle(config=config, parsed_job=parsed_job, results=all_results, trace=trace, summary=summary)








