"""Native MKL exporter for localized AdNDP orbitals."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from adndp.core.enums import BackendKind
from adndp.core.results import BondResult, RunBundle
from adndp.exporters.molden_export import _atomic_number, _molden_permutation, _shell_component_count
from adndp.services.project_io import write_text

_EPSILON = 1e-12


def _unavailable_content(bundle: RunBundle) -> str:
    return "\n".join(
        [
            "$MKL",
            "#",
            f"# MKL export unavailable for {bundle.parsed_job.backend.value}.",
            "# Missing basis shells, atoms, or localized orbitals.",
            "#",
            "",
        ]
    )


def _ordered_coefficients(result: BondResult, permutation: list[int], basis_size: int) -> list[float]:
    coefficients = list(result.ao_coefficients)
    if len(coefficients) != basis_size:
        raise ValueError("MKL orbital coefficients do not match the AO basis size.")
    if not permutation:
        return coefficients
    return [float(coefficients[index]) for index in permutation]


def _results_by_spin(results: list[BondResult]) -> list[tuple[str, list[BondResult]]]:
    has_beta = any(result.spin_label == "beta" for result in results)
    if not has_beta:
        alpha_results = [result for result in results if result.spin_label != "beta"]
        return [("ALPHA", alpha_results)]
    alpha_results = [result for result in results if result.spin_label == "alpha"]
    beta_results = [result for result in results if result.spin_label == "beta"]
    sections: list[tuple[str, list[BondResult]]] = []
    if alpha_results:
        sections.append(("ALPHA", alpha_results))
    if beta_results:
        sections.append(("BETA", beta_results))
    return sections


def _render_char_mult(bundle: RunBundle) -> list[str]:
    molecule = bundle.parsed_job.molecule
    charge = int(molecule.charge or 0)
    multiplicity = int(molecule.multiplicity or 1)
    return ["$CHAR_MULT", f" {charge:2d} {multiplicity:2d}", "$END", ""]


def _render_coord(bundle: RunBundle) -> list[str]:
    lines = ["$COORD"]
    for atom in bundle.parsed_job.molecule.atoms:
        lines.append(
            f" {_atomic_number(atom.symbol):3d} {atom.x:11.6f} {atom.y:11.6f} {atom.z:11.6f}"
        )
    lines.append("$END")
    lines.append("")
    return lines


def _render_basis(bundle: RunBundle) -> list[str]:
    basis = bundle.parsed_job.basis
    atom_count = bundle.parsed_job.molecule.n_atoms
    lines = ["$BASIS"]
    for atom_index in range(atom_count):
        atom_shells = [shell for shell in basis.shells if shell.atom_index == atom_index]
        for shell in atom_shells:
            component_count = _shell_component_count(shell, basis)
            lines.append(f" {component_count:d} {shell.angular_momentum.upper()} {float(shell.scale_factor):.1f}")
            for primitive in shell.primitives:
                # orca_2mkl normalizes primitives when reading the file.
                lines.append(
                    f" {primitive.exponent:20.12e} {primitive.coefficient:20.12e}"
                )
        lines.append("$$" if atom_index < atom_count - 1 else "$END")
    lines.append("")
    return lines


def _channel_for_spin(bundle: RunBundle, spin_label: str):
    orbitals = bundle.parsed_job.orbitals
    if orbitals is None:
        return None
    if spin_label == "beta":
        return orbitals.beta
    if spin_label == "alpha":
        return orbitals.alpha or orbitals.restricted
    return orbitals.restricted or orbitals.alpha


def _nao_fock_matrix(bundle: RunBundle, spin_label: str) -> np.ndarray | None:
    channel = _channel_for_spin(bundle, spin_label)
    nbo = bundle.parsed_job.nbo
    basis = bundle.parsed_job.basis
    if channel is None or nbo is None or not nbo.ao_to_nao or not channel.energies or not channel.coefficients:
        return None

    ao_to_nao = np.array(nbo.ao_to_nao, dtype=float)
    if ao_to_nao.shape != (basis.n_basis, basis.n_basis):
        return None

    coefficients_ao = np.array(channel.coefficients, dtype=float)
    if coefficients_ao.shape[0] != basis.n_basis or coefficients_ao.shape[1] == 0:
        return None

    orbital_count = min(coefficients_ao.shape[1], len(channel.energies))
    if orbital_count == 0:
        return None

    coefficients_ao = coefficients_ao[:, :orbital_count]
    energies = np.array(channel.energies[:orbital_count], dtype=float)

    nao_from_ao = np.linalg.pinv(ao_to_nao)
    coefficients_nao = np.array(nao_from_ao @ coefficients_ao, dtype=float)
    inverse = np.linalg.pinv(coefficients_nao)
    fock = coefficients_nao @ np.diag(energies) @ inverse
    return np.array(0.5 * (fock + fock.T), dtype=float)


def _result_energy(bundle: RunBundle, result: BondResult, cache: dict[str, np.ndarray | None]) -> float:
    spin_label = result.spin_label if result.spin_label in {"alpha", "beta"} else "total"
    if spin_label not in cache:
        cache[spin_label] = _nao_fock_matrix(bundle, spin_label)
    fock = cache[spin_label]
    if fock is None:
        return 0.0

    vector = np.array(result.nao_coefficients, dtype=float)
    if vector.size != fock.shape[0]:
        return 0.0
    norm = float(np.dot(vector, vector))
    if norm <= _EPSILON:
        return 0.0
    energy = float(np.real(vector.T @ fock @ vector) / norm)
    return energy


def _render_coeff_section(
    label: str,
    results: list[BondResult],
    permutation: list[int],
    basis_size: int,
    orbital_energies: list[float] | None = None,
) -> list[str]:
    lines = [f"$COEFF_{label}"]
    if not results:
        lines.append("$END")
        lines.append("")
        return lines

    ordered_columns = [_ordered_coefficients(result, permutation, basis_size) for result in results]
    energies = list(orbital_energies or [])
    if len(energies) < len(results):
        energies.extend([0.0] * (len(results) - len(energies)))
    block_size = 5
    for start in range(0, len(results), block_size):
        block_columns = ordered_columns[start : start + block_size]
        block_energies = energies[start : start + block_size]
        lines.append(" " + "  ".join(["a1g" for _ in block_columns]))
        lines.append("".join(f"{float(value):13.7f}" for value in block_energies))
        for basis_index in range(basis_size):
            values = [f"{float(column[basis_index]):13.7f}" for column in block_columns]
            lines.append("".join(values))
    lines.append("$END")
    lines.append("")
    return lines


def _render_occ_section(label: str, results: list[BondResult]) -> list[str]:
    lines = [f"$OCC_{label}"]
    if not results:
        lines.append("$END")
        lines.append("")
        return lines

    block_size = 5
    occupations = [float(result.occupancy) for result in results]
    for start in range(0, len(occupations), block_size):
        block = occupations[start : start + block_size]
        lines.append("".join(f"{value:13.7f}" for value in block))
    lines.append("$END")
    lines.append("")
    return lines


def export_mkl(path: Path, bundle: RunBundle, extra_results: list[BondResult] | None = None) -> None:
    """Write localized orbitals as an MKL file when basis-shell data is available."""
    basis = bundle.parsed_job.basis
    export_results = list(bundle.results) + list(extra_results or [])
    if not basis.shells or not bundle.parsed_job.molecule.atoms or not export_results:
        write_text(path, _unavailable_content(bundle))
        return

    if bundle.parsed_job.backend != BackendKind.ORCA_NBO:
        raise ValueError("MKL export requires an ORCA source calculation. Use Molden or JSON for other backends.")
    permutation = _molden_permutation(basis)
    energy_cache: dict[str, np.ndarray | None] = {}
    lines = ["$MKL", "#", "# MKL format file produced by adndp-framework", "#"]
    lines.extend(_render_char_mult(bundle))
    lines.extend(_render_coord(bundle))
    lines.extend(_render_basis(bundle))
    for spin_label, spin_results in _results_by_spin(export_results):
        orbital_energies = [_result_energy(bundle, result, energy_cache) for result in spin_results]
        lines.extend(_render_coeff_section(spin_label, spin_results, permutation, basis.n_basis, orbital_energies))
        lines.extend(_render_occ_section(spin_label, spin_results))
    write_text(path, "\n".join(lines))
