"""Q-Chem+NBO parser implementation."""

from __future__ import annotations

import re
from pathlib import Path

from adndp.core.basis import BasisFunction, BasisPrimitive, BasisSetInfo, BasisShell
from adndp.core.density import DensityChannel, NboData
from adndp.core.enums import BackendKind, SpinMode
from adndp.core.molecule import Atom, Molecule
from adndp.core.orbitals import OrbitalChannel, OrbitalSet
from adndp.core.results import ParsedJob
from adndp.parsers.base import BaseParser, ParseError, require_single_point
from adndp.utils.math import compute_distance_matrix
from adndp.utils.text import extract_first_int, read_text

_FLOAT_VALUE = re.compile(r"[-+]?(?:\d+\.\d+|\d+)(?:[DEde][-+]?\d+)?")
_GEOMETRY_LINE = re.compile(
    r"^\s*(\d+)\s+([A-Z][a-z]?)\s+"
    r"(-?\d+(?:\.\d+)?(?:[DEde][-+]?\d+)?)\s+"
    r"(-?\d+(?:\.\d+)?(?:[DEde][-+]?\d+)?)\s+"
    r"(-?\d+(?:\.\d+)?(?:[DEde][-+]?\d+)?)\s*$"
)
_LABEL_PREFIX = re.compile(r"^(?P<symbol>[A-Z][a-z]?)\s*(?P<atom>\d+)\b\s*(?P<shell>.*)$")
_SHELL_LINE = re.compile(r"^([SPDFGH])\s+(\d+)\s+([0-9DdEe+\-.]+)\s*$", re.IGNORECASE)
_PRIMITIVE_LINE = re.compile(r"^\s*([0-9DdEe+\-.]+)\s+([0-9DdEe+\-.]+)\s*$")
_POPULATION_LABELS = (
    "Core",
    "Valence",
    "Natural Minimal Basis",
    "Natural Rydberg Basis",
)


def _parse_float_token(token: str) -> float:
    return float(token.replace("D", "E").replace("d", "e"))


def _find_line_index(lines: list[str], marker: str, start: int = 0) -> int | None:
    for index in range(start, len(lines)):
        if marker in lines[index]:
            return index
    return None


def _is_integer_header(line: str) -> bool:
    tokens = line.split()
    return bool(tokens) and all(token.isdigit() for token in tokens)


def _parse_atoms(lines: list[str]) -> list[Atom]:
    start_index = _find_line_index(lines, "Standard Nuclear Orientation (Angstroms)")
    if start_index is None:
        return []

    atoms: list[Atom] = []
    for line in lines[start_index + 1 :]:
        match = _GEOMETRY_LINE.match(line)
        if match:
            atoms.append(
                Atom(
                    index=int(match.group(1)) - 1,
                    symbol=match.group(2),
                    x=_parse_float_token(match.group(3)),
                    y=_parse_float_token(match.group(4)),
                    z=_parse_float_token(match.group(5)),
                )
            )
            continue
        if atoms:
            break
    return atoms


def _parse_charge_multiplicity(text: str) -> tuple[int | None, int | None]:
    match = re.search(
        r"^\s*\$molecule\s*$\s*^\s*(-?\d+)\s+(\d+)\s*$",
        text,
        re.MULTILINE,
    )
    if match is None:
        return None, None
    return int(match.group(1)), int(match.group(2))


def _parse_mo_channel(
    lines: list[str],
    marker: str,
    n_basis: int,
    occupied_count: int,
    occupation_value: float,
) -> tuple[OrbitalChannel | None, list[str]]:
    start_index = _find_line_index(lines, marker)
    if start_index is None:
        return None, []

    channel = OrbitalChannel(coefficients=[[] for _ in range(n_basis)])
    row_labels: list[str] = []
    line_index = start_index + 1

    while line_index < len(lines):
        while line_index < len(lines) and not _is_integer_header(lines[line_index]):
            stripped = lines[line_index].strip()
            if channel.energies and (
                "MOLECULAR ORBITAL COEFFICIENTS" in stripped
                or stripped.startswith("[Molden Format]")
                or stripped.startswith("Density Matrix")
            ):
                line_index = len(lines)
                break
            line_index += 1
        if line_index >= len(lines):
            break

        orbital_indices = [int(token) for token in lines[line_index].split()]
        if line_index + 1 >= len(lines) or "eigenvalues:" not in lines[line_index + 1]:
            if channel.energies:
                break
            line_index += 1
            continue
        energies = [_parse_float_token(match.group(0)) for match in _FLOAT_VALUE.finditer(lines[line_index + 1])]
        if len(energies) != len(orbital_indices):
            raise ParseError("Unexpected Q-Chem MO eigenvalue block format.")

        line_index += 2
        block_labels: list[str] = []
        for row_index in range(n_basis):
            if line_index >= len(lines):
                raise ParseError("Unexpected end of file inside Q-Chem MO coefficient rows.")
            matches = list(_FLOAT_VALUE.finditer(lines[line_index]))
            if len(matches) < len(orbital_indices) + 1:
                raise ParseError("Malformed Q-Chem MO coefficient row.")
            value_matches = matches[-len(orbital_indices):]
            label = lines[line_index][: value_matches[0].start()].strip()
            label = re.sub(r"^\d+\s+", "", label).strip()
            block_labels.append(label)
            channel.coefficients[row_index].extend(
                _parse_float_token(match.group(0)) for match in value_matches
            )
            line_index += 1

        if not row_labels:
            row_labels = block_labels
        channel.labels.extend(str(index) for index in orbital_indices)
        channel.energies.extend(energies)

    if not channel.energies:
        return None, row_labels
    channel.occupations = [
        occupation_value if index < occupied_count else 0.0
        for index in range(len(channel.energies))
    ]
    return channel, row_labels


def _parse_matrix_row_values(line: str, column_count: int) -> tuple[str, list[float]]:
    matches = list(_FLOAT_VALUE.finditer(line))
    if len(matches) < column_count:
        raise ParseError("Malformed Q-Chem NBO matrix row: not enough numeric values.")
    value_matches = matches[-column_count:]
    label = re.sub(r"^\s*\d+\.\s*", "", line[: value_matches[0].start()]).strip()
    values = [_parse_float_token(match.group(0)) for match in value_matches]
    return label, values


def _parse_square_matrix_section(
    lines: list[str],
    marker: str,
    n_rows: int,
    start: int = 0,
) -> tuple[list[str], list[list[float]]] | None:
    start_index = _find_line_index(lines, marker, start)
    if start_index is None:
        return None

    labels: list[str] = []
    matrix: list[list[float]] = [[] for _ in range(n_rows)]
    line_index = start_index + 1
    while line_index < len(lines):
        stripped = lines[line_index].strip()
        if not stripped or set(stripped.replace(" ", "")) <= {"-"}:
            line_index += 1
            continue
        tokens = lines[line_index].split()
        if len(tokens) >= 2 and tokens[0] in {"AO", "NAO"} and all(token.isdigit() for token in tokens[1:]):
            column_count = len(tokens) - 1
            line_index += 1
            while line_index < len(lines):
                divider = lines[line_index].strip().replace(" ", "")
                if not divider or set(divider) <= {"-"}:
                    line_index += 1
                    continue
                break
            for row_index in range(n_rows):
                if line_index >= len(lines):
                    raise ParseError(f"Unexpected end of file inside Q-Chem NBO matrix section: {marker}")
                label, values = _parse_matrix_row_values(lines[line_index], column_count)
                if len(labels) < n_rows:
                    labels.append(label)
                matrix[row_index].extend(values)
                line_index += 1
            continue
        if labels:
            break
        line_index += 1

    if not labels:
        return None
    if any(len(row) != n_rows for row in matrix):
        raise ParseError(f"Q-Chem NBO matrix section is incomplete: {marker}")
    return labels, matrix


def _parse_molden_basis_shells(lines: list[str], n_basis: int) -> tuple[list[BasisShell], bool | None, bool | None]:
    start_index = next((index for index, line in enumerate(lines) if line.strip().lower() == "[gto]"), None)
    if start_index is None:
        return [], None, None

    shells: list[BasisShell] = []
    current_atom_index: int | None = None
    line_index = start_index + 1
    while line_index < len(lines):
        stripped = lines[line_index].strip()
        if stripped.lower() == "[mo]":
            break
        if not stripped:
            line_index += 1
            continue
        atom_match = re.match(r"^(\d+)\s+0\s*$", stripped)
        if atom_match:
            current_atom_index = int(atom_match.group(1)) - 1
            line_index += 1
            continue
        shell_match = _SHELL_LINE.match(stripped)
        if shell_match and current_atom_index is not None:
            primitive_count = int(shell_match.group(2))
            primitives: list[BasisPrimitive] = []
            for primitive_offset in range(primitive_count):
                primitive_line = lines[line_index + 1 + primitive_offset]
                primitive_match = _PRIMITIVE_LINE.match(primitive_line)
                if primitive_match is None:
                    raise ParseError("Malformed primitive in the Q-Chem Molden basis section.")
                primitives.append(
                    BasisPrimitive(
                        exponent=_parse_float_token(primitive_match.group(1)),
                        coefficient=_parse_float_token(primitive_match.group(2)),
                    )
                )
            shells.append(
                BasisShell(
                    atom_index=current_atom_index,
                    angular_momentum=shell_match.group(1).lower(),
                    scale_factor=_parse_float_token(shell_match.group(3)),
                    primitives=primitives,
                )
            )
            line_index += primitive_count + 1
            continue
        line_index += 1

    has_d = any(shell.angular_momentum == "d" for shell in shells)
    has_f = any(shell.angular_momentum == "f" for shell in shells)
    first_molden_end = _find_line_index(lines, "END OF MOLDEN-FORMAT MOLECULAR ORBITALS", start_index)
    flag_limit = first_molden_end if first_molden_end is not None else len(lines)
    flag_text = "\n".join(lines[start_index:flag_limit])
    spherical_d = True if has_d and any(flag in flag_text for flag in ("[5D]", "[5D7F]", "[5D10F]")) else (False if has_d else None)
    spherical_f = True if has_f and any(flag in flag_text for flag in ("[7F]", "[5D7F]")) else (False if has_f else None)
    if shells and _shell_component_total(shells, spherical_d, spherical_f) != n_basis:
        return [], None, None
    return shells, spherical_d, spherical_f


def _shell_component_total(shells: list[BasisShell], spherical_d: bool | None, spherical_f: bool | None) -> int:
    counts = {"s": 1, "p": 3, "g": 9, "h": 11}
    total = 0
    for shell in shells:
        if shell.angular_momentum == "d":
            total += 5 if spherical_d is not False else 6
        elif shell.angular_momentum == "f":
            total += 7 if spherical_f is not False else 10
        elif shell.angular_momentum in counts:
            total += counts[shell.angular_momentum]
        else:
            raise ParseError(f"Unsupported Q-Chem basis shell: {shell.angular_momentum}")
    return total


def _parse_basis_label(label: str) -> tuple[int, str]:
    match = _LABEL_PREFIX.match(label.strip())
    if match is None:
        return -1, ""
    return int(match.group("atom")) - 1, match.group("shell").strip()


def _build_basis_info(
    n_basis: int,
    source_labels: list[str],
    ao_labels: list[str],
    nao_labels: list[str],
    atom_count: int,
    shells: list[BasisShell],
    spherical_d: bool | None,
    spherical_f: bool | None,
) -> BasisSetInfo:
    basis_per_atom = [0 for _ in range(atom_count)]
    functions: list[BasisFunction] = []
    for label in source_labels:
        atom_index, shell = _parse_basis_label(label)
        if atom_index >= 0:
            basis_per_atom[atom_index] += 1
        functions.append(BasisFunction(atom_index=atom_index, label=label, shell=shell, backend_label=label))
    if source_labels and sum(basis_per_atom) != n_basis:
        raise ParseError(f"Could not map all Q-Chem basis labels to atoms ({sum(basis_per_atom)} of {n_basis}).")
    return BasisSetInfo(
        n_basis=n_basis,
        functions=functions,
        basis_per_atom=basis_per_atom,
        ao_labels=ao_labels,
        nao_labels=nao_labels,
        shells=shells,
        spherical_d=spherical_d,
        spherical_f=spherical_f,
    )


def _parse_population_summary(text: str) -> dict[str, float]:
    summary_source = text.split("*******         Alpha spin orbitals         *******")[0]
    summary: dict[str, float] = {}
    for label in _POPULATION_LABELS:
        match = re.search(rf"^\s*{re.escape(label)}\s+([0-9]+(?:\.[0-9]+)?)", summary_source, re.MULTILINE)
        if match:
            summary[label] = float(match.group(1))
    return summary


def _sum_matrices(left: list[list[float]], right: list[list[float]]) -> list[list[float]]:
    return [
        [left[row][column] + right[row][column] for column in range(len(left[row]))]
        for row in range(len(left))
    ]


class QchemNboParser(BaseParser):
    """Parse Q-Chem outputs containing built-in or external NBO data."""

    backend = BackendKind.QCHEM_NBO
    markers = ("Welcome to Q-Chem",)

    @classmethod
    def can_parse(cls, path: Path, text: str | None = None) -> bool:
        sample = text if text is not None else read_text(path)
        return (
            all(marker in sample for marker in cls.markers)
            and "Standard Nuclear Orientation (Angstroms)" in sample
            and "NAOs in the AO basis:" in sample
            and "NAO density matrix:" in sample
        )

    @classmethod
    def parse(cls, path: Path) -> ParsedJob:
        text = read_text(path)
        lines = text.splitlines()
        require_single_point(lines, geometry_marker='Standard Nuclear Orientation (Angstroms)', job_marker=r'^\s*Welcome to Q-Chem')
        atoms = _parse_atoms(lines)
        charge, multiplicity = _parse_charge_multiplicity(text)
        electron_match = re.search(r"There are\s+(\d+)\s+alpha and\s+(\d+)\s+beta electrons", text)
        alpha_electrons = int(electron_match.group(1)) if electron_match else None
        beta_electrons = int(electron_match.group(2)) if electron_match else None
        n_basis = extract_first_int(text, r"There are\s+\d+\s+shells and\s+(\d+)\s+basis functions")
        if n_basis is None:
            raise ParseError("Could not determine the number of basis functions from the Q-Chem output.")

        alpha_channel, _ = _parse_mo_channel(
            lines, "ALPHA MOLECULAR ORBITAL COEFFICIENTS", n_basis, alpha_electrons or 0, 1.0
        )
        beta_channel, _ = _parse_mo_channel(
            lines, "BETA  MOLECULAR ORBITAL COEFFICIENTS", n_basis, beta_electrons or 0, 1.0
        )
        restricted_channel, _ = _parse_mo_channel(
            lines, "RESTRICTED (RHF) MOLECULAR ORBITAL COEFFICIENTS", n_basis, alpha_electrons or 0, 2.0
        )
        orbitals: OrbitalSet | None
        if alpha_channel is not None and beta_channel is not None:
            orbitals = OrbitalSet(spin_mode=SpinMode.UNRESTRICTED, alpha=alpha_channel, beta=beta_channel)
        elif restricted_channel is not None:
            orbitals = OrbitalSet(spin_mode=SpinMode.RESTRICTED, restricted=restricted_channel)
        else:
            orbitals = None

        ao_to_nao_section = _parse_square_matrix_section(lines, "NAOs in the AO basis:", n_basis)
        if ao_to_nao_section is None:
            raise ParseError("Q-Chem NBO output does not contain the AO-to-NAO transformation.")
        ao_labels, ao_to_nao = ao_to_nao_section

        alpha_index = _find_line_index(lines, "*******         Alpha spin orbitals         *******")
        beta_index = _find_line_index(lines, "*******         Beta  spin orbitals         *******")
        unrestricted_nbo = (
            alpha_index is not None or beta_index is not None
            or (orbitals is not None and orbitals.spin_mode == SpinMode.UNRESTRICTED)
        )
        total_section = alpha_section = beta_section = None
        if alpha_index is not None and beta_index is not None and alpha_index < beta_index:
            alpha_section = _parse_square_matrix_section(lines[:beta_index], "NAO density matrix:", n_basis, start=alpha_index)
            beta_section = _parse_square_matrix_section(lines, "NAO density matrix:", n_basis, start=beta_index)
        elif not unrestricted_nbo:
            total_section = _parse_square_matrix_section(lines, "NAO density matrix:", n_basis)
        if total_section is None and (alpha_section is None or beta_section is None):
            raise ParseError("Q-Chem output is missing a complete NAO density for the reference spin channels.")
        nao_labels = (total_section or alpha_section or beta_section or ([], []))[0]
        total_density = DensityChannel(matrix=total_section[1]) if total_section else None
        alpha_density = DensityChannel(matrix=alpha_section[1]) if alpha_section else None
        beta_density = DensityChannel(matrix=beta_section[1]) if beta_section else None
        if total_density is None and alpha_density is not None and beta_density is not None:
            total_density = DensityChannel(matrix=_sum_matrices(alpha_density.matrix, beta_density.matrix))

        shells, spherical_d, spherical_f = _parse_molden_basis_shells(lines, n_basis)
        molecule = Molecule(
            atoms=atoms,
            charge=charge,
            multiplicity=multiplicity,
            declared_atom_count=len(atoms),
            distances=compute_distance_matrix(atoms),
        )
        basis = _build_basis_info(
            n_basis=n_basis,
            source_labels=ao_labels,
            ao_labels=ao_labels,
            nao_labels=nao_labels,
            atom_count=molecule.n_atoms,
            shells=shells,
            spherical_d=spherical_d,
            spherical_f=spherical_f,
        )
        nbo = NboData(
            nao_labels=nao_labels,
            ao_to_nao=ao_to_nao,
            total_density=total_density,
            alpha_density=alpha_density,
            beta_density=beta_density,
            population_summary=_parse_population_summary(text),
            metadata={
                "has_total_density": total_density is not None,
                "has_alpha_density": alpha_density is not None,
                "has_beta_density": beta_density is not None,
            },
        )

        channels = [
            channel
            for channel in (
                orbitals.restricted if orbitals else None,
                orbitals.alpha if orbitals else None,
                orbitals.beta if orbitals else None,
            )
            if channel is not None
        ]
        printed_orbital_counts = [len(channel.energies) for channel in channels]
        occupied_counts = [
            sum(occupation > 1e-8 for occupation in channel.occupations)
            for channel in channels
        ]
        expected_occupied_counts = (
            [alpha_electrons, beta_electrons]
            if orbitals and orbitals.spin_mode == SpinMode.UNRESTRICTED
            else [alpha_electrons]
        )
        has_complete_occupied_space = bool(channels) and all(
            expected is not None and actual >= expected
            for actual, expected in zip(occupied_counts, expected_occupied_counts, strict=False)
        )
        metadata = {
            "parse_status": "parsed",
            "parser": cls.__name__,
            "supports_nbo": True,
            "alpha_electrons": alpha_electrons,
            "beta_electrons": beta_electrons,
            "has_spin_resolved_orbitals": orbitals is not None and orbitals.spin_mode == SpinMode.UNRESTRICTED,
            "has_alpha_beta_nbo_blocks": unrestricted_nbo,
            "charge": charge,
            "multiplicity": multiplicity,
            "printed_orbital_counts": printed_orbital_counts,
            "has_complete_orbital_space": bool(channels) and all(count == n_basis for count in printed_orbital_counts),
            "has_complete_occupied_space": has_complete_occupied_space,
            "basis_shells_available_for_export": bool(shells),
        }
        return ParsedJob(
            source_path=str(path),
            backend=cls.backend,
            molecule=molecule,
            basis=basis,
            orbitals=orbitals,
            nbo=nbo,
            metadata=metadata,
        )
