"""ORCA+NBO parser implementation."""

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

_COORD_LINE = re.compile(
    r"^\s*([A-Z][a-z]?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*$"
)
_BASIS_ELEMENT_LINE = re.compile(r"^\s*#\s+Basis set for element\s*:\s*([A-Z][a-z]?)\s*$")
_BASIS_SHELL_LINE = re.compile(r"^\s*([SPDFGH])\s+(\d+)\s*$")
_BASIS_PRIMITIVE_LINE = re.compile(
    r"^\s*\d+\s+([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)\s+([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)\s*$"
)
_FLOAT_VALUE_RE = re.compile(r"[-+]?(?:\d+\.\d+|\.\d+)(?:[EeDd][-+]?\d+)?")
_POPULATION_LABELS = (
    "Core",
    "Valence",
    "Natural Minimal Basis",
    "Natural Rydberg Basis",
)



def _find_line_index(lines: list[str], marker: str, start: int = 0) -> int | None:
    for index in range(start, len(lines)):
        if marker in lines[index]:
            return index
    return None



def _parse_atoms_from_coordinates(text: str) -> list[Atom]:
    atoms: list[Atom] = []
    lines = text.splitlines()

    in_coords = False
    for line in lines:
        stripped = line.strip()
        if "CARTESIAN COORDINATES (ANGSTROEM)" in line:
            in_coords = True
            continue
        if not in_coords:
            continue
        if not stripped or stripped.startswith("-"):
            continue
        if stripped.startswith("CARTESIAN COORDINATES (A.U.)"):
            break
        match = _COORD_LINE.match(line)
        if not match:
            if atoms:
                break
            continue
        atoms.append(
            Atom(
                index=len(atoms),
                symbol=match.group(1),
                x=float(match.group(2)),
                y=float(match.group(3)),
                z=float(match.group(4)),
            )
        )
    return atoms



def _is_integer_header(line: str) -> bool:
    tokens = line.split()
    return bool(tokens) and all(token.lstrip("+-").isdigit() for token in tokens)



def _parse_float_tokens(tokens: list[str]) -> list[float]:
    return [float(token) for token in tokens]



def _parse_float_values_from_line(line: str) -> list[float]:
    return [float(match.group(0).replace("D", "E").replace("d", "e")) for match in _FLOAT_VALUE_RE.finditer(line)]



def _parse_orbital_row(line: str, expected_count: int) -> tuple[str, list[float]]:
    matches = list(_FLOAT_VALUE_RE.finditer(line))
    if len(matches) < expected_count:
        raise ParseError("Malformed ORCA MO coefficient row.")
    matches = matches[-expected_count:]
    label = " ".join(line[: matches[0].start()].split())
    values = [float(match.group(0).replace("D", "E").replace("d", "e")) for match in matches]
    return label, values



def _sum_matrices(left: list[list[float]], right: list[list[float]]) -> list[list[float]]:
    return [
        [left[row_index][column_index] + right[row_index][column_index] for column_index in range(len(left[row_index]))]
        for row_index in range(len(left))
    ]



def _parse_basis_label(label: str) -> tuple[int, str]:
    normalized = " ".join(str(label).split())
    if not normalized:
        return -1, ""

    orca_match = re.match(r"^\d+\.\s+[A-Z][a-z]?\s+(\d+)\s*\(\s*([^)]+?)\s*\)$", normalized)
    if orca_match:
        atom_index = int(orca_match.group(1)) - 1
        shell = orca_match.group(2).replace(" ", "")
        return atom_index, shell

    tokens = normalized.split()
    compact_match = re.match(r"^(\d+)([A-Za-z]+)$", tokens[0])
    if compact_match:
        atom_index = int(compact_match.group(1))
        shell = tokens[1] if len(tokens) > 1 else ""
        return atom_index, shell

    if len(tokens) >= 3 and tokens[1].isdigit():
        atom_index = int(tokens[1]) - 1
        shell = " ".join(tokens[2:]).strip()
        return atom_index, shell

    return -1, tokens[-1]



def _basis_component_count(shell: BasisShell, spherical_d: bool | None, spherical_f: bool | None) -> int:
    angular_momentum = shell.angular_momentum.lower()
    if angular_momentum == "s":
        return 1
    if angular_momentum == "p":
        return 3
    if angular_momentum == "d":
        return 5 if spherical_d is not False else 6
    if angular_momentum == "f":
        return 7 if spherical_f is not False else 10
    if angular_momentum == "g":
        return 9
    if angular_momentum == "h":
        return 11
    raise ParseError(f"Unsupported shell angular momentum for Molden export: {shell.angular_momentum}")



def _infer_pure_flags(shells: list[BasisShell], n_basis: int) -> tuple[bool | None, bool | None]:
    has_d = any(shell.angular_momentum.lower() == "d" for shell in shells)
    has_f = any(shell.angular_momentum.lower() == "f" for shell in shells)
    d_options = [True, False] if has_d else [None]
    f_options = [True, False] if has_f else [None]

    for spherical_d in d_options:
        for spherical_f in f_options:
            total = sum(_basis_component_count(shell, spherical_d, spherical_f) for shell in shells)
            if total == n_basis:
                return spherical_d if has_d else None, spherical_f if has_f else None
    return (True if has_d else None, True if has_f else None)



def _clone_shells_for_atom(shells: list[BasisShell], atom_index: int) -> list[BasisShell]:
    cloned: list[BasisShell] = []
    for shell in shells:
        cloned.append(
            BasisShell(
                atom_index=atom_index,
                angular_momentum=shell.angular_momentum,
                scale_factor=shell.scale_factor,
                primitives=[BasisPrimitive(exponent=primitive.exponent, coefficient=primitive.coefficient) for primitive in shell.primitives],
            )
        )
    return cloned



def _parse_orca_basis_shells(lines: list[str], atoms: list[Atom], reference_basis_count: int) -> tuple[list[BasisShell], bool | None, bool | None]:
    start_index = _find_line_index(lines, "BASIS SET IN INPUT FORMAT")
    if start_index is None:
        return [], None, None

    element_shells: dict[str, list[BasisShell]] = {}
    current_element: str | None = None
    line_index = start_index + 1
    while line_index < len(lines):
        stripped = lines[line_index].strip()
        if not stripped:
            line_index += 1
            continue
        element_match = _BASIS_ELEMENT_LINE.match(lines[line_index])
        if element_match:
            current_element = element_match.group(1)
            element_shells.setdefault(current_element, [])
            line_index += 1
            continue
        if stripped.startswith("NewGTO"):
            line_index += 1
            continue
        if stripped.lower() == "end;":
            current_element = None
            line_index += 1
            continue
        shell_match = _BASIS_SHELL_LINE.match(lines[line_index])
        if shell_match and current_element is not None:
            angular_momentum = shell_match.group(1).lower()
            primitive_count = int(shell_match.group(2))
            primitives: list[BasisPrimitive] = []
            for primitive_offset in range(primitive_count):
                primitive_line = lines[line_index + 1 + primitive_offset]
                primitive_match = _BASIS_PRIMITIVE_LINE.match(primitive_line)
                if primitive_match is None:
                    raise ParseError("Malformed ORCA primitive line in basis section.")
                primitives.append(
                    BasisPrimitive(
                        exponent=float(primitive_match.group(1)),
                        coefficient=float(primitive_match.group(2)),
                    )
                )
            element_shells[current_element].append(
                BasisShell(atom_index=-1, angular_momentum=angular_momentum, primitives=primitives)
            )
            line_index += primitive_count + 1
            continue
        if element_shells and current_element is None and stripped.startswith("*"):
            break
        if element_shells and current_element is None and stripped.startswith("#"):
            line_index += 1
            continue
        if element_shells and current_element is None and stripped.startswith("["):
            break
        if element_shells and current_element is None and "Number of basis functions" in stripped:
            break
        line_index += 1

    shells: list[BasisShell] = []
    for atom in atoms:
        shells.extend(_clone_shells_for_atom(element_shells.get(atom.symbol, []), atom.index))

    spherical_d, spherical_f = _infer_pure_flags(shells, reference_basis_count) if shells else (None, None)
    return shells, spherical_d, spherical_f



def _effective_basis_dimension(text: str, fallback: int) -> int:
    basis_dimension = extract_first_int(text, r"Basis Dimension\s+Dim\s+\.\.\.\.\s+(\d+)")
    if basis_dimension is None or basis_dimension <= 0:
        return fallback
    return basis_dimension


def _shell_component_total(shells: list[BasisShell], spherical_d: bool | None, spherical_f: bool | None) -> int:
    basis = BasisSetInfo(n_basis=0, shells=shells, spherical_d=spherical_d, spherical_f=spherical_f)
    return sum(_basis_component_count(shell, basis.spherical_d, basis.spherical_f) for shell in shells)


def _build_basis_info(
    n_basis: int,
    mo_labels: list[str],
    ao_labels: list[str],
    nao_labels: list[str],
    atom_count: int,
    shells: list[BasisShell],
    spherical_d: bool | None,
    spherical_f: bool | None,
) -> BasisSetInfo:
    source_labels = mo_labels or ao_labels
    basis_per_atom = [0 for _ in range(atom_count)]
    functions: list[BasisFunction] = []

    for label in source_labels:
        atom_index, shell = _parse_basis_label(label)
        if atom_index >= 0:
            while atom_index >= len(basis_per_atom):
                basis_per_atom.append(0)
            basis_per_atom[atom_index] += 1
        functions.append(
            BasisFunction(
                atom_index=atom_index,
                label=label,
                shell=shell,
                backend_label=label,
            )
        )

    return BasisSetInfo(
        n_basis=n_basis,
        functions=functions,
        basis_per_atom=basis_per_atom,
        ao_labels=ao_labels or mo_labels,
        nao_labels=nao_labels,
        shells=shells,
        spherical_d=spherical_d,
        spherical_f=spherical_f,
    )



def _parse_orbital_channels(lines: list[str], n_basis: int) -> tuple[OrbitalSet | None, list[str]]:
    start_index = _find_line_index(lines, "MOLECULAR ORBITALS (")
    if start_index is None:
        return None, []

    title = lines[start_index]
    expected_channels = 2 if "UHF" in title else 1
    channels: list[OrbitalChannel] = []
    row_labels: list[str] = []
    current_channel: OrbitalChannel | None = None

    line_index = start_index + 1
    while line_index < len(lines) and len(channels) < expected_channels:
        line = lines[line_index]
        if not _is_integer_header(line):
            line_index += 1
            continue

        orbital_indices = [int(token) for token in line.split()]
        if line_index + 3 >= len(lines):
            break
        energies = _parse_float_values_from_line(lines[line_index + 1])
        occupations = _parse_float_values_from_line(lines[line_index + 2])
        if len(orbital_indices) != len(energies) or len(orbital_indices) != len(occupations):
            raise ParseError("Unexpected ORCA MO block format.")

        line_index += 4
        block_row_labels: list[str] = []
        block_values: list[list[float]] = []
        for _ in range(n_basis):
            if line_index >= len(lines):
                raise ParseError("Unexpected end of file inside ORCA MO block.")
            label, values = _parse_orbital_row(lines[line_index], len(orbital_indices))
            block_row_labels.append(label)
            block_values.append(values)
            line_index += 1

        if current_channel is None:
            current_channel = OrbitalChannel(
                labels=[],
                energies=[],
                occupations=[],
                coefficients=[[] for _ in range(n_basis)],
            )
            row_labels = block_row_labels

        current_channel.labels.extend(str(index) for index in orbital_indices)
        current_channel.energies.extend(energies)
        current_channel.occupations.extend(occupations)
        for row_index, values in enumerate(block_values):
            current_channel.coefficients[row_index].extend(values)

        if len(current_channel.energies) >= n_basis:
            channels.append(current_channel)
            current_channel = None

    if not channels:
        return None, row_labels
    if expected_channels == 2 and len(channels) != 2:
        raise ParseError("Expected both alpha and beta MO channels in the ORCA UHF block.")

    if expected_channels == 1:
        return OrbitalSet(spin_mode=SpinMode.RESTRICTED, restricted=channels[0]), row_labels
    return OrbitalSet(spin_mode=SpinMode.UNRESTRICTED, alpha=channels[0], beta=channels[1]), row_labels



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
        if not stripped:
            line_index += 1
            continue

        tokens = lines[line_index].split()
        if len(tokens) >= 2 and tokens[0] in {"AO", "NAO"} and all(token.isdigit() for token in tokens[1:]):
            column_count = len(tokens) - 1
            first_column = len(matrix[0]) + 1
            if [int(token) for token in tokens[1:]] != list(range(first_column, first_column + column_count)):
                raise ParseError(f"Unexpected ORCA NBO matrix columns: {marker}")
            line_index += 1
            while line_index < len(lines):
                divider = lines[line_index].strip().replace(" ", "")
                if not divider or set(divider) <= {"-"}:
                    line_index += 1
                    continue
                break

            for row_index in range(n_rows):
                if line_index >= len(lines):
                    raise ParseError(f"Unexpected end of file inside ORCA matrix section: {marker}")
                label, values = _parse_orbital_row(lines[line_index], column_count)
                if len(labels) < n_rows:
                    labels.append(label)
                elif labels[row_index] != label:
                    raise ParseError(f"Inconsistent ORCA NBO matrix row labels: {marker}")
                matrix[row_index].extend(values)
                line_index += 1
            continue

        if labels:
            break
        line_index += 1

    if not labels:
        return None
    if any(len(row) != n_rows for row in matrix):
        raise ParseError(f"ORCA NBO matrix section is incomplete: {marker}")
    return labels, matrix



def _parse_population_summary(text: str) -> dict[str, float]:
    summary_source = text.split("*******         Alpha spin orbitals         *******")[0]
    summary: dict[str, float] = {}
    for label in _POPULATION_LABELS:
        match = re.search(rf"^\s*{re.escape(label)}\s+([0-9]+(?:\.[0-9]+)?)", summary_source, re.MULTILINE)
        if match:
            summary[label] = float(match.group(1))
    return summary


class OrcaNboParser(BaseParser):
    """Detects and parses ORCA outputs containing NBO data."""

    backend = BackendKind.ORCA_NBO
    markers = ("O   R   C   A", "CARTESIAN COORDINATES (ANGSTROEM)", "Number of basis functions")

    @classmethod
    def parse(cls, path: Path) -> ParsedJob:
        text = read_text(path)
        lines = text.splitlines()
        require_single_point(lines, geometry_marker='CARTESIAN COORDINATES (ANGSTROEM)', job_marker=r'^\s*\*\s+O\s+R\s+C\s+A\s+\*')
        atoms = _parse_atoms_from_coordinates(text)
        charge = extract_first_int(text, r"Total Charge\s+Charge\s+\.\.\.\.\s+(-?\d+)")
        multiplicity = extract_first_int(text, r"Multiplicity\s+Mult\s+\.\.\.\.\s+(\d+)")
        original_basis_count = extract_first_int(text, r"Number of basis functions\s+\.\.\.\s+(\d+)")
        if original_basis_count is None:
            raise ParseError("Could not determine the number of basis functions from the ORCA output.")
        n_basis = _effective_basis_dimension(text, original_basis_count)

        orbitals, mo_labels = _parse_orbital_channels(lines, n_basis)
        ao_to_nao_section = _parse_square_matrix_section(lines, "NAOs in the AO basis:", n_basis)
        ao_labels = ao_to_nao_section[0] if ao_to_nao_section else []
        ao_to_nao = ao_to_nao_section[1] if ao_to_nao_section else []

        unrestricted = "SPIN UP ORBITALS" in text and "SPIN DOWN ORBITALS" in text
        alpha_index = _find_line_index(lines, "*******         Alpha spin orbitals         *******") or 0
        beta_index = _find_line_index(lines, "*******         Beta  spin orbitals         *******") or 0

        total_density_section = None if unrestricted else _parse_square_matrix_section(lines, "NAO density matrix:", n_basis)
        alpha_density_section = None
        if unrestricted and (not alpha_index or not beta_index or alpha_index >= beta_index):
            alpha_density_section = beta_density_section = None
        elif unrestricted:
            alpha_density_section = _parse_square_matrix_section(lines[:beta_index], "NAO density matrix:", n_basis, start=alpha_index)
            beta_density_section = _parse_square_matrix_section(lines, "NAO density matrix:", n_basis, start=beta_index)
        else:
            beta_density_section = None

        nao_labels = []
        if total_density_section:
            nao_labels = total_density_section[0]
        elif alpha_density_section:
            nao_labels = alpha_density_section[0]
        elif beta_density_section:
            nao_labels = beta_density_section[0]

        total_density = None
        alpha_density = None
        beta_density = None
        if total_density_section:
            total_density = DensityChannel(matrix=total_density_section[1])
        if alpha_density_section:
            alpha_density = DensityChannel(matrix=alpha_density_section[1])
        if beta_density_section:
            beta_density = DensityChannel(matrix=beta_density_section[1])
        if total_density is None and alpha_density is not None and beta_density is not None:
            total_density = DensityChannel(matrix=_sum_matrices(alpha_density.matrix, beta_density.matrix))

        nbo_requested = "%nbo" in text.lower() or "NBOKEYLIST" in text
        nbo_skipped = "Skipping NBO-Analysis" in text
        has_nbo_payload = bool(
            ao_to_nao and nao_labels and (
                (alpha_density is not None and beta_density is not None)
                if unrestricted else total_density is not None
            )
        )
        nbo_failure_match = re.search(r"^\s*(WORTH:.*(?:failed|failure).*)$", text, re.MULTILINE | re.IGNORECASE)
        if nbo_requested and nbo_skipped and not has_nbo_payload:
            missing_nbo_reason = "ORCA skipped NBO analysis because NBOEXE was not configured."
        elif nbo_requested and nbo_failure_match and not has_nbo_payload:
            missing_nbo_reason = f"NBO analysis failed: {nbo_failure_match.group(1).strip()}"
        elif nbo_requested and not has_nbo_payload:
            missing_nbo_reason = "The ORCA job requested NBO analysis but did not produce AO-to-NAO or NAO-density data."
        else:
            missing_nbo_reason = ""

        shells, spherical_d, spherical_f = _parse_orca_basis_shells(lines, atoms, original_basis_count)
        if shells and _shell_component_total(shells, spherical_d, spherical_f) != n_basis:
            shells = []
            spherical_d = None
            spherical_f = None
        molecule = Molecule(
            atoms=atoms,
            charge=charge,
            multiplicity=multiplicity,
            declared_atom_count=len(atoms) or extract_first_int(text, r"Number of atoms\s+\.\.\.\s+(\d+)"),
            distances=compute_distance_matrix(atoms),
        )
        basis = _build_basis_info(
            n_basis=n_basis,
            mo_labels=mo_labels,
            ao_labels=ao_labels,
            nao_labels=nao_labels,
            atom_count=molecule.n_atoms,
            shells=shells,
            spherical_d=spherical_d,
            spherical_f=spherical_f,
        )
        nbo = None
        if has_nbo_payload:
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
        metadata = {
            "parse_status": "parsed",
            "parser": cls.__name__,
            "supports_nbo": has_nbo_payload,
            "nbo_requested": nbo_requested,
            "nbo_skipped": nbo_skipped,
            "missing_nbo_reason": missing_nbo_reason,
            "has_spin_resolved_orbitals": unrestricted,
            "has_alpha_beta_nbo_blocks": "Alpha spin orbitals" in text and "Beta  spin orbitals" in text,
            "charge": charge,
            "multiplicity": multiplicity,
            "original_basis_count": original_basis_count,
            "effective_basis_dimension": n_basis,
            "basis_dimension_reduced": n_basis != original_basis_count,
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
