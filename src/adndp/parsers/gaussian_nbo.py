"""Gaussian+NBO parser implementation."""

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

_PERIODIC_TABLE = (
    "",
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
    "Fr",
    "Ra",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
    "Am",
    "Cm",
    "Bk",
    "Cf",
    "Es",
    "Fm",
    "Md",
    "No",
    "Lr",
    "Rf",
    "Db",
    "Sg",
    "Bh",
    "Hs",
    "Mt",
    "Ds",
    "Rg",
    "Cn",
    "Nh",
    "Fl",
    "Mc",
    "Lv",
    "Ts",
    "Og",
)
_GEOMETRY_LINE = re.compile(
    r"^\s*(\d+)\s+(\d+)\s+\d+\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*$"
)
_FLOAT_VALUE = re.compile(r"[-+]?(?:\d+\.\d+|\d+)(?:[DEde][-+]?\d+)?")
_LABEL_PREFIX = re.compile(r"^(?P<symbol>[A-Z][a-z]?)(?:\s+)?(?P<atom>\d+)\b\s*(?P<shell>.*)$")
_GAUSSIAN_SHELL_LINE = re.compile(r"^\s*([SPDFGH])\s+(\d+)\s+([0-9DdEe+\-.]+)")
_GAUSSIAN_PRIMITIVE_LINE = re.compile(r"^\s*([0-9DdEe+\-.]+)\s+([0-9DdEe+\-.]+)\s*$")
_POPULATION_LABELS = (
    "Core",
    "Valence",
    "Natural Minimal Basis",
    "Natural Rydberg Basis",
)



_GAUSSIAN_BASIS_STOP_MARKERS = (
    "Effective core potential in the form of general ECP input:",
    "Population analysis using the SCF Density.",
    "Orbital symmetries:",
    "Molecular Orbital Coefficients:",
    "Alpha Molecular Orbital Coefficients:",
)



def _find_line_index(lines: list[str], marker: str, start: int = 0) -> int | None:
    for index in range(start, len(lines)):
        if marker in lines[index]:
            return index
    return None



def _atomic_number_to_symbol(atomic_number: int) -> str:
    if 0 < atomic_number < len(_PERIODIC_TABLE):
        return _PERIODIC_TABLE[atomic_number]
    raise ParseError(f"Unsupported atomic number in Gaussian orientation block: {atomic_number}")



def _parse_orientation_block(lines: list[str], marker: str) -> list[Atom]:
    start_index = next((index for index, line in enumerate(lines) if line.strip() == marker), None)
    if start_index is None:
        return []

    atoms: list[Atom] = []
    line_index = start_index + 5
    while line_index < len(lines):
        line = lines[line_index]
        if set(line.strip()) <= {"-"}:
            break
        match = _GEOMETRY_LINE.match(line)
        if not match:
            if atoms:
                break
            line_index += 1
            continue
        atoms.append(
            Atom(
                index=len(atoms),
                symbol=_atomic_number_to_symbol(int(match.group(2))),
                x=float(match.group(3)),
                y=float(match.group(4)),
                z=float(match.group(5)),
            )
        )
        line_index += 1
    return atoms



def _is_integer_header(line: str) -> bool:
    tokens = line.split()
    return bool(tokens) and all(token.lstrip("+-").isdigit() for token in tokens)



def _parse_float_token(token: str) -> float:
    return float(token.replace("D", "E").replace("d", "e"))



def _parse_float_tokens(tokens: list[str]) -> list[float]:
    return [_parse_float_token(token) for token in tokens]



def _extract_float_values(line: str) -> list[float]:
    return [_parse_float_token(token) for token in _FLOAT_VALUE.findall(line)]



def _parse_matrix_row_values(line: str, column_count: int) -> tuple[str, list[float]]:
    matches = list(_FLOAT_VALUE.finditer(line))
    if len(matches) < column_count:
        raise ParseError("Malformed Gaussian matrix row: not enough numeric values.")
    value_matches = matches[-column_count:]
    label_part = line[: value_matches[0].start()]
    label = re.sub(r"^\s*\d+\.\s*", "", label_part).strip()
    values = [_parse_float_token(match.group(0)) for match in value_matches]
    return label, values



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



def _parse_gaussian_spherical_flags(text: str) -> tuple[bool | None, bool | None]:
    match = re.search(r"\((\d+)D,\s*(\d+)F\)", text)
    if not match:
        return None, None
    d_count = int(match.group(1))
    f_count = int(match.group(2))
    spherical_d = True if d_count == 5 else False if d_count == 6 else None
    spherical_f = True if f_count == 7 else False if f_count == 10 else None
    return spherical_d, spherical_f



def _parse_gaussian_basis_shells(lines: list[str], text: str, n_basis: int) -> tuple[list[BasisShell], bool | None, bool | None]:
    start_index = _find_line_index(lines, "AO basis set in the form of general basis input")
    if start_index is None:
        return [], None, None

    shells: list[BasisShell] = []
    current_atom_index: int | None = None
    line_index = start_index + 1
    while line_index < len(lines):
        stripped = lines[line_index].strip()
        if any(marker in lines[line_index] for marker in _GAUSSIAN_BASIS_STOP_MARKERS):
            break
        if not stripped:
            line_index += 1
            continue
        atom_match = re.match(r"^(\d+)\s+0\s*$", stripped)
        if atom_match:
            current_atom_index = int(atom_match.group(1)) - 1
            line_index += 1
            continue
        if stripped == "****":
            current_atom_index = None
            line_index += 1
            continue
        shell_match = _GAUSSIAN_SHELL_LINE.match(lines[line_index])
        if shell_match and current_atom_index is not None:
            angular_momentum = shell_match.group(1).lower()
            primitive_count = int(shell_match.group(2))
            scale_factor = _parse_float_token(shell_match.group(3))
            primitives: list[BasisPrimitive] = []
            for primitive_offset in range(primitive_count):
                primitive_line = lines[line_index + 1 + primitive_offset]
                primitive_match = _GAUSSIAN_PRIMITIVE_LINE.match(primitive_line)
                if primitive_match is None:
                    raise ParseError("Malformed Gaussian primitive line in basis section.")
                primitives.append(
                    BasisPrimitive(
                        exponent=_parse_float_token(primitive_match.group(1)),
                        coefficient=_parse_float_token(primitive_match.group(2)),
                    )
                )
            shells.append(
                BasisShell(
                    atom_index=current_atom_index,
                    angular_momentum=angular_momentum,
                    scale_factor=scale_factor,
                    primitives=primitives,
                )
            )
            line_index += primitive_count + 1
            continue
        if shells and current_atom_index is None and (stripped.startswith("There are") or stripped.endswith("basis functions")):
            break
        line_index += 1

    spherical_d, spherical_f = _parse_gaussian_spherical_flags(text)
    if shells and (spherical_d is None or spherical_f is None):
        inferred_d, inferred_f = _infer_pure_flags(shells, n_basis)
        if spherical_d is None:
            spherical_d = inferred_d
        if spherical_f is None:
            spherical_f = inferred_f
    return shells, spherical_d, spherical_f



def _parse_gaussian_mo_row_label(
    tokens: list[str],
    current_atom_number: int | None,
    current_symbol: str | None,
) -> tuple[str, int, str]:
    if len(tokens) >= 4 and tokens[1].isdigit():
        atom_number = int(tokens[1])
        symbol = tokens[2]
        shell = " ".join(tokens[3:]).strip()
        return f"{symbol} {atom_number} {shell}".strip(), atom_number, symbol
    if len(tokens) >= 2 and current_atom_number is not None and current_symbol is not None:
        shell = " ".join(tokens[1:]).strip()
        return f"{current_symbol} {current_atom_number} {shell}".strip(), current_atom_number, current_symbol
    raise ParseError("Malformed Gaussian MO coefficient row.")



def _parse_gaussian_orbital_channel(
    lines: list[str],
    marker: str,
    n_basis: int,
    occupied_count: int,
    occupation_value: float,
) -> tuple[OrbitalChannel | None, list[str]]:
    start_index = next((index for index, line in enumerate(lines) if line.strip() == marker), None)
    if start_index is None:
        return None, []

    channel = OrbitalChannel(
        labels=[],
        energies=[],
        occupations=[],
        coefficients=[[] for _ in range(n_basis)],
    )
    row_labels: list[str] = []
    line_index = start_index + 1

    while line_index < len(lines) and len(channel.energies) < n_basis:
        if not _is_integer_header(lines[line_index]):
            line_index += 1
            continue

        orbital_indices = [int(token) for token in lines[line_index].split()]
        if line_index + 2 >= len(lines):
            raise ParseError("Unexpected end of file inside Gaussian MO block.")
        energies = _extract_float_values(lines[line_index + 2])
        if len(orbital_indices) != len(energies):
            raise ParseError("Unexpected Gaussian MO block format.")

        current_atom_number: int | None = None
        current_symbol: str | None = None
        line_index += 3
        for row_index in range(n_basis):
            if line_index >= len(lines):
                raise ParseError("Unexpected end of file inside Gaussian MO coefficient rows.")
            matches = list(_FLOAT_VALUE.finditer(lines[line_index]))
            if len(matches) < len(orbital_indices) + 1:
                raise ParseError("Malformed Gaussian MO coefficient row.")
            value_matches = matches[-len(orbital_indices):]
            label_tokens = lines[line_index][: value_matches[0].start()].split()
            label, current_atom_number, current_symbol = _parse_gaussian_mo_row_label(
                label_tokens,
                current_atom_number,
                current_symbol,
            )
            if len(row_labels) < n_basis:
                row_labels.append(label)
            channel.coefficients[row_index].extend(
                _parse_float_token(match.group(0)) for match in value_matches
            )
            line_index += 1

        channel.labels.extend(str(index) for index in orbital_indices)
        channel.energies.extend(energies)

    if not channel.energies:
        return None, row_labels

    channel.occupations = [
        occupation_value if orbital_index < occupied_count else 0.0
        for orbital_index in range(len(channel.energies))
    ]
    return channel, row_labels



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
            line_index += 1
            while line_index < len(lines):
                divider = lines[line_index].strip().replace(" ", "")
                if not divider or set(divider) <= {"-"}:
                    line_index += 1
                    continue
                break

            for row_index in range(n_rows):
                if line_index >= len(lines):
                    raise ParseError(f"Unexpected end of file inside Gaussian matrix section: {marker}")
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
    return labels, matrix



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
        [left[row_index][column_index] + right[row_index][column_index] for column_index in range(len(left[row_index]))]
        for row_index in range(len(left))
    ]



def _parse_basis_label(label: str) -> tuple[int, str]:
    match = _LABEL_PREFIX.match(label.strip())
    if not match:
        return -1, ""
    atom_index = int(match.group("atom")) - 1
    shell = match.group("shell").strip()
    return atom_index, shell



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

    parsed_basis_count = sum(basis_per_atom)
    if source_labels and parsed_basis_count != n_basis:
        raise ParseError(
            f"Could not map all Gaussian basis labels to atoms ({parsed_basis_count} of {n_basis})."
        )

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


def _gaussian_nbo_requested(text: str) -> bool:
    """Detect Gaussian inputs that asked for NBO but may not have printed usable NBO matrices."""
    return bool(
        re.search(r"\bPop\s*=\s*(?:\([^)]*\bNBO\w*|\bNBO\w*)", text, re.IGNORECASE)
        or re.search(r"\bNBO(?:Read|Del|Save|7)\b", text, re.IGNORECASE)
        or re.search(r"\$NBO\b", text, re.IGNORECASE)
        or re.search(r"\b(?:AONAO|DMNAO|NAOMO)\b", text, re.IGNORECASE)
    )


class GaussianNboParser(BaseParser):
    """Detects and parses Gaussian outputs containing NBO data."""

    backend = BackendKind.GAUSSIAN_NBO
    markers = ("NAtoms=",)

    @classmethod
    def can_parse(cls, path: Path, text: str | None = None) -> bool:
        sample = text if text is not None else read_text(path)
        has_nbo_payload = (
            "Gaussian NBO Version" in sample
            or "NBO 5.0" in sample
            or "NBO 6.0" in sample
            or "NBO 7.0" in sample
            or ("NAOs in the AO basis:" in sample and "NAO density matrix:" in sample)
        )
        nbo_requested = _gaussian_nbo_requested(sample)
        return all(marker in sample for marker in cls.markers) and (has_nbo_payload or nbo_requested)

    @classmethod
    def parse(cls, path: Path) -> ParsedJob:
        text = read_text(path)
        lines = text.splitlines()
        require_single_point(
            lines, geometry_marker="Standard orientation:",
            alternate_geometry_marker="Input orientation:",
            job_marker=r"^\s*Normal termination of Gaussian",
        )

        declared_atom_count = extract_first_int(text, r"NAtoms=\s*(\d+)")
        charge = extract_first_int(text, r"Charge\s*=\s*(-?\d+)")
        multiplicity = extract_first_int(text, r"Multiplicity\s*=\s*(\d+)")
        n_basis = extract_first_int(text, r"(\d+)\s+basis functions")
        alpha_electrons = extract_first_int(text, r"(\d+)\s+alpha electrons")
        beta_electrons = extract_first_int(text, r"(\d+)\s+beta electrons")
        if n_basis is None:
            raise ParseError("Could not determine the number of basis functions from the Gaussian output.")

        atoms = _parse_orientation_block(lines, "Standard orientation:")
        if not atoms:
            atoms = _parse_orientation_block(lines, "Input orientation:")

        alpha_channel, alpha_labels = _parse_gaussian_orbital_channel(
            lines,
            "Alpha Molecular Orbital Coefficients:",
            n_basis,
            alpha_electrons or 0,
            1.0,
        )
        beta_channel, beta_labels = _parse_gaussian_orbital_channel(
            lines,
            "Beta Molecular Orbital Coefficients:",
            n_basis,
            beta_electrons or 0,
            1.0,
        )
        restricted_channel, restricted_labels = _parse_gaussian_orbital_channel(
            lines,
            "Molecular Orbital Coefficients:",
            n_basis,
            alpha_electrons or 0,
            2.0,
        )

        orbitals: OrbitalSet | None = None
        mo_labels: list[str] = []
        if alpha_channel is not None and beta_channel is not None:
            orbitals = OrbitalSet(
                spin_mode=SpinMode.UNRESTRICTED,
                alpha=alpha_channel,
                beta=beta_channel,
            )
            mo_labels = alpha_labels or beta_labels
        elif restricted_channel is not None:
            orbitals = OrbitalSet(
                spin_mode=SpinMode.RESTRICTED,
                restricted=restricted_channel,
            )
            mo_labels = restricted_labels
        elif alpha_channel is not None:
            orbitals = OrbitalSet(
                spin_mode=SpinMode.RESTRICTED,
                restricted=alpha_channel,
            )
            mo_labels = alpha_labels

        ao_to_nao_section = _parse_square_matrix_section(lines, "NAOs in the AO basis:", n_basis)
        ao_labels = ao_to_nao_section[0] if ao_to_nao_section else []
        ao_to_nao = ao_to_nao_section[1] if ao_to_nao_section else []

        alpha_block_index = _find_line_index(lines, "*******         Alpha spin orbitals         *******")
        beta_block_index = _find_line_index(lines, "*******         Beta  spin orbitals         *******")
        unrestricted_nbo = alpha_block_index is not None or beta_block_index is not None

        total_density_section = None
        alpha_density_section = None
        beta_density_section = None
        if alpha_block_index is not None and beta_block_index is not None and alpha_block_index < beta_block_index:
            alpha_density_section = _parse_square_matrix_section(lines[:beta_block_index], "NAO density matrix:", n_basis, start=alpha_block_index)
            beta_density_section = _parse_square_matrix_section(lines, "NAO density matrix:", n_basis, start=beta_block_index)
        elif not unrestricted_nbo and (orbitals is None or orbitals.spin_mode != SpinMode.UNRESTRICTED):
            total_density_section = _parse_square_matrix_section(lines, "NAO density matrix:", n_basis)

        nao_labels = []
        if total_density_section:
            nao_labels = total_density_section[0]
        elif alpha_density_section:
            nao_labels = alpha_density_section[0]
        elif beta_density_section:
            nao_labels = beta_density_section[0]

        total_density = DensityChannel(matrix=total_density_section[1]) if total_density_section else None
        alpha_density = DensityChannel(matrix=alpha_density_section[1]) if alpha_density_section else None
        beta_density = DensityChannel(matrix=beta_density_section[1]) if beta_density_section else None
        if total_density is None and alpha_density is not None and beta_density is not None:
            total_density = DensityChannel(matrix=_sum_matrices(alpha_density.matrix, beta_density.matrix))
        has_nbo_payload = bool(
            ao_to_nao
            and nao_labels
            and (total_density is not None or (alpha_density is not None and beta_density is not None))
        )
        nbo_requested = _gaussian_nbo_requested(text)
        normal_termination = "Normal termination" in text
        entered_l607 = "l607.exe" in text.lower()
        if nbo_requested and not has_nbo_payload and entered_l607 and not normal_termination:
            missing_nbo_reason = (
                "The Gaussian job requested NBO analysis, but the output appears to stop before the NBO "
                "section finished. No AO-to-NAO transformation or NAO density matrix was printed."
            )
        elif nbo_requested and not has_nbo_payload:
            missing_nbo_reason = (
                "The Gaussian job requested NBO analysis but did not print the AO-to-NAO transformation "
                "and NAO density matrix required for AdNDP. Include NBO print keys such as AONAO and DMNAO, "
                "and make sure the Gaussian output is complete."
            )
        elif not has_nbo_payload:
            missing_nbo_reason = "The Gaussian output does not contain usable NBO matrix data for AdNDP."
        else:
            missing_nbo_reason = ""

        shells, spherical_d, spherical_f = _parse_gaussian_basis_shells(lines, text, n_basis)
        molecule = Molecule(
            atoms=atoms,
            charge=charge,
            multiplicity=multiplicity,
            declared_atom_count=declared_atom_count,
            distances=compute_distance_matrix(atoms),
        )
        basis = _build_basis_info(
            n_basis=n_basis,
            source_labels=ao_labels or mo_labels,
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
            "missing_nbo_reason": missing_nbo_reason,
            "normal_termination": normal_termination,
            "alpha_electrons": alpha_electrons,
            "beta_electrons": beta_electrons,
            "has_molecular_orbitals": orbitals is not None,
            "has_spin_resolved_orbitals": orbitals is not None and orbitals.spin_mode == SpinMode.UNRESTRICTED,
            "has_alpha_beta_nbo_blocks": unrestricted_nbo,
            "charge": charge,
            "multiplicity": multiplicity,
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
