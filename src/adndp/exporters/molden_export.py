"""Molden exporter for localized AdNDP orbitals."""

from __future__ import annotations

from pathlib import Path
import re

from adndp.core.basis import BasisSetInfo, BasisShell
from adndp.core.results import RunBundle
from adndp.services.project_io import write_text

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



def _atomic_number(symbol: str) -> int:
    try:
        return _PERIODIC_TABLE.index(symbol)
    except ValueError:
        return 0



def _shell_component_count(shell: BasisShell, basis: BasisSetInfo) -> int:
    angular_momentum = shell.angular_momentum.lower()
    if angular_momentum == "s":
        return 1
    if angular_momentum == "p":
        return 3
    if angular_momentum == "d":
        return 5 if basis.spherical_d is not False else 6
    if angular_momentum == "f":
        return 7 if basis.spherical_f is not False else 10
    if angular_momentum == "g":
        return 9
    if angular_momentum == "h":
        return 11
    return 1



def _normalize_component_label(label: str) -> str:
    compact = label.lower().replace(" ", "")
    replacements = {
        "(px)": "px",
        "(py)": "py",
        "(pz)": "pz",
        "(d5)": "d0",
        "(d2)": "d+1",
        "(d3)": "d-1",
        "(d4)": "d+2",
        "(d1)": "d-2",
        "dz2": "d0",
        "dxz": "d+1",
        "dyz": "d-1",
        "dx2y2": "d+2",
        "dxy": "d-2",
        "f(0)": "f0",
        "f(c1)": "f+1",
        "f(s1)": "f-1",
        "f(c2)": "f+2",
        "f(s2)": "f-2",
        "f(c3)": "f+3",
        "f(s3)": "f-3",
        "(f1)": "f0",
        "(f2)": "f+1",
        "(f3)": "f-1",
        "(f4)": "f+2",
        "(f5)": "f-2",
        "(f6)": "f+3",
        "(f7)": "f-3",
    }
    spherical_g = re.search(r'g(0|[+-][1-4])\)?$', compact)
    if spherical_g:
        return 'g' + spherical_g[1]
    for marker, normalized in replacements.items():
        if marker in compact:
            return normalized
    if compact.endswith("px"):
        return "px"
    if compact.endswith("py"):
        return "py"
    if compact.endswith("pz"):
        return "pz"
    if compact.endswith("d5"):
        return "d0"
    if compact.endswith("d2"):
        return "d+1"
    if compact.endswith("d3"):
        return "d-1"
    if compact.endswith("d4"):
        return "d+2"
    if compact.endswith("d1"):
        return "d-2"
    if compact.endswith("f1"):
        return "f0"
    if compact.endswith("f2"):
        return "f+1"
    if compact.endswith("f3"):
        return "f-1"
    if compact.endswith("f4"):
        return "f+2"
    if compact.endswith("f5"):
        return "f-2"
    if compact.endswith("f6"):
        return "f+3"
    if compact.endswith("f7"):
        return "f-3"
    return compact



def _target_component_order(shell: BasisShell, basis: BasisSetInfo) -> list[str] | None:
    angular_momentum = shell.angular_momentum.lower()
    if angular_momentum == "p":
        return ["px", "py", "pz"]
    if angular_momentum == "d" and basis.spherical_d is not False:
        return ["d0", "d+1", "d-1", "d+2", "d-2"]
    if angular_momentum == "d":
        return ["xx", "yy", "zz", "xy", "xz", "yz"]
    if angular_momentum == "f" and basis.spherical_f is not False:
        return ["f0", "f+1", "f-1", "f+2", "f-2", "f+3", "f-3"]
    if angular_momentum == "f":
        return ["xxx", "yyy", "zzz", "xyy", "xxy", "xxz", "xzz", "yzz", "yyz", "xyz"]
    if angular_momentum == "g":
        return ["g0", "g+1", "g-1", "g+2", "g-2", "g+3", "g-3", "g+4", "g-4"]
    return None



def _molden_permutation(basis: BasisSetInfo) -> list[int]:
    if not basis.shells or not basis.ao_labels:
        return list(range(basis.n_basis))

    permutation: list[int] = []
    basis_index = 0
    for shell in basis.shells:
        component_count = _shell_component_count(shell, basis)
        current_indices = list(range(basis_index, basis_index + component_count))
        current_labels = basis.ao_labels[basis_index : basis_index + component_count]
        target_order = _target_component_order(shell, basis)
        if target_order is None or len(current_labels) != component_count:
            permutation.extend(current_indices)
            basis_index += component_count
            continue

        if target_order[0] in {"xx", "xxx"}:
            normalized_to_index = {}
            width = len(target_order[0])
            for index, label in zip(current_indices, current_labels):
                component = re.search(rf'([xyz]{{{width}}})\)?$', label.lower().replace(' ', ''))
                if component:
                    normalized_to_index[''.join(sorted(component[1]))] = index
        else:
            normalized_to_index = {_normalize_component_label(label): index for index, label in zip(current_indices, current_labels)}
        if all(component in normalized_to_index for component in target_order):
            permutation.extend(normalized_to_index[component] for component in target_order)
        elif shell.angular_momentum.lower() == "g" or target_order[0] in {"xx", "xxx"}:
            raise ValueError(f"Cannot identify the {shell.angular_momentum} component order in this output.")
        else:
            permutation.extend(current_indices)
        basis_index += component_count

    if len(permutation) != basis.n_basis:
        return list(range(basis.n_basis))
    return permutation



def _molden_flag_lines(basis: BasisSetInfo) -> list[str]:
    lines: list[str] = []
    if basis.spherical_d is not False and basis.spherical_f is not False:
        lines.append("[5D7F]")
    elif basis.spherical_d is not False:
        lines.append("[5D10F]")
    elif basis.spherical_f is not False:
        lines.append("[7F]")
    if any(shell.angular_momentum.lower() == "g" for shell in basis.shells):
        lines.append("[9G]")
    return lines



def _render_atoms(bundle: RunBundle) -> list[str]:
    lines = ["[Atoms] Angs"]
    for atom in bundle.parsed_job.molecule.atoms:
        lines.append(
            f"{atom.symbol:>2} {atom.index + 1:>4} {_atomic_number(atom.symbol):>4} {atom.x:>16.8f} {atom.y:>16.8f} {atom.z:>16.8f}"
        )
    lines.append("")
    return lines



def _render_gto(basis: BasisSetInfo, atom_count: int) -> list[str]:
    lines = ["[GTO]"]
    for atom_index in range(atom_count):
        lines.append(f"{atom_index + 1} 0")
        for shell in [shell for shell in basis.shells if shell.atom_index == atom_index]:
            lines.append(f" {shell.angular_momentum.lower()} {len(shell.primitives)} {shell.scale_factor:.2f}")
            for primitive in shell.primitives:
                lines.append(f"   {primitive.exponent:>16.8f} {primitive.coefficient:>16.8f}")
        lines.append("")
    return lines



def _render_mo(results, permutation: list[int]) -> list[str]:
    lines = ["[MO]"]
    for result in results:
        spin_label = "Beta" if result.spin_label == "beta" else "Alpha"
        lines.append(f"Sym= {result.metadata.get('localization_class', 'loc')}_{result.metadata.get('rank', 0)}")
        lines.append("Ene= 0.000000")
        lines.append(f"Spin= {spin_label}")
        lines.append(f"Occup= {result.occupancy:.8f}")
        coefficients = result.ao_coefficients
        ordered_coefficients = [coefficients[index] for index in permutation] if permutation else list(coefficients)
        for ao_index, coefficient in enumerate(ordered_coefficients, start=1):
            lines.append(f"{ao_index:>6} {float(coefficient):>16.8f}")
    lines.append("")
    return lines



def export_molden(path: Path, bundle: RunBundle, extra_results: list | None = None) -> None:
    """Write localized orbitals as a Molden file when basis-shell data is available."""
    basis = bundle.parsed_job.basis
    export_results = list(bundle.results) + list(extra_results or [])
    if not basis.shells or not bundle.parsed_job.molecule.atoms or not export_results:
        content = "\n".join(
            [
                "[Molden Format]",
                "[Comment]",
                f"Molden export unavailable for {bundle.parsed_job.backend.value}.",
                "Missing basis shells, atoms, or localized orbitals.",
                "",
            ]
        )
        write_text(path, content)
        return

    if any(shell.angular_momentum.lower() not in {"s", "p", "d", "f", "g"} for shell in basis.shells):
        raise ValueError("Molden export supports s through g shells.")
    permutation = _molden_permutation(basis)
    lines = [
        "[Molden Format]",
        "[Title]",
        f"Localized AdNDP orbitals from {bundle.parsed_job.backend.value}",
        "",
    ]
    lines.extend(_render_atoms(bundle))
    lines.extend(_molden_flag_lines(basis))
    if lines[-1] != "":
        lines.append("")
    lines.extend(_render_gto(basis, bundle.parsed_job.molecule.n_atoms))
    lines.extend(_render_mo(export_results, permutation))
    write_text(path, "\n".join(lines))
