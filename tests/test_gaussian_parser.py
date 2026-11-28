"""Tests for the Gaussian parser implementation."""

from __future__ import annotations

import pytest

from adndp.core.enums import BackendKind, SpinMode
from adndp.parsers.autodetect import get_parser
from adndp.parsers.gaussian_nbo import (
    GaussianNboParser,
    _build_basis_info,
    _parse_basis_label,
    _parse_gaussian_basis_shells,
    _parse_gaussian_orbital_channel,
    _parse_matrix_row_values,
)


def test_gaussian_parser_extracts_spin_resolved_nbo_data(gaussian_path):
    parsed = GaussianNboParser.parse(gaussian_path)

    assert parsed.molecule.n_atoms == 4
    assert parsed.molecule.charge == 2
    assert parsed.molecule.multiplicity == 3
    assert parsed.molecule.atoms[0].symbol == "Cu"
    assert parsed.molecule.atoms[0].x == pytest.approx(0.039659, abs=1e-6)
    assert parsed.molecule.atoms[0].y == pytest.approx(-1.353708, abs=1e-6)
    assert len(parsed.molecule.distances) == 4
    assert len(parsed.molecule.distances[0]) == 4

    assert parsed.basis.n_basis == 98
    assert parsed.basis.basis_per_atom == [31, 31, 18, 18]
    assert len(parsed.basis.ao_labels) == 98
    assert len(parsed.basis.nao_labels) == 98
    assert parsed.basis.ao_labels[0] == "Cu 1 (s)"
    assert parsed.basis.nao_labels[0] == "Cu 1( 1s )"

    assert parsed.metadata["has_spin_resolved_orbitals"] is True
    assert parsed.metadata["has_alpha_beta_nbo_blocks"] is True
    assert parsed.metadata["alpha_electrons"] == 46
    assert parsed.metadata["beta_electrons"] == 44

    assert parsed.orbitals is not None
    assert parsed.orbitals.spin_mode == SpinMode.UNRESTRICTED
    assert parsed.orbitals.alpha is not None
    assert parsed.orbitals.beta is not None
    assert len(parsed.orbitals.alpha.energies) == 98
    assert len(parsed.orbitals.beta.energies) == 98
    assert len(parsed.orbitals.alpha.coefficients) == 98
    assert len(parsed.orbitals.alpha.coefficients[0]) == 98
    assert len(parsed.orbitals.beta.coefficients) == 98
    assert len(parsed.orbitals.beta.coefficients[0]) == 98
    assert parsed.orbitals.alpha.energies[0] == pytest.approx(-323.65786, abs=1e-5)
    assert parsed.orbitals.beta.energies[0] == pytest.approx(-323.65775, abs=1e-5)
    assert parsed.orbitals.alpha.occupations[0] == pytest.approx(1.0)
    assert parsed.orbitals.alpha.occupations[45] == pytest.approx(1.0)
    assert parsed.orbitals.alpha.occupations[46] == pytest.approx(0.0)
    assert parsed.orbitals.beta.occupations[43] == pytest.approx(1.0)
    assert parsed.orbitals.beta.occupations[44] == pytest.approx(0.0)

    assert parsed.nbo is not None
    assert len(parsed.nbo.ao_to_nao) == 98
    assert len(parsed.nbo.ao_to_nao[0]) == 98
    assert parsed.nbo.ao_to_nao[0][0] == pytest.approx(0.8367, abs=1e-4)
    assert parsed.nbo.alpha_density is not None
    assert parsed.nbo.beta_density is not None
    assert parsed.nbo.total_density is not None
    assert len(parsed.nbo.alpha_density.matrix) == 98
    assert len(parsed.nbo.alpha_density.matrix[0]) == 98
    assert len(parsed.nbo.beta_density.matrix) == 98
    assert len(parsed.nbo.beta_density.matrix[0]) == 98
    assert parsed.nbo.alpha_density.matrix[0][0] == pytest.approx(1.0, abs=1e-4)
    assert parsed.nbo.beta_density.matrix[0][0] == pytest.approx(1.0, abs=1e-4)
    assert parsed.nbo.total_density.matrix[0][0] == pytest.approx(2.0, abs=1e-4)
    assert parsed.nbo.population_summary["Core"] == pytest.approx(55.99979, abs=1e-5)
    assert parsed.nbo.population_summary["Valence"] == pytest.approx(33.85186, abs=1e-5)


def test_gaussian_nbo_requested_without_matrix_payload_is_readable_but_unsupported(tmp_path):
    path = tmp_path / "gaussian_missing_nbo.log"
    path.write_text(
        """
 ******************************************
 Gaussian 16:  ES64L-G16RevB.01
 ******************************************
 ----------------------------------------------------------------------
 #p HF/STO-3G Pop=(Full,NBORead)
 ----------------------------------------------------------------------
 Charge =  0 Multiplicity = 1
 Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          1           0        0.000000    0.000000    0.000000
      2          1           0        0.000000    0.000000    0.740000
 ---------------------------------------------------------------------
 NAtoms=    2 NActive=    2 NUniq=    2
 2 basis functions,     2 primitive gaussians,     2 cartesian basis functions
 1 alpha electrons        1 beta electrons
 Molecular Orbital Coefficients:
                         1         2
                     (A1)--O   (A1)--V
 Eigenvalues --      -0.50000   0.20000
   1   1 H  1S        0.70711   0.70711
   2   2 H  1S        0.70711  -0.70711
 Leave Link  601
 (Enter /path/to/g16/l607.exe)
        """.strip()
        + "\n",
        encoding="utf-8",
    )

    assert get_parser(path) is GaussianNboParser
    parsed = GaussianNboParser.parse(path)

    assert parsed.backend == BackendKind.GAUSSIAN_NBO
    assert parsed.molecule.n_atoms == 2
    assert parsed.basis.n_basis == 2
    assert parsed.orbitals is not None
    assert parsed.nbo is None
    assert parsed.metadata["nbo_requested"] is True
    assert parsed.metadata["supports_nbo"] is False
    assert "No AO-to-NAO transformation" in parsed.metadata["missing_nbo_reason"]


def test_gaussian_nbo_payload_without_printed_mos_is_supported(tmp_path):
    path = tmp_path / "gaussian_nbo_without_mos.log"
    path.write_text(
        """
 ******************************************
 Gaussian 16:  ES64L-G16RevB.01
 ******************************************
 #p HF/STO-3G Pop=NBORead
 Charge =  0 Multiplicity = 1
 Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          1           0        0.000000    0.000000    0.000000
      2          1           0        0.000000    0.000000    0.740000
 ---------------------------------------------------------------------
 NAtoms=    2 NActive=    2 NUniq=    2
 2 basis functions,     2 primitive gaussians,     2 cartesian basis functions
 1 alpha electrons        1 beta electrons
 ******************************Gaussian NBO Version 3.1******************************
 NAOs in the AO basis:

          AO         1       2
      ---------- ------- -------
   1. H 1 (s)    1.0000  0.0000
   2. H 2 (s)    0.0000  1.0000

 NAO density matrix:

         NAO         1       2
      ---------- ------- -------
   1. H 1( 1s )  1.0000  0.0000
   2. H 2( 1s )  0.0000  1.0000

 Normal termination of Gaussian 16
        """.strip()
        + "\n",
        encoding="utf-8",
    )

    assert get_parser(path) is GaussianNboParser
    parsed = GaussianNboParser.parse(path)

    assert parsed.orbitals is None
    assert parsed.nbo is not None
    assert parsed.metadata["supports_nbo"] is True
    assert parsed.metadata["has_molecular_orbitals"] is False
    assert parsed.metadata["has_spin_resolved_orbitals"] is False


def test_gaussian_matrix_row_parser_handles_adjacent_negative_values():
    label, values = _parse_matrix_row_values(
        "   3.  C 1 (s)     -0.0038 -0.0052-10.8456  0.0197",
        4,
    )

    assert label == "C 1 (s)"
    assert values == pytest.approx([-0.0038, -0.0052, -10.8456, 0.0197])


def test_gaussian_mo_parser_handles_adjacent_large_coefficients():
    lines = [
        "Molecular Orbital Coefficients:",
        "                         1         2",
        "                     (A1)--O   (A1)--V",
        " Eigenvalues --     -10.00000   0.50000",
        "   1   1 C  1S        0.50000-101.13491",
        "   2        2S       -0.50000 101.13491",
    ]

    channel, labels = _parse_gaussian_orbital_channel(
        lines,
        "Molecular Orbital Coefficients:",
        n_basis=2,
        occupied_count=1,
        occupation_value=2.0,
    )

    assert channel is not None
    assert labels == ["C 1 1S", "C 1 2S"]
    assert channel.coefficients[0] == pytest.approx([0.5, -101.13491])
    assert channel.coefficients[1] == pytest.approx([-0.5, 101.13491])


def test_gaussian_basis_parser_stops_before_ecp_section():
    lines = [
        " AO basis set in the form of general basis input (Overlap normalization):",
        "      1 0",
        " S   1 1.00       0.000000000000",
        "      1.0000000000D+00  1.0000000000D+00",
        " ****",
        "",
        " Effective core potential in the form of general ECP input:",
        "      1 0",
        " Ba1-ECP   3 46",
    ]

    shells, spherical_d, spherical_f = _parse_gaussian_basis_shells(lines, "\n".join(lines), n_basis=1)

    assert len(shells) == 1
    assert shells[0].atom_index == 0
    assert shells[0].angular_momentum == "s"
    assert spherical_d is None
    assert spherical_f is None


def test_gaussian_basis_label_parser_handles_compact_atom_numbers():
    atom_index, shell = _parse_basis_label("C10 (s)")
    assert atom_index == 9
    assert shell == "(s)"

    atom_index, shell = _parse_basis_label("H97 (s)")
    assert atom_index == 96
    assert shell == "(s)"

    atom_index, shell = _parse_basis_label("C10( 2pz )")
    assert atom_index == 9
    assert shell == "( 2pz )"


def test_build_basis_info_raises_when_labels_do_not_cover_all_basis_functions():
    with pytest.raises(Exception, match="Could not map all Gaussian basis labels to atoms"):
        _build_basis_info(
            n_basis=3,
            source_labels=["C 1 (s)", "bad_label", "bad_label"],
            ao_labels=["C 1 (s)", "bad_label", "bad_label"],
            nao_labels=[],
            atom_count=1,
            shells=[],
            spherical_d=None,
            spherical_f=None,
        )
