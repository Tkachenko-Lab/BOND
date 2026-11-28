"""Tests for the ORCA parser implementation."""

from __future__ import annotations

import pytest

from adndp.core.enums import BackendKind, SpinMode
from adndp.parsers.orca_nbo import OrcaNboParser, _parse_basis_label


def test_orca_closed_shell_parser_extracts_core_structures(orca_closed_path):
    parsed = OrcaNboParser.parse(orca_closed_path)

    assert parsed.molecule.n_atoms == 4
    assert parsed.molecule.charge == 0
    assert parsed.molecule.multiplicity == 1
    assert parsed.basis.n_basis == 38
    assert parsed.basis.basis_per_atom == [14, 14, 5, 5]
    assert len(parsed.basis.ao_labels) == 38
    assert len(parsed.basis.nao_labels) == 38

    assert parsed.orbitals is not None
    assert parsed.orbitals.spin_mode == SpinMode.RESTRICTED
    assert parsed.orbitals.restricted is not None
    assert len(parsed.orbitals.restricted.energies) == 38
    assert len(parsed.orbitals.restricted.occupations) == 38
    assert len(parsed.orbitals.restricted.coefficients) == 38
    assert len(parsed.orbitals.restricted.coefficients[0]) == 38
    assert parsed.orbitals.restricted.energies[0] == pytest.approx(-20.56752)
    assert parsed.orbitals.restricted.occupations[0] == pytest.approx(2.0)

    assert parsed.nbo is not None
    assert len(parsed.nbo.ao_to_nao) == 38
    assert len(parsed.nbo.ao_to_nao[0]) == 38
    assert parsed.nbo.nao_to_ao is parsed.nbo.ao_to_nao
    assert parsed.nbo.total_density is not None
    assert len(parsed.nbo.total_density.matrix) == 38
    assert len(parsed.nbo.total_density.matrix[0]) == 38
    assert parsed.nbo.total_density.matrix[0][0] == pytest.approx(2.0, abs=1e-4)
    assert parsed.nbo.population_summary["Core"] == pytest.approx(3.99995)
    assert parsed.nbo.population_summary["Valence"] == pytest.approx(11.93596)


def test_orca_open_shell_parser_extracts_spin_resolved_data(orca_open_path):
    parsed = OrcaNboParser.parse(orca_open_path)

    assert parsed.molecule.n_atoms == 4
    assert parsed.molecule.charge == 1
    assert parsed.molecule.multiplicity == 2
    assert parsed.basis.n_basis == 38
    assert parsed.basis.basis_per_atom == [14, 14, 5, 5]
    assert parsed.metadata["has_spin_resolved_orbitals"] is True
    assert parsed.metadata["has_alpha_beta_nbo_blocks"] is True

    assert parsed.orbitals is not None
    assert parsed.orbitals.spin_mode == SpinMode.UNRESTRICTED
    assert parsed.orbitals.alpha is not None
    assert parsed.orbitals.beta is not None
    assert len(parsed.orbitals.alpha.energies) == 38
    assert len(parsed.orbitals.beta.energies) == 38
    assert len(parsed.orbitals.alpha.coefficients) == 38
    assert len(parsed.orbitals.alpha.coefficients[0]) == 38
    assert len(parsed.orbitals.beta.coefficients) == 38
    assert len(parsed.orbitals.beta.coefficients[0]) == 38
    assert parsed.orbitals.alpha.energies[0] == pytest.approx(-21.05732, abs=1e-5)
    assert parsed.orbitals.beta.energies[0] == pytest.approx(-21.00813, abs=1e-5)
    assert parsed.orbitals.alpha.occupations[0] == pytest.approx(1.0)
    assert parsed.orbitals.beta.occupations[7] == pytest.approx(0.0)

    assert parsed.nbo is not None
    assert len(parsed.nbo.ao_to_nao) == 38
    assert len(parsed.nbo.ao_to_nao[0]) == 38
    assert parsed.nbo.alpha_density is not None
    assert parsed.nbo.beta_density is not None
    assert parsed.nbo.total_density is not None
    assert len(parsed.nbo.alpha_density.matrix) == 38
    assert len(parsed.nbo.alpha_density.matrix[0]) == 38
    assert len(parsed.nbo.beta_density.matrix) == 38
    assert len(parsed.nbo.beta_density.matrix[0]) == 38
    assert parsed.nbo.alpha_density.matrix[0][0] == pytest.approx(1.0, abs=1e-4)
    assert parsed.nbo.beta_density.matrix[0][0] == pytest.approx(1.0, abs=1e-4)
    assert parsed.nbo.total_density.matrix[0][0] == pytest.approx(2.0, abs=1e-4)
    assert parsed.nbo.population_summary["Core"] == pytest.approx(3.99995)
    assert parsed.nbo.population_summary["Valence"] == pytest.approx(10.94592)


def test_orca_closed_shell_parser_handles_merged_mo_coefficients(orca_benzene_path):
    parsed = OrcaNboParser.parse(orca_benzene_path)

    assert parsed.molecule.n_atoms == 12
    assert parsed.molecule.charge == 0
    assert parsed.molecule.multiplicity == 1
    assert parsed.basis.n_basis == 114
    assert parsed.orbitals is not None
    assert parsed.orbitals.spin_mode == SpinMode.RESTRICTED
    assert parsed.orbitals.restricted is not None
    assert len(parsed.orbitals.restricted.energies) == 114
    assert len(parsed.orbitals.restricted.coefficients) == 114
    assert len(parsed.orbitals.restricted.coefficients[0]) == 114
    assert parsed.basis.functions[16].label == "1C 3s"
    assert parsed.orbitals.restricted.coefficients[16][71] == pytest.approx(-15.662572, abs=1e-6)
    assert parsed.nbo is not None
    assert len(parsed.nbo.ao_to_nao) == 114
    assert len(parsed.nbo.ao_to_nao[0]) == 114


def test_orca_parser_handles_outputs_where_nbo_was_requested_but_skipped(orca_missing_nbo_path):
    parsed = OrcaNboParser.parse(orca_missing_nbo_path)

    assert parsed.backend == BackendKind.ORCA_NBO
    assert parsed.molecule.n_atoms == 2
    assert parsed.molecule.charge == 0
    assert parsed.molecule.multiplicity == 1
    assert parsed.basis.n_basis == 5
    assert parsed.orbitals is None
    assert parsed.nbo is None
    assert parsed.metadata["nbo_requested"] is True
    assert parsed.metadata["nbo_skipped"] is True
    assert parsed.metadata["supports_nbo"] is False
    assert "NBOEXE" in parsed.metadata["missing_nbo_reason"]


def test_orca_basis_label_parser_handles_spaced_ao_and_nao_labels():
    assert _parse_basis_label('1. B 1 (s)') == (0, 's')
    assert _parse_basis_label('14. O 6 (d5)') == (5, 'd5')
    assert _parse_basis_label('73. O 6( 3s )') == (5, '3s')


def test_orca_parser_prefers_effective_basis_dimension_when_orca_reduces_the_scf_space(tmp_path):
    sample = """
                                 *****************
                                 * O   R   C   A *
                                 *****************

Total Charge         Charge          ....    0
Multiplicity         Mult            ....    1
Number of basis functions                   ...      5
Basis Dimension        Dim             ....      3

---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  H      0.000000    0.000000    0.000000
  H      0.000000    0.000000    0.740000

MOLECULAR ORBITALS (RHF, ROHF)
------------------
                      0         1         2
                  -0.50000  -0.20000   0.10000
                   2.00000   0.00000   0.00000
                  --------  --------  --------
  0H   1s         0.700000  0.100000  0.000000
  1H   1s         0.700000 -0.100000  0.000000
  1H   2s         0.000000  0.000000  1.000000

 NAOs in the AO basis:

           AO          1       2       3
      ------------ ------- ------- -------
   1.  H 1 (s)      1.0000  0.0000  0.0000
   2.  H 2 (s)      0.0000  1.0000  0.0000
   3.  H 2 (s)      0.0000  0.0000  1.0000

 NAO density matrix:

          NAO          1       2       3
      ------------ ------- ------- -------
   1.  H 1 (1s)     1.0000  0.0000  0.0000
   2.  H 2 (1s)     0.0000  1.0000  0.0000
   3.  H 2 (2s)     0.0000  0.0000  0.0000

NATURAL BOND ORBITAL ANALYSIS:

Core           2.0000
Valence        0.0000
"""
    path = tmp_path / 'reduced_basis.out'
    path.write_text(sample, encoding='utf-8')

    parsed = OrcaNboParser.parse(path)

    assert parsed.basis.n_basis == 3
    assert parsed.metadata['original_basis_count'] == 5
    assert parsed.metadata['effective_basis_dimension'] == 3
    assert parsed.metadata['basis_dimension_reduced'] is True
    assert parsed.orbitals is not None
    assert parsed.orbitals.restricted is not None
    assert len(parsed.orbitals.restricted.coefficients) == 3
    assert len(parsed.orbitals.restricted.coefficients[0]) == 3
    assert parsed.nbo is not None
    assert len(parsed.nbo.ao_to_nao) == 3
    assert len(parsed.nbo.total_density.matrix) == 3
