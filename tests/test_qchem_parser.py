"""Tests for native Q-Chem+NBO parsing."""

from __future__ import annotations

import pytest

from adndp.core.enums import BackendKind, SpinMode
from adndp.parsers.qchem_nbo import QchemNboParser


def test_qchem_parser_extracts_restricted_nbo_data(qchem_path):
    parsed = QchemNboParser.parse(qchem_path)

    assert parsed.backend == BackendKind.QCHEM_NBO
    assert parsed.molecule.n_atoms == 2
    assert parsed.molecule.charge == 0
    assert parsed.molecule.multiplicity == 1
    assert parsed.basis.n_basis == 2
    assert parsed.basis.basis_per_atom == [1, 1]
    assert len(parsed.basis.shells) == 2

    assert parsed.orbitals is not None
    assert parsed.orbitals.spin_mode == SpinMode.RESTRICTED
    assert parsed.orbitals.restricted is not None
    assert parsed.orbitals.restricted.energies == pytest.approx([-0.5, 0.2])
    assert parsed.orbitals.restricted.occupations == pytest.approx([2.0, 0.0])
    assert parsed.orbitals.restricted.coefficients[0] == pytest.approx([0.70711, 0.70711])

    assert parsed.nbo is not None
    assert parsed.nbo.ao_to_nao == [[1.0, 0.0], [0.0, 1.0]]
    assert parsed.nbo.total_density is not None
    assert parsed.nbo.total_density.matrix == [[1.0, 1.0], [1.0, 1.0]]
    assert parsed.nbo.population_summary["Valence"] == pytest.approx(2.0)
    assert parsed.metadata["has_complete_occupied_space"] is True
    assert parsed.metadata["basis_shells_available_for_export"] is True
