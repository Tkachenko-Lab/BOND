"""Regression checks for the optional multi-backend ferrocene corpus."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from adndp.config.models import AnalysisConfig
from adndp.core.enums import CoreCutMode, RunMode, SearchMode
from adndp.methods.adndp import AdNDPMethod
from adndp.parsers.autodetect import get_parser

CORPUS = Path(__file__).resolve().parents[1] / "Parsing_test_files"


_COMPLETED_CASES = (
    ("Tests_ORCA_NBOs/Ferocene_6311G.out", 348, False),
    ("Tests_ORCA_NBOs/Ferocene_def2_svp.out", 221, False),
    ("Tests_ORCA_NBOs/Ferocene_def2_svp_triplet.out", 221, True),
    ("Tests_ORCA_NBOs/Ferocene_def2_tzvppd.out", 415, False),
    ("Tests_ORCA_NBOs/Ferocene_pcseg2.out", 496, False),
    ("Test_Gaussian_NBOs/Ferocene_6311G.log", 348, False),
    ("Test_Gaussian_NBOs/Ferocene_def2_svp.log", 221, False),
    ("Test_Gaussian_NBOs/Ferocene_def2_svp_triplet.log", 221, True),
    ("Test_Gaussian_NBOs/Ferocene_def2_tzvppd.log", 415, False),
    ("Test_Qchem_NBOs/Ferocene_def2_svp.qchem.out", 221, False),
    ("Test_Qchem_NBOs/Ferocene_def2_svp_triplet.qchem.out", 221, True),
    ("Test_Qchem_NBOs/Ferocene_def2_tzvppd.qchem.out", 415, False),
)


@pytest.mark.skipif(not CORPUS.exists(), reason="Optional ferrocene parser corpus is not available")
@pytest.mark.parametrize(("relative_path", "n_basis", "open_shell"), _COMPLETED_CASES)
def test_ferrocene_outputs_have_consistent_nbo_dimensions(relative_path, n_basis, open_shell):
    path = CORPUS / relative_path
    parsed = get_parser(path).parse(path)

    assert parsed.molecule.n_atoms == 21
    assert parsed.molecule.charge == 0
    assert parsed.molecule.multiplicity == (3 if open_shell else 1)
    assert parsed.basis.n_basis == n_basis
    assert sum(parsed.basis.basis_per_atom) == n_basis
    assert parsed.nbo is not None
    assert np.asarray(parsed.nbo.ao_to_nao).shape == (n_basis, n_basis)
    assert parsed.nbo.total_density is not None

    total_density = np.asarray(parsed.nbo.total_density.matrix)
    assert total_density.shape == (n_basis, n_basis)
    assert total_density == pytest.approx(total_density.T, abs=1e-12)
    assert np.trace(total_density) == pytest.approx(96.0, abs=0.005)
    total_eigenvalues = np.linalg.eigvalsh(total_density)
    assert total_eigenvalues.min() >= -0.002
    assert total_eigenvalues.max() <= 2.002

    if open_shell:
        assert parsed.nbo.alpha_density is not None
        assert parsed.nbo.beta_density is not None
        alpha = np.asarray(parsed.nbo.alpha_density.matrix)
        beta = np.asarray(parsed.nbo.beta_density.matrix)
        assert np.trace(alpha) == pytest.approx(49.0, abs=0.005)
        assert np.trace(beta) == pytest.approx(47.0, abs=0.005)
        assert total_density == pytest.approx(alpha + beta, abs=1e-12)


@pytest.mark.skipif(not CORPUS.exists(), reason="Optional ferrocene parser corpus is not available")
def test_orca_aug_cc_pvdz_reports_nbo_linear_dependence_failure():
    path = CORPUS / "Tests_ORCA_NBOs" / "Ferocene_aug_cc_pvdz.out"
    parsed = get_parser(path).parse(path)

    assert parsed.nbo is None
    assert parsed.metadata["supports_nbo"] is False
    assert "linear dependence" in str(parsed.metadata["missing_nbo_reason"]).lower()


@pytest.mark.skipif(not CORPUS.exists(), reason="Optional ferrocene parser corpus is not available")
@pytest.mark.parametrize(
    "relative_path",
    (
        "Tests_ORCA_NBOs/Ferocene_def2_svp.out",
        "Test_Gaussian_NBOs/Ferocene_def2_svp.log",
        "Test_Qchem_NBOs/Ferocene_def2_svp.qchem.out",
    ),
)
def test_def2_svp_backends_complete_same_one_center_smoke_analysis(relative_path):
    parsed = get_parser(CORPUS / relative_path).parse(CORPUS / relative_path)
    config = AnalysisConfig(
        search_mode=SearchMode.LD,
        run_mode=RunMode.RESEARCH,
        max_centers=1,
        occupancy_thresholds=[1.8],
        core_cut_mode=CoreCutMode.SHELL_AWARE,
    )

    bundle = AdNDPMethod().run(parsed, config)

    assert bundle.summary["status"] == "completed"
    assert bundle.summary["core_orbitals"] == 19
    assert bundle.summary["valence_orbitals"] == 1
