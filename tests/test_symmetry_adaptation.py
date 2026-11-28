"""Scientific tests for near-degenerate planar symmetry adaptation."""

from __future__ import annotations

import numpy as np

from adndp.config.models import AnalysisConfig
from adndp.core.basis import BasisSetInfo
from adndp.core.density import DensityChannel, NboData
from adndp.core.enums import BackendKind, CoreCutMode, SearchMode
from adndp.core.molecule import Atom, Molecule
from adndp.core.results import ParsedJob
from adndp.methods.adndp import AdNDPMethod
from adndp.methods.symmetry_adaptation import adapt_planar_two_orbital_subspace, descending_eigensystem
from adndp.exporters.report import render_report
from adndp.services.inspection import compute_residual_density_matrices
from adndp.utils.math import compute_distance_matrix


def _planar_near_degenerate_job() -> tuple[ParsedJob, np.ndarray, np.ndarray, np.ndarray]:
    atoms = [
        Atom(index=0, symbol="C", x=-0.66, y=0.0, z=0.0),
        Atom(index=1, symbol="C", x=0.66, y=0.0, z=0.0),
        Atom(index=2, symbol="H", x=-1.20, y=0.92, z=0.0),
        Atom(index=3, symbol="H", x=-1.20, y=-0.92, z=0.0),
        Atom(index=4, symbol="H", x=1.20, y=0.92, z=0.0),
        Atom(index=5, symbol="H", x=1.20, y=-0.92, z=0.0),
    ]
    labels = [
        "C 1( 2s )", "C 1( 2px)", "C 1( 2py)", "C 1( 2pz)",
        "C 2( 2s )", "C 2( 2px)", "C 2( 2py)", "C 2( 2pz)",
    ]
    sigma = np.array([0.5, 0.5, 0.0, 0.0, 0.5, -0.5, 0.0, 0.0], dtype=float)
    pi = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], dtype=float) / np.sqrt(2.0)
    angle = np.deg2rad(14.0)
    mixed_one = np.cos(angle) * sigma + np.sin(angle) * pi
    mixed_two = -np.sin(angle) * sigma + np.cos(angle) * pi
    occupations = np.array([1.99970, 1.99964], dtype=float)
    density = (
        occupations[0] * np.outer(mixed_one, mixed_one)
        + occupations[1] * np.outer(mixed_two, mixed_two)
    )
    parsed = ParsedJob(
        source_path="synthetic_planar_near_degenerate",
        backend=BackendKind.ORCA_NBO,
        molecule=Molecule(atoms=atoms, distances=compute_distance_matrix(atoms)),
        basis=BasisSetInfo(
            n_basis=8,
            basis_per_atom=[4, 4, 0, 0, 0, 0],
            ao_labels=list(labels),
            nao_labels=list(labels),
        ),
        nbo=NboData(
            nao_labels=list(labels),
            ao_to_nao=np.eye(8).tolist(),
            total_density=DensityChannel(matrix=density.tolist()),
            population_summary={"Core": 0.0},
        ),
    )
    return parsed, density, sigma, pi


def test_planar_rotation_recovers_parity_and_preserves_complete_density_block():
    parsed, density, sigma, pi = _planar_near_degenerate_job()
    eigenvalues, eigenvectors = descending_eigensystem(density)

    adaptation, reason = adapt_planar_two_orbital_subspace(
        density,
        eigenvalues[:2],
        eigenvectors[:, :2],
        parsed.nbo.nao_labels,
        list(range(8)),
        [(0, 4), (4, 8), (8, 8), (8, 8), (8, 8), (8, 8)],
        parsed.molecule.atoms,
    )

    assert reason == ""
    assert adaptation is not None
    assert adaptation.symmetry_eigenvalues[0] > 0.99
    assert adaptation.symmetry_eigenvalues[1] < -0.99
    assert abs(float(adaptation.local_vectors[:, 0] @ sigma)) > 0.999999
    assert abs(float(adaptation.local_vectors[:, 1] @ pi)) > 0.999999
    reconstructed = adaptation.local_vectors @ adaptation.occupation_matrix @ adaptation.local_vectors.T
    assert np.allclose(reconstructed, density, atol=1e-12)
    assert adaptation.max_density_offdiagonal > 0.0


def test_adndp_warns_without_silently_rotating_near_degenerate_pair():
    parsed, _density, _sigma, _pi = _planar_near_degenerate_job()
    bundle = AdNDPMethod().run(
        parsed,
        AnalysisConfig(
            search_mode=SearchMode.LD,
            max_centers=2,
            occupancy_thresholds=[None, 1.8],
            core_cut_mode=CoreCutMode.SHELL_AWARE,
            degeneracy_tolerance=1e-3,
            symmetry_adapt_degenerate=False,
        ),
    )

    assert bundle.summary["near_degenerate_groups"] == 1
    assert bundle.summary["symmetry_adapted_groups"] == 0
    assert any(event.step == "near_degeneracy_warning" for event in bundle.trace)
    assert not any(result.metadata.get("symmetry_adapted") for result in bundle.results)
    assert "## Scientific Warnings" in render_report(bundle)


def test_adndp_symmetry_adapts_pair_and_rebuilds_exact_group_residual():
    parsed, density, sigma, pi = _planar_near_degenerate_job()
    bundle = AdNDPMethod().run(
        parsed,
        AnalysisConfig(
            search_mode=SearchMode.LD,
            max_centers=2,
            occupancy_thresholds=[None, 1.8],
            core_cut_mode=CoreCutMode.SHELL_AWARE,
            degeneracy_tolerance=1e-3,
            symmetry_adapt_degenerate=True,
        ),
    )

    assert len(bundle.results) == 2
    assert bundle.summary["near_degenerate_groups"] == 1
    assert bundle.summary["symmetry_adapted_groups"] == 1
    even = next(result for result in bundle.results if result.metadata.get("symmetry_parity") == "even")
    odd = next(result for result in bundle.results if result.metadata.get("symmetry_parity") == "odd")
    assert abs(float(np.asarray(even.nao_coefficients) @ sigma)) > 0.999999
    assert abs(float(np.asarray(odd.nao_coefficients) @ pi)) > 0.999999

    rebuilt = compute_residual_density_matrices(parsed, bundle.results)["total"]
    assert np.allclose(rebuilt, np.zeros_like(density), atol=1e-11)
    assert abs(float(np.trace(rebuilt))) < 1e-11
