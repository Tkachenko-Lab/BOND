"""Tests for the AdNDP method implementation."""

from __future__ import annotations

import numpy as np

from adndp.config.defaults import default_analysis_config
from adndp.config.models import AnalysisConfig
from adndp.core.basis import BasisSetInfo
from adndp.core.density import DensityChannel, NboData
from adndp.core.enums import BackendKind, CoreCutMode, SearchMode
from adndp.core.molecule import Atom, Molecule
from adndp.core.results import ParsedJob
from adndp.methods.adndp import (
    AdNDPMethod,
    _build_atom_slices,
    _build_candidate_groups,
    _collect_top_contributors,
    _run_fc_search,
    _run_ld_search,
    _run_ldfc_search,
)
from adndp.services.inspection import _collect_top_contributors as _collect_direct_top_contributors
from adndp.parsers.gaussian_nbo import GaussianNboParser
from adndp.parsers.orca_nbo import OrcaNboParser



def test_adndp_method_produces_standard_run_outputs_for_orca_closed(orca_closed_path):
    parsed = OrcaNboParser.parse(orca_closed_path)
    bundle = AdNDPMethod().run(parsed, default_analysis_config())

    assert bundle.summary["status"] == "completed"
    assert bundle.summary["engine_stage"] == "standard_adndp_v1"
    assert bundle.summary["core_orbitals"] > 0
    assert bundle.summary["valence_orbitals"] > 0
    assert any(result.metadata.get("localization_class") == "core" for result in bundle.results)
    assert any(result.metadata.get("localization_class") == "valence" for result in bundle.results)
    assert any(event.step == "core_cut" for event in bundle.trace)
    assert any(event.step == "accept_localization" for event in bundle.trace)



def test_adndp_method_preserves_spin_channels_for_gaussian(gaussian_path):
    parsed = GaussianNboParser.parse(gaussian_path)
    bundle = AdNDPMethod().run(parsed, default_analysis_config())

    channel_labels = {channel["spin_label"] for channel in bundle.summary["channels"]}
    result_spins = {result.spin_label for result in bundle.results}

    assert bundle.summary["status"] == "completed"
    assert bundle.summary["engine_stage"] == "standard_adndp_v1"
    assert bundle.summary["core_orbitals"] > 0
    assert bundle.summary["valence_orbitals"] > 0
    assert channel_labels == {"alpha", "beta"}
    assert {"alpha", "beta"}.issubset(result_spins)


def test_shell_aware_core_cut_avoids_transition_metal_valence_shells(orca_mn2o_path):
    parsed = OrcaNboParser.parse(orca_mn2o_path)
    bundle = AdNDPMethod().run(
        parsed,
        AnalysisConfig(
            search_mode=SearchMode.LD,
            max_centers=2,
            occupancy_thresholds=[0.8, 0.8],
            core_cut_mode=CoreCutMode.SHELL_AWARE,
        ),
    )

    core_results = [result for result in bundle.results if result.metadata.get("localization_class") == "core"]
    assert core_results
    assert bundle.summary["core_cut_mode"] == CoreCutMode.SHELL_AWARE.value
    assert all(result.metadata.get("core_cut_mode") == CoreCutMode.SHELL_AWARE.value for result in core_results)
    assert not any(result.metadata.get("core_subspace_label") == "3d" for result in core_results)
    assert not any(
        result.metadata.get("center_labels") == ["O2"] and result.metadata.get("core_subspace_label") in {"2s", "2p"}
        for result in core_results
    )
    assert any(result.metadata.get("center_labels") == ["O2"] and result.metadata.get("core_subspace_label") == "1s" for result in core_results)


def test_explicit_max_centers_builds_six_center_benzene_candidates(orca_benzene_path):
    parsed = OrcaNboParser.parse(orca_benzene_path)
    atom_slices = _build_atom_slices(parsed.basis.basis_per_atom, parsed.basis.n_basis)
    candidate_groups = _build_candidate_groups(parsed, default_analysis_config(max_centers=6), atom_slices)

    assert 6 in candidate_groups



def _synthetic_mode_case():
    parsed = ParsedJob(
        source_path="synthetic",
        backend=BackendKind.GAUSSIAN_NBO,
        molecule=Molecule(
            atoms=[
                Atom(index=1, symbol="A", x=0.0, y=0.0, z=0.0),
                Atom(index=2, symbol="B", x=1.0, y=0.0, z=0.0),
                Atom(index=3, symbol="C", x=2.0, y=0.0, z=0.0),
            ],
            distances=[
                [0.0, 1.0, 2.0],
                [1.0, 0.0, 1.0],
                [2.0, 1.0, 0.0],
            ],
        ),
        basis=BasisSetInfo(n_basis=3, basis_per_atom=[1, 1, 1], ao_labels=["A1", "B2", "C3"], nao_labels=["A1", "B2", "C3"]),
        nbo=NboData(total_density=DensityChannel(matrix=[[0.0]])),
    )
    atom_slices = [(0, 1), (1, 2), (2, 3)]
    candidate_groups = {
        2: [
            {"centers": (0, 1), "size": 2, "basis_indices": [0, 1], "center_labels": ["A1", "B2"]},
            {"centers": (1, 2), "size": 2, "basis_indices": [1, 2], "center_labels": ["B2", "C3"]},
        ]
    }
    config = AnalysisConfig(search_mode=SearchMode.LD, occupancy_thresholds=[0.0, 0.0])
    return parsed, atom_slices, candidate_groups, config


def test_ld_sweeps_candidates_in_combination_order_before_cutting():
    parsed, atom_slices, candidate_groups, config = _synthetic_mode_case()
    config.occupancy_thresholds = [0.0, 0.8387115399748148]
    residual_density = [
        [0.7006, 0.2933, -1.1210],
        [0.2933, 0.3020, -0.4397],
        [-1.1210, -0.4397, 1.8201],
    ]

    results = _run_ld_search(
        candidate_groups,
        np.array(residual_density, dtype=float),
        parsed,
        config,
        "total",
        2.0,
        atom_slices,
        np.eye(3),
        ["A1", "B2", "C3"],
        [],
        0,
    )

    assert [result.centers for result in results] == [(1, 2), (2, 3)]


def test_fc_cuts_immediately_in_candidate_order():
    parsed, atom_slices, candidate_groups, config = _synthetic_mode_case()
    config.search_mode = SearchMode.FC
    config.occupancy_thresholds = [0.0, 1.1962957825078373]
    residual_density = [
        [0.35755525, -0.19342035, 0.00506512],
        [-0.19342035, 1.26929325, -0.80975597],
        [0.00506512, -0.80975597, 1.24794313],
    ]

    results = _run_fc_search(
        candidate_groups,
        np.array(residual_density, dtype=float),
        parsed,
        config,
        "total",
        2.0,
        atom_slices,
        np.eye(3),
        ["A1", "B2", "C3"],
        [],
        0,
    )

    assert [result.centers for result in results] == [(1, 2)]


def test_ld_and_fc_restart_sweeps_until_no_more_localizations():
    parsed = ParsedJob(
        source_path="synthetic_repeat",
        backend=BackendKind.GAUSSIAN_NBO,
        molecule=Molecule(atoms=[Atom(index=1, symbol="A", x=0.0, y=0.0, z=0.0)], distances=[[0.0]]),
        basis=BasisSetInfo(n_basis=2, basis_per_atom=[2], ao_labels=["A1 s", "A1 p"], nao_labels=["A1 s", "A1 p"]),
        nbo=NboData(total_density=DensityChannel(matrix=[[0.0]])),
    )
    atom_slices = [(0, 2)]
    candidate_groups = {
        1: [
            {"centers": (0,), "size": 1, "basis_indices": [0, 1], "center_labels": ["A1"]},
        ]
    }
    residual_density = np.array([
        [2.0, 0.0],
        [0.0, 1.9],
    ], dtype=float)

    ld_config = AnalysisConfig(search_mode=SearchMode.LD, occupancy_thresholds=[1.8])
    fc_config = AnalysisConfig(search_mode=SearchMode.FC, occupancy_thresholds=[1.8])

    ld_results = _run_ld_search(
        candidate_groups,
        residual_density.copy(),
        parsed,
        ld_config,
        "total",
        2.0,
        atom_slices,
        np.eye(2),
        ["A1 s", "A1 p"],
        [],
        0,
    )
    fc_results = _run_fc_search(
        candidate_groups,
        residual_density.copy(),
        parsed,
        fc_config,
        "total",
        2.0,
        atom_slices,
        np.eye(2),
        ["A1 s", "A1 p"],
        [],
        0,
    )

    assert [result.centers for result in ld_results] == [(1,), (1,)]
    assert [result.centers for result in fc_results] == [(1,), (1,)]


def test_ldfc_does_not_run_additional_cut_on_skipped_seed():
    parsed, atom_slices, candidate_groups, config = _synthetic_mode_case()
    config.search_mode = SearchMode.LDFC
    config.occupancy_thresholds = [0.0, 0.7285292327425983]
    residual_density = [
        [1.02774416, -0.01666665, 0.30925242],
        [-0.01666665, 1.8805788, -0.45640123],
        [0.30925242, -0.45640123, 0.33206148],
    ]

    results = _run_ldfc_search(
        candidate_groups,
        np.array(residual_density, dtype=float),
        parsed,
        config,
        "total",
        2.0,
        atom_slices,
        np.eye(3),
        ["A1", "B2", "C3"],
        [],
        0,
    )

    assert [result.centers for result in results] == [(2, 3)]


def test_distance_cutoff_requires_farthest_pair_within_threshold():
    parsed, atom_slices, _candidate_groups, _config = _synthetic_mode_case()
    config = AnalysisConfig(max_centers=3, distance_thresholds=[1.5, 1.5])

    candidate_groups = _build_candidate_groups(parsed, config, atom_slices)

    assert candidate_groups[2]
    assert candidate_groups[3] == []


def test_nao_contributors_are_not_truncated_and_reproduce_equal_atom_weights():
    atoms = [
        Atom(index=1, symbol="C", x=0.0, y=0.0, z=0.0),
        Atom(index=2, symbol="O", x=1.0, y=0.0, z=0.0),
    ]
    vector = np.array([0.5, 0.5, np.sqrt(0.5), 0.0], dtype=float)
    labels = ["C 2s", "C 2p", "O 2p", "O 3s"]
    atom_slices = [(0, 2), (2, 4)]

    for collector in (_collect_top_contributors, _collect_direct_top_contributors):
        contributors = collector(vector, labels, atom_slices, atoms)
        assert len(contributors) == 3
        weights_by_atom = {
            atom_index: sum(float(item["weight"]) for item in contributors if item["atom_index"] == atom_index)
            for atom_index in (1, 2)
        }
        assert np.allclose([weights_by_atom[1], weights_by_atom[2]], [0.5, 0.5])
        assert sum(item["atom_index"] == 1 for item in contributors) == 2
        assert sum(item["atom_index"] == 2 for item in contributors) == 1


def test_nao_contributor_display_cutoff_is_strictly_above_point_zero_one():
    atoms = [Atom(index=1, symbol="C", x=0.0, y=0.0, z=0.0)]
    vector = np.array([0.02, 0.01, 0.0099], dtype=float)
    labels = ["shown", "boundary", "small"]
    atom_slices = [(0, 3)]

    for collector in (_collect_top_contributors, _collect_direct_top_contributors):
        contributors = collector(vector, labels, atom_slices, atoms)
        assert [item["label"] for item in contributors] == ["shown"]
