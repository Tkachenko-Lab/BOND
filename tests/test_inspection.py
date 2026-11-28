"""Tests for residual-density inspection helpers."""

from __future__ import annotations

from adndp.config.defaults import default_analysis_config
from adndp.methods.adndp import AdNDPMethod
from adndp.parsers.gaussian_nbo import GaussianNboParser
from adndp.parsers.orca_nbo import OrcaNboParser
from adndp.services.inspection import (
    compute_residual_density_by_atom,
    evaluate_fragment_search,
    evaluate_fragment_searches,
    fragment_search_result_to_bond_result,
)



def test_residual_density_rows_cover_each_orca_atom(orca_closed_path):
    parsed = OrcaNboParser.parse(orca_closed_path)
    bundle = AdNDPMethod().run(parsed, default_analysis_config())

    rows = compute_residual_density_by_atom(parsed, bundle.results)

    assert len(rows) == parsed.molecule.n_atoms
    assert rows[0]["atom_index"] == 1
    assert rows[-1]["atom_index"] == parsed.molecule.n_atoms
    assert all("total_residual" in row for row in rows)
    assert sum(float(row["total_residual"]) for row in rows) >= 0.0



def test_fragment_search_returns_total_channel_for_restricted_orca(orca_closed_path):
    parsed = OrcaNboParser.parse(orca_closed_path)
    bundle = AdNDPMethod().run(parsed, default_analysis_config())

    results = evaluate_fragment_search(parsed, bundle.results, [1, 2], threshold=0.1)

    assert len(results) == 1
    assert results[0].spin_label == "total"
    assert results[0].fragment_atoms == [1, 2]
    assert results[0].accepted is True



def test_fragment_search_can_extract_multiple_orbitals_from_same_fragment(orca_closed_path):
    parsed = OrcaNboParser.parse(orca_closed_path)
    bundle = AdNDPMethod().run(parsed, default_analysis_config())

    results = evaluate_fragment_searches(parsed, bundle.results, [[1, 2]], threshold=0.0, orbitals_per_fragment=2)

    assert len(results) == 2
    assert [result.orbital_index for result in results] == [1, 2]
    assert all(result.fragment_atoms == [1, 2] for result in results)



def test_fragment_search_cutting_committed_bonds_changes_followup_search(orca_closed_path):
    parsed = OrcaNboParser.parse(orca_closed_path)
    bundle = AdNDPMethod().run(parsed, default_analysis_config())

    initial_results = evaluate_fragment_searches(parsed, bundle.results, [[1, 2]], threshold=0.0)
    committed_bond = fragment_search_result_to_bond_result(initial_results[0], len(bundle.results) + 1)
    followup_results = evaluate_fragment_searches(parsed, bundle.results + [committed_bond], [[1, 2]], threshold=0.0)

    assert followup_results[0].occupancy <= initial_results[0].occupancy + 1e-8



def test_fragment_search_can_run_symmetric_search_across_fragments(orca_closed_path):
    parsed = OrcaNboParser.parse(orca_closed_path)
    bundle = AdNDPMethod().run(parsed, default_analysis_config())

    results = evaluate_fragment_searches(parsed, bundle.results, [[1], [2]], threshold=0.0, symmetric_search=True)

    assert len(results) == 2
    assert all(result.symmetric_search for result in results)
    assert {tuple(result.fragment_atoms) for result in results} == {(1,), (2,)}



def test_fragment_search_returns_spin_resolved_rows_for_gaussian(gaussian_path):
    parsed = GaussianNboParser.parse(gaussian_path)
    bundle = AdNDPMethod().run(parsed, default_analysis_config())

    results = evaluate_fragment_search(parsed, bundle.results, [1, 2], threshold=0.1)

    assert {result.spin_label for result in results} == {"alpha", "beta", "total"}
