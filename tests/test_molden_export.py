"""Tests for basis-shell parsing and Molden export."""

from __future__ import annotations

from pathlib import Path

from adndp.config.defaults import default_analysis_config
from adndp.exporters.molden_export import export_molden
from adndp.methods.adndp import AdNDPMethod
from adndp.parsers.gaussian_nbo import GaussianNboParser
from adndp.parsers.orca_nbo import OrcaNboParser
from adndp.services.inspection import evaluate_fragment_searches, fragment_search_result_to_bond_result
from adndp.services.run_analysis import run_analysis



def test_orca_parser_populates_basis_shells(orca_closed_path):
    parsed = OrcaNboParser.parse(orca_closed_path)

    assert parsed.basis.shells
    assert parsed.basis.spherical_d is True
    assert len(parsed.basis.shells) == 18
    assert parsed.basis.shells[0].angular_momentum == "s"
    assert len(parsed.basis.shells[0].primitives) == 5



def test_gaussian_parser_populates_basis_shells(gaussian_path):
    parsed = GaussianNboParser.parse(gaussian_path)

    assert parsed.basis.shells
    assert parsed.basis.spherical_d is True
    assert parsed.basis.spherical_f is True
    assert parsed.basis.shells[0].atom_index == 0
    assert parsed.basis.shells[0].angular_momentum == "s"



def test_run_analysis_writes_real_molden_file_for_orca(orca_closed_path, tmp_path: Path):
    output_dir = tmp_path / "orca_molden_run"
    bundle = run_analysis(orca_closed_path, default_analysis_config(output_dir=str(output_dir)))
    molden_path = output_dir / "visualization" / "orbitals.molden"
    text = molden_path.read_text(encoding="utf-8")

    assert bundle.summary["accepted_orbitals"] > 0
    assert "[Atoms] Angs" in text
    assert "[GTO]" in text
    assert "[MO]" in text
    assert "Localized AdNDP orbitals from orca_nbo" in text
    assert text.count("Sym=") == bundle.summary["accepted_orbitals"]



def test_export_molden_can_append_direct_search_results(orca_closed_path, tmp_path: Path):
    parsed = OrcaNboParser.parse(orca_closed_path)
    bundle = AdNDPMethod().run(parsed, default_analysis_config())
    direct_results = evaluate_fragment_searches(parsed, bundle.results, [[1, 2]], threshold=0.0)
    extra_result = fragment_search_result_to_bond_result(direct_results[0], len(bundle.results) + 1)

    molden_path = tmp_path / "orbitals.molden"
    export_molden(molden_path, bundle, extra_results=[extra_result])
    text = molden_path.read_text(encoding="utf-8")

    assert text.count("Sym=") == bundle.summary["accepted_orbitals"] + 1
    assert "direct_fragment" in text
