import numpy as np
import pytest

from adndp.api import parse_path
from adndp.config.defaults import default_analysis_config
from adndp.core.basis import BasisSetInfo, BasisShell
from adndp.exporters.molden_export import _molden_flag_lines, _molden_permutation
from adndp.methods.orthogonalization import build_active_space_from_bonds, single_bond_complement_patterns
from adndp.parsers.base import ParseError
from adndp.parsers.orca_nbo import _parse_square_matrix_section
from adndp.services.active_space_io import load_active_space_run
from adndp.services.run_analysis import run_analysis
from test_orthogonalization import _synthetic_active_space_case, _synthetic_multicenter_case


@pytest.mark.parametrize("mode", ["lowdin", "gram_schmidt"])
def test_dependent_bond_does_not_displace_later_label(mode):
    parsed, bonds = _synthetic_active_space_case()
    result = build_active_space_from_bonds(parsed, [bonds[0], *bonds], mode=mode)
    channel = result.channels[0]
    assert [orbital.source_result_index for orbital in channel.bonding_orbitals] == [0, 2]
    assert [orbital.source_result_index for orbital in channel.antibonding_orbitals] == [0, 2]
    np.testing.assert_allclose(channel.bonding_orbitals[1].nao_coefficients, bonds[1].nao_coefficients)


def test_unsupported_restricted_occupation_rejected():
    parsed, bonds = _synthetic_active_space_case()
    parsed.orbitals.restricted.occupations = [2.0, 2.0, 1.0, 0.0]
    with pytest.raises(ValueError, match="fractional orbital occupations"):
        build_active_space_from_bonds(parsed, bonds)


def test_multicenter_diagnostic_counts_retained_partners():
    parsed, bonds = _synthetic_multicenter_case()
    default = build_active_space_from_bonds(parsed, bonds).channels[0]
    explicit = build_active_space_from_bonds(
        parsed, bonds, phase_patterns={0: single_bond_complement_patterns(3)}
    ).channels[0]
    assert default.diagnostics["multicenter_trials"][0]["retained_partners"] == 1
    assert explicit.diagnostics["multicenter_trials"][0]["retained_partners"] == 2


def test_saved_active_space_run_after_original_moves(orca_closed_path, tmp_path):
    source = tmp_path / "starting.out"
    source.write_bytes(orca_closed_path.read_bytes())
    run_dir = tmp_path / "run"
    original = run_analysis(source, default_analysis_config(output_dir=str(run_dir)))
    source.rename(tmp_path / "relocated.out")
    loaded = load_active_space_run(run_dir)
    assert loaded.parsed_job == original.parsed_job
    assert loaded.results == original.results


def test_reject_two_geometries(orca_closed_path, tmp_path):
    text = orca_closed_path.read_text(encoding="utf-8")
    stop = text.index("CARTESIAN COORDINATES (A.U.)")
    second_geometry = text[text.index("CARTESIAN COORDINATES (ANGSTROEM)"):stop]
    path = tmp_path / "two_geometries.out"
    path.write_text(text[:stop] + second_geometry + text[stop:], encoding="utf-8")
    with pytest.raises(ParseError, match="separate single-point"):
        parse_path(path)


def test_orca_rejects_matrix_cut_between_column_blocks():
    lines = ["NAO density matrix:", " NAO 1", "-----", " 1. H 1 (s) 1.0", " 2. H 2 (s) 0.0"]
    with pytest.raises(ParseError, match="matrix section is incomplete"):
        _parse_square_matrix_section(lines, "NAO density matrix:", 2)


def test_molden_mixed_flags_and_g_order():
    basis = BasisSetInfo(spherical_d=True, spherical_f=False, n_basis=9,
                        shells=[BasisShell(0, "g")],
                        ao_labels=["g0", "g-1", "g+1", "g+2", "g-2", "g+3", "g-3", "g+4", "g-4"])
    assert _molden_flag_lines(basis) == ["[5D10F]", "[9G]"]
    assert _molden_permutation(basis) == [0, 2, 1, 3, 4, 5, 6, 7, 8]
