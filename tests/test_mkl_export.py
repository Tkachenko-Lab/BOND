"""Tests for native MKL export."""

from __future__ import annotations

from pathlib import Path

import pytest

from adndp.api import orthogonalize_results
from adndp.config.defaults import default_analysis_config
from adndp.core.results import BondResult
from adndp.exporters.mkl_export import _render_basis, _render_coeff_section
from adndp.services.active_space_export import export_active_space_mkl_set
from adndp.services.active_space_io import ActiveSpaceRunData
from adndp.services.run_analysis import run_analysis


def test_mkl_preserves_printed_contraction_coefficients(orca_closed_path, tmp_path):
    bundle = run_analysis(orca_closed_path, default_analysis_config(output_dir=str(tmp_path)))
    basis_lines = _render_basis(bundle)
    first_shell = bundle.parsed_job.basis.shells[0]
    for primitive, line in zip(first_shell.primitives, basis_lines[2:]):
        exponent, coefficient = map(float, line.split())
        assert exponent == pytest.approx(primitive.exponent, rel=1e-11)
        assert coefficient == pytest.approx(primitive.coefficient, rel=1e-11)


def test_coeff_section_writes_energy_row_before_coefficients():
    result = BondResult(ao_coefficients=[0.1, -0.2], nao_coefficients=[0.1, -0.2], occupancy=2.0)
    lines = _render_coeff_section("ALPHA", [result], [0, 1], 2, [-11.25])

    assert lines[0] == "$COEFF_ALPHA"
    assert lines[1].strip() == "a1g"
    assert lines[2].strip() == "-11.2500000"
    assert lines[3].strip() == "0.1000000"
    assert lines[4].strip() == "-0.2000000"


def test_run_analysis_writes_mkl_for_closed_shell_orca(orca_closed_path, tmp_path: Path):
    output_dir = tmp_path / "orca_closed_mkl_run"
    config = default_analysis_config(output_dir=str(output_dir))
    config.exports.write_mkl = True

    bundle = run_analysis(orca_closed_path, config)

    mkl_path = output_dir / "visualization" / "orbitals.mkl"
    text = mkl_path.read_text(encoding="utf-8")

    assert bundle.summary["accepted_orbitals"] > 0
    assert "$MKL" in text
    assert "$CHAR_MULT" in text
    assert "$COORD" in text
    assert "$BASIS" in text
    assert "$COEFF_ALPHA" in text
    assert "$OCC_ALPHA" in text
    assert "$COEFF_BETA" not in text
    assert "$OCC_BETA" not in text


def test_run_analysis_writes_mkl_for_open_shell_orca(orca_open_path, tmp_path: Path):
    output_dir = tmp_path / "orca_open_mkl_run"
    config = default_analysis_config(output_dir=str(output_dir))
    config.exports.write_mkl = True

    bundle = run_analysis(orca_open_path, config)

    mkl_path = output_dir / "visualization" / "orbitals.mkl"
    text = mkl_path.read_text(encoding="utf-8")

    assert bundle.summary["accepted_orbitals"] > 0
    assert "$COEFF_ALPHA" in text
    assert "$OCC_ALPHA" in text
    assert "$COEFF_BETA" in text
    assert "$OCC_BETA" in text


def test_active_space_export_writes_mkl_set(orca_open_path, tmp_path: Path):
    output_dir = tmp_path / "active_space_mkl_run"
    bundle = run_analysis(orca_open_path, default_analysis_config(output_dir=str(output_dir)))

    alpha_index = next(
        (
            index
            for index, result in enumerate(bundle.results)
            if result.metadata.get("localization_class") == "valence"
            and len(result.centers) == 2
            and result.spin_label == "alpha"
        ),
        None,
    )
    beta_index = next(
        (
            index
            for index, result in enumerate(bundle.results)
            if result.metadata.get("localization_class") == "valence"
            and len(result.centers) == 2
            and result.spin_label == "beta"
        ),
        None,
    )
    selected_indices = [index for index in (alpha_index, beta_index) if index is not None]
    assert len(selected_indices) == 2

    active_result = orthogonalize_results(
        bundle.parsed_job,
        [bundle.results[index] for index in selected_indices],
        source_indices=selected_indices,
    )
    run_data = ActiveSpaceRunData(
        run_dir=output_dir,
        results_path=output_dir / "results.json",
        input_path=orca_open_path,
        parsed_job=bundle.parsed_job,
        results=bundle.results,
        summary=bundle.summary,
    )

    export_paths = export_active_space_mkl_set(tmp_path / "mkl_set", run_data, active_result)

    assert set(export_paths) == {"reference", "orthogonalized", "projected"}
    assert all(path.exists() for path in export_paths.values())
    projected_text = export_paths["projected"].read_text(encoding="utf-8")
    assert "$MKL" in projected_text
    assert "$COEFF_BETA" in projected_text
    assert "$OCC_BETA" in projected_text
