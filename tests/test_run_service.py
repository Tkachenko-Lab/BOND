"""Tests for the run service."""

from __future__ import annotations

from pathlib import Path

from adndp.config.defaults import default_analysis_config
from adndp.config.models import AnalysisConfig
from adndp.core.enums import RunMode, SearchMode
from adndp.utils.thresholds import build_center_thresholds
from adndp.services.project_io import copy_output_tree
from adndp.services.run_analysis import run_analysis



def test_run_analysis_writes_outputs_for_orca_closed(orca_closed_path, tmp_path: Path):
    output_dir = tmp_path / "orca_closed_run"
    bundle = run_analysis(orca_closed_path, default_analysis_config(output_dir=str(output_dir)))

    assert bundle.summary["status"] == "completed"
    assert bundle.summary["engine_stage"] == "standard_adndp_v1"
    assert bundle.summary["core_orbitals"] > 0
    assert bundle.summary["valence_orbitals"] > 0
    assert bundle.parsed_job.basis.n_basis == 38
    assert output_dir.joinpath("report.md").exists()
    assert output_dir.joinpath("results.json").exists()
    assert output_dir.joinpath("bonds.csv").exists()
    assert output_dir.joinpath("trace.jsonl").exists()
    assert output_dir.joinpath("visualization", "orbitals.molden").exists()
    report_text = output_dir.joinpath("report.md").read_text(encoding="utf-8")
    assert "sweep `1`" in report_text or "[sweep 1]" in report_text



def test_copy_output_tree_exports_run_outputs(orca_closed_path, tmp_path: Path):
    source_dir = tmp_path / "orca_closed_run"
    export_dir = tmp_path / "exported_run"
    run_analysis(orca_closed_path, default_analysis_config(output_dir=str(source_dir)))

    copied_paths = copy_output_tree(source_dir, export_dir)

    assert copied_paths
    assert export_dir.joinpath("report.md").exists()
    assert export_dir.joinpath("results.json").exists()
    assert export_dir.joinpath("visualization", "orbitals.molden").exists()


def test_run_analysis_returns_unsupported_when_orca_skipped_nbo(orca_missing_nbo_path, tmp_path: Path):
    output_dir = tmp_path / "orca_missing_nbo_run"
    bundle = run_analysis(orca_missing_nbo_path, default_analysis_config(output_dir=str(output_dir)))

    assert bundle.summary["status"] == "unsupported"
    assert bundle.parsed_job.metadata["nbo_skipped"] is True
    assert "NBOEXE" in bundle.summary["missing_nbo_reason"]
    assert output_dir.joinpath("report.md").exists()
    assert "no NBO analysis" in output_dir.joinpath("report.md").read_text(encoding="utf-8").lower() or "NBOEXE" in output_dir.joinpath("report.md").read_text(encoding="utf-8")


def test_open_shell_report_groups_channels_under_alpha_and_beta(orca_open_path, tmp_path: Path):
    output_dir = tmp_path / "orca_open_report_run"
    run_analysis(orca_open_path, default_analysis_config(output_dir=str(output_dir)))

    report_text = output_dir.joinpath("report.md").read_text(encoding="utf-8")
    assert "### Alpha" in report_text
    assert "### Beta" in report_text


def test_open_shell_analysis_honors_spin_specific_thresholds(orca_open_path, tmp_path: Path):
    output_dir = tmp_path / "orca_open_spin_threshold_run"
    bundle = run_analysis(
        orca_open_path,
        AnalysisConfig(
            search_mode=SearchMode.LD,
            run_mode=RunMode.RESEARCH,
            max_centers=2,
            occupancy_thresholds=build_center_thresholds(0.0, 2, ""),
            alpha_occupancy_thresholds=build_center_thresholds(0.0, 2, ""),
            beta_occupancy_thresholds=build_center_thresholds(1.05, 2, ""),
            output_dir=str(output_dir),
        ),
    )

    alpha_valence = [result for result in bundle.results if result.spin_label == "alpha" and result.metadata.get("localization_class") == "valence"]
    beta_valence = [result for result in bundle.results if result.spin_label == "beta" and result.metadata.get("localization_class") == "valence"]

    assert alpha_valence
    assert beta_valence == []
