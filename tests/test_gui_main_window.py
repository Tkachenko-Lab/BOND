"""GUI tests for direct-search actions."""

from __future__ import annotations

import json

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog

from adndp.config.defaults import default_analysis_config
from adndp.core.results import BondResult, RunBundle
import adndp.gui.main_window as main_window_module
from adndp.gui.main_window import MainWindow
from adndp.services.inspection import compute_residual_density_by_atom
from adndp.services.run_analysis import run_analysis


def test_element_surface_cache_key_tracks_orbital_content(qapp):
    window = MainWindow()
    first = BondResult(centers=(1, 2), spin_label="total", ao_coefficients=[1.0, 0.0])
    equivalent = BondResult(centers=(1, 2), spin_label="total", ao_coefficients=[1.0, 0.0])
    replacement = BondResult(centers=(1, 2), spin_label="total", ao_coefficients=[0.0, 1.0])

    first_key = window._element_surface_cache_key(first, first.centers, first.ao_coefficients)
    equivalent_key = window._element_surface_cache_key(
        equivalent,
        equivalent.centers,
        equivalent.ao_coefficients,
    )
    replacement_key = window._element_surface_cache_key(
        replacement,
        replacement.centers,
        replacement.ao_coefficients,
    )
    density_key = window._element_surface_cache_key(
        first,
        first.centers,
        first.ao_coefficients,
        "enclosed_density",
        0.90,
    )
    lower_amplitude_key = window._element_surface_cache_key(
        first,
        first.centers,
        first.ao_coefficients,
        "relative_amplitude",
        0.07,
    )

    assert first_key == equivalent_key
    assert first_key != replacement_key
    assert first_key != density_key
    assert first_key != lower_amplitude_key
    assert window.surface_mode_combo.currentData() == "enclosed_density"
    assert window.surface_mode_combo.currentText() == "Percentage of enclosed density"
    assert window.surface_percentage_spin.minimum() == 1.0
    assert window.surface_percentage_spin.maximum() == 99.0
    assert window.surface_percentage_spin.value() == 90.0
    window.surface_mode_combo.setCurrentIndex(window.surface_mode_combo.findData("relative_amplitude"))
    assert window.surface_mode_combo.currentText() == "Percentage of maximum |psi|"
    assert window.surface_percentage_spin.value() == 12.0
    window.surface_percentage_spin.setValue(7.0)
    window.surface_mode_combo.setCurrentIndex(window.surface_mode_combo.findData("enclosed_density"))
    assert window.surface_percentage_spin.value() == 90.0
    window.surface_percentage_spin.setValue(3.0)
    window.surface_mode_combo.setCurrentIndex(window.surface_mode_combo.findData("relative_amplitude"))
    assert window.surface_percentage_spin.value() == 7.0
    window.close()



def test_cut_direct_results_auto_appends_to_molden(qapp, orca_closed_path, tmp_path: Path):
    output_dir = tmp_path / "gui_cut_run"
    bundle = run_analysis(orca_closed_path, default_analysis_config(output_dir=str(output_dir)))
    molden_path = output_dir / "visualization" / "orbitals.molden"
    base_symmetry_count = molden_path.read_text(encoding="utf-8").count("Sym=")

    window = MainWindow()
    qapp.processEvents()
    window._bundle = bundle
    window._preview_job = bundle.parsed_job
    window._residual_rows = compute_residual_density_by_atom(bundle.parsed_job, bundle.results)
    window._populate_input_summary(bundle.parsed_job)
    window._populate_results(bundle)
    window.advanced_thresholds_checkbox.setChecked(True)
    window.direct_on_spin.setValue(0.0)
    window.fragment_input_edit.setText("1 2")

    window._run_fragment_search()
    accepted_count = sum(1 for result in window._direct_results if result.accepted)
    assert accepted_count > 0

    window._commit_direct_results_to_residual()

    updated_symmetry_count = molden_path.read_text(encoding="utf-8").count("Sym=")
    assert len(window._committed_direct_results) == accepted_count
    assert len(window._appended_direct_results) == accepted_count
    assert updated_symmetry_count == base_symmetry_count + accepted_count
    window.close()


def test_direct_search_history_and_summary_track_committed_results(qapp, orca_closed_path, tmp_path: Path):
    output_dir = tmp_path / "gui_direct_history_run"
    bundle = run_analysis(orca_closed_path, default_analysis_config(output_dir=str(output_dir)))

    window = MainWindow()
    qapp.processEvents()
    window._bundle = bundle
    window._preview_job = bundle.parsed_job
    window._residual_rows = compute_residual_density_by_atom(bundle.parsed_job, bundle.results)
    window._populate_input_summary(bundle.parsed_job)
    window._populate_results(bundle)
    window.advanced_thresholds_checkbox.setChecked(True)
    window.direct_on_spin.setValue(0.0)

    initial_accepted = int(window.accepted_value.text())
    window.fragment_input_edit.setText("1 2")
    window._run_fragment_search()
    first_results = list(window._direct_results)
    first_accepted = sum(1 for result in first_results if result.accepted)

    assert first_accepted > 0
    assert window.direct_run_combo.count() == 1
    assert int(window.accepted_value.text()) == initial_accepted
    assert int(window.direct_value.text()) == 0

    window._commit_direct_results_to_residual()

    assert int(window.accepted_value.text()) == initial_accepted + first_accepted
    assert int(window.direct_value.text()) == first_accepted
    assert "cut" in window.direct_run_combo.itemText(0)
    assert window.direct_table.item(0, 8).text() == "yes"

    window.fragment_input_edit.setText("3 4")
    window._run_fragment_search()

    assert window.direct_run_combo.count() == 2
    assert window.direct_run_combo.currentIndex() == 1
    window.direct_run_combo.setCurrentIndex(0)
    qapp.processEvents()
    assert window._direct_results[0].fragment_atoms == first_results[0].fragment_atoms
    assert window.direct_table.item(0, 0).text() == first_results[0].fragment_name
    assert window._selected_element_result is first_results[0]
    assert window.molecule_canvas._highlight_atoms == set(first_results[0].fragment_atoms)
    assert window.cut_direct_button.isEnabled() is False
    window.close()



def test_viewer_label_checkbox_toggles_atom_labels(qapp):
    window = MainWindow()
    window.show()
    qapp.processEvents()

    assert window.show_atom_labels_checkbox.isChecked() is True
    assert window.molecule_canvas._show_atom_labels is True

    window.show_atom_labels_checkbox.setChecked(False)
    qapp.processEvents()
    assert window.molecule_canvas._show_atom_labels is False

    window.show_atom_labels_checkbox.setChecked(True)
    qapp.processEvents()
    assert window.molecule_canvas._show_atom_labels is True
    window.close()


def test_history_and_localizations_show_sweep_indices(qapp, orca_closed_path, tmp_path: Path):
    output_dir = tmp_path / "gui_sweep_run"
    bundle = run_analysis(orca_closed_path, default_analysis_config(output_dir=str(output_dir)))

    window = MainWindow()
    window._bundle = bundle
    window._preview_job = bundle.parsed_job
    window._residual_rows = compute_residual_density_by_atom(bundle.parsed_job, bundle.results)
    window._populate_input_summary(bundle.parsed_job)
    window._populate_results(bundle)

    localization_headers = [window.localization_table.horizontalHeaderItem(index).text() for index in range(window.localization_table.columnCount())]
    history_headers = [window.history_table.horizontalHeaderItem(index).text() for index in range(window.history_table.columnCount())]

    assert "Sweep" in localization_headers
    assert "Sweep" in history_headers
    assert any((window.localization_table.item(row, 6).text() or "").strip() for row in range(window.localization_table.rowCount()))
    assert any((window.history_table.item(row, 1).text() or "").strip() for row in range(window.history_table.rowCount()))
    window.close()


def test_preview_and_run_show_missing_nbo_message(qapp, orca_missing_nbo_path, tmp_path: Path, monkeypatch):
    window = MainWindow()
    messages: list[str] = []
    monkeypatch.setattr(window, "_show_info", lambda message: messages.append(message))

    window.input_path_edit.setText(str(orca_missing_nbo_path))
    window._load_input_preview()
    assert messages
    assert "NBO" in messages[-1]

    messages.clear()
    window.output_dir_edit.setText(str(tmp_path / "gui_missing_nbo"))
    window._run_analysis()
    assert messages
    assert "no NBO analysis" in messages[-1] or "NBOEXE" in messages[-1]
    window.close()


def test_localizations_table_orders_on_within_sweep_and_center_groups(qapp, orca_closed_path, tmp_path: Path):
    output_dir = tmp_path / "gui_sort_run"
    source_bundle = run_analysis(orca_closed_path, default_analysis_config(output_dir=str(output_dir)))

    custom_results = [
        BondResult(
            centers=(1,),
            occupancy=1.8100,
            spin_label="total",
            metadata={
                "rank": 1,
                "localization_class": "valence",
                "center_labels": ["C1"],
                "center_size": 1,
                "sweep_index": 1,
                "strategy": "ld",
                "threshold": 1.8,
            },
        ),
        BondResult(
            centers=(2,),
            occupancy=1.9500,
            spin_label="total",
            metadata={
                "rank": 2,
                "localization_class": "valence",
                "center_labels": ["C2"],
                "center_size": 1,
                "sweep_index": 1,
                "strategy": "ld",
                "threshold": 1.8,
            },
        ),
        BondResult(
            centers=(1, 2),
            occupancy=1.7000,
            spin_label="total",
            metadata={
                "rank": 3,
                "localization_class": "valence",
                "center_labels": ["C1", "C2"],
                "center_size": 2,
                "sweep_index": 2,
                "strategy": "ld",
                "threshold": 1.8,
            },
        ),
        BondResult(
            centers=(2, 3),
            occupancy=1.9900,
            spin_label="total",
            metadata={
                "rank": 4,
                "localization_class": "valence",
                "center_labels": ["C2", "H3"],
                "center_size": 2,
                "sweep_index": 2,
                "strategy": "ld",
                "threshold": 1.8,
            },
        ),
    ]
    bundle = RunBundle(
        config=source_bundle.config,
        parsed_job=source_bundle.parsed_job,
        results=custom_results,
        trace=[],
        summary=dict(source_bundle.summary),
        artifacts=dict(source_bundle.artifacts),
    )

    window = MainWindow()
    window._bundle = bundle
    window._preview_job = bundle.parsed_job
    window._residual_rows = compute_residual_density_by_atom(bundle.parsed_job, bundle.results)
    window._populate_localizations(bundle.results)

    grouped_ons: dict[tuple[str, str, str], list[float]] = {}
    for row in range(window.localization_table.rowCount()):
        key = (
            window.localization_table.item(row, 1).text(),
            window.localization_table.item(row, 5).text(),
            window.localization_table.item(row, 6).text(),
        )
        grouped_ons.setdefault(key, []).append(float(window.localization_table.item(row, 2).text()))

    assert grouped_ons[("valence", "1", "1")] == [1.95, 1.81]
    assert grouped_ons[("valence", "2", "2")] == [1.99, 1.7]

    remapped_rows = []
    for row in range(window.localization_table.rowCount()):
        stored_index = int(window.localization_table.item(row, 0).data(Qt.ItemDataRole.UserRole))
        if stored_index != row:
            remapped_rows.append((row, stored_index))

    assert remapped_rows
    selected_row, stored_index = remapped_rows[0]
    window.localization_table.selectRow(selected_row)
    qapp.processEvents()

    assert window.selection_on_value.text() == f"{bundle.results[stored_index].occupancy:.4f}"
    assert window.selection_centers_value.text() == ", ".join(bundle.results[stored_index].metadata["center_labels"])
    window.close()


def test_saved_fragment_can_be_updated_and_removed(qapp):
    window = MainWindow()
    window.show()
    qapp.processEvents()

    assert window.update_fragment_button.isEnabled() is False
    assert window.remove_fragment_button.isEnabled() is False

    window.fragment_input_edit.setText("1 2")
    window._add_fragment()
    qapp.processEvents()

    assert window.fragment_list.count() == 1
    assert window.update_fragment_button.isEnabled() is True
    assert window.remove_fragment_button.isEnabled() is True
    assert list(window.fragment_list.item(0).data(Qt.ItemDataRole.UserRole)) == [1, 2]

    window.fragment_input_edit.setText("1 3")
    window._update_selected_fragment()
    qapp.processEvents()

    assert list(window.fragment_list.item(0).data(Qt.ItemDataRole.UserRole)) == [1, 3]
    assert window.fragment_input_edit.text() == "1 3"

    window._remove_selected_fragment()
    qapp.processEvents()

    assert window.fragment_list.count() == 0
    assert window.fragment_input_edit.text() == ""
    assert window.update_fragment_button.isEnabled() is False
    assert window.remove_fragment_button.isEnabled() is False
    window.close()


def test_fragment_parser_supports_all_ranges_and_center_count_labels(qapp, orca_closed_path, tmp_path: Path):
    output_dir = tmp_path / "gui_fragment_parse_run"
    bundle = run_analysis(orca_closed_path, default_analysis_config(output_dir=str(output_dir)))

    window = MainWindow()
    window._preview_job = bundle.parsed_job

    assert window._parse_fragment_text("2-4") == [2, 3, 4]
    assert window._parse_fragment_text("all") == list(range(1, bundle.parsed_job.molecule.n_atoms + 1))
    assert window._fragment_label([1, 2, 3]).startswith("3c:")
    window.close()


def test_rebuild_residual_uses_only_checked_regular_localizations(qapp, orca_closed_path, tmp_path: Path):
    output_dir = tmp_path / "gui_rebuild_residual_run"
    bundle = run_analysis(orca_closed_path, default_analysis_config(output_dir=str(output_dir)))

    window = MainWindow()
    window._bundle = bundle
    window._preview_job = bundle.parsed_job
    window._residual_rows = compute_residual_density_by_atom(bundle.parsed_job, bundle.results)
    window._populate_input_summary(bundle.parsed_job)
    window._populate_results(bundle)

    base_total = sum(float(row.get("total_residual", 0.0)) for row in window._residual_rows)
    accepted_item = window.localization_table.item(0, 8)
    accepted_item.setCheckState(Qt.CheckState.Unchecked)

    window._rebuild_residual_from_checked_localizations()
    qapp.processEvents()

    rebuilt_total = sum(float(row.get("total_residual", 0.0)) for row in window._residual_rows)
    assert len(window._checked_bundle_results()) == len(bundle.results) - 1
    assert rebuilt_total > base_total
    window.close()


def test_viewer_structure_checkbox_hides_structure(qapp):
    window = MainWindow()
    window.show()
    qapp.processEvents()

    assert window.show_structure_checkbox.isChecked() is True
    assert window.molecule_canvas._show_structure is True

    window.show_structure_checkbox.setChecked(False)
    qapp.processEvents()
    assert window.molecule_canvas._show_structure is False

    window.show_structure_checkbox.setChecked(True)
    qapp.processEvents()
    assert window.molecule_canvas._show_structure is True
    window.close()


def test_molden_export_tracks_deselected_regular_bonds_and_committed_direct_results(qapp, orca_closed_path, tmp_path: Path):
    output_dir = tmp_path / "gui_rebuild_direct_export_run"
    bundle = run_analysis(orca_closed_path, default_analysis_config(output_dir=str(output_dir)))
    molden_path = output_dir / "visualization" / "orbitals.molden"
    base_symmetry_count = molden_path.read_text(encoding="utf-8").count("Sym=")

    window = MainWindow()
    qapp.processEvents()
    window._bundle = bundle
    window._preview_job = bundle.parsed_job
    window._residual_rows = compute_residual_density_by_atom(bundle.parsed_job, bundle.results)
    window._populate_input_summary(bundle.parsed_job)
    window._populate_results(bundle)

    accepted_item = window.localization_table.item(0, 8)
    accepted_item.setCheckState(Qt.CheckState.Unchecked)
    window._rebuild_residual_from_checked_localizations()
    qapp.processEvents()

    rebuilt_symmetry_count = molden_path.read_text(encoding="utf-8").count("Sym=")
    assert rebuilt_symmetry_count == base_symmetry_count - 1

    window.advanced_thresholds_checkbox.setChecked(True)
    window.direct_on_spin.setValue(0.0)
    window.fragment_input_edit.setText("1 2")

    window._run_fragment_search()
    accepted_count = sum(1 for result in window._direct_results if result.accepted)
    assert accepted_count > 0

    window._commit_direct_results_to_residual()
    qapp.processEvents()

    updated_symmetry_count = molden_path.read_text(encoding="utf-8").count("Sym=")
    assert updated_symmetry_count == len(window._effective_results())
    assert updated_symmetry_count == base_symmetry_count - 1 + accepted_count
    window.close()


def test_committed_direct_results_are_written_to_report_and_output_files(qapp, orca_closed_path, tmp_path: Path):
    output_dir = tmp_path / "gui_direct_outputs_run"
    bundle = run_analysis(orca_closed_path, default_analysis_config(output_dir=str(output_dir)))

    window = MainWindow()
    qapp.processEvents()
    window._bundle = bundle
    window._preview_job = bundle.parsed_job
    window._residual_rows = compute_residual_density_by_atom(bundle.parsed_job, bundle.results)
    window._populate_input_summary(bundle.parsed_job)
    window._populate_results(bundle)
    window.advanced_thresholds_checkbox.setChecked(True)
    window.direct_on_spin.setValue(0.0)
    window.fragment_input_edit.setText("1 2")

    window._run_fragment_search()
    window._commit_direct_results_to_residual()

    report_text = output_dir.joinpath("report.md").read_text(encoding="utf-8")
    results_payload = json.loads(output_dir.joinpath("results.json").read_text(encoding="utf-8"))
    bonds_csv = output_dir.joinpath("bonds.csv").read_text(encoding="utf-8")
    trace_text = output_dir.joinpath("trace.jsonl").read_text(encoding="utf-8")

    assert "Direct Fragment Localizations" in report_text
    assert any(result["metadata"].get("localization_class") == "direct_fragment" for result in results_payload["results"])
    assert "direct_fragment" in bonds_csv
    assert "commit_direct_localization" in trace_text
    window.close()


def test_gui_run_writes_workflow_file(qapp, orca_closed_path, tmp_path: Path):
    output_dir = tmp_path / "gui_workflow_run"

    window = MainWindow()
    window.input_path_edit.setText(str(orca_closed_path))
    window.output_dir_edit.setText(str(output_dir))
    window._run_analysis()

    workflow_path = output_dir / "workflow.json"
    workflow = json.loads(workflow_path.read_text(encoding="utf-8"))

    assert workflow_path.exists()
    assert Path(workflow["input_path"]).resolve() == orca_closed_path.resolve()
    assert workflow["actions"] == []
    window.close()


def test_import_workflow_replays_recorded_actions(qapp, orca_closed_path, tmp_path: Path, monkeypatch):
    source_output_dir = tmp_path / "gui_workflow_source_run"

    source_window = MainWindow()
    source_window.input_path_edit.setText(str(orca_closed_path))
    source_window.output_dir_edit.setText(str(source_output_dir))
    source_window._run_analysis()
    source_window.advanced_thresholds_checkbox.setChecked(True)
    source_window.direct_on_spin.setValue(0.0)
    source_window.fragment_input_edit.setText("1 2")
    source_window._run_fragment_search()
    source_window._commit_direct_results_to_residual()

    workflow_path = source_output_dir / "workflow.json"
    workflow = json.loads(workflow_path.read_text(encoding="utf-8"))
    assert workflow["actions"]
    source_window.close()

    replay_window = MainWindow()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args, **kwargs: (str(workflow_path), "Workflow files (*.json)"))
    replay_window._import_workflow()

    replay_output_dir = Path(replay_window.output_dir_edit.text())
    replay_results = json.loads(replay_output_dir.joinpath("results.json").read_text(encoding="utf-8"))
    replay_workflow = json.loads(replay_output_dir.joinpath("workflow.json").read_text(encoding="utf-8"))

    assert any(result["metadata"].get("localization_class") == "direct_fragment" for result in replay_results["results"])
    assert replay_workflow["actions"]
    replay_window.close()


def test_open_shell_direct_search_can_filter_alpha_and_use_alpha_threshold(qapp, orca_open_path, tmp_path: Path):
    output_dir = tmp_path / "gui_open_shell_direct_run"
    bundle = run_analysis(orca_open_path, default_analysis_config(output_dir=str(output_dir)))

    window = MainWindow()
    qapp.processEvents()
    window._bundle = bundle
    window._preview_job = bundle.parsed_job
    window._residual_rows = compute_residual_density_by_atom(bundle.parsed_job, bundle.results)
    window._populate_input_summary(bundle.parsed_job)
    window._populate_results(bundle)
    window.spin_thresholds_checkbox.setChecked(True)
    window.advanced_thresholds_checkbox.setChecked(True)
    window.alpha_direct_on_spin.setValue(0.0)
    window.beta_direct_on_spin.setValue(1.1)
    spin_index = window.fragment_spin_combo.findData("alpha")
    window.fragment_spin_combo.setCurrentIndex(spin_index)
    window.fragment_input_edit.setText("1 2")

    window._run_fragment_search()

    assert window._direct_results
    assert all(result.spin_label == "alpha" for result in window._direct_results)
    assert all(result.threshold == 0.0 for result in window._direct_results)
    assert all(window.direct_table.item(row, 2).text() == "alpha" for row in range(window.direct_table.rowCount()))
    window.close()


def test_open_shell_localizations_are_grouped_by_spin(qapp, orca_open_path, tmp_path: Path):
    output_dir = tmp_path / "gui_open_shell_group_run"
    bundle = run_analysis(orca_open_path, default_analysis_config(output_dir=str(output_dir)))

    window = MainWindow()
    window._bundle = bundle
    window._preview_job = bundle.parsed_job
    window._residual_rows = compute_residual_density_by_atom(bundle.parsed_job, bundle.results)
    window._populate_input_summary(bundle.parsed_job)
    window._populate_localizations(bundle.results)

    spins = [window.localization_table.item(row, 3).text() for row in range(window.localization_table.rowCount())]
    first_beta = next((index for index, spin in enumerate(spins) if spin == "beta"), None)
    assert first_beta is not None
    assert all(spin == "beta" for spin in spins[first_beta:])
    window.close()


def test_open_path_uses_windows_startfile_for_existing_artifacts(qapp, tmp_path: Path, monkeypatch):
    opened: list[str] = []
    target = tmp_path / 'orbitals.molden'
    target.write_text('[Molden Format]\n', encoding='utf-8')

    monkeypatch.setattr(main_window_module.os, 'startfile', lambda value: opened.append(value), raising=False)

    window = MainWindow()
    window._open_path(target)

    assert opened == [str(target)]
    window.close()
