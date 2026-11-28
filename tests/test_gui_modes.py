"""GUI tests for the single explicit Research workflow."""

from __future__ import annotations

from adndp.core.enums import CoreCutMode, RunMode, SearchMode
from adndp.gui.main_window import MainWindow
from adndp.utils.thresholds import build_center_thresholds, build_distance_thresholds


def test_research_controls_are_always_available_and_honor_overrides(qapp):
    window = MainWindow()
    window.show()
    qapp.processEvents()

    window.search_mode_combo.setCurrentIndex(window.search_mode_combo.findData(SearchMode.FC))
    window.max_centers_spin.setValue(6)
    window.core_cut_mode_combo.setCurrentIndex(window.core_cut_mode_combo.findData(CoreCutMode.LEGACY))
    window.min_on_spin.setValue(1.82)
    window.per_center_on_edit.setText("2=1.55, 3=x, 4=1.61")
    window.distance_cutoffs_edit.setText("2=2.20, 4=3.10")
    window.advanced_thresholds_checkbox.setChecked(True)
    window.core_on_spin.setValue(1.99)
    window.direct_on_spin.setValue(1.44)
    window.degeneracy_tolerance_spin.setValue(0.0005)
    window.symmetry_adapt_checkbox.setChecked(True)
    window.report_export_checkbox.setChecked(False)
    window.csv_export_checkbox.setChecked(False)
    window.mkl_export_checkbox.setChecked(True)

    assert not hasattr(window, "mode_combo")
    assert not window.search_mode_combo.isHidden()
    assert not window.max_centers_spin.isHidden()
    assert not window.fragment_group.isHidden()
    assert window.tabs.isTabVisible(window.direct_tab_index)
    assert window.tabs.isTabVisible(window.history_tab_index)

    config = window._build_config()
    assert config.run_mode == RunMode.RESEARCH
    assert config.search_mode == SearchMode.FC
    assert config.max_centers == 6
    assert config.occupancy_thresholds == build_center_thresholds(1.82, 6, "2=1.55, 3=x, 4=1.61")
    assert config.distance_thresholds == build_distance_thresholds(6, "2=2.20, 4=3.10")
    assert config.core_threshold == 1.99
    assert config.core_cut_mode == CoreCutMode.LEGACY
    assert config.direct_search_threshold == 1.44
    assert config.degeneracy_tolerance == 0.0005
    assert config.symmetry_adapt_degenerate is True
    assert config.exports.write_report is False
    assert config.exports.write_csv is False
    assert config.exports.write_mkl is True
    window.close()


def test_research_defaults_use_shell_aware_core_and_no_mode_selector(qapp):
    window = MainWindow()
    window.show()
    qapp.processEvents()

    assert not hasattr(window, "mode_combo")
    assert window.core_cut_mode_combo.currentData() == CoreCutMode.SHELL_AWARE
    assert window.search_mode_combo.currentData() == SearchMode.LD
    legacy_index = window.core_cut_mode_combo.findData(CoreCutMode.LEGACY)
    assert window.core_cut_mode_combo.itemText(legacy_index) == "Legacy"
    window.close()


def test_open_shell_defaults_and_spin_specific_overrides(qapp, orca_open_path):
    window = MainWindow()
    window.input_path_edit.setText(str(orca_open_path))
    window._load_input_preview()
    qapp.processEvents()

    assert window.spin_thresholds_checkbox.isChecked()
    assert window.alpha_min_on_spin.value() == 0.9
    assert window.beta_min_on_spin.value() == 0.9
    assert window.alpha_direct_on_spin.value() == 0.9
    assert window.beta_direct_on_spin.value() == 0.9

    window.max_centers_spin.setValue(4)
    window.min_on_spin.setValue(0.80)
    window.per_center_on_edit.setText("3=x")
    window.alpha_min_on_spin.setValue(0.70)
    window.beta_min_on_spin.setValue(0.92)
    window.advanced_thresholds_checkbox.setChecked(True)
    window.alpha_core_on_spin.setValue(0.98)
    window.beta_core_on_spin.setValue(0.96)
    window.alpha_direct_on_spin.setValue(0.55)
    window.beta_direct_on_spin.setValue(0.88)

    config = window._build_config()
    assert config.occupancy_thresholds == build_center_thresholds(0.80, 4, "3=x")
    assert config.alpha_occupancy_thresholds == build_center_thresholds(0.70, 4, "3=x")
    assert config.beta_occupancy_thresholds == build_center_thresholds(0.92, 4, "3=x")
    assert config.alpha_core_threshold == 0.98
    assert config.beta_core_threshold == 0.96
    assert config.alpha_direct_search_threshold == 0.55
    assert config.beta_direct_search_threshold == 0.88
    window.close()
