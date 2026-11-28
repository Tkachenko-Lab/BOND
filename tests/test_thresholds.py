"""Tests for center-specific threshold parsing."""

from __future__ import annotations

from adndp.config.models import AnalysisConfig
from adndp.methods.adndp import _resolve_distance_cutoff, _resolve_valence_threshold
from adndp.utils.thresholds import build_center_thresholds, build_distance_thresholds



def test_build_center_thresholds_uses_global_default():
    assert build_center_thresholds(1.8, 4, "") == [1.8, 1.8, 1.8, 1.8]



def test_build_center_thresholds_applies_specific_overrides():
    thresholds = build_center_thresholds(1.8, 5, "2=1.5, 4:1.55")

    assert thresholds == [1.8, 1.5, 1.8, 1.55, 1.8]



def test_build_center_thresholds_can_skip_specific_center_sizes():
    thresholds = build_center_thresholds(1.8, 4, "3=x")

    assert thresholds == [1.8, 1.8, None, 1.8]



def test_build_center_thresholds_rejects_invalid_center_index():
    try:
        build_center_thresholds(1.8, 3, "4=1.2")
    except ValueError:
        pass
    else:  # pragma: no cover - defensive failure branch
        raise AssertionError("Expected invalid center index to raise ValueError.")



def test_build_distance_thresholds_parses_center_specific_cutoffs():
    thresholds = build_distance_thresholds(5, "2=2.20, 4=3.10")

    assert thresholds == [2.2, None, 3.1, None]



def test_resolve_valence_threshold_prefers_specific_override_and_can_skip():
    config = AnalysisConfig(
        occupancy_thresholds=[1.8, 1.5, None],
        alpha_occupancy_thresholds=[0.9, 0.8, None],
        beta_occupancy_thresholds=[1.0, 0.95, None],
    )

    assert _resolve_valence_threshold(config, 2, 2.0, "total") == 1.5
    assert _resolve_valence_threshold(config, 3, 2.0, "total") is None
    assert _resolve_valence_threshold(config, 2, 1.0, "alpha") == 0.8
    assert _resolve_valence_threshold(config, 2, 1.0, "beta") == 0.95



def test_resolve_distance_cutoff_uses_only_manual_values():
    distances = [
        [0.0, 1.4, 2.1],
        [1.4, 0.0, 1.5],
        [2.1, 1.5, 0.0],
    ]
    config = AnalysisConfig(distance_thresholds=[2.0, None])

    assert _resolve_distance_cutoff(config, 2, distances) == 2.0
    assert _resolve_distance_cutoff(config, 3, distances) is None


def test_open_shell_default_threshold_is_point_nine():
    assert _resolve_valence_threshold(AnalysisConfig(), 1, 1.0, "alpha") == 0.9
    assert _resolve_valence_threshold(AnalysisConfig(), 6, 1.0, "beta") == 0.9
