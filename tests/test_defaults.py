"""Tests for default and config normalization behavior."""

from __future__ import annotations

from adndp.config.defaults import default_analysis_config
from adndp.config.models import AnalysisConfig
from adndp.core.enums import RunMode, SearchMode



def test_default_config_uses_research_ld_defaults():
    config = default_analysis_config()

    assert config.run_mode is RunMode.RESEARCH
    assert config.search_mode is SearchMode.LD



def test_analysis_config_normalizes_string_modes():
    config = AnalysisConfig(run_mode="research", search_mode="ldfc")

    assert config.run_mode is RunMode.RESEARCH
    assert config.search_mode is SearchMode.LDFC


def test_default_config_accepts_explicit_max_centers_and_output_dir():
    config = default_analysis_config(output_dir="run", max_centers=6)

    assert config.run_mode is RunMode.RESEARCH
    assert config.search_mode is SearchMode.LD
    assert config.max_centers == 6
    assert config.output_dir == "run"
