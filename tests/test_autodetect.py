"""Tests for backend autodetection."""

from __future__ import annotations

from adndp.core.enums import BackendKind
from adndp.parsers.autodetect import detect_backend


def test_detects_gaussian_backend(gaussian_path):
    assert detect_backend(gaussian_path) == BackendKind.GAUSSIAN_NBO


def test_detects_orca_closed_backend(orca_closed_path):
    assert detect_backend(orca_closed_path) == BackendKind.ORCA_NBO


def test_detects_orca_open_backend(orca_open_path):
    assert detect_backend(orca_open_path) == BackendKind.ORCA_NBO


def test_detects_qchem_backend(qchem_path):
    assert detect_backend(qchem_path) == BackendKind.QCHEM_NBO
