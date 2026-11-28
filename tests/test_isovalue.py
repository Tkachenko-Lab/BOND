"""Tests for density-enclosing orbital isovalues."""

from __future__ import annotations

import math

import numpy as np
import pytest

from adndp.core.basis import BasisPrimitive, BasisSetInfo, BasisShell
from adndp.core.molecule import Atom, Molecule
import adndp.gui.orbital_surface as orbital_surface_module
from adndp.gui.orbital_surface import SurfaceMesh, build_orbital_surface, density_enclosing_isovalue


def _anisotropic_orbital_grid() -> tuple[np.ndarray, np.ndarray]:
    axes = [np.linspace(-4.0, 4.0, 45) for _ in range(3)]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    values = np.exp(
        -0.75 * np.square(x - 0.13)
        -1.05 * np.square(y + 0.07)
        -1.35 * np.square(z - 0.19)
    )
    spacing = np.array([axis[1] - axis[0] for axis in axes], dtype=float)
    return values, spacing


def _normalized_s_gaussian_enclosed_fraction(isovalue: float) -> float:
    value_at_origin = (2.0 / np.pi) ** 0.75
    radius_bohr = np.sqrt(-np.log(float(isovalue) / value_at_origin))
    return float(
        math.erf(np.sqrt(2.0) * radius_bohr)
        - 2.0
        * np.sqrt(2.0 / np.pi)
        * radius_bohr
        * np.exp(-2.0 * radius_bohr * radius_bohr)
    )


def test_density_isovalue_encloses_requested_fraction():
    values, spacing = _anisotropic_orbital_grid()

    isovalue, achieved_fraction, integrated_density = density_enclosing_isovalue(
        values,
        spacing,
        0.90,
    )

    assert 0.0 < isovalue < float(np.max(values))
    assert 0.90 <= achieved_fraction < 0.905
    assert integrated_density > 0.0


def test_density_isovalue_is_scale_invariant_in_enclosed_fraction():
    values, spacing = _anisotropic_orbital_grid()

    base_level, base_fraction, _ = density_enclosing_isovalue(values, spacing, 0.90)
    scaled_level, scaled_fraction, _ = density_enclosing_isovalue(3.5 * values, spacing, 0.90)

    assert scaled_level == pytest.approx(3.5 * base_level, rel=1e-12)
    assert scaled_fraction == pytest.approx(base_fraction, abs=1e-12)


@pytest.mark.parametrize("target", [0.0, 1.0, -0.1, 1.1])
def test_density_isovalue_rejects_invalid_target(target):
    values, spacing = _anisotropic_orbital_grid()

    with pytest.raises(ValueError, match="between zero and one"):
        density_enclosing_isovalue(values, spacing, target)


def test_surface_builder_reports_density_enclosure_without_mesh_backend(monkeypatch):
    molecule = Molecule(atoms=[Atom(index=0, symbol="H", x=0.0, y=0.0, z=0.0)])
    basis = BasisSetInfo(
        n_basis=1,
        shells=[BasisShell(0, "s", [BasisPrimitive(1.0, 1.0)])],
    )
    dummy_mesh = SurfaceMesh(
        vertices=np.zeros((3, 3), dtype=float),
        faces=np.array([[0, 1, 2]], dtype=np.uint32),
    )

    def fake_extract(volume, level, minimum, spacing):
        return dummy_mesh if float(np.max(volume)) > level else None

    monkeypatch.setattr(orbital_surface_module, "_extract_surface", fake_extract)
    surface = build_orbital_surface(
        molecule,
        basis,
        [1.0],
        [1],
        grid_size=40,
        contour_mode="enclosed_density",
        enclosed_density_fraction=0.90,
    )

    assert surface.contour_mode == "enclosed_density"
    assert surface.target_density_fraction == pytest.approx(0.90)
    assert surface.enclosed_density_fraction >= 0.90
    assert _normalized_s_gaussian_enclosed_fraction(surface.isovalue) == pytest.approx(0.90, abs=0.015)
    assert surface.integrated_density == pytest.approx(1.0, rel=2e-3)


def test_density_surface_expands_grid_for_diffuse_orbital(monkeypatch):
    molecule = Molecule(atoms=[Atom(index=0, symbol="H", x=0.0, y=0.0, z=0.0)])
    basis = BasisSetInfo(
        n_basis=1,
        shells=[BasisShell(0, "s", [BasisPrimitive(0.02, 1.0)])],
    )
    dummy_mesh = SurfaceMesh(
        vertices=np.zeros((3, 3), dtype=float),
        faces=np.array([[0, 1, 2]], dtype=np.uint32),
    )
    monkeypatch.setattr(
        orbital_surface_module,
        "_extract_surface",
        lambda volume, level, minimum, spacing: dummy_mesh,
    )

    surface = build_orbital_surface(
        molecule,
        basis,
        [1.0],
        [1],
        grid_size=24,
        contour_mode="enclosed_density",
        enclosed_density_fraction=0.90,
    )

    assert surface.grid_shape[0] > 24
    assert surface.boundary_density_ratio <= 1e-4
    assert surface.integrated_density == pytest.approx(1.0, rel=2e-3)


def test_density_surface_rejects_uncontained_diffuse_tail(monkeypatch):
    molecule = Molecule(atoms=[Atom(index=0, symbol="H", x=0.0, y=0.0, z=0.0)])
    basis = BasisSetInfo(
        n_basis=1,
        shells=[BasisShell(0, "s", [BasisPrimitive(0.02, 1.0)])],
    )
    monkeypatch.setattr(orbital_surface_module, "_extract_surface", lambda *args: None)

    with pytest.raises(ValueError, match="diffuse orbital tails"):
        build_orbital_surface(
            molecule,
            basis,
            [1.0],
            [1],
            grid_size=24,
            contour_mode="enclosed_density",
            enclosed_density_fraction=0.90,
            density_grid_expansions=0,
        )
