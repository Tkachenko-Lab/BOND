"""Numerical checks for native localized-orbital surface generation."""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("pyqtgraph")

from adndp.core.basis import BasisPrimitive, BasisSetInfo, BasisShell
from adndp.core.molecule import Atom, Molecule
from adndp.gui.orbital_surface import build_orbital_surface, evaluate_orbital_values


def _one_atom_molecule() -> Molecule:
    return Molecule(atoms=[Atom(index=0, symbol="H", x=0.0, y=0.0, z=0.0)])


def _normalized_s_gaussian_enclosed_fraction(isovalue: float) -> float:
    value_at_origin = (2.0 / math.pi) ** 0.75
    radius_bohr = math.sqrt(-math.log(float(isovalue) / value_at_origin))
    return (
        math.erf(math.sqrt(2.0) * radius_bohr)
        - 2.0
        * math.sqrt(2.0 / math.pi)
        * radius_bohr
        * math.exp(-2.0 * radius_bohr * radius_bohr)
    )


def test_normalized_s_primitive_has_expected_value_at_origin():
    basis = BasisSetInfo(
        n_basis=1,
        shells=[BasisShell(0, "s", [BasisPrimitive(1.0, 1.0)])],
    )

    value = evaluate_orbital_values(
        _one_atom_molecule(),
        basis,
        [1.0],
        np.array([[0.0, 0.0, 0.0]]),
    )[0]

    assert value == pytest.approx((2.0 / math.pi) ** 0.75, rel=1e-12)


def test_px_component_has_the_expected_nodal_plane_and_phase():
    basis = BasisSetInfo(
        n_basis=3,
        shells=[BasisShell(0, "p", [BasisPrimitive(1.0, 1.0)])],
    )
    points = np.array(
        [
            [0.5, 0.0, 0.0],
            [-0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
        ]
    )

    values = evaluate_orbital_values(_one_atom_molecule(), basis, [1.0, 0.0, 0.0], points)

    assert values[0] == pytest.approx(-values[1], rel=1e-12)
    assert values[0] > 0.0
    assert abs(values[2]) < 1e-14


def test_surface_builder_extracts_a_closed_s_orbital_mesh():
    basis = BasisSetInfo(
        n_basis=1,
        shells=[BasisShell(0, "s", [BasisPrimitive(1.0, 1.0)])],
    )

    surface = build_orbital_surface(
        _one_atom_molecule(),
        basis,
        [1.0],
        [1],
        grid_size=20,
    )

    assert surface.positive is not None
    assert surface.negative is None
    assert surface.positive.vertices.shape[1] == 3
    assert surface.positive.faces.shape[1] == 3
    assert surface.grid_shape == (20, 20, 20)


def test_surface_builder_can_enclose_ninety_percent_of_grid_density():
    basis = BasisSetInfo(
        n_basis=1,
        shells=[BasisShell(0, "s", [BasisPrimitive(1.0, 1.0)])],
    )

    surface = build_orbital_surface(
        _one_atom_molecule(),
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
    assert surface.boundary_density_ratio < 1e-6


def test_surface_bounds_follow_ao_support_outside_localization_centers():
    molecule = Molecule(
        atoms=[
            Atom(index=1, symbol="H", x=0.0, y=0.0, z=0.0),
            Atom(index=2, symbol="H", x=10.0, y=0.0, z=0.0),
        ]
    )
    basis = BasisSetInfo(
        n_basis=2,
        shells=[
            BasisShell(0, "s", [BasisPrimitive(1.0, 1.0)]),
            BasisShell(1, "s", [BasisPrimitive(1.0, 1.0)]),
        ],
    )

    surface = build_orbital_surface(molecule, basis, [0.0, 1.0], [1], grid_size=24)

    assert surface.positive is not None
    assert float(np.max(surface.positive.vertices[:, 0])) > 9.0
