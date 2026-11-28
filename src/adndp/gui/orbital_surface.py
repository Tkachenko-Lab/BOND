"""Native AO-grid evaluation and isosurface extraction for localized orbitals."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from adndp.core.basis import BasisSetInfo, BasisShell
from adndp.exporters.molden_export import _molden_permutation, _shell_component_count

_ANGSTROM_TO_BOHR = 1.8897261254578281
_RELATIVE_AMPLITUDE_MODE = "relative_amplitude"
_ENCLOSED_DENSITY_MODE = "enclosed_density"
_DENSITY_BOUNDARY_TOLERANCE = 1e-6
_DENSITY_BOUNDARY_FAILURE = 1e-4
_MAX_DENSITY_GRID_SIZE = 80


@dataclass(slots=True)
class SurfaceMesh:
    vertices: np.ndarray
    faces: np.ndarray


@dataclass(slots=True)
class OrbitalSurface:
    positive: SurfaceMesh | None
    negative: SurfaceMesh | None
    isovalue: float
    maximum_amplitude: float
    grid_shape: tuple[int, int, int]
    contour_mode: str
    target_density_fraction: float | None
    enclosed_density_fraction: float | None
    integrated_density: float
    boundary_density_ratio: float


def build_orbital_surface(
    molecule,
    basis: BasisSetInfo,
    ao_coefficients: list[float],
    centers: tuple[int, ...] | list[int],
    *,
    grid_size: int = 40,
    margin_angstrom: float = 2.5,
    relative_isovalue: float = 0.12,
    contour_mode: str = _RELATIVE_AMPLITUDE_MODE,
    enclosed_density_fraction: float = 0.90,
    density_grid_expansions: int = 2,
) -> OrbitalSurface:
    """Evaluate one AO expansion and extract positive/negative surface meshes."""
    if grid_size < 16:
        raise ValueError("Orbital surface grids require at least 16 points per axis.")
    if contour_mode not in {_RELATIVE_AMPLITUDE_MODE, _ENCLOSED_DENSITY_MODE}:
        raise ValueError(f"Unsupported orbital contour mode: {contour_mode}")
    if not 0.0 < float(relative_isovalue) < 1.0:
        raise ValueError("Relative orbital isovalues must lie between zero and one.")
    if not 0.0 < float(enclosed_density_fraction) < 1.0:
        raise ValueError("Enclosed orbital-density fractions must lie between zero and one.")
    if density_grid_expansions < 0:
        raise ValueError("Density-grid expansion count cannot be negative.")
    if not molecule.atoms or not basis.shells:
        raise ValueError("Orbital visualization requires molecular coordinates and parsed basis shells.")

    coefficients = np.asarray(ao_coefficients, dtype=float)
    if coefficients.shape != (basis.n_basis,):
        raise ValueError(
            f"Orbital coefficient length ({coefficients.size}) does not match the basis dimension ({basis.n_basis})."
        )

    atom_coordinates = np.array([[atom.x, atom.y, atom.z] for atom in molecule.atoms], dtype=float)
    center_indices = {int(center) - 1 for center in centers if 0 < int(center) <= len(molecule.atoms)}
    support_indices, diffuse_margin = _coefficient_support(basis, coefficients, relative_isovalue)
    focus_indices = sorted(center_indices | support_indices)
    focus_coordinates = atom_coordinates[focus_indices] if focus_indices else atom_coordinates
    effective_margin = max(float(margin_angstrom), diffuse_margin)
    base_extent = focus_coordinates.max(axis=0) - focus_coordinates.min(axis=0) + 2.0 * effective_margin
    base_max_extent = max(float(np.max(base_extent)), 1e-12)
    current_margin = effective_margin
    current_grid_size = int(grid_size)
    volume, minimum, maximum, spacing = _evaluate_surface_grid(
        molecule,
        basis,
        coefficients,
        focus_coordinates,
        current_margin,
        current_grid_size,
    )
    integrated_density = _integrated_grid_density(volume, spacing)
    boundary_density_ratio = _boundary_density_ratio(volume)

    if contour_mode == _ENCLOSED_DENSITY_MODE:
        for _ in range(int(density_grid_expansions)):
            if boundary_density_ratio <= _DENSITY_BOUNDARY_TOLERANCE:
                break
            previous_density = integrated_density
            current_margin += max(1.0, 0.4 * current_margin)
            expanded_extent = (
                focus_coordinates.max(axis=0)
                - focus_coordinates.min(axis=0)
                + 2.0 * current_margin
            )
            scale = float(np.max(expanded_extent)) / base_max_extent
            current_grid_size = min(
                _MAX_DENSITY_GRID_SIZE,
                max(int(grid_size), int(math.ceil(float(grid_size) * scale))),
            )
            volume, minimum, maximum, spacing = _evaluate_surface_grid(
                molecule,
                basis,
                coefficients,
                focus_coordinates,
                current_margin,
                current_grid_size,
            )
            integrated_density = _integrated_grid_density(volume, spacing)
            boundary_density_ratio = _boundary_density_ratio(volume)
            density_change = abs(integrated_density - previous_density) / max(integrated_density, 1e-20)
            if density_change <= 1e-3 and boundary_density_ratio <= _DENSITY_BOUNDARY_TOLERANCE:
                break
        if boundary_density_ratio > _DENSITY_BOUNDARY_FAILURE:
            raise ValueError(
                "The adaptive visualization grid could not contain the diffuse orbital tails; "
                "use the relative-amplitude contour or a less diffuse orbital representation."
            )

    maximum_amplitude = float(np.max(np.abs(volume)))
    if maximum_amplitude <= 1e-12:
        raise ValueError("The selected orbital is numerically zero on its visualization grid.")
    target_density_fraction: float | None = None
    achieved_density_fraction: float | None = None
    if contour_mode == _ENCLOSED_DENSITY_MODE:
        target_density_fraction = float(enclosed_density_fraction)
        isovalue, achieved_density_fraction, integrated_density = density_enclosing_isovalue(
            volume,
            spacing,
            target_density_fraction,
        )
    else:
        isovalue = max(maximum_amplitude * float(relative_isovalue), 1e-8)

    positive = _extract_surface(volume, isovalue, minimum, spacing)
    negative = _extract_surface(-volume, isovalue, minimum, spacing)
    if positive is None and negative is None:
        raise ValueError("No orbital isosurface could be extracted at the automatic contour level.")
    return OrbitalSurface(
        positive=positive,
        negative=negative,
        isovalue=isovalue,
        maximum_amplitude=maximum_amplitude,
        grid_shape=tuple(int(value) for value in volume.shape),
        contour_mode=contour_mode,
        target_density_fraction=target_density_fraction,
        enclosed_density_fraction=achieved_density_fraction,
        integrated_density=integrated_density,
        boundary_density_ratio=boundary_density_ratio,
    )


def density_enclosing_isovalue(
    volume: np.ndarray,
    spacing: np.ndarray | list[float] | tuple[float, float, float],
    target_fraction: float,
) -> tuple[float, float, float]:
    """Return the |psi| cutoff enclosing a target fraction of grid density."""
    values = np.asarray(volume, dtype=float)
    grid_spacing = np.asarray(spacing, dtype=float)
    if values.ndim != 3 or any(size < 2 for size in values.shape):
        raise ValueError("Orbital-density integration requires a three-dimensional grid.")
    if grid_spacing.shape != (3,) or np.any(grid_spacing <= 0.0):
        raise ValueError("Orbital-density grid spacing must contain three positive values.")
    if not 0.0 < float(target_fraction) < 1.0:
        raise ValueError("Target enclosed density must lie between zero and one.")

    density = np.square(values)
    weights = _trapezoid_weights(density.shape, grid_spacing)
    contributions = density * weights
    integrated_density = float(np.sum(contributions))
    if integrated_density <= 1e-20:
        raise ValueError("The orbital has negligible integrated density on its visualization grid.")

    flat_density = density.reshape(-1)
    flat_contributions = contributions.reshape(-1)
    order = np.argsort(flat_density)[::-1]
    cumulative = np.cumsum(flat_contributions[order])
    target = float(target_fraction) * integrated_density
    cutoff_index = min(int(np.searchsorted(cumulative, target, side="left")), len(order) - 1)
    density_cutoff = float(flat_density[order[cutoff_index]])
    included = flat_density >= density_cutoff
    achieved_fraction = float(np.sum(flat_contributions[included]) / integrated_density)
    return max(math.sqrt(max(density_cutoff, 0.0)), 1e-10), achieved_fraction, integrated_density


def _evaluate_surface_grid(
    molecule,
    basis: BasisSetInfo,
    coefficients: np.ndarray,
    focus_coordinates: np.ndarray,
    margin_angstrom: float,
    grid_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    minimum = focus_coordinates.min(axis=0) - float(margin_angstrom)
    maximum = focus_coordinates.max(axis=0) + float(margin_angstrom)
    axes = [np.linspace(minimum[axis], maximum[axis], grid_size) for axis in range(3)]
    mesh = np.meshgrid(*axes, indexing="ij")
    points_angstrom = np.column_stack([component.reshape(-1) for component in mesh])
    values = evaluate_orbital_values(molecule, basis, coefficients, points_angstrom)
    volume = np.ascontiguousarray(values.reshape((grid_size, grid_size, grid_size)))
    spacing = np.array(
        [(maximum[axis] - minimum[axis]) / (grid_size - 1) for axis in range(3)],
        dtype=float,
    )
    return volume, minimum, maximum, spacing


def _trapezoid_weights(shape: tuple[int, int, int], spacing: np.ndarray) -> np.ndarray:
    weights = np.ones(shape, dtype=float)
    for axis in range(3):
        lower = [slice(None)] * 3
        upper = [slice(None)] * 3
        lower[axis] = 0
        upper[axis] = -1
        weights[tuple(lower)] *= 0.5
        weights[tuple(upper)] *= 0.5
    # AO values use bohr-based normalization, while visualization coordinates
    # and grid spacings are stored in Angstrom.
    weights *= float(np.prod(spacing * _ANGSTROM_TO_BOHR))
    return weights


def _integrated_grid_density(volume: np.ndarray, spacing: np.ndarray) -> float:
    return float(np.sum(np.square(volume) * _trapezoid_weights(volume.shape, spacing)))


def _boundary_density_ratio(volume: np.ndarray) -> float:
    density = np.square(volume)
    maximum_density = float(np.max(density))
    if maximum_density <= 1e-30:
        return 0.0
    boundary_maximum = max(
        float(np.max(density[0, :, :])),
        float(np.max(density[-1, :, :])),
        float(np.max(density[:, 0, :])),
        float(np.max(density[:, -1, :])),
        float(np.max(density[:, :, 0])),
        float(np.max(density[:, :, -1])),
    )
    return boundary_maximum / maximum_density


def _coefficient_support(
    basis: BasisSetInfo,
    coefficients: np.ndarray,
    relative_isovalue: float,
) -> tuple[set[int], float]:
    """Return atoms carrying meaningful AO coefficients and a diffuse-shell margin."""
    permutation = _molden_permutation(basis)
    if len(permutation) != basis.n_basis:
        return set(), 0.0
    ordered_coefficients = coefficients[np.asarray(permutation, dtype=int)]
    atom_weights: dict[int, float] = {}
    support_shells: list[tuple[BasisShell, float]] = []
    offset = 0
    for shell in basis.shells:
        component_count = _shell_component_count(shell, basis)
        shell_coefficients = ordered_coefficients[offset : offset + component_count]
        offset += component_count
        weight = float(np.dot(shell_coefficients, shell_coefficients))
        atom_weights[shell.atom_index] = atom_weights.get(shell.atom_index, 0.0) + weight
        if weight > 1e-20:
            support_shells.append((shell, weight))

    total_weight = sum(atom_weights.values())
    if total_weight <= 1e-20:
        return set(), 0.0
    support_atoms = {
        atom_index
        for atom_index, weight in atom_weights.items()
        if weight >= total_weight * 1e-10
    }

    minimum_exponent: float | None = None
    for shell, shell_weight in support_shells:
        if shell_weight < total_weight * 1e-10:
            continue
        scale_squared = float(shell.scale_factor) ** 2
        for primitive in shell.primitives:
            exponent = float(primitive.exponent) * scale_squared
            if exponent > 0.0 and (minimum_exponent is None or exponent < minimum_exponent):
                minimum_exponent = exponent
    if minimum_exponent is None:
        return support_atoms, 0.0

    tail_level = max(min(float(relative_isovalue) * 0.25, 0.1), 1e-6)
    diffuse_radius_bohr = math.sqrt(-math.log(tail_level) / minimum_exponent)
    diffuse_margin_angstrom = min(8.0, diffuse_radius_bohr / _ANGSTROM_TO_BOHR)
    return support_atoms, diffuse_margin_angstrom


def evaluate_orbital_values(
    molecule,
    basis: BasisSetInfo,
    ao_coefficients: np.ndarray | list[float],
    points_angstrom: np.ndarray,
) -> np.ndarray:
    """Evaluate an AO expansion at Cartesian points supplied in Angstrom."""
    points = np.asarray(points_angstrom, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Orbital evaluation points must have shape (n_points, 3).")
    coefficients = np.asarray(ao_coefficients, dtype=float)
    if coefficients.shape != (basis.n_basis,):
        raise ValueError("AO coefficient dimensions do not match the parsed basis.")

    permutation = _molden_permutation(basis)
    if len(permutation) != basis.n_basis:
        raise ValueError("Could not map backend AO ordering into Molden component ordering.")
    ordered_coefficients = coefficients[np.asarray(permutation, dtype=int)]

    expected_components = sum(_shell_component_count(shell, basis) for shell in basis.shells)
    if expected_components != basis.n_basis:
        raise ValueError(
            f"Parsed basis shells describe {expected_components} functions, expected {basis.n_basis}."
        )

    points_bohr = points * _ANGSTROM_TO_BOHR
    atom_coordinates_bohr = np.array(
        [[atom.x, atom.y, atom.z] for atom in molecule.atoms],
        dtype=float,
    ) * _ANGSTROM_TO_BOHR
    result = np.zeros(points.shape[0], dtype=float)
    coefficient_offset = 0
    relative_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    for shell in basis.shells:
        angular_momentum = _angular_momentum(shell)
        component_orders = _component_orders(shell, basis)
        component_count = len(component_orders)
        shell_coefficients = ordered_coefficients[coefficient_offset : coefficient_offset + component_count]
        coefficient_offset += component_count
        if not np.any(np.abs(shell_coefficients) > 1e-14):
            continue
        if shell.atom_index < 0 or shell.atom_index >= len(atom_coordinates_bohr):
            raise ValueError(f"Basis shell refers to invalid atom index {shell.atom_index + 1}.")

        if shell.atom_index not in relative_cache:
            relative = points_bohr - atom_coordinates_bohr[shell.atom_index]
            radius_squared = np.einsum("ij,ij->i", relative, relative)
            relative_cache[shell.atom_index] = (
                relative[:, 0],
                relative[:, 1],
                relative[:, 2],
                radius_squared,
            )
        x, y, z, radius_squared = relative_cache[shell.atom_index]
        radial = _contracted_radial(shell, angular_momentum, radius_squared)
        radius = np.sqrt(radius_squared)
        solid_scale = np.power(radius, angular_momentum)
        for coefficient, magnetic_order in zip(shell_coefficients, component_orders):
            if abs(float(coefficient)) <= 1e-14:
                continue
            angular = _real_spherical_harmonic(angular_momentum, magnetic_order, x, y, z, radius)
            result += float(coefficient) * radial * solid_scale * angular

    return result


def _extract_surface(
    volume: np.ndarray,
    level: float,
    minimum: np.ndarray,
    spacing: np.ndarray,
) -> SurfaceMesh | None:
    import pyqtgraph as pg

    if float(np.max(volume)) <= level or float(np.min(volume)) >= level:
        return None
    vertices, faces = pg.isosurface(volume, level)
    if len(vertices) == 0 or len(faces) == 0:
        return None
    vertices = minimum + np.asarray(vertices, dtype=float) * spacing
    return SurfaceMesh(vertices=vertices, faces=np.asarray(faces, dtype=np.uint32))


def _angular_momentum(shell: BasisShell) -> int:
    mapping = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4, "h": 5}
    try:
        return mapping[shell.angular_momentum.lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported shell angular momentum: {shell.angular_momentum}") from exc


def _component_orders(shell: BasisShell, basis: BasisSetInfo) -> list[int]:
    angular_momentum = _angular_momentum(shell)
    if angular_momentum == 0:
        return [0]
    if angular_momentum == 1:
        return [1, -1, 0]  # px, py, pz
    if angular_momentum == 2 and basis.spherical_d is False:
        raise ValueError("Cartesian 6D orbital surfaces are not implemented; use a spherical-basis calculation.")
    if angular_momentum == 3 and basis.spherical_f is False:
        raise ValueError("Cartesian 10F orbital surfaces are not implemented; use a spherical-basis calculation.")
    orders = [0]
    for magnetic_order in range(1, angular_momentum + 1):
        orders.extend([magnetic_order, -magnetic_order])
    return orders


def _contracted_radial(shell: BasisShell, angular_momentum: int, radius_squared: np.ndarray) -> np.ndarray:
    if not shell.primitives:
        return np.zeros_like(radius_squared)
    scale_squared = float(shell.scale_factor) ** 2
    exponents = np.array([float(primitive.exponent) * scale_squared for primitive in shell.primitives], dtype=float)
    coefficients = np.array([float(primitive.coefficient) for primitive in shell.primitives], dtype=float)
    if np.any(exponents <= 0.0):
        raise ValueError("Gaussian primitive exponents must be positive.")

    gamma_value = math.gamma(angular_momentum + 1.5)
    primitive_norms = np.sqrt(
        2.0 * np.power(2.0 * exponents, angular_momentum + 1.5) / gamma_value
    )
    exponent_sum = exponents[:, None] + exponents[None, :]
    primitive_overlap = (
        primitive_norms[:, None]
        * primitive_norms[None, :]
        * 0.5
        * gamma_value
        / np.power(exponent_sum, angular_momentum + 1.5)
    )
    contracted_norm_squared = float(coefficients @ primitive_overlap @ coefficients)
    if contracted_norm_squared <= 1e-20:
        raise ValueError("Gaussian contraction has zero or negative normalization.")
    contraction_normalization = 1.0 / math.sqrt(contracted_norm_squared)
    primitive_values = np.exp(-exponents[:, None] * radius_squared[None, :])
    return contraction_normalization * np.sum(
        coefficients[:, None] * primitive_norms[:, None] * primitive_values,
        axis=0,
    )


def _real_spherical_harmonic(
    angular_momentum: int,
    magnetic_order: int,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    radius: np.ndarray,
) -> np.ndarray:
    absolute_order = abs(int(magnetic_order))
    safe_radius = np.where(radius > 1e-15, radius, 1.0)
    cosine_theta = np.clip(z / safe_radius, -1.0, 1.0)
    azimuth = np.arctan2(y, x)
    associated = _associated_legendre(angular_momentum, absolute_order, cosine_theta)
    normalization = math.sqrt(
        (2 * angular_momentum + 1)
        / (4.0 * math.pi)
        * math.factorial(angular_momentum - absolute_order)
        / math.factorial(angular_momentum + absolute_order)
    )
    if magnetic_order == 0:
        return normalization * associated
    phase = math.sqrt(2.0) * ((-1.0) ** absolute_order) * normalization * associated
    if magnetic_order > 0:
        return phase * np.cos(absolute_order * azimuth)
    return phase * np.sin(absolute_order * azimuth)


def _associated_legendre(angular_momentum: int, order: int, values: np.ndarray) -> np.ndarray:
    current = np.ones_like(values)
    if order > 0:
        factor = np.sqrt(np.maximum(0.0, 1.0 - values * values))
        coefficient = 1.0
        for _ in range(order):
            current *= -coefficient * factor
            coefficient += 2.0
    if angular_momentum == order:
        return current
    next_value = values * (2 * order + 1) * current
    if angular_momentum == order + 1:
        return next_value
    previous = current
    current = next_value
    for degree in range(order + 2, angular_momentum + 1):
        following = (
            (2 * degree - 1) * values * current - (degree + order - 1) * previous
        ) / (degree - order)
        previous, current = current, following
    return current
