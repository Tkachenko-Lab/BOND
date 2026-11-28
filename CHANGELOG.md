# Changelog

All notable changes to this project will be documented here.

## 0.1.1

- Preserve ORCA primitive contraction coefficients in MKL output.
- Reject multi-step outputs and unsupported active-space occupations.
- Track inputs retained during rank reduction and report multicenter virtual counts.
- Read saved calculation snapshots in the active-space builder.
- Correct Molden angular-momentum flags and CLI failure status.
- Add public installation instructions, an MIT license, and examples.

### Changes since the internal 0.1.0 build

- Retained direct-search analyses in a selectable run history with accepted
  and cut status for each fragment search, including visualization when an
  earlier run is selected.
- Updated the summary cards after direct-search localizations are committed to
  the residual density.
- Kept large all-atom and ranged fragment selections and Inspector center
  lists compact so they do not resize adjacent GUI panels.
- Renamed the recommended Conda environment from `adndp` to `bond` throughout
  the documentation.
- Moved the primary Run Analysis button directly below the ON-threshold panel.
- Added a thin white inset between the startup artwork and its rounded black
  frame so the border does not touch the BOND lettering.

## 0.1.0 - 2026-06-21

- Added ORCA+NBO, Gaussian+NBO, and Q-Chem+NBO parsing for restricted and
  unrestricted jobs.
- Added multi-backend ferrocene corpus checks for basis dimensions, density
  traces, spin resolution, eigenvalue bounds, and AdNDP smoke analyses.
- Made Gaussian MO parsing robust to adjacent fixed-width coefficients and
  Gaussian NBO 3.1 detection.
- Added explicit diagnostics for ORCA NBO linear-dependence failures.
- Added an interactive pyqtgraph/OpenGL molecule viewer.
- Added optional native positive/negative isosurfaces for selected AdNDP
  elements, same color residual spheres scaled by atomic residual density, and
  visually distinct bond-center selection cages.
- Added active-space isosurfaces for reference, orthogonalized,
  and projected bonding, antibonding, and local-virtual orbitals.
- Added LD, FC, and LDFC AdNDP searches with shell-aware and legacy core cuts.
- Added spin-specific thresholds, distance restrictions, direct fragment
  search, residual rebuilding, and workflow replay.
- Added Molden and ORCA MKL exports.
- Added a separate active-space GUI with bonding/antibonding construction,
  local virtuals, occupied/virtual projection, and full-space completion.
- Added a clean `src` package layout, console entry points, regression fixtures,
  installation documentation, and automated tests.
- Changed unrestricted alpha/beta thresholds to `0.9` and removed the canonical
  occupied-orbital count as a premature AdNDP search cap.
- Added occupied-space completeness validation, complete unrestricted
  alpha/beta active-space exports, rank-loss warnings, and self-describing
  version-7 active-space JSON bundles.
- Removed the unused cube-export placeholder.
- Made residual-sphere volume proportional to residual electron population with
  a 1.0 Angstrom radius at one electron, and added independent structure hiding.
- Simplified the legacy core-cut label to `Legacy`.
- Made Inspector, NAO, atom-weight, and molecule panels vertically resizable,
  and replaced the misleading five-NAO truncation with all significant NAOs
  plus explicit atom assignments.
- Set the displayed NAO coefficient cutoff to the strict criterion
  `|coefficient| > 1e-2`.
- Made AdNDP isosurface caching depend on AO coefficients, centers, and spin so
  consecutive direct searches cannot display a stale orbital mesh.
- Added live active-space phase-pattern visualization with blue/rose/gray
  center cages and optional isosurfaces of the corresponding antibonding trial.
