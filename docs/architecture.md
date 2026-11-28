# Architecture

AdNDP Toolkit uses a layered `src` layout. Scientific methods depend on
normalized domain models rather than backend-specific output text, while GUI
classes call the same public API as command-line users.

## Data Flow

1. `adndp.parsers.autodetect` selects the ORCA, Gaussian, or Q-Chem parser.
2. The parser creates a backend-independent `ParsedJob` containing molecule,
   basis, molecular-orbital, and NBO-derived data.
3. `AdNDPMethod` builds atom-centered candidate subspaces, performs core
   localization, and runs the selected valence search independently for each
   spin channel.
4. `RunBundle` carries accepted orbitals, trace events, summary diagnostics,
   and artifact paths.
5. Exporters write reports and orbital interchange formats.
6. The active-space service loads a completed run, constructs reference
   antibonding/local-virtual candidates, projects them into canonical
   occupied/virtual spaces, and completes the orthogonal orbital basis.

## Package Ownership

| Package | Responsibility |
|---|---|
| `adndp.core` | Backend-independent dataclasses and enums |
| `adndp.config` | Analysis and export configuration |
| `adndp.parsers` | ORCA/Gaussian/Q-Chem text parsing only |
| `adndp.methods` | AdNDP and active-space numerical algorithms |
| `adndp.services` | Workflow orchestration, replay, inspection, and I/O |
| `adndp.exporters` | Report and orbital file serialization |
| `adndp.gui` | PySide6 presentation and interaction layer |
| `adndp.api` | Stable programmatic entry points |
| `adndp.cli` | Console command dispatch |

## Indexing Conventions

- GUI, reports, workflow files, and `BondResult.centers` use one-based atom
  numbers.
- Internal candidate tuples and Python array indices use zero-based numbers.
- Orbital coefficient matrices store basis functions in rows and orbitals in
  columns.
- NAO density matrices are represented as square real matrices in the NAO
  ordering printed by NBO.

## Compatibility Boundaries

`NboData.ao_to_nao` is a historical field name. The stored matrix is the
printed "NAOs in the AO basis" coefficient matrix: rows are AOs and columns are
NAOs, and current numerical code multiplies it by an NAO coefficient vector to
obtain AO coefficients. New code should use the documented `nao_to_ao` property
when readability matters, while the original field remains serialized for
workflow compatibility.

Saved workflows are user data. Renaming serialized fields or enum values
requires a migration path and a replay regression test.

## Adding a Parser Backend

1. Implement `BaseParser.can_parse` and `BaseParser.parse`.
2. Populate a complete `ParsedJob` without backend-specific objects.
3. Validate dimensions against `BasisSetInfo.n_basis`.
4. Preserve separate alpha and beta channels for unrestricted jobs.
5. Add compact restricted and unrestricted fixtures.
6. Register the parser in `adndp.parsers.autodetect.PARSERS`.

Q-Chem commonly prints a complete occupied MO set plus only several virtual
MOs. This is sufficient for the current active-space algorithm because it
constructs the occupied projector from all occupied columns and defines the
virtual projector as its orthogonal complement. Parser metadata separately
records whether the full canonical MO list and the occupied subspace are
complete.
