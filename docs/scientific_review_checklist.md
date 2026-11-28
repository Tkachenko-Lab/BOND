# Scientific Review Checklist

Use these checks when changing the parser, AdNDP search, or orbital construction.

## Ground Rules

Use at least four reference systems:
1. closed-shell small molecule
2. open-shell molecule
3. aromatic system such as benzene
4. heavy-atom or ECP-containing system

For each system, save:
- the input file
- the run config
- `report.md`
- `results.json`
- `bonds.csv`
- `trace.jsonl`
- `workflow.json`
- `visualization/orbitals.molden`
- screenshots or notes from your orbital viewer

If direct search is used and committed to the residual, save a second snapshot after the commit and compare it to the original standard-run outputs. Also confirm that `workflow.json` replays the same sequence into a fresh run folder.

Record every discrepancy in a small table with:
- file
- system
- expected behavior
- observed behavior
- scientific impact
- whether it is parser, engine, GUI, or export related

## 1. Parser Review

Files:
- `src/adndp/parsers/gaussian_nbo.py`
- `src/adndp/parsers/orca_nbo.py`
- `src/adndp/parsers/qchem_nbo.py`
- `src/adndp/parsers/autodetect.py`

For each backend, verify:
- atom count matches the source output
- charge and multiplicity match the source output
- restricted vs unrestricted detection is correct
- basis count matches the source output
- AO labels and NAO labels have the expected length
- basis-per-atom sums exactly to the total basis count
- no atom is accidentally assigned a huge tail of basis functions
- alpha and beta density matrices have the right dimensions for open-shell jobs
- the total density equals alpha + beta when both are present
- population summary values such as `Core` and `Valence` are plausible
- ORCA files with skipped NBO are detected cleanly and reported as missing-NBO cases, not parser crashes
- ORCA/NBO failures caused by NAO linear dependence are reported as calculation failures, not parser failures
- Q-Chem metadata distinguishes a complete occupied subspace from a complete printed canonical MO space

Scientific spot checks:
- choose 3 to 5 AO or NAO labels and confirm they are mapped to the correct atom
- choose a known heavy atom and confirm its basis-shell assignment is plausible
- check that the geometry in the parser output matches the printed coordinates from the source file
- for one Gaussian compact-label case such as `C10 (s)` or `H97 (s)`, confirm the atom mapping is still correct
- for one Q-Chem case, confirm every occupied MO is present even when only a small virtual subset is printed
- compare the same molecule and basis across ORCA, Gaussian, and Q-Chem when all three outputs are available

## 2. Core Model Review

Files:
- `src/adndp/core/molecule.py`
- `src/adndp/core/basis.py`
- `src/adndp/core/density.py`
- `src/adndp/core/orbitals.py`
- `src/adndp/core/results.py`

Verify:
- atom indexing is consistent everywhere and remains 1-based in user-facing labels
- basis function ordering is consistent across parser, engine, and exporter
- the spin model is correct for restricted and unrestricted jobs
- result objects preserve the information needed for later methods, including direct-search metadata such as fragment name and orbital index

Scientific spot checks:
- compare one parsed orbital occupation list with the source output
- compare one density trace with the expected electron count per spin channel

## 3. AdNDP Engine Review

Files:
- `src/adndp/methods/adndp.py`
- `src/adndp/methods/search_strategies.py`
- `src/adndp/methods/symmetry_adaptation.py`

### First verify search-mode semantics

Current behavior to confirm:
- `LD`: for a given center size, sweep candidates in combination order on the current residual density, collect all accepted localizations from that sweep, cut them together, then restart from the beginning until no more above-threshold localizations remain
- `FC`: for a given center size, sweep candidates in combination order and cut each accepted localization immediately, continue the sweep, then restart from the beginning until no more above-threshold localizations remain
- `LDFC`: legacy hybrid mode, kept for comparison; it uses an initial ranked seed pass and then repeated cuts on the accepted fragment

For each reference system and each mode:
- compare the first accepted localization of each center size with the legacy code if available
- compare the order in which center sizes are explored
- compare the residual density after each accepted localization or sweep
- compare how many repeated cuts happen on the same fragment in `FC` and `LDFC`
- compare the final residual trace
- confirm the search stops because no threshold-eligible candidate remains, not because a canonical occupied-orbital count was reached

Scientific spot checks:
- manually inspect 1 to 3 accepted orbitals per system
- verify the listed centers make chemical sense
- verify ON values are plausible for the chemical motif
- verify per-atom weights match the expected bonding picture
- confirm sweep numbering in the GUI, trace, and report matches the actual depletion process
- confirm near-degenerate warnings compare eigenvalues from the same fragment and residual stage
- for a planar symmetry-adapted pair, verify one vector is even and one is odd under molecular-plane reflection
- verify rebuilding the residual from a complete adapted group reproduces block depletion to numerical precision
- confirm unsupported nonplanar or d/f-dominated cases retain their natural vectors and report why adaptation was skipped
- do not require the depleted matrix to remain positive semidefinite: fragment-submatrix eigenvector subtraction is not global spectral deflation; instead check ONs, trace bookkeeping, and legacy-code agreement

## 4. Threshold and Distance Logic Review

Files:
- `src/adndp/config/models.py`
- `src/adndp/config/defaults.py`
- `src/adndp/utils/thresholds.py`
- `src/adndp/methods/adndp.py`

Verify:
- global minimum ON works as expected
- per-center ON overrides take priority over global ON
- `3=x` really skips 3-center search
- manual distance cutoffs are applied to the correct center size
- distance cutoff now means the farthest pair of atoms inside a candidate fragment must still be within the cutoff
- research mode exposes every threshold, distance cutoff, search strategy, and export choice explicitly

Scientific spot checks:
- run the same system with and without a distance cutoff and confirm the candidate list changes as expected
- for a 3-center or larger test fragment, confirm a chain-like fragment is rejected if one internal pair exceeds the cutoff
- run one system with a permissive and strict ON threshold and confirm only marginal bonds disappear
- for an unrestricted system, confirm the default alpha and beta valence/direct thresholds are `0.9`

## 5. Direct Search and Residual Editing Review

Files:
- `src/adndp/services/inspection.py`
- `src/adndp/gui/main_window.py`
- any direct-search helpers in `src/adndp/methods/adndp.py`

Verify:
- direct search on one fragment finds all expected localizations on that fragment
- multiple localizations can be found on the same fragment
- symmetry search across saved fragments behaves consistently
- `Cut Accepted From Residual` really changes the working residual density
- consecutive fragment searches use the updated residual, not the original one
- committed direct-search orbitals are appended to Molden when expected
- committed direct-search orbitals are written into `report.md`, `results.json`, `bonds.csv`, and `trace.jsonl`
- committed direct-search orbitals appear in the report under a dedicated `Direct Fragment Localizations` section

Scientific spot checks:
- after cutting a direct-search bond, rerun the same fragment and confirm the same bond is no longer recovered with the same ON
- inspect whether the residual density redistribution is chemically reasonable
- verify that fragment-localization metadata such as fragment name and orbital index match what you selected in the GUI

## 6. GUI Review

Files:
- `src/adndp/gui/main_window.py`
- `src/adndp/gui/app.py`

Verify:
- atom labels in 2D and 3D viewers correspond to the real atom numbering
- residual density per atom matches the data in `results.json` or `trace.jsonl`
- the single Research workflow exposes the intended scientific controls
- no analysis-mode selector is shown because Research is the only workflow
- no hidden or automatic Black Box search path remains
- fragment entry supports `all`, explicit ranges such as `2-10`, and saved-fragment editing/removal
- saved fragments show center counts in their labels
- the regular-analysis bond table keeps bonds ordered by ON within each sweep and center size
- the regular-analysis bond table checkboxes default to checked and `Rebuild Residual From Checked` really changes the working residual state
- export buttons write files to the selected folder
- orbital isosurfaces follow meaningful AO coefficient support outside the original localization centers and do not visibly clip diffuse tails
- the 90-percent density contour reports an achieved fraction at or just above its target and an integrated norm consistent with the AO coefficients
- switching between the density contour and legacy 12-percent amplitude contour changes the mesh rather than reusing a stale cached surface

Scientific spot checks:
- click an accepted orbital and verify the reported centers and weights match the table entry
- uncheck one accepted bond, rebuild the residual, and confirm the residual-density view changes in a chemically sensible direction
- check one fragment visually in the viewer against the source geometry
- compare 80, 90, and 95 percent contours for one compact and one diffuse orbital; confirm increasing the percentage expands the surface without clipping it at the grid boundary

## 7. Export Review

Files:
- `src/adndp/exporters/report.py`
- `src/adndp/exporters/json_export.py`
- `src/adndp/exporters/csv_export.py`
- `src/adndp/exporters/molden_export.py`
- `src/adndp/gui/main_window.py`

Verify:
- `report.md`, `results.json`, and `bonds.csv` agree on ON, centers, spin, strategy, and direct-fragment rows
- `bonds.csv` includes fragment-specific metadata for direct-search rows
- `trace.jsonl` reproduces the sequence of localization decisions, including committed direct-search steps
- `workflow.json` records the analysis setup plus post-run GUI actions in the right order
- importing `workflow.json` into a fresh GUI session reproduces the same checked-localization, fragment-search, and committed-direct-search state
- Molden opens in your orbital viewer without atom-order or shell-order corruption
- appended direct-search orbitals appear in `visualization/orbitals.molden` exactly once
- the run output tree uses the `visualization/` folder name consistently

Scientific spot checks:
- open 3 to 5 localized orbitals in Molden and confirm they match the center labels and chemistry in the report
- verify that alpha and beta orbitals are not mixed in open-shell output
- after a direct-search commit, confirm the new direct fragment orbitals are present in the report, JSON, CSV, trace, and Molden output

## 8. Active-Space Construction Review

Files:
- `src/adndp/methods/orthogonalization.py`
- `src/adndp/services/active_space_export.py`
- `src/adndp/gui/active_space_window.py`

Verify:
- incomplete printed occupied MO spaces are rejected before occupied/virtual projectors are built
- unrestricted jobs always produce complete alpha and beta orbital sets, even when selected trial orbitals belong to only one spin
- projected bonding, antibonding, and local-virtual orbitals remain inside their intended spin-specific occupied or virtual subspace
- occupied and virtual complements restore exactly one full basis-sized orbital set per spin channel
- every channel satisfies `C_AO^T S_AO C_AO = I` to the precision justified by the printed source data
- rank-deficient bonding or antibonding trial sets produce a visible GUI warning and an entry in JSON diagnostics
- the version-7 JSON includes geometry, charge, multiplicity, electron counts, basis shells, AO/NAO labels, the printed NAO-to-AO transform, coefficient conventions, and the reconstructed AO overlap

Scientific spot checks:
- compare occupied/virtual projector ranks against alpha and beta electron counts
- confirm projected bonding ONs are the expected occupied-space values and projected antibonding/local-virtual ONs are zero within numerical tolerance
- inspect every rank warning and decide whether the omitted trial was intentionally redundant or signals a faulty phase pattern
- remember that the reconstructed AO overlap inherits the limited precision of the printed NAO transform; use native integral data for high-precision downstream Hamiltonian work

## 9. Test Review

Files:
- `tests/test_gaussian_parser.py`
- `tests/test_orca_parser.py`
- `tests/test_qchem_parser.py`
- `tests/test_parsing_corpus.py`
- `tests/test_adndp_method.py`
- `tests/test_run_service.py`
- `tests/test_gui_*.py`

Verify:
- each bug you find gets a regression test before or with the fix
- reference-system tests cover closed-shell, open-shell, aromatic, and heavy-atom cases
- search-mode tests include small synthetic overlap cases, not only real chemistry files
- GUI tests cover fragment parsing, residual rebuild, direct-search output persistence, and workflow replay

## Recommended Manual Review Order

1. Start with parser outputs on one small closed-shell file.
2. Validate core cut and final residual trace.
3. Compare `LD`, `FC`, and `LDFC` on the same system.
4. Repeat for one open-shell system.
5. Repeat for benzene or another aromatic system.
6. Repeat for the heavy-atom or ECP system.
7. Validate direct search and committed-fragment output persistence.
8. Validate active-space projector ranks, completeness, and AO-metric orthogonality.
9. Validate GUI displays and exports last, after engine confidence is high.

## Recommended Comparison Table

For each accepted localization, record:
- spin channel
- center size
- center labels
- ON
- search mode
- order of acceptance
- sweep number if applicable
- residual trace before and after
- whether the old code agrees
- whether the localization came from standard AdNDP or committed direct search
- your scientific judgment: correct / questionable / wrong

## What To Treat As High Priority

Investigate immediately if you see any of the following:
- many lone pairs or bonds collapsing onto the last atom in the file
- alpha and beta channels getting mixed
- large unexplained residual density after a chemically complete localization
- Molden orbitals that visually disagree with the reported centers
- different first-ranked bonds between old and new code for the same mode and thresholds
- direct-search cuts that do not change later searches
- committed direct-search orbitals that appear in Molden but not in `report.md`, `results.json`, `bonds.csv`, or `trace.jsonl`
