# Parser Validation

The parser corpus was validated on 20 June 2026 using ferrocene calculations
from ORCA, Gaussian, and Q-Chem. All completed NBO jobs produced 21 atoms,
consistent basis dimensions, square AO-to-NAO transformations, symmetric NAO
density matrices, and a total density trace within 0.005 electrons of 96.

| Backend | Basis | Dimension | Spin | Density trace | Result |
|---|---:|---:|---|---:|---|
| ORCA | 6-311G | 348 | restricted | 96.0018 | usable |
| ORCA | aug-cc-pVDZ | 783 | restricted | unavailable | NBO linear-dependence failure reported |
| ORCA | def2-SVP | 221 | restricted | 95.9999 | usable |
| ORCA | def2-SVP | 221 | triplet | 49.0004 + 47.0013 | usable |
| ORCA | def2-TZVPPD | 415 | restricted | 95.9998 | usable |
| ORCA | pcseg-2 | 496 | restricted | 95.9977 | usable |
| Gaussian | 6-311G | 348 | restricted | 95.9985 | usable |
| Gaussian | def2-SVP | 221 | restricted | 96.0001 | usable |
| Gaussian | def2-SVP | 221 | triplet | 48.9994 + 46.9996 | usable |
| Gaussian | def2-TZVPPD | 415 | restricted | 95.9999 | usable |
| Q-Chem | def2-SVP | 221 | restricted | 96.0003 | usable |
| Q-Chem | def2-SVP | 221 | triplet | 49.0003 + 46.9999 | usable |
| Q-Chem | def2-TZVPPD | 415 | restricted | 96.0017 | usable |

For every usable density, eigenvalues of the symmetrized printed matrix were
within `[-0.002, 2.002]` for total density and the alpha/beta matrices summed
exactly to the parsed total matrix. Small excursions outside the ideal bounds
come from NBO's four-decimal printed matrix precision.

The def2-SVP files from all three backends also completed the same one-center
shell-aware AdNDP smoke analysis, yielding 19 core orbitals and one accepted
valence localization at an ON threshold of 1.8.

Q-Chem printed 53 restricted canonical orbitals for these 48-pair systems and
54 alpha/52 beta orbitals for the 49/47 triplet. Thus the full canonical MO
list is not present, but every occupied orbital is present. The parser records
both facts in `has_complete_orbital_space` and
`has_complete_occupied_space`. The active-space builder can form the occupied
projector and constructs the virtual subspace as its orthogonal complement.

The optional large-file checks live in `tests/test_parsing_corpus.py`. They run
when a `Parsing_test_files` directory is placed at the repository root and are
otherwise skipped, keeping the Git repository compact.
