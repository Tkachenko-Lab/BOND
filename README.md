# BOND

BOND (Basis of Orthogonal orbitals from Natural Density partitioning) uses
adaptive natural density partitioning (AdNDP) to identify bonding orbitals and
construct active spaces with their virtual partners. The resulting orbitals can
be used for CAS-CI, CASSCF, and methods that restrict correlation between
orbital groups.

## Install and run

From the repository directory, with Python 3.11 or newer:

```console
python -m pip install ".[gui]"
adndp-gui tests/data/orca_closed_shell.out
```

Run the analysis in the AdNDP window. Then open its run folder or
`results.json` in `active-space-gui`, select the bonding orbitals, and build the
active space. The Diagnostics tab reports retained virtual partners and rank
loss. The projected export includes the remaining occupied and virtual
orbitals as well as the selected orbitals.

For batch AdNDP analysis, install with `python -m pip install .` and run:

```console
adndp analyze tests/data/orca_closed_shell.out --output-dir runs/formaldehyde
```

See [installation](INSTALL.md), [input templates](QUANTUM_CHEMISTRY_INPUTS.md),
and the [orbital construction and CAS-CI examples](examples/README.md).

## Input and export limits

Use a single-point NBO calculation at the geometry you want to study. BOND
reads ORCA, Gaussian, and Q-Chem text output with the NAO transformation
and density matrices. Active-space projection requires all occupied
canonical MOs. Virtual MOs can be obtained as the orthogonal complement of
that space. The builder accepts closed-shell and spin-resolved unrestricted
references with integer occupations.

The default phase pattern gives one trial virtual for a multicenter bond.
Supply additional patterns for the local orbital space you intend to use.
Check the result after projection, since some patterns may become dependent.

BOND exports JSON, Molden, and MKL. MKL requires an ORCA source calculation.
Text output limits AO coefficient accuracy. Check the orbital overlap in the
target program and arrange the inactive and active orbitals for that program
before starting a correlated calculation.

## Cite BOND

Use the software citation in [CITATION.cff](CITATION.cff) and record the
version used. Cite Zubarev and Boldyrev for the original AdNDP method
([PCCP, 2008](https://doi.org/10.1039/B804083D)).

The BOND source code is distributed under the [MIT license](LICENSE).
