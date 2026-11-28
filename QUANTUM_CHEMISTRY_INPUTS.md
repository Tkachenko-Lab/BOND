# Preparing ORCA, Gaussian, and Q-Chem Jobs for BOND

BOND reads the text output of a completed ORCA, Gaussian, or Q-Chem
calculation. It does not read checkpoint, GBW, or scratch files directly.
The calculation must run an NBO analysis and print the matrices needed to
construct the density matrix in the natural atomic orbital (NAO) basis.

Use a separate single-point job at the intended geometry. The templates below
follow the formats covered by the parser tests. Replace the method, basis set, charge, multiplicity, coordinates, and
resource settings as appropriate for the system.

## Required Output

A standard AdNDP analysis requires all of the following:

- Molecular geometry and charge/multiplicity.
- AO and NAO labels with a consistent basis dimension.
- The AO-to-NAO transformation, requested with `AONAO`.
- The NAO density matrix, requested with `DMNAO`.
- Separate alpha and beta NAO density matrices for an unrestricted
  open-shell calculation.

Orbital isosurfaces and chemically useful Molden output also require the
atomic basis functions to be printed. The active-space GUI additionally
requires every occupied canonical MO. The virtual subspace is their
orthogonal complement. Use the templates below to print the basis and the
available canonical MOs.

Restricted open-shell and ROHF workflows are not currently supported. Use a
restricted calculation for a closed-shell state or an unrestricted
calculation for an open-shell state.

## ORCA

### Recommended input

```text
! B3LYP def2-SVP TightSCF NBO PrintBasis PrintMOs

%nbo
  NBOKEYLIST = "$NBO AONAO DMNAO $END"
end

* xyz 0 1
O    0.000000    0.000000    0.000000
H    0.000000    0.757000    0.586000
H    0.000000   -0.757000    0.586000
*
```

Run the job and retain the complete `.out` file:

```bash
orca molecule.inp > molecule.out
```

The important settings are:

- `NBO` runs the NBO interface.
- `PrintBasis` prints basis-shell information used for Molden export and
  isosurfaces.
- `PrintMOs` prints the complete canonical orbital coefficients needed by
  the active-space builder.
- `AONAO DMNAO` prints the transformation and density matrices required by
  AdNDP.

ORCA requires a separately installed and licensed NBO executable. Configure
the `NBOEXE` environment variable as required by the ORCA/NBO installation.
If the output contains `Skipping NBO-Analysis` or reports that `NBOEXE` is
not set, the file cannot be used for AdNDP.

For an open-shell job, use the desired multiplicity and an unrestricted
method as appropriate for the ORCA version and method. For example, a triplet
uses `* xyz 0 3`. Confirm that the output contains both spin-up/spin-down MOs
and alpha/beta NBO sections.

## Gaussian

### Recommended input

```text
%chk=molecule.chk
%mem=8GB
%nprocshared=8
#p B3LYP/def2SVP SP NoSymm Pop=(Full,NBORead) GFInput GFPrint

BOND-compatible NBO calculation

0 1
O    0.000000    0.000000    0.000000
H    0.000000    0.757000    0.586000
H    0.000000   -0.757000    0.586000

$NBO AONAO DMNAO $END

```

Run the job and retain the complete `.log` or `.out` file:

```bash
g16 < molecule.com > molecule.log
```

The important settings are:

- `NBORead` tells Gaussian to read the `$NBO ... $END` instruction block.
- `AONAO DMNAO` prints the matrices required by AdNDP.
- `Pop=Full` prints the complete canonical MO coefficients needed by the
  active-space builder.
- `GFInput GFPrint` prints detailed basis information used for Molden export
  and isosurfaces.
- `NoSymm` is recommended to keep atom and AO ordering straightforward.

The `$NBO AONAO DMNAO $END` line must be an input section after the geometry,
not part of the title text. A Gaussian file with valid `AONAO` and `DMNAO`
sections can be used for standard AdNDP even if canonical MOs were not
printed, but it cannot be used for occupied/virtual active-space projection.

For an open-shell state, use an unrestricted method and the appropriate
multiplicity, for example `UB3LYP/def2SVP` with `0 3` for a neutral triplet.

## Q-Chem

### Recommended input

```text
$molecule
0 1
O    0.000000    0.000000    0.000000
H    0.000000    0.757000    0.586000
H    0.000000   -0.757000    0.586000
$end

$rem
jobtype          sp
method           B3LYP
basis            def2-svp
nbo              true
print_orbitals   true
molden_format    true
symmetry         false
sym_ignore       true
$end

$nbo
AONAO DMNAO
$end
```

Run the job and retain the complete `.out` file:

```bash
qchem -nt 8 molecule.in molecule.out
```

The important settings are:

- `nbo true` enables NBO analysis.
- The `$nbo` block requests `AONAO` and `DMNAO`.
- `print_orbitals true` prints canonical MO coefficients for active-space
  construction.
- `molden_format true` prints the basis and MO information in the format
  currently consumed by the BOND Q-Chem parser.
- Disabling symmetry is recommended to keep orbital and atom ordering
  unambiguous.

For an open-shell calculation, set the required multiplicity in `$molecule`
and add the following to `$rem`:

```text
unrestricted     true
```

Confirm that the output contains both alpha and beta NBO density sections.

## Checking an Output Before Opening It

The text output should be complete and should contain both of these exact
NBO section headings:

```text
NAOs in the AO basis:
NAO density matrix:
```

For active-space construction, it should also contain canonical MO
coefficient sections for the selected backend. Open-shell outputs must
contain separate alpha and beta MO/NBO sections.

Also verify that the job ended normally and that NBO did not report an
execution, licensing, matrix-dimension, or linear-dependence failure. A route
line that merely requests NBO is not sufficient if the output stops before
the NBO matrices are printed.

## Common Problems

- **BOND reports that no NBO analysis was found:** add `AONAO DMNAO`, verify
  that NBO actually ran, and check that the output is complete.
- **ORCA says that NBO was skipped:** configure `NBOEXE` and rerun the job.
- **Standard AdNDP works but active-space construction does not:** print all
  occupied canonical MOs using the settings above.
- **Molden export or isosurfaces are unavailable:** print full basis-shell
  information using `PrintBasis`, `GFInput GFPrint`, or `molden_format true`.
- **Open-shell densities are combined or missing:** use a genuinely
  unrestricted calculation and verify separate alpha and beta output blocks.
- **NBO fails for a very diffuse or linearly dependent basis:** the resulting
  output is not scientifically usable by BOND. Reconsider the basis or the
  parent program's linear-dependence treatment, then rerun and validate the
  result.

After a successful calculation, launch `adndp-gui`, select the text output,
and use the preview before starting the analysis. Use `active-space-gui` with
the `workflow.json` produced by the AdNDP GUI when constructing an active
orbital space.
