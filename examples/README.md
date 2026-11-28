# Examples

## Build an active space from ORCA output

Install BOND from the repository root with `python -m pip install .`. Then run:

```console
python examples/build_formaldehyde.py
```

The supplied ORCA/NBO output gives two selected bonding orbitals and two
virtual partners. The script writes the projected MKL and an
`active_space_orbitals.json` file to `runs/formaldehyde`. The JSON lists
orbital roles and source bond indices for each spin channel.

The projected export places bonding, antibonding, and manually requested
virtual orbitals first, followed by their occupied and virtual complements.
For a CAS input that takes a contiguous active block after the inactive
orbitals, move the occupied complement before the selected block. Preserve
the order of the selected orbitals if a downstream input refers to them by
index. For ORMAS, reorder the active block further if the solver requires
contiguous fragment groups and record their new indices.

For an ORCA source, convert a complete projected MKL using
`orca_2mkl projected_orbitals -gbw` in the output folder. Check the basis,
electron count, and orbital overlaps with the downstream calculation. The
optional ORCA test in `tests/test_orca_roundtrip.py` compares the imported
basis with a native ORCA calculation at the same geometry. Set
`BOND_TEST_ORCA_DIR` to the directory containing the ORCA executables to run it.

## Complete one three-center bonding space

For one bond with a nonzero atomic contribution on each of three centers,
use **Fill Single-Bond Complement** to generate two phase patterns. The same
patterns can be passed through the Python API:

```python
from adndp.api import orthogonalize_bundle
from adndp.methods.orthogonalization import single_bond_complement_patterns

# bundle is the completed AdNDP analysis, and bond_index selects the bridge
patterns = {bond_index: single_bond_complement_patterns(3)}
result = orthogonalize_bundle(bundle, [bond_index], phase_patterns=patterns)
print(result.channels[0].diagnostics["multicenter_trials"])
```

The patterns are `[-1,+1,+1]` and `[+1,-1,+1]` in the displayed atom
order. Their bond-orthogonal trials span the two-dimensional complement
before projection, assuming three nonzero atomic contributions. Check that
both survive virtual-space projection. When several occupied bonding
elements share one local framework, choose trials jointly and check the
combined rank.

## Reproduce two manuscript CAS-CI energies

The archived `FCIDUMP` files contain the active-space Hamiltonians, including
the inactive-electron and nuclear energy. The exact benchmark geometries are
in the corresponding XYZ files. The associated active orbitals came from
RHF reference calculations with spherical basis functions.

| System | Reference | Local groups | CAS | CAS-CI energy (Eh) |
| --- | --- | --- | --- | ---: |
| H₂O | RHF/6-31G(d) | Two O–H groups, CAS(2,2) each | (4,4) | −76.047072030410 |
| B₄H₁₀ | RHF/def2-SVP | Four B–H–B bridges, CAS(2,3) each | (8,12) | −104.455233948935 |

Each FCIDUMP lists orbitals group by group, with the bonding orbital
followed by its virtual partner(s). The inactive occupied orbitals are
already folded into the Hamiltonian. The water calculation has three
inactive occupied orbitals, and the borane calculation has eleven.

Run with PySCF installed:

```console
python examples/replay_casci.py
```

This replays the CI step from the fixed orbitals used for the manuscript.
The archived borane calculation retained its first projected bridge partners
and added the complementary directions. The simple phase-pattern preset
above constructs a trial basis directly and can give a different set of
individual orbitals.
