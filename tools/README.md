# ORCA Tensor Packing Utility

`pack_orca_tensors_orca_order.py` combines projected orbitals with ORCA overlap
and integral data for downstream Hamiltonian construction. It is a standalone
research utility, not an installed console command.

## Inputs

- A Molden file containing projected/localized orbitals in AO coefficients.
- The corresponding ORCA output containing canonical MO coefficients.
- An ORCA JSON file produced by `orca_2json`, including the AO overlap matrix
  and MO-basis tensors required by the script.

All three files must describe the same geometry, basis, and orbital space.

## Usage

```powershell
python tools\pack_orca_tensors_orca_order.py `
  --molden projected_orbitals.molden `
  --out calculation.out `
  --json calculation.json `
  --output packed_tensors.pkl
```

Use `--projected-eri-max-norb` to limit the expensive four-index ERI
transformation. Run the script with `--help` for current defaults.

The projected coefficients are reordered from Molden component order back to
ORCA-native AO order before tensor transformations. The script validates
dimensions and reports overlap-orthogonality diagnostics; inspect those values
before using the bundle in a calculation.

The output uses Python `pickle`. Never load a pickle file from an untrusted
source because pickle deserialization can execute arbitrary code.
