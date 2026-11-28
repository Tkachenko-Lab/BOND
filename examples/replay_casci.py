"""Recompute the singlet CAS-CI energies from the archived active-space integrals."""

from pathlib import Path

from pyscf import fci, lib
from pyscf.tools import fcidump

CASES = {"H2O": -76.04707203040984, "B4H10": -104.45523394893522}


def main():
    lib.num_threads(2)
    root = Path(__file__).resolve().parent
    for system, expected in CASES.items():
        data = fcidump.read(str(root / system / "FCIDUMP"), verbose=False)
        solver = fci.direct_spin0.FCI()
        solver.conv_tol = 1e-11
        solver.max_cycle = 120
        energy, _ = solver.kernel(
            data["H1"], data["H2"], data["NORB"], data["NELEC"], ecore=data["ECORE"]
        )
        if not solver.converged or abs(energy - expected) > 1e-8:
            raise RuntimeError(f"{system}: expected {expected:.12f} Eh, obtained {energy:.12f} Eh")
        print(f"{system} CAS({data['NELEC']},{data['NORB']}): {energy:.12f} Eh", flush=True)


if __name__ == "__main__":
    main()
