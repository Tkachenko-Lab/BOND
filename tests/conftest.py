"""Shared fixtures for unit, integration, and GUI tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DATA = Path(__file__).resolve().parent / "data"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(scope="session")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        pytest.skip(f"PySide6 is not available: {exc}")
    app = QApplication.instance() or QApplication([])
    yield app
    app.closeAllWindows()
    app.processEvents()
    app.quit()


@pytest.fixture
def gaussian_path() -> Path:
    return DATA / "gaussian_open_shell.log"


@pytest.fixture
def orca_closed_path() -> Path:
    return DATA / "orca_closed_shell.out"


@pytest.fixture
def orca_open_path() -> Path:
    return DATA / "orca_open_shell.out"


@pytest.fixture
def orca_benzene_path() -> Path:
    return DATA / "orca_benzene.out"


@pytest.fixture
def qchem_path(tmp_path: Path) -> Path:
    path = tmp_path / "qchem_nbo.out"
    path.write_text(
        """
                  Welcome to Q-Chem
$molecule
0 1
H 0.0 0.0 0.0
H 0.0 0.0 0.74
$end

             Standard Nuclear Orientation (Angstroms)
    I     Atom           X                Y                Z
 ----------------------------------------------------------------
    1      H       0.0000000000     0.0000000000     0.0000000000
    2      H       0.0000000000     0.0000000000     0.7400000000
 ----------------------------------------------------------------
 There are        1 alpha and        1 beta electrons
 There are 2 shells and 2 basis functions

                        RESTRICTED (RHF) MOLECULAR ORBITAL COEFFICIENTS
                         1         2
 eigenvalues:         -0.500     0.200
   1  H     s          0.70711   0.70711
   2  H     s          0.70711  -0.70711

[Molden Format]
[GTO]
1    0
S    1    1.000000
   1.00000000E+00    1.00000000E+00

2    0
S    1    1.000000
   1.00000000E+00    1.00000000E+00

[MO]
======= END OF MOLDEN-FORMAT MOLECULAR ORBITALS =======

 *********************************** NBO 5.0 ***********************************
 NAOs in the AO basis:

          AO         1       2
      ---------- ------- -------
   1. H 1 (s)    1.0000  0.0000
   2. H 2 (s)    0.0000  1.0000

 NAO density matrix:

         NAO         1       2
      ---------- ------- -------
   1. H 1( 1s )  1.0000  1.0000
   2. H 2( 1s )  1.0000  1.0000

 Core                   0.00000
 Valence                2.00000
 Natural Minimal Basis  2.00000
 Natural Rydberg Basis  0.00000
        """.strip()
        + "\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def orca_mn2o_path() -> Path:
    return DATA / "orca_mn2o.out"


@pytest.fixture
def orca_missing_nbo_path(tmp_path: Path) -> Path:
    path = tmp_path / "orca_missing_nbo.out"
    path.write_text(
        """
                                 *****************
                                 * O   R   C   A *
                                 *****************
|  1> ! wb97x-d4 def2-svpd NBO
|  5> %nbo
|  6> NBOKEYLIST    = "$NBO    AONAO DMNAO $END"

CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
C      0.000000    0.000000    0.000000
H      0.000000    0.000000    1.089000

Number of basis functions               ...   5
Total Charge           Charge          ....    0
Multiplicity           Mult            ....    1

Environment variable NBOEXE for nbo6.exe or nbo5.exe not set! Skipping NBO-Analysis
        """.strip() + "\n",
        encoding="utf-8",
    )
    return path
