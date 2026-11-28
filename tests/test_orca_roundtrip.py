"""Check the projected MKL basis against a native ORCA calculation."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from adndp.api import orthogonalize_bundle
from adndp.config.defaults import default_analysis_config
from adndp.services.active_space_export import export_active_space_mkl
from adndp.services.active_space_io import load_active_space_run
from adndp.services.run_analysis import run_analysis


def test_mkl_roundtrip_against_native_overlap(orca_closed_path, tmp_path):
    orca_dir = os.environ.get("BOND_TEST_ORCA_DIR")
    if not orca_dir:
        pytest.skip("Set BOND_TEST_ORCA_DIR to run the ORCA round-trip test.")
    orca_dir = Path(orca_dir).resolve()
    env = dict(os.environ, PATH=str(orca_dir) + os.pathsep + os.environ.get("PATH", ""))

    def run(program, *args):
        suffix = ".exe" if os.name == "nt" else ""
        subprocess.run([str(orca_dir / (program + suffix)), *args], cwd=tmp_path,
                       env=env, check=True, timeout=90, capture_output=True)

    bundle = run_analysis(orca_closed_path, default_analysis_config(output_dir=str(tmp_path)))
    selected = [
        i for i, bond in enumerate(bundle.results)
        if len(bond.centers) == 2 and bond.metadata.get("localization_class") == "valence"
    ][:2]
    assert len(selected) == 2
    result = orthogonalize_bundle(bundle, selected)
    run_data = load_active_space_run(tmp_path)
    export_active_space_mkl(tmp_path / "projected.mkl", run_data, result)

    atoms = "\n".join(
        f"{atom.symbol} {atom.x:.8f} {atom.y:.8f} {atom.z:.8f}"
        for atom in bundle.parsed_job.molecule.atoms
    )
    (tmp_path / "native.inp").write_text(f"! HF def2-SVP NoIter\n* xyz 0 1\n{atoms}\n*\n")
    (tmp_path / "orca.json.conf").write_text(json.dumps({
        "MOCoefficients": True, "BasisSet": True,
        "1elIntegrals": ["S"], "JSONFormats": ["json"],
    }))
    run("orca", "native.inp")
    run("orca_2mkl", "projected", "-gbw")
    for name in ("native", "projected"):
        run("orca_2json", f"{name}.gbw")
    native = json.loads((tmp_path / "native.json").read_text())["Molecule"]
    imported = json.loads((tmp_path / "projected.json").read_text())["Molecule"]
    np.testing.assert_allclose(imported["S-Matrix"], native["S-Matrix"], atol=1e-8, rtol=0)
    coefficients = np.array([mo["MOCoefficients"] for mo in imported["MolecularOrbitals"]["MOs"]]).T
    occupations = [mo["Occupancy"] for mo in imported["MolecularOrbitals"]["MOs"]]
    assert sum(occupations) == pytest.approx(16.0)
    np.testing.assert_allclose(
        coefficients.T @ np.array(native["S-Matrix"]) @ coefficients,
        np.eye(coefficients.shape[1]), atol=6e-4, rtol=0,
    )
