import importlib.util
from pathlib import Path

import numpy as np

from adndp.exporters.molden_export import _molden_permutation
from adndp.parsers.orca_nbo import OrcaNboParser


def _load_script_module():
    script_path = Path(__file__).resolve().parents[1] / "tools" / "pack_orca_tensors_orca_order.py"
    spec = importlib.util.spec_from_file_location("pack_orca_tensors_orca_order", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load script module from {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reorder_projected_molden_to_orca_ao_order_restores_native_order():
    module = _load_script_module()
    out_path = Path(__file__).resolve().parent / "data" / "orca_closed_shell.out"
    parsed_job = OrcaNboParser.parse(out_path)
    permutation = _molden_permutation(parsed_job.basis)

    native = np.arange(parsed_job.basis.n_basis * 2, dtype=float).reshape(parsed_job.basis.n_basis, 2)
    molden_ordered = native[np.asarray(permutation, dtype=int), :]

    restored, reported_perm, inverse_perm = module.reorder_projected_molden_to_orca_ao_order(molden_ordered, out_path)

    assert np.array_equal(restored, native)
    assert reported_perm == permutation
    assert np.array_equal(np.asarray(inverse_perm, dtype=int), np.argsort(np.asarray(permutation, dtype=int)))
