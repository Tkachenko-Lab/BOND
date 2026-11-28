"""Build and export two bonding pairs from the bundled ORCA example."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from adndp.api import analyze_path, orthogonalize_bundle
from adndp.config.defaults import default_analysis_config
from adndp.services.active_space_export import (
    export_active_space_bundle,
    export_active_space_mkl,
)
from adndp.services.active_space_io import load_active_space_run


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/formaldehyde"))
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1] / "tests/data/orca_closed_shell.out"
    bundle = analyze_path(source, default_analysis_config(output_dir=str(args.output_dir)))
    indices = [
        i for i, bond in enumerate(bundle.results)
        if len(bond.centers) == 2 and bond.metadata.get("localization_class") == "valence"
    ][:2]
    result = orthogonalize_bundle(bundle, indices)
    channel = result.channels[0]
    active = channel.bonding_orbitals + channel.antibonding_orbitals
    if len(channel.bonding_orbitals) != 2 or len(channel.antibonding_orbitals) != 2:
        raise RuntimeError("Expected two occupied and two virtual active orbitals.")
    coefficients = np.column_stack([orbital.nao_coefficients for orbital in active])
    np.testing.assert_allclose(coefficients.T @ coefficients, np.eye(4), atol=1e-10)
    run = load_active_space_run(args.output_dir)
    export_active_space_bundle(
        args.output_dir / "active_space_orbitals.json", run, result,
        selected_result_indices=indices,
    )
    export_active_space_mkl(args.output_dir / "projected_orbitals.mkl", run, result)
    for orbital in active:
        print(orbital.label, orbital.centers, f"{orbital.occupation:.6f}")


if __name__ == "__main__":
    main()
