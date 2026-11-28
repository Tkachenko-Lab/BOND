"""Command line entry point for the AdNDP framework."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from adndp.api import analyze_path, detect_backend
from adndp.config.models import AnalysisConfig
from adndp.core.enums import RunMode, SearchMode
from adndp.parsers.base import ParseError



def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser shared by the installed entry point."""
    parser = argparse.ArgumentParser(prog="adndp", description="AdNDP Toolkit")
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze_parser = subparsers.add_parser("analyze", help="Analyze a single output file")
    analyze_parser.add_argument("input_path", help="Path to a Gaussian, ORCA, or Q-Chem NBO output file")
    analyze_parser.add_argument("--output-dir", help="Directory for run outputs")
    analyze_parser.add_argument(
        "--run-mode",
        choices=[mode.value for mode in RunMode],
        default=RunMode.RESEARCH.value,
        help="Execution mode for the run",
    )
    analyze_parser.add_argument(
        "--search-mode",
        choices=[mode.value for mode in SearchMode],
        default=SearchMode.LD.value,
        help="Search strategy to request from the engine",
    )
    analyze_parser.add_argument(
        "--max-centers",
        type=int,
        help="Maximum number of atomic centers to include in candidate searches",
    )
    analyze_parser.add_argument(
        "--degeneracy-tolerance",
        type=float,
        default=1e-3,
        help="Maximum ON separation used for near-degeneracy warnings (default: 1e-3)",
    )
    analyze_parser.add_argument(
        "--symmetry-adapt-degenerate",
        action="store_true",
        help="Rotate supported planar two-orbital near-degenerate groups into even/odd parity",
    )

    detect_parser = subparsers.add_parser("detect", help="Detect the backend for an input file")
    detect_parser.add_argument("input_path", help="Path to a Gaussian, ORCA, or Q-Chem NBO output file")

    gui_parser = subparsers.add_parser("gui", help="Launch the desktop GUI")
    gui_parser.add_argument("input_path", nargs="?", help="Optional file to load on startup")

    active_space_parser = subparsers.add_parser("active-space", help="Launch the active-space builder GUI")
    active_space_parser.add_argument("run_path", nargs="?", help="Optional workflow.json, results.json, or run folder to load on startup")

    return parser



def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch a CLI command and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "detect":
        backend = detect_backend(args.input_path)
        print(backend.value)
        return 0

    if args.command == "gui":
        from adndp.gui.app import main as gui_main

        gui_args = [args.input_path] if args.input_path else []
        return gui_main(gui_args)

    if args.command == "active-space":
        from adndp.gui.active_space_app import main as active_space_main

        active_args = [args.run_path] if args.run_path else []
        return active_space_main(active_args)

    config = AnalysisConfig(
        search_mode=SearchMode(args.search_mode),
        run_mode=RunMode(args.run_mode),
        max_centers=args.max_centers,
        degeneracy_tolerance=args.degeneracy_tolerance,
        symmetry_adapt_degenerate=args.symmetry_adapt_degenerate,
        output_dir=args.output_dir,
    )
    try:
        bundle = analyze_path(Path(args.input_path), config)
    except (ParseError, OSError) as exc:
        print(f"Analysis failed: {exc}", file=sys.stderr)
        return 1

    print(f"Backend: {bundle.parsed_job.backend.value}")
    print(f"Status: {bundle.summary.get('status', 'unknown')}")
    print(f"Engine stage: {bundle.summary.get('engine_stage', 'unknown')}")
    print(f"Accepted orbitals: {bundle.summary.get('accepted_orbitals', 0)}")
    print(f"Core orbitals: {bundle.summary.get('core_orbitals', 0)}")
    print(f"Valence orbitals: {bundle.summary.get('valence_orbitals', 0)}")
    missing_nbo_reason = bundle.summary.get("missing_nbo_reason") or bundle.parsed_job.metadata.get("missing_nbo_reason")
    if missing_nbo_reason:
        print(f"NBO status: {missing_nbo_reason}")
    output_dir = bundle.artifacts.get("output_dir", "<not written>")
    print(f"Output directory: {output_dir}")
    return 0 if bundle.summary.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
