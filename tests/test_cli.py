"""Tests for CLI wiring."""

from __future__ import annotations

from pathlib import Path
import tomllib

from adndp.cli import build_parser, main



def test_cli_parser_accepts_gui_command():
    parser = build_parser()
    args = parser.parse_args(["gui"])

    assert args.command == "gui"
    assert args.input_path is None


def test_cli_parser_accepts_active_space_command():
    parser = build_parser()
    args = parser.parse_args(["active-space"])

    assert args.command == "active-space"
    assert args.run_path is None


def test_pyproject_declares_active_space_gui_script():
    pyproject_path = Path(__file__).resolve().parents[1] / 'pyproject.toml'
    payload = tomllib.loads(pyproject_path.read_text(encoding='utf-8'))

    assert payload["project"]["name"] == "adndp-toolkit"
    assert payload["project"]["scripts"]["adndp-gui"] == "adndp.gui.app:main"
    assert payload["project"]["scripts"]["active-space-gui"] == "adndp.gui.active_space_app:main"


def test_cli_main_reports_missing_nbo_reason(capsys, orca_missing_nbo_path, tmp_path: Path):
    exit_code = main([
        "analyze",
        str(orca_missing_nbo_path),
        "--output-dir",
        str(tmp_path / "cli_missing_nbo"),
    ])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Status: unsupported" in captured.out
    assert "NBO status:" in captured.out
    assert "NBOEXE" in captured.out
