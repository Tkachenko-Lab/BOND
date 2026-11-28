"""GUI entry point for the AdNDP desktop application."""

from __future__ import annotations

import sys
from typing import Sequence

from adndp.gui.runtime import configure_graphics_environment


def main(argv: Sequence[str] | None = None) -> int:
    """Launch the Qt desktop GUI if the optional dependency is installed."""
    configure_graphics_environment()
    try:
        from PySide6.QtWidgets import QApplication
    except ModuleNotFoundError:
        print(
            'PySide6 is required. From the repository run: python -m pip install -e ".[gui]"',
            file=sys.stderr,
        )
        return 1
    except ImportError as exc:
        print("PySide6 is installed, but Qt could not load in this Python environment.", file=sys.stderr)
        print(f"Details: {exc}", file=sys.stderr)
        print(
            "This is usually a Windows/Conda DLL mismatch. Try reinstalling PySide6 in the same environment, "
            "preferably with conda-forge, or launch the app from a Python where `from PySide6.QtCore import QLibraryInfo` works.",
            file=sys.stderr,
        )
        return 1

    user_args = list(argv) if argv is not None else sys.argv[1:]
    app = QApplication([sys.argv[0], *user_args])
    from adndp.gui.splash import finish_startup_splash, set_application_icon, show_startup_splash

    application_icon = set_application_icon(app)
    splash, shown_at = show_startup_splash(app)
    from adndp.gui.main_window import MainWindow

    initial_path = user_args[0] if user_args else None
    window = MainWindow(initial_path=initial_path)
    window.setWindowIcon(application_icon)
    finish_startup_splash(splash, window, shown_at)
    return app.exec()
