"""Platform-specific runtime preparation for the desktop applications."""

from __future__ import annotations

import os
from pathlib import Path


def configure_graphics_environment() -> None:
    """Select a PyOpenGL-compatible Qt backend under WSL.

    WSLg can expose Qt through Wayland or X11, while PyOpenGL's Linux default
    is GLX. Keeping both libraries on XCB/GLX avoids a valid Qt window paired
    with an unusable OpenGL context. Explicit user settings always win.
    """
    if not _running_under_wsl():
        return
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
    os.environ.setdefault("QT_XCB_GL_INTEGRATION", "xcb_glx")
    os.environ.setdefault("QT_OPENGL", "desktop")
    os.environ.setdefault("PYOPENGL_PLATFORM", "glx")


def _running_under_wsl() -> bool:
    if os.environ.get("WSL_INTEROP") or os.environ.get("WSL_DISTRO_NAME"):
        return True
    try:
        release = Path("/proc/sys/kernel/osrelease").read_text(encoding="utf-8")
    except OSError:
        return False
    return "microsoft" in release.lower()
