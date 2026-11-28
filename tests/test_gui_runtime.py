"""Tests for platform-specific GUI runtime configuration."""

from __future__ import annotations

from adndp.gui import runtime


_GRAPHICS_VARIABLES = (
    "QT_QPA_PLATFORM",
    "QT_XCB_GL_INTEGRATION",
    "QT_OPENGL",
    "PYOPENGL_PLATFORM",
)


def test_wsl_graphics_defaults_use_xcb_glx(monkeypatch):
    monkeypatch.setattr(runtime, "_running_under_wsl", lambda: True)
    for name in _GRAPHICS_VARIABLES:
        monkeypatch.delenv(name, raising=False)

    runtime.configure_graphics_environment()

    assert runtime.os.environ["QT_QPA_PLATFORM"] == "xcb"
    assert runtime.os.environ["QT_XCB_GL_INTEGRATION"] == "xcb_glx"
    assert runtime.os.environ["QT_OPENGL"] == "desktop"
    assert runtime.os.environ["PYOPENGL_PLATFORM"] == "glx"


def test_wsl_graphics_configuration_preserves_user_settings(monkeypatch):
    monkeypatch.setattr(runtime, "_running_under_wsl", lambda: True)
    monkeypatch.setenv("QT_QPA_PLATFORM", "wayland")
    monkeypatch.setenv("QT_OPENGL", "software")

    runtime.configure_graphics_environment()

    assert runtime.os.environ["QT_QPA_PLATFORM"] == "wayland"
    assert runtime.os.environ["QT_OPENGL"] == "software"


def test_non_wsl_graphics_configuration_is_unchanged(monkeypatch):
    monkeypatch.setattr(runtime, "_running_under_wsl", lambda: False)
    for name in _GRAPHICS_VARIABLES:
        monkeypatch.delenv(name, raising=False)

    runtime.configure_graphics_environment()

    assert all(name not in runtime.os.environ for name in _GRAPHICS_VARIABLES)
