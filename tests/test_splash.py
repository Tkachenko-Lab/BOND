"""Tests for the packaged BOND startup splash."""

from __future__ import annotations

from pathlib import Path
import tomllib

from PySide6.QtGui import QColor, QPixmap

from adndp.gui import splash as splash_module
from adndp.gui.splash import create_startup_splash, set_application_icon


def test_splash_asset_is_packaged_by_setuptools():
    root = Path(__file__).resolve().parents[1]
    payload = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))

    assert payload["tool"]["setuptools"]["package-data"]["adndp.gui"] == ["assets/*.png"]
    assert (root / "src" / "adndp" / "gui" / "assets" / "bond_splash.png").is_file()


def test_splash_image_loads(qapp):
    splash = create_startup_splash(qapp)

    assert splash is not None
    assert not splash.pixmap().isNull()
    assert splash.pixmap().width() <= 620
    assert splash.pixmap().height() <= 420
    corner = splash.pixmap().toImage().pixelColor(0, 0)
    interior = splash.pixmap().toImage().pixelColor(1, splash.pixmap().height() // 2)
    border = splash.pixmap().toImage().pixelColor(splash.pixmap().width() // 2, 1)
    assert corner.alpha() == 0
    assert interior.alpha() == 255
    assert max(border.red(), border.green(), border.blue()) <= 10
    assert splash_module._SPLASH_DURATION_MS == 1000
    splash.close()


def test_splash_frame_adds_white_padding_around_artwork(qapp):
    artwork = QPixmap(40, 20)
    artwork.fill(QColor("#d00000"))

    framed = splash_module._frame_splash_pixmap(artwork)
    padding = splash_module._SPLASH_PADDING
    image = framed.toImage()

    assert framed.width() == artwork.width() + 2 * padding
    assert framed.height() == artwork.height() + 2 * padding
    padding_pixel = image.pixelColor(padding // 2, framed.height() // 2)
    artwork_pixel = image.pixelColor(padding + 1, framed.height() // 2)
    assert (padding_pixel.red(), padding_pixel.green(), padding_pixel.blue()) == (255, 255, 255)
    assert artwork_pixel.red() > 180
    assert artwork_pixel.green() < 30
    assert artwork_pixel.blue() < 30


def test_application_icon_uses_packaged_logo(qapp):
    icon = set_application_icon(qapp)

    assert not icon.isNull()
    assert not qapp.windowIcon().isNull()
