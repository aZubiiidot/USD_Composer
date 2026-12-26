"""Compatibility re-export shim for the split viewport modules."""

from usd_composer.ui.viewport.viewport_widget import GLViewportWidget
from usd_composer.ui.viewport.display_panel import ViewportDisplayPanel
from usd_composer.ui.viewport.hud_theme import (
    VerticalShowButton,
    _GridTextTextureCache,
    _ensure_dm_sans_font,
    _get_dm_sans_font,
)

HydraViewport = GLViewportWidget

__all__ = [
    "GLViewportWidget",
    "HydraViewport",
    "ViewportDisplayPanel",
    "VerticalShowButton",
    "_GridTextTextureCache",
    "_ensure_dm_sans_font",
    "_get_dm_sans_font",
]
