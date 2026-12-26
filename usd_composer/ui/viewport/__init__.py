"""Viewport UI package for USD Composer."""

from usd_composer.ui.viewport.viewport_widget import GLViewportWidget
from usd_composer.ui.viewport.display_panel import ViewportDisplayPanel

HydraViewport = GLViewportWidget

__all__ = [
    "GLViewportWidget",
    "HydraViewport",
    "ViewportDisplayPanel",
]
