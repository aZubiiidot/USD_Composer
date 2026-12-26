"""HUD theme helpers, font loading, VerticalShowButton, and grid text texture cache."""

from __future__ import annotations
from typing import Optional, Tuple
import OpenGL
OpenGL.ERROR_CHECKING = False
from OpenGL import GL
from PySide6.QtWidgets import QPushButton
from PySide6.QtCore import QRectF, Qt, QSize
from PySide6.QtGui import QPainter, QColor, QFont, QFontMetrics, QImage, QPaintEvent
from usd_composer.ui.icon_manager import IconManager

class VerticalShowButton(QPushButton):
    """Button rendering an SVG eye emblem + vertical text rotated 90 degrees counter-clockwise."""
    def __init__(self, text: str = "Show", parent=None):
        super().__init__(text, parent)
        self.setFixedSize(22, 62)

    def sizeHint(self) -> QSize:
        return QSize(22, 62)

    def minimumSizeHint(self) -> QSize:
        return QSize(22, 62)

    def paintEvent(self, event: QPaintEvent):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # Background
        bg_col = QColor(56, 56, 56) if self.underMouse() else QColor(36, 36, 36)
        painter.fillRect(self.rect(), bg_col)
        painter.setPen(QColor(70, 70, 70))
        painter.drawRect(0, 0, self.width() - 1, self.height() - 1)

        eye_renderer = IconManager.get_svg_renderer("viewport/show_eye.svg")
        top_pad = 0.0
        if eye_renderer is not None and eye_renderer.isValid():
            eye_renderer.render(painter, QRectF(4.0, 4.0, 14.0, 14.0))
            top_pad = 18.0

        # Draw vertical rotated text
        painter.save()
        painter.translate(0, self.height())
        painter.rotate(-90)
        painter.setPen(QColor(210, 210, 210))
        f = QFont("Segoe UI", 8, QFont.Bold)
        painter.setFont(f)
        fm = painter.fontMetrics()
        text_w = fm.horizontalAdvance(self.text())
        text_h = fm.capHeight()
        avail = max(1.0, float(self.height()) - top_pad)
        x = (avail - text_w) / 2.0
        y = (self.width() + text_h) / 2.0 - 1.0
        painter.drawText(int(round(x)), int(round(y)), self.text())
        painter.restore()

_DM_SANS_LOADED = False

def _ensure_dm_sans_font():
    global _DM_SANS_LOADED
    if _DM_SANS_LOADED:
        return
    import os
    from PySide6.QtGui import QFontDatabase
    base_dir = os.path.dirname(os.path.abspath(__file__))
    fonts_dir = os.path.normpath(os.path.join(base_dir, "..", "..", "resources", "fonts"))
    for fname in ("DMSans-Medium.ttf", "DMSans-Bold.ttf", "DMSans-Regular.ttf"):
        fp = os.path.join(fonts_dir, fname)
        if os.path.exists(fp):
            QFontDatabase.addApplicationFont(fp)
    _DM_SANS_LOADED = True

def _get_dm_sans_font(point_size: float = 10.0, weight: QFont.Weight = QFont.Medium) -> QFont:
    _ensure_dm_sans_font()
    f = QFont("DM Sans", point_size, weight)
    f.setStyleHint(QFont.SansSerif)
    return f


class _GridTextTextureCache:
    """Caches rasterized DM Sans text glyphs as OpenGL 2D textures for ultra-fast flat 3D drawing."""
    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self._textures: dict[tuple[int, str], Tuple[int, int, int]] = {}
        self._font: Optional[QFont] = None

    def clear_context(self, ctx_token: Optional[int]):
        if not ctx_token:
            return
        for k in [key for key in self._textures.keys() if isinstance(key, tuple) and key[0] == ctx_token]:
            tid, _, _ = self._textures.pop(k, (0, 0, 0))
            if tid:
                try:
                    GL.glDeleteTextures([int(tid)])
                except Exception:
                    pass

    def get_texture(self, text: str, color_rgb: Tuple[int, int, int] = (195, 200, 210)) -> Optional[Tuple[int, int, int]]:
        from usd_composer.renderer.textures import _current_gl_ctx_id
        ctx_id = _current_gl_ctx_id()
        key = (ctx_id, f"{text}_{color_rgb[0]}_{color_rgb[1]}_{color_rgb[2]}")
        if key in self._textures:
            tid = self._textures[key][0]
            try:
                if GL.glIsTexture(tid):
                    return self._textures[key]
            except Exception:
                pass
            self._textures.pop(key, None)

        if self._font is None:
            self._font = _get_dm_sans_font(44.0, QFont.Bold)

        fm = QFontMetrics(self._font)
        tw = fm.horizontalAdvance(text) + 16
        th = fm.height() + 10
        img = QImage(tw, th, QImage.Format_RGBA8888)
        img.fill(QColor(0, 0, 0, 0))

        p = QPainter(img)
        p.setFont(self._font)
        p.setRenderHint(QPainter.TextAntialiasing)
        p.setPen(QColor(color_rgb[0], color_rgb[1], color_rgb[2], 255))
        p.drawText(img.rect(), Qt.AlignCenter, text)
        p.end()

        try:
            tex_id = GL.glGenTextures(1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, tex_id)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
            GL.glTexImage2D(
                GL.GL_TEXTURE_2D,
                0,
                GL.GL_RGBA,
                tw,
                th,
                0,
                GL.GL_RGBA,
                GL.GL_UNSIGNED_BYTE,
                img.constBits().tobytes(),
            )
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            entry = (int(tex_id), tw, th)
            self._textures[key] = entry
            return entry
        except Exception:
            return None
