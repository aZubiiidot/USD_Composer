"""Custom Houdini Solaris / Nuke style timeline ruler widget."""
from __future__ import annotations

import math
from typing import Tuple

from PySide6.QtCore import Qt, Signal, QRectF, QPointF
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPolygonF,
    QWheelEvent,
)
from PySide6.QtWidgets import QWidget

from usd_composer.ui.viewport.hud_theme import _get_dm_sans_font


class TimelineRulerWidget(QWidget):
    """Adaptive tick-marked timeline scrubber with Houdini/Nuke styling."""

    frame_changed = Signal(float)
    valueChanged = Signal(float)

    _PAD_X = 12.0

    def __init__(
        self,
        start_frame: float = 1.0,
        end_frame: float = 240.0,
        current_frame: float = 1.0,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._start_frame = float(start_frame)
        self._end_frame = max(float(end_frame), self._start_frame + 1.0)
        self._current_frame = self._clamp_frame(float(current_frame))
        self._hover_frame: float | None = None
        self._scrubbing = False
        self._drag_start_x = 0.0
        self._drag_start_frame = self._current_frame

        self.setMinimumHeight(34)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setCursor(Qt.PointingHandCursor)

    # ------------------------------------------------------------------
    # Public API & QSlider-compatible shims
    # ------------------------------------------------------------------
    @property
    def start_frame(self) -> float:
        return self._start_frame

    @property
    def end_frame(self) -> float:
        return self._end_frame

    @property
    def current_frame(self) -> float:
        return self._current_frame

    def set_range(self, start_frame: float, end_frame: float) -> None:
        s = float(start_frame)
        e = float(end_frame)
        if e <= s:
            e = s + 1.0
        self._start_frame = s
        self._end_frame = e
        self._current_frame = self._clamp_frame(self._current_frame)
        self.update()

    def setRange(self, minimum: float, maximum: float) -> None:
        self.set_range(minimum, maximum)

    def set_frame(self, frame: float) -> None:
        clamped = self._clamp_frame(float(frame))
        if abs(clamped - self._current_frame) > 1e-6:
            self._current_frame = clamped
            self.update()

    def setValue(self, value: float) -> None:
        self.set_frame(value)

    def value(self) -> float:
        return self._current_frame

    # ------------------------------------------------------------------
    # Coordinate & Adaptive Tick Math
    # ------------------------------------------------------------------
    def _clamp_frame(self, frame: float) -> float:
        return max(self._start_frame, min(self._end_frame, frame))

    def _track_span(self) -> Tuple[float, float]:
        left = self._PAD_X
        right = max(left + 1.0, float(self.width()) - self._PAD_X)
        return left, right

    def frame_to_x(self, frame: float) -> float:
        left, right = self._track_span()
        span = max(1e-6, self._end_frame - self._start_frame)
        t = (frame - self._start_frame) / span
        return left + t * (right - left)

    def x_to_frame(self, x: float) -> float:
        left, right = self._track_span()
        width = max(1.0, right - left)
        t = (x - left) / width
        raw = self._start_frame + t * (self._end_frame - self._start_frame)
        return self._clamp_frame(raw)

    @staticmethod
    def compute_tick_steps(
        start_frame: float,
        end_frame: float,
        pixel_width: float,
        min_label_px: float = 42.0,
    ) -> Tuple[int, int]:
        """Return (major_step, minor_subdivisions) using 10^k * {1, 2, 5}."""
        frame_span = max(1.0, end_frame - start_frame)
        usable_px = max(40.0, pixel_width - 2.0 * TimelineRulerWidget._PAD_X)
        max_ticks = max(2.0, usable_px / max(24.0, min_label_px))
        min_step = frame_span / max_ticks

        exp = math.floor(math.log10(max(1e-6, min_step)))
        base = 10.0 ** exp
        for mult in (1.0, 2.0, 5.0, 10.0):
            cand = base * mult
            if cand >= min_step:
                major = max(1, int(round(cand)))
                break
        else:
            major = max(1, int(round(base * 10.0)))

        if major == 1:
            minor = 1
        elif major % 5 == 0:
            minor = 5
        elif major % 2 == 0:
            minor = 4 if major >= 4 else 2
        else:
            minor = 5
        return major, minor

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------
    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.TextAntialiasing, True)

        w = float(self.width())
        h = float(self.height())
        left, right = self._track_span()
        track_y = h - 11.0
        track_h = 5.0

        # Background groove
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#191b1f"))
        painter.drawRoundedRect(QRectF(left, track_y, right - left, track_h), 2.5, 2.5)

        # Active range highlight up to playhead
        play_x = self.frame_to_x(self._current_frame)
        if play_x > left:
            painter.setBrush(QColor(229, 126, 37, 150))
            painter.drawRoundedRect(
                QRectF(left, track_y, max(2.0, play_x - left), track_h),
                2.5,
                2.5,
            )

        # Adaptive ticks + QFontMetrics overlap guard
        font = _get_dm_sans_font(8.5, QFont.Medium)
        painter.setFont(font)
        fm = QFontMetrics(font)
        max_lbl = max(
            fm.horizontalAdvance(str(int(round(self._start_frame)))),
            fm.horizontalAdvance(str(int(round(self._end_frame)))),
        )
        min_label_px = float(max(36, max_lbl + 18))
        major_step, minor_div = self.compute_tick_steps(
            self._start_frame, self._end_frame, w, min_label_px=min_label_px
        )

        minor_step = major_step / float(max(1, minor_div))
        first_major = math.floor(self._start_frame / major_step) * major_step

        minor_pen = QPen(QColor("#3c4048"), 1.0)
        major_pen = QPen(QColor("#6a717e"), 1.0)
        text_pen = QPen(QColor("#8c93a0"), 1.0)

        # Minor ticks
        if minor_div > 1:
            painter.setPen(minor_pen)
            t_frame = first_major
            while t_frame <= self._end_frame + 1e-4:
                if t_frame >= self._start_frame - 1e-4:
                    tx = self.frame_to_x(t_frame)
                    painter.drawLine(QPointF(tx, track_y - 4.0), QPointF(tx, track_y))
                t_frame += minor_step

        # Major ticks & labels
        last_label_right = -1e9
        t_frame = first_major
        while t_frame <= self._end_frame + 1e-4:
            if t_frame >= self._start_frame - 1e-4:
                tx = self.frame_to_x(t_frame)
                painter.setPen(major_pen)
                painter.drawLine(QPointF(tx, track_y - 8.0), QPointF(tx, track_y + 1.0))

                lbl = str(int(round(t_frame)))
                tw = fm.horizontalAdvance(lbl)
                lx = tx - tw * 0.5
                if lx >= last_label_right + 6.0 and lx >= 2.0 and lx + tw <= w - 2.0:
                    painter.setPen(text_pen)
                    painter.drawText(QPointF(lx, track_y - 10.0), lbl)
                    last_label_right = lx + tw
            t_frame += major_step

        # Hover ghost marker
        if self._hover_frame is not None and not self._scrubbing:
            hx = self.frame_to_x(self._hover_frame)
            painter.setPen(QPen(QColor(255, 255, 255, 70), 1.0))
            painter.drawLine(QPointF(hx, 3.0), QPointF(hx, h - 2.0))

        # Orange playhead needle + top cap + frame readout badge
        orange = QColor("#e57e25")
        painter.setPen(QPen(orange, 1.8))
        painter.drawLine(QPointF(play_x, 4.0), QPointF(play_x, h - 2.0))

        cap = QPolygonF(
            [
                QPointF(play_x - 5.0, 2.0),
                QPointF(play_x + 5.0, 2.0),
                QPointF(play_x + 5.0, 7.0),
                QPointF(play_x, 12.0),
                QPointF(play_x - 5.0, 7.0),
            ]
        )
        painter.setPen(Qt.NoPen)
        painter.setBrush(orange)
        painter.drawPolygon(cap)

        # Numeric readout pill beside playhead
        if abs(self._current_frame - round(self._current_frame)) < 0.05:
            readout = str(int(round(self._current_frame)))
        else:
            readout = f"{self._current_frame:.1f}"
        read_font = _get_dm_sans_font(8.5, QFont.Bold)
        painter.setFont(read_font)
        rfm = QFontMetrics(read_font)
        rw = rfm.horizontalAdvance(readout) + 10.0
        rh = 14.0
        rx = play_x + 7.0
        if rx + rw > w - 2.0:
            rx = play_x - rw - 7.0
        ry = 1.5
        painter.setBrush(QColor(229, 126, 37, 230))
        painter.drawRoundedRect(QRectF(rx, ry, rw, rh), 3.0, 3.0)
        painter.setPen(QColor("#111317"))
        painter.drawText(QRectF(rx, ry, rw, rh), Qt.AlignCenter, readout)

        painter.end()

    # ------------------------------------------------------------------
    # Mouse & Wheel Interaction
    # ------------------------------------------------------------------
    def _emit_scrub(self, frame: float) -> None:
        clamped = self._clamp_frame(frame)
        if abs(clamped - self._current_frame) > 1e-6:
            self._current_frame = clamped
            self.update()
            self.frame_changed.emit(self._current_frame)
            self.valueChanged.emit(self._current_frame)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            self._scrubbing = True
            self._drag_start_x = float(event.position().x())
            if event.modifiers() & Qt.ShiftModifier:
                self._drag_start_frame = self._current_frame
            else:
                target = round(self.x_to_frame(self._drag_start_x))
                self._drag_start_frame = float(target)
                self._emit_scrub(target)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        px = float(event.position().x())
        self._hover_frame = self.x_to_frame(px)
        if self._scrubbing:
            if event.modifiers() & Qt.ShiftModifier:
                left, right = self._track_span()
                width = max(1.0, right - left)
                dx = px - self._drag_start_x
                span = self._end_frame - self._start_frame
                fine_delta = (dx / width) * span * 0.1
                snapped = round((self._drag_start_frame + fine_delta) * 10.0) / 10.0
                self._emit_scrub(snapped)
            else:
                target = float(round(self.x_to_frame(px)))
                self._emit_scrub(target)
            event.accept()
            return
        self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton and self._scrubbing:
            self._scrubbing = False
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover_frame = None
        self.update()
        super().leaveEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta_y = event.angleDelta().y()
        if delta_y == 0:
            super().wheelEvent(event)
            return
        step = 0.1 if (event.modifiers() & Qt.ShiftModifier) else 1.0
        direction = 1.0 if delta_y > 0 else -1.0
        new_frame = self._current_frame + direction * step
        if step < 1.0:
            new_frame = round(new_frame * 10.0) / 10.0
        else:
            new_frame = float(round(new_frame))
        self._emit_scrub(new_frame)
        event.accept()
