"""Phase 4A tests: Houdini-style TimelineRulerWidget and TransportBar integration."""
from __future__ import annotations

import sys
import unittest

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QImage, QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication

from usd_composer.ui.timeline.ruler import TimelineRulerWidget
from usd_composer.ui.timeline.transport_bar import TransportBar


class TestTimelineRulerAndUI(unittest.TestCase):
    _app = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication(sys.argv)

    def test_adaptive_tick_steps_across_ranges(self):
        major_short, minor_short = TimelineRulerWidget.compute_tick_steps(1.0, 50.0, 800.0)
        self.assertIn(major_short, (1, 2, 5, 10))
        self.assertGreaterEqual(minor_short, 1)

        major_med, minor_med = TimelineRulerWidget.compute_tick_steps(1.0, 240.0, 800.0)
        self.assertIn(major_med, (10, 20, 25, 50))
        self.assertGreaterEqual(minor_med, 2)

        major_long, _ = TimelineRulerWidget.compute_tick_steps(1.0, 5000.0, 600.0)
        self.assertGreaterEqual(major_long, 200)
        self.assertGreater(major_long, major_med)
        self.assertGreater(major_med, major_short)

    def test_ruler_mouse_scrubbing_and_shift_fine_scrub(self):
        ruler = TimelineRulerWidget(start_frame=1.0, end_frame=100.0, current_frame=1.0)
        ruler.resize(624, 38)
        emitted: list[float] = []
        ruler.frame_changed.connect(emitted.append)

        mid_x = ruler.frame_to_x(50.0)
        press_ev = QMouseEvent(
            QMouseEvent.MouseButtonPress,
            QPointF(mid_x, 18.0),
            QPointF(mid_x, 18.0),
            Qt.LeftButton,
            Qt.LeftButton,
            Qt.NoModifier,
        )
        ruler.mousePressEvent(press_ev)
        self.assertGreaterEqual(ruler.current_frame, 48.0)
        self.assertLessEqual(ruler.current_frame, 52.0)
        self.assertTrue(emitted)
        self.assertEqual(emitted[-1], ruler.current_frame)

        rel_ev = QMouseEvent(
            QMouseEvent.MouseButtonRelease,
            QPointF(mid_x, 18.0),
            QPointF(mid_x, 18.0),
            Qt.LeftButton,
            Qt.NoButton,
            Qt.NoModifier,
        )
        ruler.mouseReleaseEvent(rel_ev)

        before = ruler.current_frame
        wheel_ev = QWheelEvent(
            QPointF(mid_x, 18.0),
            QPointF(mid_x, 18.0),
            QPointF(0, 0).toPoint(),
            QPointF(0, 120).toPoint(),
            Qt.NoButton,
            Qt.ShiftModifier,
            Qt.ScrollUpdate,
            False,
        )
        ruler.wheelEvent(wheel_ev)
        self.assertAlmostEqual(ruler.current_frame - before, 0.1, places=4)

    def test_transport_bar_sync_and_hidpi_paint(self):
        tb = TransportBar()
        tb.resize(900, 42)
        self.assertEqual(tb.height(), 42)
        self.assertIs(tb.slider, tb.ruler)

        frames: list[float] = []
        tb.frame_changed.connect(frames.append)

        tb.set_frame(42.0)
        self.assertEqual(tb.ruler.current_frame, 42.0)
        self.assertEqual(tb.frame_spin.value(), 42.0)
        self.assertEqual(frames[-1], 42.0)

        tb.start_spin.setValue(10)
        tb.end_spin.setValue(120)
        tb._on_range_changed()
        self.assertEqual(tb.ruler.start_frame, 10.0)
        self.assertEqual(tb.ruler.end_frame, 120.0)

        img = QImage(1800, 84, QImage.Format_ARGB32_Premultiplied)
        img.setDevicePixelRatio(2.0)
        img.fill(Qt.transparent)
        tb.ruler.resize(800, 38)
        tb.ruler.render(img)
        self.assertFalse(img.isNull())


if __name__ == "__main__":
    unittest.main()
