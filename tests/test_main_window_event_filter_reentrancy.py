"""Regression tests for MainWindow.eventFilter KeyPress forwarding re-entrancy safety."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from usd_composer.ui.main_window import ComposerMainWindow

_PREFS_TMPDIR = None
_ORIG_PREFS_ENV = None
_ORIG_LOG_ENV = None


def setUpModule():
    global _PREFS_TMPDIR, _ORIG_PREFS_ENV, _ORIG_LOG_ENV
    from usd_composer.core.preferences import PreferencesManager, _default_project_prefs_path

    _ORIG_PREFS_ENV = os.environ.get("USD_COMPOSER_PREFS_PATH")
    _ORIG_LOG_ENV = os.environ.get("USD_COMPOSER_LOG_DIR")
    _PREFS_TMPDIR = tempfile.TemporaryDirectory()
    tmp_prefs = os.path.join(_PREFS_TMPDIR.name, "preferences.json")
    live_prefs = _default_project_prefs_path()
    if os.path.isfile(live_prefs):
        shutil.copy2(live_prefs, tmp_prefs)
    os.environ["USD_COMPOSER_PREFS_PATH"] = tmp_prefs
    os.environ["USD_COMPOSER_LOG_DIR"] = os.path.join(_PREFS_TMPDIR.name, "logs")
    os.makedirs(os.environ["USD_COMPOSER_LOG_DIR"], exist_ok=True)
    PreferencesManager._instance = None


def tearDownModule():
    from usd_composer.core.preferences import PreferencesManager

    if _ORIG_PREFS_ENV is None:
        os.environ.pop("USD_COMPOSER_PREFS_PATH", None)
    else:
        os.environ["USD_COMPOSER_PREFS_PATH"] = _ORIG_PREFS_ENV
    if _ORIG_LOG_ENV is None:
        os.environ.pop("USD_COMPOSER_LOG_DIR", None)
    else:
        os.environ["USD_COMPOSER_LOG_DIR"] = _ORIG_LOG_ENV
    PreferencesManager._instance = None
    if _PREFS_TMPDIR is not None:
        _PREFS_TMPDIR.cleanup()


class TestMainWindowEventFilterReentrancy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.win = ComposerMainWindow()
        self.win.show()
        self.app.processEvents()

    def tearDown(self):
        self.win._skip_close_save_prompt = True
        self.win.close()
        self.win.deleteLater()
        self.win = None
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self.app.processEvents()

    def test_send_event_cannot_recurse_when_focus_fails_or_bounces(self):
        win = self.win
        vp = win.viewport_3d
        tree_w = win.scene_tree.tree
        nv = win.node_view
        self.assertIsNotNone(vp)
        self.assertIsNotNone(tree_w)
        self.assertIsNotNone(nv)

        ev = QKeyEvent(QEvent.KeyPress, Qt.Key_F, Qt.NoModifier)

        # 1. Exact crash.log reproduction: setFocus() does NOT change focusWidget() (still returns vp),
        #    while sendEvent triggers MainWindow.eventFilter synchronously again.
        #    Must NOT raise RecursionError and MUST forward event to target_focus (tree_w) exactly ONCE.
        forwarded = []

        def _reentrant_send(target, sent_ev):
            forwarded.append((target, sent_ev))
            # Simulate Qt app-wide eventFilter synchronous re-entry during sendEvent
            reentered_handled = win.eventFilter(target, sent_ev)
            self.assertFalse(reentered_handled)
            return True

        with patch.object(QApplication, "activeModalWidget", return_value=None), patch.object(
            QApplication, "activePopupWidget", return_value=None
        ), patch.object(QApplication, "widgetAt", return_value=tree_w), patch.object(
            QApplication, "focusWidget", return_value=vp
        ), patch.object(tree_w, "setFocus") as m_set_focus, patch.object(
            QApplication, "sendEvent", side_effect=_reentrant_send
        ):
            res = win.eventFilter(nv, ev)
            self.assertTrue(res)
            m_set_focus.assert_called_once_with(Qt.MouseFocusReason)

        self.assertEqual(len(forwarded), 1)
        self.assertIs(forwarded[0][0], tree_w)
        self.assertIs(forwarded[0][1], ev)
        self.assertFalse(win._in_event_filter_forward)

        # 2. If target_focus is watched, do not self-forward back to watched
        with patch.object(QApplication, "activeModalWidget", return_value=None), patch.object(
            QApplication, "activePopupWidget", return_value=None
        ), patch.object(QApplication, "widgetAt", return_value=tree_w), patch.object(
            QApplication, "focusWidget", return_value=vp
        ), patch.object(
            QApplication, "sendEvent", side_effect=AssertionError("Must not forward when target_focus is watched")
        ) as m_send:
            res = win.eventFilter(tree_w, ev)
            self.assertFalse(res)
            m_send.assert_not_called()

        # 3. Exception inside sendEvent still resets _in_event_filter_forward via finally
        with patch.object(QApplication, "activeModalWidget", return_value=None), patch.object(
            QApplication, "activePopupWidget", return_value=None
        ), patch.object(QApplication, "widgetAt", return_value=vp), patch.object(
            QApplication, "focusWidget", return_value=nv
        ), patch.object(QApplication, "sendEvent", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                win.eventFilter(nv, ev)
        self.assertFalse(win._in_event_filter_forward)


if __name__ == "__main__":
    unittest.main()
