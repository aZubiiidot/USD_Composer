import os
import shutil
import tempfile
import unittest
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt, QPoint, QEvent, QCoreApplication
from PySide6.QtGui import QMouseEvent, QKeyEvent, QFocusEvent

from usd_composer.nodes.base import NodeRegistry
from usd_composer.ui.main_window import ComposerMainWindow

_PREFS_TMPDIR = None
_ORIG_PREFS_ENV = None


def setUpModule():
    global _PREFS_TMPDIR, _ORIG_PREFS_ENV
    from usd_composer.core.preferences import PreferencesManager, _default_project_prefs_path

    _ORIG_PREFS_ENV = os.environ.get("USD_COMPOSER_PREFS_PATH")
    _PREFS_TMPDIR = tempfile.TemporaryDirectory()
    tmp_prefs = os.path.join(_PREFS_TMPDIR.name, "preferences.json")
    live_prefs = _default_project_prefs_path()
    if os.path.isfile(live_prefs):
        shutil.copy2(live_prefs, tmp_prefs)
    os.environ["USD_COMPOSER_PREFS_PATH"] = tmp_prefs
    PreferencesManager._instance = None


def tearDownModule():
    from usd_composer.core.preferences import PreferencesManager

    if _ORIG_PREFS_ENV is None:
        os.environ.pop("USD_COMPOSER_PREFS_PATH", None)
    else:
        os.environ["USD_COMPOSER_PREFS_PATH"] = _ORIG_PREFS_ENV
    PreferencesManager._instance = None
    if _PREFS_TMPDIR is not None:
        _PREFS_TMPDIR.cleanup()


class TestPhase3NodeEditorAndParams(unittest.TestCase):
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

    def test_multi_bypass_click_toggles_all_selected(self):
        n1 = NodeRegistry.create("cube", name="c1")
        n2 = NodeRegistry.create("cube", name="c2")
        n3 = NodeRegistry.create("sphere", name="s1")
        for n in (n1, n2, n3):
            self.win.graph.add_node(n)
        self.win.shared_node_scene.node_items[n1.id].setPos(0, 0)
        self.win.shared_node_scene.node_items[n2.id].setPos(0, 100)
        self.win.shared_node_scene.node_items[n3.id].setPos(0, 200)
        self.app.processEvents()

        it1 = self.win.shared_node_scene.node_items[n1.id]
        it2 = self.win.shared_node_scene.node_items[n2.id]
        it3 = self.win.shared_node_scene.node_items[n3.id]
        it1.setSelected(True)
        it2.setSelected(True)
        it3.setSelected(False)

        # Click bypass on it1 -> both n1 and n2 bypass ON, n3 unaffected
        evt = QMouseEvent(
            QEvent.MouseButtonPress,
            it1.bypass_flag_rect.center(),
            Qt.LeftButton,
            Qt.LeftButton,
            Qt.NoModifier,
        )
        # QGraphicsItem expects QGraphicsSceneMouseEvent; emulate via scene rect click helper or bypass call
        it1._bypass_flag_hovered = True
        class _FakeSceneEvt:
            def __init__(self, p):
                self._p = p
            def pos(self):
                return self._p
            def accept(self):
                pass
        it1.mousePressEvent(_FakeSceneEvt(it1.bypass_flag_rect.center()))
        self.assertTrue(n1.bypass_flag)
        self.assertTrue(n2.bypass_flag)
        self.assertFalse(n3.bypass_flag)

        # Click bypass again -> both OFF
        it2._bypass_flag_hovered = True
        it2.mousePressEvent(_FakeSceneEvt(it2.bypass_flag_rect.center()))
        self.assertFalse(n1.bypass_flag)
        self.assertFalse(n2.bypass_flag)

        # Undo restores ON
        self.win.undo_stack.undo()
        self.assertTrue(n1.bypass_flag)
        self.assertTrue(n2.bypass_flag)

    def test_rename_enter_clears_focus_and_blinking_cursor(self):
        c1 = NodeRegistry.create("cube", name="cube_old")
        self.win.graph.add_node(c1)
        self.app.processEvents()
        it = self.win.shared_node_scene.node_items[c1.id]
        nw = it.name_edit_widget

        nw.setFocus()
        self.app.processEvents()
        self.assertFalse(nw.isReadOnly())
        nw.setText("cube_new")
        nw.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Return, Qt.NoModifier))
        self.app.processEvents()

        self.assertEqual(c1.name, "cube_new")
        self.assertTrue(nw.isReadOnly())
        self.assertFalse(nw.hasFocus())
        self.assertIsNone(self.win.shared_node_scene.focusItem())

    def test_drag_unselected_node_does_not_load_params(self):
        c1 = NodeRegistry.create("cube", name="c1")
        c2 = NodeRegistry.create("sphere", name="s2")
        self.win.graph.add_node(c1)
        self.win.graph.add_node(c2)
        self.win.shared_node_scene.node_items[c1.id].setPos(0, 0)
        self.win.shared_node_scene.node_items[c2.id].setPos(200, 0)
        self.app.processEvents()

        view = self.win.node_view
        view.fitInView(-50, -50, 400, 200, Qt.KeepAspectRatio)
        self.app.processEvents()

        # Select c1 directly
        self.win._on_node_selected(c1.id)
        self.assertEqual(self.win.param_panel.current_node, c1)

        # Press, drag >10px, and release on unselected c2
        it2 = self.win.shared_node_scene.node_items[c2.id]
        center_vp = view.mapFromScene(it2.scenePos() + it2.boundingRect().center())
        view.mousePressEvent(QMouseEvent(QEvent.MouseButtonPress, center_vp, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
        view.mouseMoveEvent(QMouseEvent(QEvent.MouseMove, center_vp + QPoint(30, 20), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
        view.mouseReleaseEvent(QMouseEvent(QEvent.MouseButtonRelease, center_vp + QPoint(30, 20), Qt.LeftButton, Qt.NoButton, Qt.NoModifier))
        self.app.processEvents()

        # Parameter panel must STILL hold c1, and c2 must have moved!
        self.assertEqual(self.win.param_panel.current_node, c1)
        self.assertFalse(it2.isSelected())
        self.assertGreater(abs(c2.pos_x - 200), 1.0)

        # Direct clean click on c2 (<4px move) selects and loads c2!
        new_center_vp = view.mapFromScene(it2.scenePos() + it2.boundingRect().center())
        view.mousePressEvent(QMouseEvent(QEvent.MouseButtonPress, new_center_vp, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
        view.mouseReleaseEvent(QMouseEvent(QEvent.MouseButtonRelease, new_center_vp, Qt.LeftButton, Qt.NoButton, Qt.NoModifier))
        self.app.processEvents()
        self.assertEqual(self.win.param_panel.current_node, c2)

    def test_delete_node_display_flag_returns_to_input_or_history(self):
        c1 = NodeRegistry.create("cube", name="c1")
        xf1 = NodeRegistry.create("transform", name="xf1")
        c_other = NodeRegistry.create("sphere", name="s_hist")
        for n in (c_other, c1, xf1):
            self.win.graph.add_node(n)
        self.win.graph.connect(c1.id, "output", xf1.id, "input")

        # 1. Delete xf1 (display node) -> returns to connected input c1!
        self.win.graph.set_display_node(c_other.id)
        self.win.graph.set_display_node(xf1.id)
        from usd_composer.core.undo import DeleteNodesCommand
        self.win.undo_stack.push(DeleteNodesCommand(self.win.graph, [xf1]))
        self.assertEqual(self.win.graph.display_node_id, c1.id)

        # Undo restores display to xf1
        self.win.undo_stack.undo()
        self.assertEqual(self.win.graph.display_node_id, xf1.id)

        # 2. Switch display to c_other (no inputs), then delete c_other -> falls back to history (xf1)
        self.win.graph.set_display_node(xf1.id)
        self.win.graph.set_display_node(c_other.id)
        self.win.undo_stack.push(DeleteNodesCommand(self.win.graph, [c_other]))
        self.assertEqual(self.win.graph.display_node_id, xf1.id)

    def test_multiselect_param_panel_only_syncs_edited_param_and_reuses_widgets(self):
        t1 = NodeRegistry.create("transform", name="t1")
        t2 = NodeRegistry.create("transform", name="t2")
        t1.set_param_value("uniform_scale", 2.5)
        t2.set_param_value("uniform_scale", 1.0)
        t1.set_param_value("translate", [0.0, 0.0, 0.0])
        t2.set_param_value("translate", [5.0, 0.0, 0.0])
        self.win.graph.add_node(t1)
        self.win.graph.add_node(t2)

        panel = self.win.param_panel
        panel.set_node(t1)
        w_scale_before = panel.param_widgets["uniform_scale"]

        # Select both (t2 active): same-type widget is reused, focusOut does NOT stomp t1.uniform_scale!
        panel.set_node(t2, selected_nodes=[t1, t2])
        self.assertIs(panel.param_widgets["uniform_scale"], w_scale_before)

        # Simulate focusIn then unchanged focusOut on uniform_scale -> t1 stays 2.5!
        w_scale_before.focusInEvent(QFocusEvent(QEvent.FocusIn))
        w_scale_before.focusOutEvent(QFocusEvent(QEvent.FocusOut))
        self.assertEqual(t1.parameters["uniform_scale"].value, 2.5)

        # Edit ONLY translate -> t1 receives [5.0, 9.0, 0.0] while t1.uniform_scale STILL stays 2.5!
        panel._update_param(t2.parameters["translate"], [5.0, 9.0, 0.0])
        self.assertEqual(t1.parameters["translate"].value, [5.0, 9.0, 0.0])
        self.assertEqual(t1.parameters["uniform_scale"].value, 2.5)


if __name__ == "__main__":
    unittest.main()
