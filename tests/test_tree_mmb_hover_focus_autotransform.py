"""
Tests for Tree MMB drag&drop, parameter replace-on-drop, hover-based context focus,
auto-transform node creation on viewport transform, details panel selection retention,
and Node Editor selection undo/redo.
"""

import os
import shutil
import tempfile
import unittest
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt, QPoint, QMimeData, QPointF, QCoreApplication, QEvent
from PySide6.QtGui import QMouseEvent, QDropEvent
from pxr import Usd, UsdGeom

from usd_composer.ui.main_window import ComposerMainWindow
from usd_composer.ui.parameters.expression_completer import ExpressionLineEdit
from usd_composer.nodes.base import NodeRegistry
from usd_composer.core.undo import SelectNodesCommand
from usd_composer.ui.node_editor.node_item import NodeItem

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


class TestTreeMmbHoverFocusAutoTransform(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.win = ComposerMainWindow()
        self.win.show()
        self.app.processEvents()

    def tearDown(self):
        self.win.close()
        self.win.deleteLater()
        self.win = None
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self.app.processEvents()

    def test_parameter_expression_completer_replace_on_drop(self):
        """Verify that dropping text onto ExpressionLineEdit replaces the content entirely."""
        edit = ExpressionLineEdit(default_val="/World/old_prim")
        self.assertEqual(edit.text(), "/World/old_prim")

        # Simulate drop event with new path
        mime = QMimeData()
        mime.setText("/World/new_prim")
        drop_evt = QDropEvent(
            QPointF(5, 5),
            Qt.CopyAction,
            mime,
            Qt.LeftButton,
            Qt.NoModifier,
        )
        edit.dropEvent(drop_evt)

        self.assertEqual(edit.text(), "/World/new_prim")
        self.assertEqual(edit.get_raw_value(), "/World/new_prim")

    def test_tree_collapsed_ancestor_yellow_row_highlight(self):
        """Verify that collapsed ancestors of selected prims get subtle warm yellow row tint on all columns."""
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(stage, "/Assets")
        UsdGeom.Cube.Define(stage, "/Assets/Skull")

        tree = self.win.scene_tree
        tree.set_stage(stage)

        # Collapse /Assets
        root = tree.tree.topLevelItem(0)
        assets_item = root.child(0)
        assets_item.setExpanded(False)

        # Select hidden child
        tree.select_prims(["/Assets/Skull"])

        # Check /Assets styling across columns
        bg_col0 = assets_item.background(0).color()
        bg_col1 = assets_item.background(1).color()
        fg_col0 = assets_item.foreground(0).color().name()

        self.assertEqual(fg_col0.lower(), "#f59e0b")
        # Check that background color is subtle yellow (245, 175, 25) with alpha ~55
        self.assertEqual(bg_col0.red(), 245)
        self.assertEqual(bg_col0.green(), 175)
        self.assertEqual(bg_col0.blue(), 25)
        self.assertEqual(bg_col0.alpha(), 55)
        self.assertEqual(bg_col1.alpha(), 55)

    def test_hover_focus_and_pane_enter_events(self):
        """Verify enterEvent transfers focus to major panes."""
        tree = self.win.scene_tree
        vp = self.win.viewport_3d
        node_view = None
        for inst in self.win.workspace.get_instances_by_type("node_editor"):
            w = inst.widget
            node_view = getattr(w, "stage_view", getattr(w, "view", w))
            break
        details = None
        for inst in self.win.workspace.get_instances_by_type("scene_details"):
            details = inst.widget
            break

        # Tree enterEvent
        tree.enterEvent(None)
        self.assertTrue(tree.tree.hasFocus())

        # Viewport enterEvent
        vp.enterEvent(None)
        self.assertTrue(vp.hasFocus())

        # Node view enterEvent
        if node_view:
            node_view.enterEvent(None)
            self.assertTrue(node_view.hasFocus())

        # Details enterEvent (if visible in current workspace tab layout)
        if details and details.isVisible():
            details.enterEvent(None)
            self.assertTrue(details.summary_table.hasFocus())

    def test_auto_create_transform_node_on_reference_prim_transform(self):
        """Verify auto-creating a TransformNode downstream of the view flag when transforming a prim with no transform options."""
        # 1. Add Reference node
        ref_node = NodeRegistry.create("reference", name="ref1")
        ref_node.set_param_value("prim_path", "/World/Skull")
        self.win.graph.add_node(ref_node)
        self.win.graph.set_display_node(ref_node.id)
        self.win._cook_graph()

        # Prim has no transform params on ref1
        self.assertNotIn("translate", ref_node.parameters)
        self.assertNotIn("position", ref_node.parameters)

        # 2. Trigger auto-creation
        xf_node = self.win._ensure_transform_node_for_prim("/World/Skull")
        self.assertIsNotNone(xf_node)
        self.assertEqual(xf_node.node_type, "transform")
        self.assertEqual(xf_node.get_param_value("prim_path"), "/World/Skull")

        # Must be connected from ref1 -> transform1
        connections = self.win.graph.get_incoming_connections(xf_node.id)
        self.assertTrue(any(c.source_node_id == ref_node.id for c in connections))

        # View flag must be moved to xf_node
        self.assertEqual(self.win.graph.display_node_id, xf_node.id)

        # 3. Test Undo
        self.win.undo_stack.undo()
        self.assertEqual(self.win.graph.display_node_id, ref_node.id)
        self.assertNotIn(xf_node.id, self.win.graph.nodes)

        # 4. Test Redo
        self.win.undo_stack.redo()
        self.assertEqual(self.win.graph.display_node_id, xf_node.id)
        self.assertIn(xf_node.id, self.win.graph.nodes)

    def test_details_panel_retains_selected_attribute_row(self):
        """Verify that Scene Graph Details retains the selected attribute row name across stage refreshes."""
        stage = Usd.Stage.CreateInMemory()
        cube = UsdGeom.Cube.Define(stage, "/World/my_cube")

        details = None
        for inst in self.win.workspace.get_instances_by_type("scene_details"):
            details = inst.widget
            break
        self.assertIsNotNone(details)

        details.set_stage(stage)
        details.inspect_prim("/World/my_cube")

        # Find row for "Computed Visibility"
        vis_row = -1
        for r in range(details.summary_table.rowCount()):
            if details.summary_table.item(r, 0).text() == "Computed Visibility":
                vis_row = r
                break
        self.assertGreaterEqual(vis_row, 0)

        # Select Computed Visibility
        details.summary_table.selectRow(vis_row)
        self.assertEqual(details._last_selected_attr_name, "Computed Visibility")

        # Now simulate recook / re-inspect
        details.inspect_prim("/World/my_cube")

        # The selected row should still be "Computed Visibility" (not row 0!)
        selected_indexes = details.summary_table.selectionModel().selectedRows()
        self.assertTrue(len(selected_indexes) > 0)
        selected_name = details.summary_table.item(selected_indexes[0].row(), 0).text()
        self.assertEqual(selected_name, "Computed Visibility")

    def test_node_editor_selection_undo_redo(self):
        """Verify that Node Editor node selection and deselection is recorded in Undo/Redo."""
        node_view = None
        for inst in self.win.workspace.get_instances_by_type("node_editor"):
            w = inst.widget
            node_view = getattr(w, "stage_view", getattr(w, "view", w))
            break
        self.assertIsNotNone(node_view)

        n1 = NodeRegistry.create("cube", name="cube1")
        n2 = NodeRegistry.create("sphere", name="sphere1")
        self.win.graph.add_node(n1)
        self.win.graph.add_node(n2)

        # Step 1: Select n1
        cmd1 = SelectNodesCommand(node_view, set(), {n1.id}, [], [n1.id])
        self.win.undo_stack.push(cmd1)

        sel_ids = {it.node.id for it in node_view.node_scene.selectedItems() if isinstance(it, NodeItem)}
        self.assertEqual(sel_ids, {n1.id})

        # Step 2: Select n2 (deselect n1)
        cmd2 = SelectNodesCommand(node_view, {n1.id}, {n2.id}, [n1.id], [n2.id])
        self.win.undo_stack.push(cmd2)

        sel_ids = {it.node.id for it in node_view.node_scene.selectedItems() if isinstance(it, NodeItem)}
        self.assertEqual(sel_ids, {n2.id})

        # Undo -> n1 should be selected
        self.win.undo_stack.undo()
        sel_ids = {it.node.id for it in node_view.node_scene.selectedItems() if isinstance(it, NodeItem)}
        self.assertEqual(sel_ids, {n1.id})

        # Redo -> n2 should be selected
        self.win.undo_stack.redo()
        sel_ids = {it.node.id for it in node_view.node_scene.selectedItems() if isinstance(it, NodeItem)}
        self.assertEqual(sel_ids, {n2.id})


if __name__ == "__main__":
    unittest.main()
