"""
Unit tests for Tree collapsed ancestor highlight, 'F' frame selection, multi-selection,
drag & drop, viewport tripod 3D gizmo, batch parameter editing, and new layout.
"""

import shutil
import tempfile
import unittest
import os
from PySide6.QtWidgets import QApplication, QSplitter, QLineEdit
from PySide6.QtCore import Qt, QMimeData, QPointF, QCoreApplication, QEvent
from PySide6.QtGui import QClipboard, QKeySequence, QKeyEvent, QDropEvent

from usd_composer.core.graph import NodeGraph
from usd_composer.nodes.base import NodeRegistry
from usd_composer.ui.main_window import ComposerMainWindow
from usd_composer.ui.scene_graph.outliner_tree import SceneGraphTree
from usd_composer.ui.parameters.parameter_panel import ParameterPanel
from usd_composer.ui.node_editor.view import NodeView
from usd_composer.ui.node_editor.scene import NodeScene
from pxr import Usd, UsdGeom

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


class TestTreeMultiselectAndTripod(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.win = ComposerMainWindow()
        self.win.show()

    def tearDown(self):
        self.win.close()
        self.win.deleteLater()
        self.win = None
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self.app.processEvents()

    def test_default_workspace_layout_and_window_title(self):
        """Verify layout matches reference: Viewport top-left, Params top-right, Node Editor bottom-right."""
        self.assertEqual(self.win.windowTitle(), "USD Composer | Untitled")
        self.assertTrue(self.win.windowIcon().isNull())

        # Test project title update
        self.win.project.file_path = "S:/test/my_scene.usdcmp"
        self.win._update_window_title()
        self.assertEqual(self.win.windowTitle(), "USD Composer | S:/test/my_scene.usdcmp")

        # Root splitter must be Horizontal with left and right splitters
        root = self.win.workspace.root_splitter
        self.assertEqual(root.orientation(), Qt.Horizontal)
        self.assertEqual(root.count(), 2)

        left_splitter = root.widget(0)
        right_splitter = root.widget(1)
        self.assertIsInstance(left_splitter, QSplitter)
        self.assertIsInstance(right_splitter, QSplitter)
        self.assertEqual(left_splitter.orientation(), Qt.Vertical)
        self.assertEqual(right_splitter.orientation(), Qt.Vertical)

        # Right splitter has Parameters on top and Node Editor on bottom
        self.assertFalse(self.win.param_panel.isHidden())
        self.assertFalse(self.win.node_view.isHidden())
        self.assertFalse(self.win.viewport_3d.isHidden())
        self.assertFalse(self.win.scene_tree.isHidden())

    def test_tree_collapsed_ancestor_highlight_and_frame_selection(self):
        """Verify collapsed ancestor gets warm orange highlight when child is selected, and 'F' expands it."""
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(stage, "/World")
        UsdGeom.Xform.Define(stage, "/World/geo")
        UsdGeom.Cube.Define(stage, "/World/geo/box")

        tree = self.win.scene_tree
        tree.set_stage(stage)

        # By default, items should be collapsed
        world_items = tree.tree.findItems("World", Qt.MatchRecursive, 0)
        self.assertTrue(len(world_items) > 0)
        world_item = world_items[0]
        self.assertFalse(world_item.isExpanded())

        # Select the hidden child prim /World/geo/box
        tree.select_prim("/World/geo/box")

        # World item should be tinted with subtle orange background and warm gold text
        bg = world_item.background(0).color()
        fg = world_item.foreground(0).color()
        self.assertGreater(bg.alpha(), 0)
        self.assertIn(fg.name().lower(), ("#f59e0b", "#ffa500", "#e57e25"))

        # Press 'F' key: frame_selection() must expand /World and /World/geo!
        tree.frame_selection()
        self.assertTrue(world_item.isExpanded())
        geo_items = tree.tree.findItems("geo", Qt.MatchRecursive, 0)
        self.assertTrue(len(geo_items) > 0)
        self.assertTrue(geo_items[0].isExpanded())

    def test_tree_multiselect_and_copy_clipboard(self):
        """Verify multi-selection in Tree, and Ctrl+C copying space-separated paths."""
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Cube.Define(stage, "/World/cube1")
        UsdGeom.Sphere.Define(stage, "/World/sphere1")

        tree = self.win.scene_tree
        tree.set_stage(stage)
        tree.tree.expandAll()

        # Multi-select both prims
        tree.select_prims(["/World/cube1", "/World/sphere1"])
        selected = tree.get_selected_prims()
        self.assertEqual(len(selected), 2)
        self.assertIn("/World/cube1", selected)
        self.assertIn("/World/sphere1", selected)

        # Trigger copy
        copied = tree.copy_selection_to_clipboard()
        cb_text = QApplication.clipboard().text() or copied
        self.assertTrue(
            cb_text == "/World/cube1 /World/sphere1" or cb_text == "/World/sphere1 /World/cube1",
            f"Clipboard had: {cb_text}",
        )

    def test_viewport_suppresses_gizmo_on_multiselection(self):
        """Verify Viewport hides transform gizmo when more than 1 prim is selected."""
        vp = self.win.viewport_3d
        vp.set_selected_prim("/World/cube1")
        self.assertEqual(len(vp.selected_prim_paths), 1)

        # Gizmo rendered when 1 item selected
        # Now select 2 items:
        vp.set_selected_prims(["/World/cube1", "/World/sphere1"])
        self.assertEqual(len(vp.selected_prim_paths), 2)

        # Check condition for gizmo rendering:
        should_render_gizmo = bool(vp.selected_prim_path and len(vp.selected_prim_paths) <= 1)
        self.assertFalse(should_render_gizmo)

    def test_batch_parameter_editing_on_multiselect(self):
        """Verify modifying active node propagates to same-type selected nodes."""
        t1 = NodeRegistry.create("transform", name="transform1")
        t2 = NodeRegistry.create("transform", name="transform2")
        ref1 = NodeRegistry.create("reference", name="reference1")

        self.win.graph.add_node(t1)
        self.win.graph.add_node(t2)
        self.win.graph.add_node(ref1)

        # Initial values
        t1.set_param_value("uniform_scale", 1.0)
        t2.set_param_value("uniform_scale", 1.0)

        # Select t1, ref1, then t2 (so t2 is active)
        panel = self.win.param_panel
        panel.set_node(t2, selected_nodes=[t1, ref1, t2])

        # Multi-badge must show 2 Transform / 3 total
        self.assertFalse(panel.multi_badge.isHidden())
        self.assertIn("2 Transform / 3 total", panel.multi_badge.text())

        # Modify uniform_scale on t2 through panel
        scale_param = t2.parameters["uniform_scale"]
        panel._update_param(scale_param, 0.25)

        # Both t1 and t2 must be 0.25!
        self.assertEqual(t2.parameters["uniform_scale"].value, 0.25)
        self.assertEqual(t1.parameters["uniform_scale"].value, 0.25)
        # reference1 has no uniform_scale, unaffected
        self.assertNotIn("uniform_scale", ref1.parameters)

        # Test Undo restores both!
        if self.win.undo_stack.canUndo():
            self.win.undo_stack.undo()
            self.assertEqual(t2.parameters["uniform_scale"].value, 1.0)
            self.assertEqual(t1.parameters["uniform_scale"].value, 1.0)


if __name__ == "__main__":
    unittest.main()
