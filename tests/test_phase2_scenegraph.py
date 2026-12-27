import os
import shutil
import tempfile
import unittest
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt, QEvent, QCoreApplication
from PySide6.QtGui import QKeyEvent
from pxr import Usd, UsdGeom, UsdLux

from usd_composer.ui.main_window import ComposerMainWindow
from usd_composer.nodes.base import NodeRegistry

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


class TestPhase2SceneGraphAndInspector(unittest.TestCase):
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

    def test_tree_columns_icons_and_type_filter(self):
        stage = Usd.Stage.CreateInMemory()
        xf = UsdGeom.Xform.Define(stage, "/World")
        Usd.ModelAPI(xf.GetPrim()).SetKind("group")
        cube = UsdGeom.Cube.Define(stage, "/World/Cube")
        light = UsdLux.DomeLight.Define(stage, "/World/Dome")

        tree = self.win.scene_tree
        tree.set_stage(stage)

        # Vis removed -> 4 columns: Prim Path / Name, Type, Kind, header toggle ("")
        self.assertEqual(tree.tree.columnCount(), 4)
        self.assertEqual(tree.tree.headerItem().text(3), "")

        root = tree.tree.topLevelItem(0)
        root.setExpanded(True)
        world_it = tree._prim_items_map["/World"]
        world_it.setExpanded(True)
        cube_it = tree._prim_items_map["/World/Cube"]
        dome_it = tree._prim_items_map["/World/Dome"]

        # Icons populated (Kind for World, Type for Cube & DomeLight)
        self.assertFalse(world_it.icon(0).isNull())
        self.assertFalse(cube_it.icon(0).isNull())
        self.assertFalse(dome_it.icon(0).isNull())

        # Type filter check
        tree.type_filter_combo.setCurrentText("Light")
        self.assertTrue(cube_it.isHidden())
        self.assertFalse(dome_it.isHidden())
        tree.type_filter_combo.setCurrentText("All Types")
        self.assertFalse(cube_it.isHidden())

    def test_tree_f_key_and_multiselect_act_checkbox(self):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(stage, "/GroupA")
        UsdGeom.Xform.Define(stage, "/GroupA/Sub")
        UsdGeom.Cube.Define(stage, "/GroupA/Sub/Mesh1")
        UsdGeom.Cube.Define(stage, "/GroupA/Sub/Mesh2")

        tree = self.win.scene_tree
        tree.set_stage(stage)

        # Collapsed initially, select deep hidden prim and press F directly on QTreeWidget
        tree.select_prim("/GroupA/Sub/Mesh1")
        group_it = tree._prim_items_map["/GroupA"]
        self.assertFalse(group_it.isExpanded())

        f_evt = QKeyEvent(QEvent.KeyPress, Qt.Key_F, Qt.NoModifier)
        tree.tree.keyPressEvent(f_evt)
        self.assertTrue(group_it.isExpanded())
        self.assertTrue(tree._prim_items_map["/GroupA/Sub"].isExpanded())

        # Multi-select Mesh1 & Mesh2 and toggle Act checkbox -> both become Unchecked (muted)
        tree.select_prims(["/GroupA/Sub/Mesh1", "/GroupA/Sub/Mesh2"])
        idx1 = tree.tree.indexFromItem(tree._prim_items_map["/GroupA/Sub/Mesh1"], 3)
        tree._toggle_act_at_index(idx1)
        self.assertIn("/GroupA/Sub/Mesh1", tree._locally_muted_paths)
        self.assertIn("/GroupA/Sub/Mesh2", tree._locally_muted_paths)
        self.assertEqual(tree._prim_items_map["/GroupA/Sub/Mesh1"].checkState(3), Qt.Unchecked)
        self.assertEqual(tree._prim_items_map["/GroupA/Sub/Mesh2"].checkState(3), Qt.Unchecked)

    def test_tree_and_ascii_inspector_ctrl_c_and_layer_icons(self):
        cube_node = NodeRegistry.create("cube", name="cube1")
        cube_node.set_param_value("prim_path", "/World/c1")
        self.win.graph.add_node(cube_node)
        self.win.graph.set_display_node(cube_node.id)
        self.win._cook_graph()
        self.app.processEvents()

        # Scene Graph Layers must have icons on root & sublayers
        layers_panel = self.win.scene_layers
        self.assertGreater(layers_panel.tree.topLevelItemCount(), 0)
        root_lyr_it = layers_panel.tree.topLevelItem(0)
        self.assertFalse(root_lyr_it.icon(0).isNull())

        # Tree Ctrl+C must copy prim path via ShortcutOverride / keyPress without MenuBuilder stealing it
        tree = self.win.scene_tree
        tree.tree.expandAll()
        tree.select_prims(["/World/c1"])
        tree.tree.setFocus()
        self.app.processEvents()
        QApplication.clipboard().clear()
        self.win.menuBar()  # ensure actions exist
        c_evt = QKeyEvent(QEvent.KeyPress, Qt.Key_C, Qt.ControlModifier)
        tree.tree.keyPressEvent(c_evt)
        self.assertEqual(QApplication.clipboard().text(), "/World/c1")

        # AsciiInspector: no dropdown, Ctrl+C copies USDA layer text
        insp = self.win.ascii_inspector
        self.assertFalse(hasattr(insp, "mode_combo"))
        insp.set_selected_node(cube_node)
        insp.setVisible(True)
        insp.show()
        insp._refresh()
        QApplication.clipboard().clear()
        insp.text_edit.setFocus()
        insp.text_edit.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_C, Qt.ControlModifier))
        self.assertIn("c1", QApplication.clipboard().text())

    def test_act_checkbox_delegate_paint_without_attribute_error(self):
        from PySide6.QtCore import QRect
        from PySide6.QtGui import QImage, QPainter
        from PySide6.QtWidgets import QStyleOptionViewItem

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Cube.Define(stage, "/Box")
        tree = self.win.scene_tree
        tree.set_stage(stage)
        tree.tree.expandAll()
        box_it = tree._prim_items_map["/Box"]
        idx = tree.tree.indexFromItem(box_it, 3)

        delegate = tree.tree.itemDelegateForColumn(3)
        img = QImage(64, 32, QImage.Format_ARGB32)
        img.fill(0)
        opt = QStyleOptionViewItem()
        opt.rect = QRect(0, 0, 64, 32)
        opt.widget = tree.tree

        painter = QPainter(img)
        try:
            delegate.paint(painter, opt, idx)
        finally:
            painter.end()
        checked_bytes = img.bits().tobytes()

        box_it.setCheckState(3, Qt.Unchecked)
        img_un = QImage(64, 32, QImage.Format_ARGB32)
        img_un.fill(0)
        painter2 = QPainter(img_un)
        try:
            delegate.paint(painter2, opt, idx)
        finally:
            painter2.end()

        self.assertTrue(any(checked_bytes))
        self.assertNotEqual(checked_bytes, img_un.bits().tobytes())
        tree.tree.grab()
        self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
