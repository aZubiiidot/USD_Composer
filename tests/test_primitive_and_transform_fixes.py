import shutil
import tempfile
import unittest
import os
import numpy as np
from pxr import Usd, UsdGeom, Gf, Sdf
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication

from usd_composer.ui.main_window import ComposerMainWindow
from usd_composer.nodes import NodeRegistry
from usd_composer.ui.viewport.gl_renderer import UsdStageGLRenderer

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


class TestPrimitiveAndTransformFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.win = ComposerMainWindow()

    def tearDown(self):
        self.win.close()
        self.win.deleteLater()
        self.win = None
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self.app.processEvents()

    def test_primitive_node_path_variations_no_crash(self):
        """Test that editing PrimitiveNode prim_paths to /ASD, relative, or empty never crashes."""
        prim_node = NodeRegistry.create("primitive", name="prim1")
        self.win.graph.add_node(prim_node)
        self.win.graph.set_display_node(prim_node.id)
        self.win.param_panel.set_node(prim_node)

        param = prim_node.get_parameter("prim_paths")

        # 1. Path without leading slash (fallback gracefully, no crash)
        self.win.param_panel._update_param(param, "ASD")
        self.app.processEvents()

        # 2. Path with /ASD
        self.win.param_panel._update_param(param, "/ASD")
        self.app.processEvents()
        self.assertIsNotNone(self.win.evaluator.evaluate_to_node(prim_node.id))
        st = self.win.evaluator.evaluate_to_node(prim_node.id)
        self.assertTrue(st.GetPrimAtPath("/ASD").IsValid())

        # 3. Empty string
        self.win.param_panel._update_param(param, "")
        self.app.processEvents()

        # 4. Complex path /World/geo/test
        self.win.param_panel._update_param(param, "/World/geo/test")
        self.app.processEvents()
        st2 = self.win.evaluator.evaluate_to_node(prim_node.id)
        self.assertTrue(st2.GetPrimAtPath("/World/geo/test").IsValid())

    def test_hierarchical_transform_preserves_child_offsets(self):
        """Test that rotating a parent does not collapse child meshes into the parent origin."""
        cube = NodeRegistry.create("cube", name="cube1")
        cube.set_param_value("prim_path", "/World/geo/cube1")
        cube.set_param_value("position", [5.0, 0.0, 0.0])
        self.win.graph.add_node(cube)

        xform = NodeRegistry.create("transform", name="transform1")
        xform.set_param_value("prim_path", "/World")
        self.win.graph.add_node(xform)
        self.win.graph.connect(cube.id, "output", xform.id, "input")
        self.win.graph.set_display_node(xform.id)
        self.win._cook_graph()

        vp = self.win.viewport_3d
        # Before interactive change, cube is at (5, 0, 0)
        self.assertEqual(len(vp.renderer.batches), 1)
        self.assertAlmostEqual(vp.renderer.batches[0].transform_matrix[3, 0], 5.0, places=2)

        # Rotate parent /World by 90 degrees around Y interactively
        self.win._on_parameter_interactive_changed(xform.id, "rotate", [0.0, 90.0, 0.0])

        # Child cube must be at [0, 0, -5], NOT [0, 0, 0]!
        child_pos = vp.renderer.batches[0].transform_matrix[3, :3]
        self.assertAlmostEqual(child_pos[0], 0.0, places=2)
        self.assertAlmostEqual(child_pos[1], 0.0, places=2)
        self.assertAlmostEqual(child_pos[2], -5.0, places=2)

    def test_reference_transform_realtime_update(self):
        """Test that rotating a referenced asset with TransformNode updates immediately in real-time."""
        sample_path = os.path.abspath("test_ref_tmp.usda")
        st = Usd.Stage.CreateNew(sample_path)
        root = UsdGeom.Xform.Define(st, "/Asset")
        st.SetDefaultPrim(root.GetPrim())
        cube = UsdGeom.Cube.Define(st, "/Asset/geom/cube")
        cube.AddTranslateOp().Set(Gf.Vec3d(3, 0, 0))
        st.GetRootLayer().Save()

        try:
            ref = NodeRegistry.create("reference", name="ref1")
            ref.set_param_value("prim_path", "/robot")
            ref.set_param_value("asset_path", sample_path)
            self.win.graph.add_node(ref)

            xform = NodeRegistry.create("transform", name="transform1")
            self.win.graph.add_node(xform)
            self.win.graph.connect(ref.id, "output", xform.id, "input")
            self.win.graph.set_display_node(xform.id)
            self.win._cook_graph()

            vp = self.win.viewport_3d
            self.assertEqual(len(vp.renderer.batches), 1)
            self.assertAlmostEqual(vp.renderer.batches[0].transform_matrix[3, 0], 3.0, places=2)

            # Scrub rotate by 90 degrees around Y on transform1
            self.win._on_parameter_interactive_changed(xform.id, "rotate", [0.0, 90.0, 0.0])

            # Child cube must be at [0, 0, -3] in real time
            child_pos = vp.renderer.batches[0].transform_matrix[3, :3]
            self.assertAlmostEqual(child_pos[0], 0.0, places=2)
            self.assertAlmostEqual(child_pos[1], 0.0, places=2)
            self.assertAlmostEqual(child_pos[2], -3.0, places=2)
        finally:
            if os.path.exists(sample_path):
                os.remove(sample_path)

    def test_compute_world_aabb_axis_aligned(self):
        """Test that compute_world_aabb stays axis-aligned and tightly bounds rotated objects."""
        local_min = Gf.Vec3d(-1, -1, -1)
        local_max = Gf.Vec3d(1, 1, 1)

        # 45 deg Y rotation
        rot_mat = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d.YAxis(), 45))
        w_min, w_max = UsdStageGLRenderer.compute_world_aabb(local_min, local_max, np.array(rot_mat, dtype=np.float32))

        # Extents along X and Z should be sqrt(2) ~ 1.414, Y stays 1.0
        self.assertAlmostEqual(w_min[0], -1.414, places=2)
        self.assertAlmostEqual(w_max[0], 1.414, places=2)
        self.assertAlmostEqual(w_min[1], -1.0, places=2)
        self.assertAlmostEqual(w_max[1], 1.0, places=2)
        self.assertAlmostEqual(w_min[2], -1.414, places=2)
        self.assertAlmostEqual(w_max[2], 1.414, places=2)

    def test_gizmo_interactive_transform_realtime(self):
        """Test that viewport gizmo dragging updates batch transform immediately in real-time."""
        cube = NodeRegistry.create("cube", name="cube1")
        self.win.graph.add_node(cube)
        xform = NodeRegistry.create("transform", name="transform1")
        self.win.graph.add_node(xform)
        self.win.graph.connect(cube.id, "output", xform.id, "input")
        self.win.graph.set_display_node(xform.id)
        self.win._cook_graph()

        vp = self.win.viewport_3d
        vp.selected_prim_path = "/cube1"

        # Gizmo interactive transform (Rotate Y = 90)
        vp._apply_interactive_transform(Gf.Vec3d(0, 0, 0), Gf.Vec3d(0, 90, 0), Gf.Vec3d(1, 1, 1))

        mat = vp.renderer.batches[0].transform_matrix
        # Matrix must be rotated by 90 degrees around Y immediately!
        self.assertAlmostEqual(mat[0, 0], 0.0, places=2)
        self.assertAlmostEqual(mat[0, 2], -1.0, places=2)
        self.assertAlmostEqual(mat[2, 0], 1.0, places=2)
        self.assertAlmostEqual(mat[2, 2], 0.0, places=2)

    def test_show_button_size_and_hint(self):
        """Test that the vertical Show button has adequate height and sizeHint so text is never clipped."""
        self.win.show()
        self.app.processEvents()
        vp = self.win.viewport_3d
        self.assertIsNotNone(vp.btn_show_menu)
        btn = vp.btn_show_menu
        self.assertGreaterEqual(btn.sizeHint().height(), 54)
        self.assertGreaterEqual(btn.height(), 54)

    def test_show_menu_width(self):
        """Test that the Show menu and its action rows have sufficient minimum width."""
        vp = self.win.viewport_3d
        self.assertIsNotNone(vp.show_menu)
        # Check action row minimum width >= 210
        for action in vp.show_menu.actions():
            w = action.defaultWidget()
            if w:
                self.assertGreaterEqual(w.minimumWidth(), 210)

    def test_tab_menu_compact_size_and_item_height(self):
        """Test that TabMenu items are compact (height <= 22) and list widget is clean."""
        from usd_composer.ui.node_editor.tab_menu import TabMenu
        tab = TabMenu(self.win)
        self.assertLessEqual(tab.width(), 260)
        self.assertGreater(tab.list_widget.count(), 0)
        for i in range(tab.list_widget.count()):
            item = tab.list_widget.item(i)
            self.assertLessEqual(item.sizeHint().height(), 22)
            self.assertGreaterEqual(item.sizeHint().height(), 18)

    def test_transform_node_layer_isolation_and_no_timesamples(self):
        """Test that TransformNode authors cleanly without timeSamples and deletes cleanly without ghost opinions."""
        sample_path = os.path.abspath("test_ref_tmp_clean.usda")
        st = Usd.Stage.CreateNew(sample_path)
        root = UsdGeom.Xform.Define(st, "/Asset")
        st.SetDefaultPrim(root.GetPrim())
        cube = UsdGeom.Cube.Define(st, "/Asset/geom")
        st.GetRootLayer().Save()

        try:
            ref = NodeRegistry.create("reference", name="ref1")
            ref.set_param_value("prim_path", "/Assets/Asset")
            ref.set_param_value("asset_path", sample_path)
            self.win.graph.add_node(ref)

            xform = NodeRegistry.create("transform", name="transform1")
            xform.set_param_value("prim_path", "/Assets/Asset")
            xform.set_param_value("scale", [1.0, 2.6, 1.0])
            self.win.graph.add_node(xform)
            self.win.graph.connect(ref.id, "output", xform.id, "input")

            # 1. View transform1: stage has transform op authored at Default (no timeSamples)
            self.win.graph.set_display_node(xform.id)
            self.win._cook_graph()
            st_xform = self.win.evaluator.evaluate_to_node(xform.id)
            prim_xform = st_xform.GetPrimAtPath("/Assets/Asset")
            self.assertTrue(prim_xform.IsValid())
            self.assertTrue(prim_xform.IsA(UsdGeom.Xformable))
            xform_layer_str = st_xform.GetEditTarget().GetLayer().ExportToString()
            self.assertNotIn("timeSamples", xform_layer_str)
            self.assertIn("matrix4d xformOp:transform:transform1", xform_layer_str)

            # 2. View ref1: reference layer must NOT contain any transform opinions
            self.win.graph.set_display_node(ref.id)
            self.win._cook_graph()
            st_ref = self.win.evaluator.evaluate_to_node(ref.id)
            ref_layer_str = st_ref.GetEditTarget().GetLayer().ExportToString()
            self.assertNotIn("xformOp:transform", ref_layer_str)
            self.assertNotIn("timeSamples", ref_layer_str)

            # 3. Delete transform1: ref1 stage remains clean
            self.win.graph.remove_node(xform.id)
            self.win._cook_graph()
            st_after_del = self.win.evaluator.evaluate_to_node(ref.id)
            after_del_str = st_after_del.GetEditTarget().GetLayer().ExportToString()
            self.assertNotIn("xformOp:transform", after_del_str)
            self.assertNotIn("timeSamples", after_del_str)
        finally:
            if os.path.exists(sample_path):
                os.remove(sample_path)


if __name__ == "__main__":
    unittest.main()
