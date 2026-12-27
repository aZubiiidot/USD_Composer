"""
Automated unit tests for:
1. Houdini-style PaneTab & Splitter Workspace (Multi-instance, Pin, Close X, Split)
2. SceneGraphTree HierarchyLinesTreeWidget structural lines
3. Standalone OpenGL UsdStageGLRenderer and HydraViewport
4. ReferenceNode USD file referencing (with and without defaultPrim)
"""

import os
import shutil
import tempfile
import unittest
from OpenGL import GL
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication
from pxr import Usd, UsdGeom, Sdf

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


app = QApplication.instance()
if not app:
    app = QApplication([])


class TestUIViewportAndReference(unittest.TestCase):
    def setUp(self):
        self.win = ComposerMainWindow()

    def tearDown(self):
        self.win._skip_close_save_prompt = True
        self.win.close()
        self.win.deleteLater()
        self.win = None
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()

    def test_multi_panel_and_pin_mechanism(self):
        """Test adding a second Parameters tab, pinning it to node1, and selecting node2."""
        n1 = NodeRegistry.create("primitive", name="prim_A")
        n2 = NodeRegistry.create("primitive", name="prim_B")
        self.win.graph.add_node(n1)
        self.win.graph.add_node(n2)

        # Select n1 -> initial param_panel shows n1
        self.win._on_node_selected(n1.id)
        self.assertEqual(self.win.param_panel.current_node, n1)

        # Pin the first param_panel
        inst1 = self.win.workspace.get_instance_by_widget(self.win.param_panel)
        self.win.workspace.set_panel_pinned(inst1, True)
        self.assertTrue(inst1.is_pinned)

        # Add a second Parameters tab next to the first one
        pane = self.win.workspace.panes[-1]
        inst2 = self.win.workspace.create_panel_in_pane("parameters", pane)
        self.assertFalse(inst2.is_pinned)

        # Select n2 -> pinned panel stays on n1, unpinned panel switches to n2!
        self.win._on_node_selected(n2.id)
        self.assertEqual(inst1.widget.current_node, n1)
        self.assertEqual(inst2.widget.current_node, n2)

        # Close second tab via close_panel_widget
        pane.close_panel_widget(inst2.widget)
        self.assertEqual(len(self.win.workspace.get_instances_by_type("parameters")), 1)

    def test_reference_node_with_and_without_default_prim(self):
        """Test ReferenceNode loads external USD files into the stage even without defaultPrim."""
        with tempfile.TemporaryDirectory() as tmpdir:
            usd_path = os.path.join(tmpdir, "test_asset.usda")
            ext_stage = Usd.Stage.CreateNew(usd_path)
            UsdGeom.Xform.Define(ext_stage, "/AssetRoot")
            UsdGeom.Cube.Define(ext_stage, "/AssetRoot/MeshCube")
            ext_stage.GetRootLayer().Save()

            ref_node = NodeRegistry.create("reference", name="my_ref")
            ref_node.set_param_value("prim_path", "/World/props/$OS")
            ref_node.set_param_value("asset_path", usd_path)
            ref_node.set_param_value("prim_kind", "Component")
            self.win.graph.add_node(ref_node)
            self.win.graph.set_display_node(ref_node.id)

            stage = self.win.evaluator.evaluate_to_node(ref_node.id)
            self.assertIsNotNone(stage)

            # Verify parent hierarchy (/World/props) and referenced child (/World/props/my_ref/MeshCube)
            parent_prim = stage.GetPrimAtPath("/World/props")
            self.assertTrue(parent_prim.IsValid())
            self.assertEqual(parent_prim.GetTypeName(), "Xform")

            ref_prim = stage.GetPrimAtPath("/World/props/my_ref")
            self.assertTrue(ref_prim.IsValid())
            self.assertEqual(Usd.ModelAPI(ref_prim).GetKind(), "component")

            cube_prim = stage.GetPrimAtPath("/World/props/my_ref/MeshCube")
            self.assertTrue(cube_prim.IsValid())
            self.assertEqual(cube_prim.GetTypeName(), "Cube")

    def test_standalone_viewport_renderer(self):
        """Test standalone UsdStageGLRenderer builds batches and renders without external DCC dependencies."""
        self.win.show()
        app.processEvents()

        n1 = NodeRegistry.create("primitive", name="box1")
        n1.set_param_value("prim_type", "Cube")
        self.win.graph.add_node(n1)
        self.win.graph.set_display_node(n1.id)
        self.win._cook_graph()
        app.processEvents()

        self.assertIsNotNone(self.win.viewport_3d.stage)
        self.assertEqual(len(self.win.viewport_3d.renderer.batches), 1)
        self.assertEqual(self.win.viewport_3d.renderer.batches[0].prim_path, "/box1")

    def test_quad_wireframe_no_diagonals(self):
        """Test that quad polygon faces produce 4 perimeter edges (8 line vertices), NOT triangulated diagonals (12 vertices)."""
        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/QuadMesh")
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
        mesh.CreateFaceVertexCountsAttr([4])  # 1 Quad
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])

        self.win.viewport_3d.set_stage(stage)
        batches = self.win.viewport_3d.renderer.batches
        self.assertEqual(len(batches), 1)
        batch = batches[0]
        # 4 perimeter edges = 4 * 2 = 8 line vertices in wire_vertices
        self.assertIsNotNone(batch.wire_vertices)
        self.assertEqual(len(batch.wire_vertices), 8)

    def test_details_large_array_formatting(self):
        """Test SceneGraphDetails formats large Vt arrays compactly without UI freeze."""
        from pxr import Vt, Gf
        from usd_composer.ui.scene_graph.details_panel import SceneGraphDetails

        details = SceneGraphDetails()
        large_vecs = Vt.Vec3fArray([Gf.Vec3f(i, i, i) for i in range(5000)])
        summary = details._format_summary_value(large_vecs)
        self.assertIn("5,000", summary)
        self.assertLess(len(summary), 200)

        detail_txt = details._format_detail_value(large_vecs)
        self.assertIn("5,000", detail_txt)
        self.assertIn("truncated for UI performance", detail_txt)
        self.assertLess(len(detail_txt), 10000)

    def test_ascii_inspector_live_update_and_truncation(self):
        """Test AsciiInspector Live Update toggle and output truncation."""
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Cube.Define(stage, "/TestBox")

        ascii_insp = self.win.ascii_inspector
        self.assertFalse(hasattr(ascii_insp, "mode_combo"), "AsciiInspector dropdown should be removed.")
        ascii_insp.live_update_chk.setChecked(False)
        ascii_insp.text_edit.setPlainText("Initial Text")

        ascii_insp.set_stage(stage)
        # Should NOT have refreshed because live_update is disabled!
        self.assertEqual(ascii_insp.text_edit.toPlainText(), "Initial Text")

        # Manual refresh should now update it
        ascii_insp.refresh_btn.click()
        self.assertIn("TestBox", ascii_insp.text_edit.toPlainText())

        # Test truncation helper
        long_str = "x" * 600_000
        truncated = ascii_insp._truncate_if_needed(long_str)
        self.assertIn("[TRUNCATED:", truncated)
        self.assertLessEqual(len(truncated), 501_000)

    def test_evaluator_request_cancel(self):
        """Test evaluator cancel request and reset."""
        cancelled = []
        self.win.evaluator.on_evaluation_cancelled.append(lambda: cancelled.append(True))
        self.win.evaluator.request_cancel()
        self.assertTrue(self.win.evaluator._cancel_requested)

        # Cook with cancel requested
        n1 = NodeRegistry.create("primitive", name="node1")
        self.win.graph.add_node(n1)
        self.win.evaluator.evaluate_to_node(n1.id)
        self.assertTrue(cancelled)
        self.assertFalse(self.win.evaluator._cancel_requested)  # Reset after handling

    def test_parameter_revert_to_default(self):
        """Test right-click Revert to Default resets parameter value to its default."""
        from PySide6.QtWidgets import QFormLayout
        from usd_composer.ui.parameters.parameter_panel import ClickableParamLabel

        n1 = NodeRegistry.create("primitive", name="test_prim")
        self.win.graph.add_node(n1)
        self.win._on_node_selected(n1.id)

        # Mutate prim_paths
        n1.set_param_value("prim_paths", "/Custom/Path")
        self.assertEqual(n1.get_param_value("prim_paths"), "/Custom/Path")

        # Refresh panel for n1
        self.win.param_panel.set_node(n1)

        # Find the label for prim_paths
        form = self.win.param_panel.form_layout
        label_widget = None
        for r in range(form.rowCount()):
            lbl_item = form.itemAt(r, QFormLayout.LabelRole)
            if lbl_item and lbl_item.widget() and "Primitive Paths" in lbl_item.widget().text():
                label_widget = lbl_item.widget()
                break

        self.assertIsNotNone(label_widget)
        self.assertIsInstance(label_widget, ClickableParamLabel)

        # Trigger revert signal
        label_widget.revert_requested.emit()

        # Prim paths should be restored to default '/$OS'
        self.assertEqual(n1.parameters["prim_paths"].value, "/$OS")
        self.assertEqual(n1.get_param_value("prim_paths"), "/test_prim")

    def test_axe_asset_purpose_and_textures(self):
        """Test production Axe asset purpose separation and MaterialX PBR texture resolution."""
        axe_usda_path = os.path.normpath(
            os.path.join(os.path.dirname(__file__), "..", "usd_composer", "Axe", "Axe.usda")
        )
        if not os.path.exists(axe_usda_path):
            self.skipTest(f"Axe asset not found at {axe_usda_path}")

        stage = Usd.Stage.Open(axe_usda_path)
        self.assertIsNotNone(stage)

        vp = self.win.viewport_3d
        vp.set_stage(stage)

        batches = vp.renderer.batches
        self.assertGreater(len(batches), 0)

        # Check render and proxy batches
        render_batches = [b for b in batches if b.purpose == "render"]
        proxy_batches = [b for b in batches if b.purpose == "proxy"]

        self.assertGreater(len(render_batches), 0, "Expected at least one 'render' purpose batch")
        self.assertGreater(len(proxy_batches), 0, "Expected at least one 'proxy' purpose batch")

        # Check texture resolution on render batch (Axe_high)
        axe_render = render_batches[0]
        self.assertIsNotNone(axe_render.diffuse_tex_path)
        self.assertTrue(os.path.exists(axe_render.diffuse_tex_path), f"Texture file does not exist: {axe_render.diffuse_tex_path}")
        self.assertIn("BaseColor", axe_render.diffuse_tex_path)

        self.assertIsNotNone(axe_render.normal_tex_path)
        self.assertTrue(os.path.exists(axe_render.normal_tex_path), f"Normal map file does not exist: {axe_render.normal_tex_path}")
        self.assertIn("Normal", axe_render.normal_tex_path)

        self.assertIsNotNone(axe_render.roughness_tex_path)
        self.assertTrue(os.path.exists(axe_render.roughness_tex_path), f"Roughness map file does not exist: {axe_render.roughness_tex_path}")
        self.assertIn("Roughness", axe_render.roughness_tex_path)

        # Test Purpose Toggling via UI buttons
        # 1. Only Render active
        vp.btn_render.setChecked(True)
        vp.btn_proxy.setChecked(False)
        vp.btn_guide.setChecked(False)
        vp._on_purpose_toggled()
        p_prims, _, _ = vp.renderer.get_visible_stats()
        self.assertEqual(p_prims, len(render_batches))

        # 2. Only Proxy active
        vp.btn_render.setChecked(False)
        vp.btn_proxy.setChecked(True)
        vp.btn_guide.setChecked(False)
        vp._on_purpose_toggled()
        prx_prims, _, _ = vp.renderer.get_visible_stats()
        self.assertEqual(prx_prims, len(proxy_batches))

        # 3. Both Render and Proxy active
        vp.btn_render.setChecked(True)
        vp.btn_proxy.setChecked(True)
        vp._on_purpose_toggled()
        both_prims, _, _ = vp.renderer.get_visible_stats()
        self.assertEqual(both_prims, len(render_batches) + len(proxy_batches))

    def test_orientation_tripod_and_flat_grid_numbers(self):
        """Test tripod horizontal-only rotation math and DM Sans GPU grid texture cache."""
        from usd_composer.ui.viewport.hydra_viewport import _get_dm_sans_font, _GridTextTextureCache
        from PySide6.QtGui import QPainter, QImage, QFont

        font = _get_dm_sans_font(10.5, QFont.Medium)
        self.assertIsNotNone(font)
        self.assertEqual(font.family(), "DM Sans")

        self.win.show()
        app.processEvents()
        vp = self.win.viewport_3d
        vp.resize(400, 300)

        # Test tripod painting on QImage with try/finally guard
        img = QImage(400, 300, QImage.Format_ARGB32)
        painter = QPainter(img)
        try:
            vp.camera.yaw = 30.0
            vp._draw_orientation_tripod(painter)
        finally:
            painter.end()

        # Verify GPU _GridTextTextureCache rasterizes DM Sans numbers into valid GL textures
        vp.makeCurrent()
        try:
            cache = _GridTextTextureCache.get_instance()
            tex_info = cache.get_texture("10", (185, 190, 200))
            self.assertIsNotNone(tex_info)
            tex_id, tw, th = tex_info
            self.assertGreater(tex_id, 0)
            self.assertGreater(tw, 8)
            self.assertGreater(th, 8)
            self.assertTrue(bool(GL.glIsTexture(tex_id)))
        finally:
            vp.doneCurrent()


if __name__ == "__main__":
    unittest.main()
