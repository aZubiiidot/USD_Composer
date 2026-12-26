import time
import unittest
import numpy as np
from OpenGL import GL
from pxr import Usd, UsdGeom, UsdLux, UsdShade, Sdf, Gf
from PySide6.QtCore import Qt, QPoint, QEvent
from PySide6.QtGui import QFocusEvent, QImage, QPainter
from PySide6.QtWidgets import QApplication, QHeaderView, QStyleOptionViewItem

from usd_composer.ui.scene_graph.outliner_tree import SceneGraphTree, SceneGraphHeaderView, ActCheckboxDelegate
from usd_composer.ui.viewport.hydra_viewport import HydraViewport


def _capture_vp_rgb(vp: HydraViewport) -> np.ndarray:
    vp.makeCurrent()
    vp.paintGL()
    GL.glFinish()
    qimg = vp.grabFramebuffer()
    qimg = qimg.convertToFormat(QImage.Format.Format_RGBA8888)
    w, h = qimg.width(), qimg.height()
    ptr = qimg.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8, count=w * h * 4).reshape(h, w, 4)
    return arr[:, :, :3].copy()


def _project_point_to_widget(vp: HydraViewport, world_pt: Gf.Vec3d) -> QPoint:
    w, h = max(vp.width(), 1), max(vp.height(), 1)
    aspect = float(w) / float(h)
    vp_mat = vp.camera.get_view_matrix() * vp.camera.get_projection_matrix(aspect)
    clip = Gf.Vec4d(float(world_pt[0]), float(world_pt[1]), float(world_pt[2]), 1.0) * vp_mat
    inv_w = 1.0 / (float(clip[3]) if abs(float(clip[3])) > 1e-6 else 1.0)
    nx = float(clip[0]) * inv_w
    ny = float(clip[1]) * inv_w
    return QPoint(int(round((nx * 0.5 + 0.5) * w)), int(round((1.0 - (ny * 0.5 + 0.5)) * h)))


class TestViewportRenderUXFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _make_stage_with_box_light_cam(self) -> Usd.Stage:
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.Xform.Define(stage, "/World")

        # Static floor
        floor = UsdGeom.Mesh.Define(stage, "/World/StaticFloor")
        floor.CreatePointsAttr([(-10, -1, -10), (10, -1, -10), (10, -1, 10), (-10, -1, 10)])
        floor.CreateFaceVertexCountsAttr([4])
        floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        floor.CreateDisplayColorAttr([(0.2, 0.2, 0.25)])

        # Movable bright red cube with explicit UsdPreviewSurface material
        box_xf = UsdGeom.Xform.Define(stage, "/World/MovingBox")
        box_xf.AddTransformOp().Set(Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(-2.5, 0.0, 0.0)))
        cube = UsdGeom.Cube.Define(stage, "/World/MovingBox/Geom")
        cube.CreateSizeAttr(1.6)
        red_mat = UsdShade.Material.Define(stage, "/World/RedMat")
        red_sh = UsdShade.Shader.Define(stage, "/World/RedMat/PBR")
        red_sh.CreateIdAttr("UsdPreviewSurface")
        red_sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.95, 0.12, 0.08))
        red_sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.4)
        red_mat.CreateSurfaceOutput().ConnectToSource(red_sh.ConnectableAPI(), "out")
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(red_mat)

        # Proxy vs Render purpose test prims
        proxy_cube = UsdGeom.Cube.Define(stage, "/World/ProxyGeo")
        proxy_cube.CreatePurposeAttr(UsdGeom.Tokens.proxy)
        proxy_cube.CreateSizeAttr(1.0)
        render_cube = UsdGeom.Cube.Define(stage, "/World/RenderGeo")
        render_cube.CreatePurposeAttr(UsdGeom.Tokens.render)
        render_cube.CreateSizeAttr(1.0)

        # Bright key + distant light & camera in open foreground
        dome = UsdLux.DomeLight.Define(stage, "/World/Ambient")
        dome.CreateIntensityAttr(0.4)
        light = UsdLux.SphereLight.Define(stage, "/World/KeyLight")
        light.AddTransformOp().Set(Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 2.2, 4.0)))
        light.CreateIntensityAttr(2.5)
        light.CreateRadiusAttr(0.6)

        cam = UsdGeom.Camera.Define(stage, "/World/ShotCam")
        cam.AddTransformOp().Set(Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(1.2, 1.0, 2.0)))
        return stage

    def test_box_selection_resets_on_engine_switch_and_focus_loss(self):
        vp = HydraViewport()
        vp.resize(200, 150)
        try:
            vp._is_box_selecting = True
            vp.set_render_engine("RTX")
            self.assertFalse(vp._is_box_selecting)

            vp._is_box_selecting = True
            vp.focusOutEvent(QFocusEvent(QEvent.FocusOut))
            self.assertFalse(vp._is_box_selecting)
        finally:
            vp.close()

    def test_proxy_purpose_saved_and_restored_across_render_roundtrip(self):
        vp = HydraViewport()
        vp.resize(200, 150)
        try:
            # Start in OpenGL with Proxy enabled and Render disabled
            vp.purpose_checks["Render"].setChecked(False)
            vp.purpose_checks["Proxy"].setChecked(True)
            self.assertIn("proxy", vp.renderer.active_purposes)
            self.assertNotIn("render", vp.renderer.active_purposes)

            # Switch to RTX -> Proxy disabled, Render active, P menu synced
            vp.set_render_engine("RTX")
            self.assertNotIn("proxy", vp.renderer.active_purposes)
            self.assertIn("render", vp.renderer.active_purposes)
            self.assertFalse(vp.purpose_checks["Proxy"].isChecked())
            self.assertTrue(vp.purpose_checks["Render"].isChecked())

            # Return to OpenGL -> Proxy restored and P menu synced back
            vp.set_render_engine("OpenGL")
            self.assertIn("proxy", vp.renderer.active_purposes)
            self.assertNotIn("render", vp.renderer.active_purposes)
            self.assertTrue(vp.purpose_checks["Proxy"].isChecked())
            self.assertFalse(vp.purpose_checks["Render"].isChecked())
        finally:
            vp.close()

    def test_lights_and_cameras_visible_and_pickable_in_render_mode(self):
        stage = self._make_stage_with_box_light_cam()
        vp = HydraViewport()
        vp.resize(240, 180)
        vp.show()
        self.app.processEvents()
        try:
            vp.set_stage(stage)
            vp.camera.target = Gf.Vec3d(0.0, 0.8, 0.0)
            vp.camera.distance = 13.0
            vp.camera.yaw = 0.0
            vp.camera.pitch = 10.0
            vp.set_render_engine("RTX")
            vp.pathtracer.prefer_compute = False
            vp.pathtracer.adaptive_sampling = False
            vp.pathtracer.rtx_enable_denoiser = False
            vp.pathtracer.max_bounces = 1
            rgb = _capture_vp_rgb(vp)

            # Find a visible projected wire vertex inside viewport for Camera and Light
            dpr = vp.devicePixelRatioF()
            vw, vh = max(1, int(vp.width() * dpr)), max(1, int(vp.height() * dpr))
            aspect = float(vw) / float(vh)
            vmat = vp.camera.get_view_matrix()
            pmat = vp.camera.get_projection_matrix(aspect)

            def _find_visible_wire_px(lb):
                m = lb.transform_matrix.astype(np.float32)
                for row in lb.wire_lines:
                    wp = np.array([row[0], row[1], row[2], 1.0], dtype=np.float32) @ m
                    pt = _project_point_to_widget(vp, Gf.Vec3d(float(wp[0]), float(wp[1]), float(wp[2])))
                    px, py = int(pt.x() * dpr), int(pt.y() * dpr)
                    if 6 <= px < vw - 6 and 6 <= py < vh - 6:
                        return px, py
                self.fail(f"No wire vertex projected inside viewport for {lb.prim_path}")

            by_path = {lb.prim_path: lb for lb in vp.renderer.light_batches}
            cx, cy = _find_visible_wire_px(by_path["/World/ShotCam"])
            lx, ly = _find_visible_wire_px(by_path["/World/KeyLight"])

            cam_patch = rgb[cy - 3:cy + 4, cx - 3:cx + 4]
            light_patch = rgb[ly - 3:ly + 4, lx - 3:lx + 4]
            self.assertGreater(float(cam_patch[:, :, 2].max()), 150.0)
            self.assertGreater(float(light_patch[:, :, 0].max()), 150.0)

            picked_cam = vp.renderer.pick_prim_at_pixel(
                cx, cy, vmat, pmat, vw, vh, default_fbo=vp.defaultFramebufferObject(),
            )
            picked_light = vp.renderer.pick_prim_at_pixel(
                lx, ly, vmat, pmat, vw, vh, default_fbo=vp.defaultFramebufferObject(),
            )
            self.assertEqual(picked_cam, "/World/ShotCam")
            self.assertEqual(picked_light, "/World/KeyLight")
        finally:
            vp.pathtracer.cleanup()
            vp.close()

    def test_scene_graph_tree_act_column_fixed_and_two_thirds_toggle(self):
        panel = SceneGraphTree()
        try:
            hdr = panel.tree.header()
            self.assertIsInstance(hdr, SceneGraphHeaderView)
            self.assertFalse(hdr.stretchLastSection())
            self.assertEqual(hdr.sectionResizeMode(0), QHeaderView.Interactive)
            self.assertEqual(hdr.sectionResizeMode(1), QHeaderView.Interactive)
            self.assertEqual(hdr.sectionResizeMode(2), QHeaderView.Stretch)
            self.assertEqual(hdr.sectionResizeMode(3), QHeaderView.Fixed)
            self.assertEqual(panel.tree.headerItem().text(3), "")
            act_w = panel.tree.columnWidth(3)
            self.assertGreaterEqual(act_w, 16)
            self.assertLessEqual(act_w, 28)

            # Verify column 3 stays pinned flush to the right edge across panel & column resizes
            panel.resize(460, 300)
            panel.show()
            self.app.processEvents()
            vp_w = panel.tree.viewport().width()
            self.assertEqual(hdr.sectionPosition(3) + hdr.sectionSize(3), vp_w)
            panel.tree.setColumnWidth(0, 140)
            panel.tree.setColumnWidth(1, 55)
            self.app.processEvents()
            self.assertEqual(hdr.sectionPosition(3) + hdr.sectionSize(3), panel.tree.viewport().width())
            panel.resize(620, 300)
            self.app.processEvents()
            self.assertEqual(hdr.sectionPosition(3) + hdr.sectionSize(3), panel.tree.viewport().width())

            stage = Usd.Stage.CreateInMemory()
            UsdGeom.Xform.Define(stage, "/World")
            UsdGeom.Cube.Define(stage, "/World/CubeA")
            UsdGeom.Cube.Define(stage, "/World/CubeB")
            panel.set_stage(stage)
            panel.tree.expandAll()

            # 1. All active -> Checked (blue check)
            self.assertEqual(hdr.act_state(), Qt.Checked)

            # 2. Click when Checked -> Unchecked (all muted)
            hdr.act_toggled.emit()
            self.assertEqual(hdr.act_state(), Qt.Unchecked)
            self.assertTrue(panel._is_path_locally_muted("/World/CubeA"))
            self.assertTrue(panel._is_path_locally_muted("/World/CubeB"))

            # 3. Unmuting one child splits parent mute -> PartiallyChecked (yellow)
            item_a = panel._prim_items_map["/World/CubeA"]
            idx_a = panel.tree.indexFromItem(item_a, 3)
            panel._toggle_act_at_index(idx_a)
            self.assertFalse(panel._is_path_locally_muted("/World/CubeA"))
            self.assertTrue(panel._is_path_locally_muted("/World/CubeB"))
            self.assertEqual(hdr.act_state(), Qt.PartiallyChecked)

            # Verify header paintSection renders yellow fill in PartiallyChecked state
            hdr_img = QImage(24, 20, QImage.Format.Format_RGBA8888)
            hdr_img.fill(0)
            hp = QPainter(hdr_img)
            hdr.paintSection(hp, hdr_img.rect(), 3)
            hp.end()
            arr = np.frombuffer(hdr_img.constBits(), dtype=np.uint8, count=24 * 20 * 4).reshape(20, 24, 4)
            yellow_px = (arr[:, :, 0] > 200) & (arr[:, :, 1] > 150) & (arr[:, :, 2] < 80)
            self.assertTrue(bool(np.any(yellow_px)))

            # 4. Click when PartiallyChecked (yellow) -> Checked (all active)
            hdr.act_toggled.emit()
            self.assertEqual(hdr.act_state(), Qt.Checked)
            self.assertEqual(len(panel._locally_muted_paths), 0)

            # 5. Click when Checked -> Unchecked, then click when Unchecked -> Checked
            hdr.act_toggled.emit()
            self.assertEqual(hdr.act_state(), Qt.Unchecked)
            hdr.act_toggled.emit()
            self.assertEqual(hdr.act_state(), Qt.Checked)
            self.assertEqual(len(panel._locally_muted_paths), 0)

            # Verify ActCheckboxDelegate paints cleanly without error
            delegate = panel.tree.itemDelegateForColumn(3)
            self.assertIsInstance(delegate, ActCheckboxDelegate)
            top_item = panel.tree.topLevelItem(0)
            self.assertIsNotNone(top_item)
            idx = panel.tree.indexFromItem(top_item, 3)

            img = QImage(32, 24, QImage.Format.Format_RGBA8888)
            img.fill(0)
            p = QPainter(img)
            opt = QStyleOptionViewItem()
            opt.rect = img.rect()
            opt.widget = panel.tree
            delegate.paint(p, opt, idx)
            p.end()
        finally:
            panel.close()

    def test_interactive_prim_transform_split_bvh_smooth_in_render_mode(self):
        stage = self._make_stage_with_box_light_cam()
        vp = HydraViewport()
        vp.resize(200, 150)
        vp.show()
        self.app.processEvents()
        try:
            vp.set_stage(stage)
            vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
            vp.camera.distance = 11.0
            vp.camera.yaw = 0.0
            vp.camera.pitch = 12.0
            vp.set_render_engine("RTX")
            vp.pathtracer.prefer_compute = False
            vp.pathtracer.adaptive_sampling = False
            vp.pathtracer.rtx_enable_denoiser = False
            vp.pathtracer.max_bounces = 1
            vp.pathtracer.interactive_scale = 1.0

            rgb_before = _capture_vp_rgb(vp)
            pt_old = _project_point_to_widget(vp, Gf.Vec3d(-2.5, 0.0, 0.0))

            # First move splits BVH once cleanly
            vp.selected_prim_path = "/World/MovingBox"
            vp._apply_interactive_transform(
                Gf.Vec3d(2.5, 0.0, 0.0),
                Gf.Vec3d(0.0, 0.0, 0.0),
                Gf.Vec3d(1.0, 1.0, 1.0),
                target_prim_path="/World/MovingBox",
            )
            self.assertGreaterEqual(vp.pathtracer._dyn_bvh_root, 0)
            self.assertFalse(vp.pathtracer._scene_dirty)

            # Second move (simulating rapid mouse drag) must NOT mark scene dirty and must be sub-25ms
            t0 = time.perf_counter()
            vp._apply_interactive_transform(
                Gf.Vec3d(2.5, 0.2, 0.0),
                Gf.Vec3d(0.0, 35.0, 0.0),
                Gf.Vec3d(1.0, 1.0, 1.0),
                target_prim_path="/World/MovingBox",
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.assertFalse(vp.pathtracer._scene_dirty)
            self.assertLess(dt_ms, 25.0)

            rgb_after = _capture_vp_rgb(vp)
            pt_new = _project_point_to_widget(vp, Gf.Vec3d(2.5, 0.2, 0.0))

            def _redness_at(img: np.ndarray, pt: QPoint) -> float:
                h, w, _ = img.shape
                dpr = vp.devicePixelRatioF()
                px = max(4, min(w - 5, int(pt.x() * dpr)))
                py = max(4, min(h - 5, int(pt.y() * dpr)))
                patch = img[py - 4:py + 5, px - 4:px + 5].astype(np.float32)
                return float((patch[:, :, 0] - patch[:, :, 2]).mean())

            old_before = _redness_at(rgb_before, pt_old)
            old_after = _redness_at(rgb_after, pt_old)
            new_before = _redness_at(rgb_before, pt_new)
            new_after = _redness_at(rgb_after, pt_new)
            self.assertGreater(old_before, old_after + 20.0)
            self.assertGreater(new_after, new_before + 20.0)
        finally:
            vp.pathtracer.cleanup()
            vp.close()

    def test_texture_array_preserves_2k_resolution(self):
        import os
        import tempfile
        from PIL import Image
        from usd_composer.renderer.textures import TextureManager

        vp = HydraViewport()
        vp.resize(64, 64)
        vp.show()
        self.app.processEvents()
        with tempfile.TemporaryDirectory() as tmpdir:
            tex_path = os.path.join(tmpdir, "hi2k.png")
            Image.new("RGBA", (2048, 2048), (120, 200, 90, 255)).save(tex_path)
            vp.makeCurrent()
            try:
                tid = TextureManager.get_texture_array([tex_path])
                self.assertIsNotNone(tid)
                GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, int(tid))
                w = int(GL.glGetTexLevelParameteriv(GL.GL_TEXTURE_2D_ARRAY, 0, GL.GL_TEXTURE_WIDTH))
                h = int(GL.glGetTexLevelParameteriv(GL.GL_TEXTURE_2D_ARRAY, 0, GL.GL_TEXTURE_HEIGHT))
                GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, 0)
                self.assertEqual(w, 2048)
                self.assertEqual(h, 2048)
            finally:
                vp.doneCurrent()
                vp.close()


if __name__ == "__main__":
    unittest.main()
