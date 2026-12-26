"""Tests for 1D: Smart Initial Frame (A1) and Empty Scene Lights RTX UX (B1)."""

from __future__ import annotations

import os
import unittest
import numpy as np
from OpenGL import GL
from PySide6.QtWidgets import QApplication
from pxr import Gf, Usd, UsdGeom, UsdLux

from usd_composer.ui.viewport.viewport_widget import GLViewportWidget


class TestCameraAutoframeAndEmptySceneLights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_a1_smart_initial_frame_and_user_camera_preservation(self):
        stage = Usd.Stage.CreateInMemory()
        cube = UsdGeom.Cube.Define(stage, "/World/OffsetCube")
        cube.AddTranslateOp().Set(Gf.Vec3d(25.0, 10.0, -15.0))
        cube.GetSizeAttr().Set(4.0)

        vp = GLViewportWidget()
        vp.resize(160, 120)
        vp.show()
        self.app.processEvents()
        try:
            self.assertFalse(vp._camera_user_modified)
            vp.set_stage(stage)

            # Untouched factory camera should auto-frame the offset cube
            self.assertAlmostEqual(float(vp.camera.target[0]), 25.0, delta=0.5)
            self.assertAlmostEqual(float(vp.camera.target[1]), 10.0, delta=0.5)
            self.assertAlmostEqual(float(vp.camera.target[2]), -15.0, delta=0.5)

            # Simulate user camera navigation; subsequent stage switch must NOT override it
            vp._camera_user_modified = True
            vp.camera.target = Gf.Vec3d(1.0, 2.0, 3.0)
            vp.camera.distance = 42.0

            stage2 = Usd.Stage.CreateInMemory()
            sphere = UsdGeom.Sphere.Define(stage2, "/World/OtherSphere")
            sphere.AddTranslateOp().Set(Gf.Vec3d(-50.0, 0.0, 0.0))
            vp.set_stage(stage2)

            self.assertAlmostEqual(float(vp.camera.target[0]), 1.0, places=3)
            self.assertAlmostEqual(float(vp.camera.target[1]), 2.0, places=3)
            self.assertAlmostEqual(float(vp.camera.target[2]), 3.0, places=3)
            self.assertAlmostEqual(float(vp.camera.distance), 42.0, places=3)
        finally:
            vp.close()

    def test_b1_empty_scene_lights_primary_miss_bg_and_hud_warning(self):
        stage = Usd.Stage.CreateInMemory()
        # A small cube at origin (covers center pixels, background pixels miss)
        cube = UsdGeom.Cube.Define(stage, "/World/CenterCube")
        cube.GetSizeAttr().Set(1.5)

        vp = GLViewportWidget()
        vp.resize(160, 120)
        vp.show()
        self.app.processEvents()
        try:
            vp.renderer.lighting_mode = "Scene Lights"
            vp.set_stage(stage)
            vp.camera.distance = 12.0
            vp.set_render_engine("RTX")
            pt = vp.pathtracer
            pt.rtx_enable_denoiser = False
            pt.rtx_samples_per_frame = 2

            vp.makeCurrent()
            vp.paintGL()
            GL.glFinish()

            idx = 1 - pt._ping_idx
            GL.glBindTexture(GL.GL_TEXTURE_2D, pt._tex_accum[idx])
            acc = np.frombuffer(
                GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT),
                dtype=np.float32,
            ).reshape(pt._fbo_h, pt._fbo_w, 4).copy()
            GL.glBindTexture(GL.GL_TEXTURE_2D, pt._tex_albedo[idx])
            alb = np.frombuffer(
                GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT),
                dtype=np.float32,
            ).reshape(pt._fbo_h, pt._fbo_w, 4).copy()
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            vp.doneCurrent()

            geom = alb[..., :3].max(axis=-1) > 0.1
            miss = alb[..., :3].max(axis=-1) < 1e-4
            self.assertGreater(int(geom.sum()), 100)
            self.assertGreater(int(miss.sum()), 100)

            # Geometry must stay physically unlit (0.0), NO fake GI/headlight!
            self.assertLess(float(acc[..., :3][geom].max()), 1e-4)
            # Primary miss background must be subtle dark gray (0.05, 0.05, 0.06)
            miss_rgb = acc[..., :3][miss].mean(axis=0)
            self.assertAlmostEqual(float(miss_rgb[0]), 0.05, delta=0.008)
            self.assertAlmostEqual(float(miss_rgb[1]), 0.05, delta=0.008)
            self.assertAlmostEqual(float(miss_rgb[2]), 0.06, delta=0.008)

            # HUD warning badge must be visible
            self.assertTrue(vp.hud_light_warn_label.isVisible())

            # Adding a light clears the HUD warning badge
            UsdLux.DistantLight.Define(stage, "/World/Sun").GetIntensityAttr().Set(1.0)
            vp.renderer.rebuild_from_stage(stage, 0.0)
            vp._update_hud()
            self.assertFalse(vp.hud_light_warn_label.isVisible())
        finally:
            vp.close()


if __name__ == "__main__":
    unittest.main()
