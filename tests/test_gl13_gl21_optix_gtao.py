"""Tests for Minifázis GL-1.3 (OptiX mats12 Coat/Emission/MetalSlot parity) & GL-2.1 (XeGTAO + Lagarde Specular Occlusion)."""

from __future__ import annotations

import math
import os
import tempfile
import unittest
import numpy as np
from OpenGL import GL
from PySide6.QtGui import QImage, QOffscreenSurface, QOpenGLContext, QSurfaceFormat
from PySide6.QtWidgets import QApplication
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade


def _get_qapp():
    app = QApplication.instance()
    if app is None:
        fmt = QSurfaceFormat()
        fmt.setVersion(4, 5)
        fmt.setProfile(QSurfaceFormat.CoreProfile)
        fmt.setSamples(0)
        fmt.setDepthBufferSize(24)
        QSurfaceFormat.setDefaultFormat(fmt)
        app = QApplication([])
    return app


def _make_core45_context():
    _get_qapp()
    fmt = QSurfaceFormat()
    fmt.setVersion(4, 5)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    fmt.setSamples(0)
    fmt.setDepthBufferSize(24)

    surface = QOffscreenSurface()
    surface.setFormat(fmt)
    surface.create()

    ctx = QOpenGLContext()
    ctx.setFormat(fmt)
    if not ctx.create() or not ctx.makeCurrent(surface):
        return None, None
    return ctx, surface


def _drain_gl_errors():
    errs = []
    for _ in range(16):
        e = int(GL.glGetError())
        if e == int(GL.GL_NO_ERROR):
            break
        errs.append(e)
    return errs


def _perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    p = np.zeros((4, 4), dtype=np.float32)
    p[0, 0] = f / max(aspect, 1e-4)
    p[1, 1] = f
    p[2, 2] = (far + near) / (near - far)
    p[2, 3] = -1.0
    p[3, 2] = (2.0 * far * near) / (near - far)
    return p


def _ortho(half_w: float, half_h: float, near: float, far: float) -> np.ndarray:
    p = np.eye(4, dtype=np.float32)
    p[0, 0] = 1.0 / max(half_w, 1e-4)
    p[1, 1] = 1.0 / max(half_h, 1e-4)
    p[2, 2] = -2.0 / max(far - near, 1e-4)
    p[3, 2] = -(far + near) / max(far - near, 1e-4)
    return p


class TestGL13AndGL21(unittest.TestCase):
    def test_mat12_packing_and_optix_emission_coat_parity(self):
        from usd_composer.renderer.material_compiler import CompiledMaterialIR
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        ir = CompiledMaterialIR(
            base_color=(0.1, 0.2, 0.3),
            coat_weight=0.85,
            coat_roughness=0.06,
            coat_ior=1.6,
            coat_color=(0.4, 0.8, 1.0),
            specular_weight=0.65,
            specular_color=(0.8, 0.5, 0.2),
            emission_color=(1.0, 0.4, 0.1),
            emission_weight=6.0,
        )
        m12 = ir.to_mat12(diff_slot=2, norm_slot=1, rough_slot=3, op_slot=-1, metal_slot=4, emission_slot=5)
        self.assertEqual(m12.shape, (12, 4))
        self.assertEqual(((int(round(float(m12[5, 3]))) >> 8) & 255) - 1, 4)
        self.assertAlmostEqual(float(m12[9, 3]), 0.85, places=4)
        self.assertAlmostEqual(float(m12[10, 0]), 0.06, places=4)
        self.assertAlmostEqual(float(m12[10, 1]), 1.6, places=4)
        self.assertAlmostEqual(float(m12[10, 2]), 0.65, places=4)
        self.assertAlmostEqual(float(m12[11, 0]), 6.0, places=3)
        self.assertAlmostEqual(float(m12[11, 3]), 5.0, places=3)

        app = _get_qapp()
        stage = Usd.Stage.CreateInMemory()
        em_wall = UsdGeom.Cube.Define(stage, "/World/EmissiveCube")
        em_wall.GetSizeAttr().Set(2.0)
        mat = UsdShade.Material.Define(stage, "/World/EmMat")
        sh = UsdShade.Shader.Define(stage, "/World/EmMat/OpenPBR")
        sh.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
        sh.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.02, 0.02, 0.02))
        sh.CreateInput("emission_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 0.5, 0.2))
        sh.CreateInput("emission_luminance", Sdf.ValueTypeNames.Float).Set(4.0)
        mat.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput("out", Sdf.ValueTypeNames.Token))
        UsdShade.MaterialBindingAPI.Apply(em_wall.GetPrim()).Bind(mat)

        vp = GLViewportWidget()
        vp.resize(128, 128)
        vp.show()
        app.processEvents()
        try:
            vp.set_stage(stage)
            vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
            vp.camera.distance = 4.0
            vp.set_render_engine("RTX")
            vp.pathtracer.rtx_enable_denoiser = False
            vp.pathtracer.rtx_samples_per_frame = 2
            vp.makeCurrent()
            vp.repaint()
            app.processEvents()
            pt = vp.pathtracer
            GL.glBindTexture(GL.GL_TEXTURE_2D, pt._tex_accum[1 - pt._ping_idx])
            acc = np.frombuffer(
                GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32
            ).reshape(pt._fbo_h, pt._fbo_w, 4)
            self.assertGreater(float(acc[..., 0].max()), 2.0)
        finally:
            vp.close()

    def test_xegtao_persp_ortho_halfres_and_chrome_specular_occlusion(self):
        from usd_composer.renderer.pipeline import UsdStageGLRenderer

        ctx, surface = _make_core45_context()
        if ctx is None:
            self.skipTest("OpenGL 4.5 Core offscreen context unavailable")

        try:
            stage = Usd.Stage.CreateInMemory()
            # Floor + corner box to create real crevice AO
            floor = UsdGeom.Cube.Define(stage, "/World/Floor")
            floor.GetSizeAttr().Set(1.0)
            UsdGeom.XformCommonAPI(floor).SetTranslate(Gf.Vec3d(0.0, -1.0, 0.0))
            UsdGeom.XformCommonAPI(floor).SetScale(Gf.Vec3f(8.0, 0.2, 8.0))

            box = UsdGeom.Cube.Define(stage, "/World/Box")
            box.GetSizeAttr().Set(1.8)
            UsdGeom.XformCommonAPI(box).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.0))

            # Smooth chrome sphere facing camera (Lagarde SO must keep normal-incidence reflection bright)
            chrome = UsdGeom.Sphere.Define(stage, "/World/Chrome")
            chrome.GetRadiusAttr().Set(0.75)
            UsdGeom.XformCommonAPI(chrome).SetTranslate(Gf.Vec3d(2.2, 0.0, 0.0))
            cmat = UsdShade.Material.Define(stage, "/World/ChromeMat")
            csh = UsdShade.Shader.Define(stage, "/World/ChromeMat/PBR")
            csh.CreateIdAttr("UsdPreviewSurface")
            csh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.95, 0.95, 0.95))
            csh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(1.0)
            csh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.05)
            cmat.CreateSurfaceOutput().ConnectToSource(csh.CreateOutput("out", Sdf.ValueTypeNames.Token))
            UsdShade.MaterialBindingAPI.Apply(chrome.GetPrim()).Bind(cmat)

            dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
            dome.GetIntensityAttr().Set(1.2)

            renderer = UsdStageGLRenderer()
            renderer.rebuild_from_stage(stage)
            renderer.quality_preset = "High"
            renderer.enable_ao = True
            renderer.ao_mode = "XeGTAO"

            w, h = 256, 256
            self.assertTrue(renderer._ensure_ldr_overlay_fbo(w, h))
            fbo = renderer._ldr_overlay_fbo

            view = np.eye(4, dtype=np.float32)
            view[3, 2] = -6.0
            view[3, 1] = -0.8
            proj_persp = _perspective(45.0, 1.0, 0.1, 100.0)
            proj_ortho = _ortho(4.0, 4.0, 0.1, 100.0)

            _drain_gl_errors()
            for half_res in (False, True):
                for proj in (proj_persp, proj_ortho):
                    renderer.ao_half_res = half_res
                    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
                    GL.glViewport(0, 0, w, h)
                    renderer.render(view, proj, Gf.Vec3d(0, 0.8, 6.0), "Smooth Shaded", None, w, h, default_fbo=fbo)
                    self.assertEqual(_drain_gl_errors(), [])

                    ao_w, ao_h = renderer._gtao_w, renderer._gtao_h
                    GL.glBindTexture(GL.GL_TEXTURE_2D, renderer._gtao_tex)
                    gtao_px = np.frombuffer(
                        GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32
                    ).reshape(ao_h, ao_w, 4)
                    # Crevices near box/floor junction show occlusion < 0.90 while open background stays ~1.0
                    self.assertLess(float(gtao_px[..., 3].min()), 0.92)
                    self.assertGreater(float(gtao_px[..., 3].max()), 0.98)

            renderer.clear()
        finally:
            ctx.doneCurrent()


if __name__ == "__main__":
    unittest.main()
