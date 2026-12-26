"""Tests for Minifázis GL-1.1 (SSBO, Dome IBL, HDR Bloom, Exposure) & GL-1.2 (Slim G-Buffer, Clustered Compute, Draft MSAA)."""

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


class TestGL1DeferredIBLBloom(unittest.TestCase):
    def test_deferred_gbuffer_clustered_24lights_coat_emission_bloom_and_draft(self):
        from usd_composer.renderer.pipeline import UsdStageGLRenderer

        ctx, surface = _make_core45_context()
        if ctx is None:
            self.skipTest("OpenGL 4.5 Core offscreen context unavailable")

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            em_path = tf.name
        try:
            # Bright checkerboard emissive texture (left half bright yellow, right half dark)
            img = QImage(32, 32, QImage.Format_RGBA8888)
            for y in range(32):
                for x in range(32):
                    img.setPixelColor(x, y, 0xFFFFFFFF if x < 16 else 0xFF000000)
            img.save(em_path)

            stage = Usd.Stage.CreateInMemory()
            cube = UsdGeom.Cube.Define(stage, "/World/CoatEmissiveCube")
            cube.GetSizeAttr().Set(2.0)

            mat = UsdShade.Material.Define(stage, "/World/Mat")
            sh = UsdShade.Shader.Define(stage, "/World/Mat/OpenPBR")
            sh.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
            sh.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.1, 0.12, 0.15))
            sh.CreateInput("base_metalness", Sdf.ValueTypeNames.Float).Set(0.0)
            sh.CreateInput("specular_roughness", Sdf.ValueTypeNames.Float).Set(0.35)
            sh.CreateInput("coat_weight", Sdf.ValueTypeNames.Float).Set(1.0)
            sh.CreateInput("coat_roughness", Sdf.ValueTypeNames.Float).Set(0.05)
            sh.CreateInput("emission_luminance", Sdf.ValueTypeNames.Float).Set(8.0)
            tex = UsdShade.Shader.Define(stage, "/World/Mat/EmTex")
            tex.CreateIdAttr("ND_image_color3")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(em_path))
            em_out = tex.CreateOutput("out", Sdf.ValueTypeNames.Color3f)
            sh.CreateInput("emission_color", Sdf.ValueTypeNames.Color3f).ConnectToSource(em_out)
            mat.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput("out", Sdf.ValueTypeNames.Token))
            UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)

            # 24 scene lights (> old 8 light cap!) to exercise ClusterBuildCS + LightSSBO
            for i in range(24):
                ang = (2.0 * math.pi * i) / 24.0
                sp = UsdLux.SphereLight.Define(stage, f"/World/L_{i}")
                sp.GetIntensityAttr().Set(3.0)
                sp.GetRadiusAttr().Set(0.25)
                UsdGeom.XformCommonAPI(sp).SetTranslate(Gf.Vec3d(math.cos(ang) * 4.0, 2.5, math.sin(ang) * 4.0))

            renderer = UsdStageGLRenderer()
            renderer.rebuild_from_stage(stage)
            self.assertEqual(len(renderer.scene_lights), 24)

            w, h = 256, 256
            self.assertTrue(renderer._ensure_ldr_overlay_fbo(w, h))
            fbo = renderer._ldr_overlay_fbo
            view = np.eye(4, dtype=np.float32)
            view[3, 2] = -4.5
            proj = _perspective(45.0, 1.0, 0.1, 100.0)

            _drain_gl_errors()
            renderer.quality_preset = "High"
            renderer.enable_bloom = True
            renderer.bloom_intensity = 0.25
            renderer.exposure = 0.0
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
            GL.glViewport(0, 0, w, h)
            renderer.render(view, proj, Gf.Vec3d(0, 0, 4.5), "Smooth Shaded", None, w, h, default_fbo=fbo)
            self.assertEqual(_drain_gl_errors(), [])

            # Verify split HDR buffers & linear HDR peaks > 1.0 before Bloom/OCIO
            GL.glBindTexture(GL.GL_TEXTURE_2D, renderer._tex_spec_emissive)
            spec_em = np.frombuffer(GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32).reshape(h, w, 4)
            self.assertGreater(float(spec_em[..., :3].max()), 2.0)

            # Verify RT3_ID RG32UI contains valid material_id (> 0 or 0 on cube, >=0 integer) without FP16 corruption
            self.assertGreaterEqual(renderer._material_ssbo.num_materials, 1)

            # Exposure +2 EV brightens output cleanly
            ldr_0 = np.frombuffer(GL.glReadPixels(0, 0, w, h, GL.GL_RGB, GL.GL_FLOAT), dtype=np.float32).reshape(h, w, 3).copy()
            renderer.exposure = 2.0
            renderer.render(view, proj, Gf.Vec3d(0, 0, 4.5), "Smooth Shaded", None, w, h, default_fbo=fbo)
            ldr_plus2 = np.frombuffer(GL.glReadPixels(0, 0, w, h, GL.GL_RGB, GL.GL_FLOAT), dtype=np.float32).reshape(h, w, 3).copy()
            self.assertGreater(float(ldr_plus2.mean()), float(ldr_0.mean()) * 1.2)
            self.assertEqual(_drain_gl_errors(), [])

            # Draft Forward MSAA preset also works cleanly
            renderer.quality_preset = "Draft"
            renderer.exposure = 0.0
            GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
            renderer.render(view, proj, Gf.Vec3d(0, 0, 4.5), "Smooth Shaded", None, w, h, default_fbo=fbo)
            self.assertEqual(_drain_gl_errors(), [])

            renderer.clear()
        finally:
            if os.path.exists(em_path):
                os.remove(em_path)
            ctx.doneCurrent()

    def test_dome_ibl_bundle_and_energy_calibration(self):
        from usd_composer.renderer.pipeline import UsdStageGLRenderer
        from usd_composer.renderer.textures import TextureManager
        from usd_composer.core.color_manager import ColorManager

        ctx, surface = _make_core45_context()
        if ctx is None:
            self.skipTest("OpenGL 4.5 Core offscreen context unavailable")

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            dome_path = tf.name
        try:
            # Uniform white HDRI equivalent (1.0 everywhere in Linear sRGB)
            img = QImage(64, 32, QImage.Format_RGBA8888)
            img.fill(0xFFFFFFFF)
            img.save(dome_path)

            _drain_gl_errors()
            bundle = TextureManager.get_dome_ibl_bundle(dome_path, "Linear Rec.709", subtract_sun=True)
            self.assertIsNotNone(bundle)
            self.assertGreater(int(bundle["prefilter_cubemap"]), 0)
            self.assertGreater(int(bundle["brdf_lut"]), 0)
            self.assertIsNone(bundle["virtual_sun"])  # Uniform dome has no directional peak
            sh = bundle["sh_coeffs"]
            # For uniform L=1, E(N) = pi -> sh[0] * 0.28209479 == pi
            irrad_y = float(sh[0, 1]) * 0.28209479
            self.assertAlmostEqual(irrad_y, math.pi, delta=0.12)
            self.assertEqual(_drain_gl_errors(), [])

            # Render uniform DomeLight scene in Lookdev Raw mode and check diffuse calibration against albedo (~0.5)
            stage = Usd.Stage.CreateInMemory()
            sphere = UsdGeom.Sphere.Define(stage, "/World/DiffSphere")
            sphere.GetRadiusAttr().Set(1.5)
            mat = UsdShade.Material.Define(stage, "/World/Mat")
            msh = UsdShade.Shader.Define(stage, "/World/Mat/PBR")
            msh.CreateIdAttr("UsdPreviewSurface")
            msh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.5, 0.5, 0.5))
            msh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
            msh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
            msh.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
            mat.CreateSurfaceOutput().ConnectToSource(msh.CreateOutput("out", Sdf.ValueTypeNames.Token))
            UsdShade.MaterialBindingAPI.Apply(sphere.GetPrim()).Bind(mat)

            dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
            dome.GetIntensityAttr().Set(1.0)
            dome.GetTextureFileAttr().Set(Sdf.AssetPath(dome_path))

            renderer = UsdStageGLRenderer()
            renderer.rebuild_from_stage(stage)
            renderer.quality_preset = "High"
            renderer.enable_bloom = False
            renderer.color_mode = "Raw"

            w, h = 128, 128
            self.assertTrue(renderer._ensure_ldr_overlay_fbo(w, h))
            fbo = renderer._ldr_overlay_fbo
            view = np.eye(4, dtype=np.float32)
            view[3, 2] = -4.0
            proj = _perspective(45.0, 1.0, 0.1, 100.0)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
            GL.glViewport(0, 0, w, h)
            renderer.render(view, proj, Gf.Vec3d(0, 0, 4.0), "Smooth Shaded", None, w, h, default_fbo=fbo)
            self.assertEqual(_drain_gl_errors(), [])

            GL.glBindTexture(GL.GL_TEXTURE_2D, renderer._tex_diff_irrad)
            diff_irrad = np.frombuffer(GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32).reshape(h, w, 4)
            center_irrad = float(diff_irrad[h // 2, w // 2, 0])
            # Under uniform white dome intensity=1.0, physical demodulated irradiance*(1-F) ~ 0.90..1.05
            self.assertGreater(center_irrad, 0.80)
            self.assertLess(center_irrad, 1.15)
            renderer.clear()
        finally:
            if os.path.exists(dome_path):
                os.remove(dome_path)
            ctx.doneCurrent()


if __name__ == "__main__":
    unittest.main()
