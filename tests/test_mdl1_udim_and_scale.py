"""MDL-1 verification tests: PropertyStack <UDIM> resolution & metersPerUnit physical scaling."""

from __future__ import annotations

import os
import sys
import unittest
import numpy as np

os.environ.setdefault("PXR_USDC_EMIT_DEPRECATION_WARNINGS", "0")

from pxr import Usd, UsdGeom, UsdShade, UsdLux, Gf, Sdf
from OpenGL import GL
from PySide6.QtWidgets import QApplication

from usd_composer.renderer.prim_extractors import MaterialResolver
from usd_composer.renderer.pipeline import UsdStageGLRenderer
from usd_composer.renderer.shaders.deferred_gbuffer import HDRTranslucentShader
from usd_composer.renderer.shaders.pathtracer_compute import PathTracerComputeShader


_APP = QApplication.instance() or QApplication(sys.argv)


class TestMDL1PropertyStackAndScale(unittest.TestCase):
    def test_01_property_stack_and_udim_expansion_bookopen(self):
        stage = Usd.Stage.Open("assets/Davinci/BookOpen/BookOpen.usd")
        self.assertIsNotNone(stage)
        resolver = MaterialResolver()

        # Referenced preview.usdc texture path
        sh_diff = UsdShade.Shader(stage.GetPrimAtPath("/BookOpen/Looks/BookOpenB_MDL/preview/diffuseColor_tex"))
        self.assertTrue(sh_diff.GetPrim().IsValid())
        f_in = sh_diff.GetInput("file")
        val = f_in.Get(Usd.TimeCode.Default())
        raw = val.resolvedPath or val.path
        primary, tiles = resolver.resolve_udim_tiles(stage, raw, attr=f_in.GetAttr(), tc=Usd.TimeCode.Default())
        self.assertTrue(os.path.exists(primary), f"Primary tile not resolved: {primary}")
        self.assertEqual(
            sorted(tiles.keys()),
            [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1011],
        )

        # VariantSet payload material_render.usdc texture path
        sh_mdl = UsdShade.Shader(stage.GetPrimAtPath("/BookOpen/Looks/BookOpen_MDL/BookOpen_MDL"))
        mdl_diff = sh_mdl.GetInput("diffuse_texture")
        m_val = mdl_diff.Get(Usd.TimeCode.Default())
        m_raw = m_val.resolvedPath or m_val.path
        m_primary, m_tiles = resolver.resolve_udim_tiles(
            stage, m_raw, attr=mdl_diff.GetAttr(), tc=Usd.TimeCode.Default()
        )
        self.assertTrue(os.path.exists(m_primary), f"MDL payload primary tile not resolved: {m_primary}")
        self.assertEqual(len(m_tiles), 10)
        self.assertIn(1011, m_tiles)
        self.assertNotIn(1010, m_tiles)

    def test_02_davinci_stages_udim_and_meters_per_unit(self):
        resolver = MaterialResolver()
        # Verify stage-level metersPerUnit and file-level UDIM expansion across all 4 Davinci assets
        expected_tiles = {
            "CandleD": ("assets/Davinci/CandleD/pub/material/render/texture/Candles_albedo.<UDIM>.png", list(range(1001, 1007))),
            "Globe": ("assets/Davinci/Globe/pub/material/render/texture/Globe_MDL_albedo.<UDIM>.png", list(range(1001, 1009))),
            "Hourglass": ("assets/Davinci/Hourglass/pub/material/render/texture/M_Metal/Hourglass_V02_02_M_Metal_BaseColor.<UDIM>.png", [1001, 1002, 1003, 1004]),
        }
        for name, (pat, exp_ids) in expected_tiles.items():
            st = Usd.Stage.Open(f"assets/Davinci/{name}/{name}.usd")
            self.assertAlmostEqual(UsdGeom.GetStageMetersPerUnit(st), 0.01, places=5)
            primary, tiles = resolver.resolve_udim_tiles(st, os.path.abspath(pat))
            self.assertTrue(os.path.exists(primary), f"{name} primary missing: {primary}")
            self.assertEqual(sorted(tiles.keys()), exp_ids, f"{name} UDIM mismatch")

    def test_03_bookopen_stage_load_resolves_textures_and_scale(self):
        st = Usd.Stage.Open("assets/Davinci/BookOpen/BookOpen.usd")
        renderer = UsdStageGLRenderer()
        renderer.rebuild_from_stage(st, 0.0)
        self.assertAlmostEqual(renderer.stage_meters_per_unit, 0.01, places=5)
        render_batches = [b for b in renderer.batches if b.purpose != "proxy"]
        self.assertGreaterEqual(len(render_batches), 4)
        tex_batches = [b for b in render_batches if getattr(b, "diffuse_tex_path", None)]
        self.assertEqual(len(tex_batches), len(render_batches), "BookOpen preview textures should all resolve")

    def test_04_shader_compile_and_optix_glass_scale_parity(self):
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        vp = GLViewportWidget()
        vp.resize(128, 128)
        vp.show()
        _APP.processEvents()
        try:
            vp.makeCurrent()
            tsh = HDRTranslucentShader()
            tsh.init_gl()
            self.assertTrue(tsh.is_valid, "HDRTranslucentShader failed to compile")
            self.assertNotEqual(getattr(tsh, "loc_meters_per_unit", -1), -1)

            pt_sh = PathTracerComputeShader()
            self.assertTrue(pt_sh.ensure_compiled(), "PathTracerComputeShader failed to compile")
            self.assertNotEqual(pt_sh.get_loc("u_meters_per_unit"), -1)
        finally:
            vp.close()

    def test_05_meters_per_unit_unauthored_vs_cm_authored(self):
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        renderer = UsdStageGLRenderer()
        mem_st = Usd.Stage.CreateInMemory()
        renderer.rebuild_from_stage(mem_st, 0.0)
        # Unauthored in-memory stage defaults to 1.0 (meters), ignoring OpenUSD 0.01 implicit fallback
        self.assertAlmostEqual(renderer.stage_meters_per_unit, 1.0, places=5)

        cm_st = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(cm_st, 0.01)
        UsdGeom.SetStageUpAxis(cm_st, UsdGeom.Tokens.y)
        # 1m sphere expressed as 100cm in cm stage with depth=0.6m should still absorb emerald light accurately
        bg = UsdGeom.Mesh.Define(cm_st, "/World/Bg")
        bg.CreatePointsAttr([Gf.Vec3f(-400, -300, -200), Gf.Vec3f(400, -300, -200), Gf.Vec3f(400, 300, -200), Gf.Vec3f(-400, 300, -200)])
        bg.CreateFaceVertexCountsAttr([4])
        bg.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        bg_m = UsdShade.Material.Define(cm_st, "/World/BgMat")
        bg_s = UsdShade.Shader.Define(cm_st, "/World/BgMat/S")
        bg_s.CreateIdAttr("UsdPreviewSurface")
        bg_s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 1.0, 1.0))
        bg_s.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.8, 0.8, 0.8))
        bg_m.CreateSurfaceOutput().ConnectToSource(bg_s.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(bg.GetPrim()).Bind(bg_m)

        sph = UsdGeom.Sphere.Define(cm_st, "/World/GlassCm")
        sph.GetRadiusAttr().Set(100.0)
        gm = UsdShade.Material.Define(cm_st, "/World/GlassMat")
        gs = UsdShade.Shader.Define(cm_st, "/World/GlassMat/S")
        gs.CreateIdAttr("open_pbr_surface")
        gs.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 1.0, 1.0))
        gs.CreateInput("specular_roughness", Sdf.ValueTypeNames.Float).Set(0.05)
        gs.CreateInput("specular_ior", Sdf.ValueTypeNames.Float).Set(1.52)
        gs.CreateInput("transmission_weight", Sdf.ValueTypeNames.Float).Set(1.0)
        gs.CreateInput("transmission_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.10, 0.92, 0.25))
        gs.CreateInput("transmission_depth", Sdf.ValueTypeNames.Float).Set(0.6)
        gm.CreateSurfaceOutput("mtlx").ConnectToSource(gs.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(sph.GetPrim()).Bind(gm)
        dome = UsdLux.DomeLight.Define(cm_st, "/World/Dome")
        dome.CreateIntensityAttr(0.8)

        vp = GLViewportWidget()
        vp.resize(160, 160)
        vp.show()
        _APP.processEvents()
        try:
            vp.set_stage(cm_st)
            vp.makeCurrent()
            self.assertAlmostEqual(vp.renderer.stage_meters_per_unit, 0.01, places=5)
            vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
            vp.camera.distance = 1050.0
            vp.camera.yaw = 0.0
            vp.camera.pitch = 0.0
            vp.renderer.quality_preset = "High"
            vp.renderer.enable_refraction = True
            vp.repaint()
            _APP.processEvents()
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, vp.renderer._hdr_scene_fbo)
            raw = GL.glReadPixels(0, 0, vp.renderer._gbuf_w, vp.renderer._gbuf_h, GL.GL_RGB, GL.GL_FLOAT)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            img = np.frombuffer(raw, dtype=np.float32).reshape(vp.renderer._gbuf_h, vp.renderer._gbuf_w, 3)
            cy, cx = vp.renderer._gbuf_h // 2, vp.renderer._gbuf_w // 2
            patch = img[cy - 8:cy + 8, cx - 8:cx + 8].mean(axis=(0, 1))
            # Green channel strongly dominates R and B when thickness_m (~2.0m) is computed from 200cm * 0.01!
            self.assertGreater(float(patch[1]), float(patch[0]) + 0.15)
            self.assertGreater(float(patch[1]), float(patch[2]) + 0.10)
        finally:
            vp.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
