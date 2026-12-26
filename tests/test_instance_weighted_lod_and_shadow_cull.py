"""Minifázis 5 verification: Instance-weighted Auto-LOD, Shadow Pass Frustum Culling, and Mega-VBO 120k tuning."""

from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest

import numpy as np
from OpenGL import GL
from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
from PySide6.QtWidgets import QApplication
from pxr import Gf, Usd, UsdGeom, UsdLux

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from usd_composer.renderer import usd_composer_native as _NATIVE  # noqa: E402
from usd_composer.renderer.pipeline import UsdStageGLRenderer  # noqa: E402
from usd_composer.renderer.prim_extractors import openusd_stage_cache_id  # noqa: E402


def _make_grid_mesh(stage: Usd.Stage, path: str, nx: int, ny: int, scale: float = 1.0, offset=(0.0, 0.0, 0.0)) -> UsdGeom.Mesh:
    """Creates a manifold subdivided quad-grid mesh (~2*nx*ny triangles)."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    pts = []
    ox, oy, oz = offset
    for j in range(ny + 1):
        v = (j / float(ny) - 0.5) * scale
        for i in range(nx + 1):
            u = (i / float(nx) - 0.5) * scale
            z_bump = 0.05 * scale * np.sin(u * 3.0) * np.cos(v * 3.0)
            pts.append(Gf.Vec3f(ox + u, oy + v, oz + float(z_bump)))
    counts = []
    indices = []
    stride = nx + 1
    for j in range(ny):
        for i in range(nx):
            i0 = j * stride + i
            i1 = i0 + 1
            i2 = i0 + stride + 1
            i3 = i0 + stride
            counts.append(4)
            indices.extend([i0, i1, i2, i3])
    mesh.GetPointsAttr().Set(pts)
    mesh.GetFaceVertexCountsAttr().Set(counts)
    mesh.GetFaceVertexIndicesAttr().Set(indices)
    return mesh


def _make_box_mesh(stage: Usd.Stage, path: str, center=(0.0, 0.0, 0.0), half=(0.5, 0.5, 0.5)) -> UsdGeom.Mesh:
    cx, cy, cz = center
    hx, hy, hz = half
    pts = [
        Gf.Vec3f(cx - hx, cy - hy, cz - hz),
        Gf.Vec3f(cx + hx, cy - hy, cz - hz),
        Gf.Vec3f(cx + hx, cy + hy, cz - hz),
        Gf.Vec3f(cx - hx, cy + hy, cz - hz),
        Gf.Vec3f(cx - hx, cy - hy, cz + hz),
        Gf.Vec3f(cx + hx, cy - hy, cz + hz),
        Gf.Vec3f(cx + hx, cy + hy, cz + hz),
        Gf.Vec3f(cx - hx, cy + hy, cz + hz),
    ]
    counts = [4, 4, 4, 4, 4, 4]
    indices = [
        0, 3, 2, 1,
        4, 5, 6, 7,
        0, 1, 5, 4,
        2, 3, 7, 6,
        1, 2, 6, 5,
        0, 4, 7, 3,
    ]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetPointsAttr().Set(pts)
    mesh.GetFaceVertexCountsAttr().Set(counts)
    mesh.GetFaceVertexIndicesAttr().Set(indices)
    return mesh


class TestInstanceWeightedLodAndShadowCull(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication([])
        fmt = QSurfaceFormat()
        fmt.setVersion(4, 5)
        fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        fmt.setDepthBufferSize(24)
        cls._surf = QOffscreenSurface()
        cls._surf.setFormat(fmt)
        cls._surf.create()
        cls._ctx = QOpenGLContext()
        cls._ctx.setFormat(fmt)
        assert cls._ctx.create(), "Failed to create headless OpenGL 4.5 context"
        assert cls._ctx.makeCurrent(cls._surf)

    @classmethod
    def tearDownClass(cls):
        if cls._ctx is not None:
            cls._ctx.doneCurrent()

    def setUp(self):
        self.assertTrue(self._ctx.makeCurrent(self._surf))

    def test_01_instance_weighted_auto_lod_and_gl_frametime(self):
        """100x 20k prop + 50x 80k prop + 1x 120k hero: instanced budget triggers, props decimate aggressively, hero preserved, GL frame faster."""
        with tempfile.TemporaryDirectory() as tmpdir:
            usd_path = os.path.join(tmpdir, "instanced_lod_scene.usda")
            stage = Usd.Stage.CreateNew(usd_path)
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)

            # Prototype A: ~20k tris (100x100 quads = 20,000 tris), instanced 100x -> 2.0M tris
            proto_a = _make_grid_mesh(stage, "/World/Protos/Prop20k", 100, 100, scale=1.0)
            proto_a.GetPurposeAttr().Set(UsdGeom.Tokens.guide)  # keep proto invisible, instances reference it

            # Prototype B: ~80k tris (200x200 quads = 80,000 tris), instanced 50x -> 4.0M tris
            proto_b = _make_grid_mesh(stage, "/World/Protos/Prop80k", 200, 200, scale=1.5)
            proto_b.GetPurposeAttr().Set(UsdGeom.Tokens.guide)

            # Hero C: ~120k tris (245x245 quads = 120,050 tris), 1x instance
            hero = _make_grid_mesh(stage, "/World/Hero120k", 245, 245, scale=4.0, offset=(0.0, 0.0, 0.0))

            # Build 100 instances of Prop20k and 50 instances of Prop80k via UsdGeomMesh copies referencing same geometry
            # (or prototype references; C++ content/source dedup detects identical geometry)
            pts_a = proto_a.GetPointsAttr().Get()
            cnt_a = proto_a.GetFaceVertexCountsAttr().Get()
            idx_a = proto_a.GetFaceVertexIndicesAttr().Get()
            for i in range(100):
                m = UsdGeom.Mesh.Define(stage, f"/World/Props20k/Inst_{i:03d}")
                m.GetPointsAttr().Set(pts_a)
                m.GetFaceVertexCountsAttr().Set(cnt_a)
                m.GetFaceVertexIndicesAttr().Set(idx_a)
                xf = UsdGeom.Xformable(m)
                xf.AddTranslateOp().Set(Gf.Vec3d((i % 10) * 2.0 - 9.0, 0.0, (i // 10) * 2.0 - 9.0))

            pts_b = proto_b.GetPointsAttr().Get()
            cnt_b = proto_b.GetFaceVertexCountsAttr().Get()
            idx_b = proto_b.GetFaceVertexIndicesAttr().Get()
            for i in range(50):
                m = UsdGeom.Mesh.Define(stage, f"/World/Props80k/Inst_{i:03d}")
                m.GetPointsAttr().Set(pts_b)
                m.GetFaceVertexCountsAttr().Set(cnt_b)
                m.GetFaceVertexIndicesAttr().Set(idx_b)
                xf = UsdGeom.Xformable(m)
                xf.AddTranslateOp().Set(Gf.Vec3d((i % 10) * 2.5 - 11.0, 2.0, (i // 10) * 2.5 - 5.0))

            # Remove guide protos so only 100 + 50 + 1 = 151 renderable instances remain
            stage.RemovePrim("/World/Protos")
            stage.Save()

            # 1) Verify C++ extraction dual-budget & instance-weighted ratios directly
            with openusd_stage_cache_id(stage) as sid:
                res_off = _NATIVE.usd_extract_stage_meshes(
                    int(sid), 0.0, [], [], True, 0, False, True,
                    False, 8_000_000, 25_000, 2_000_000,
                )
                res_on = _NATIVE.usd_extract_stage_meshes(
                    int(sid), 0.0, [], [], True, 0, False, True,
                    True, 8_000_000, 25_000, 2_000_000,
                )

            st_off = res_off["stats"]
            st_on = res_on["stats"]
            self.assertEqual(st_off["total_instances"], 151)
            self.assertEqual(st_off["unique_protos"], 3)
            self.assertFalse(st_off["lod_applied"])
            self.assertEqual(st_off["raw_total_tris"], 100 * 20_000 + 50 * 80_000 + 120_050)

            self.assertTrue(st_on["lod_applied"])
            self.assertLessEqual(st_on["lod_instanced_tris"], 2_050_000)

            # Check per-prototype reduction ratios
            m_20k = res_on["meshes"]["/World/Props20k/Inst_000"]["proto"]
            m_80k = res_on["meshes"]["/World/Props80k/Inst_000"]["proto"]
            m_hero = res_on["meshes"]["/World/Hero120k"]["proto"]

            tris_20k = len(m_20k["verts"]) // 3
            tris_80k = len(m_80k["verts"]) // 3
            tris_hero = len(m_hero["verts"]) // 3
            ratio_20k = tris_20k / 20_000.0
            ratio_80k = tris_80k / 80_000.0
            ratio_hero = tris_hero / 120_050.0

            print(
                f"[Minifázis 5 LOD] raw_inst={st_on['raw_total_tris']:,} -> lod_inst={st_on['lod_instanced_tris']:,} | "
                f"100x20k={tris_20k} ({ratio_20k:.2%}), 50x80k={tris_80k} ({ratio_80k:.2%}), 1x120k_hero={tris_hero} ({ratio_hero:.2%})"
            )
            self.assertLess(ratio_20k, ratio_80k)
            self.assertLess(ratio_20k, ratio_hero * 0.5)
            self.assertGreaterEqual(ratio_hero, 0.95)

            # 2) Compare OpenGL frame time with Auto-LOD OFF vs ON
            renderer = UsdStageGLRenderer()
            try:
                renderer.auto_lod_poly_budget = 8_000_000
                renderer.auto_lod_instanced_budget = 2_000_000

                eye = Gf.Vec3d(0, 12, 24)
                view = Gf.Matrix4d().SetLookAt(eye, Gf.Vec3d(0, 0, 0), Gf.Vec3d(0, 1, 0))
                fr = Gf.Frustum()
                fr.SetPerspective(45.0, 640.0 / 360.0, 0.1, 500.0)
                proj = fr.ComputeProjectionMatrix()

                fbo = GL.glGenFramebuffers(1)
                color_tex = GL.glGenTextures(1)
                depth_rbo = GL.glGenRenderbuffers(1)
                GL.glBindTexture(GL.GL_TEXTURE_2D, color_tex)
                GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, 640, 360, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, None)
                GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, depth_rbo)
                GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_DEPTH24_STENCIL8, 640, 360)
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
                GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, color_tex, 0)
                GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_STENCIL_ATTACHMENT, GL.GL_RENDERBUFFER, depth_rbo)

                def _bench_gl(lod_enabled: bool) -> float:
                    renderer.auto_lod_enabled = lod_enabled
                    renderer.rebuild_from_stage(stage, 0.0)
                    for _ in range(2):
                        renderer.render(view, proj, eye, viewport_width=640, viewport_height=360, default_fbo=int(fbo))
                    GL.glFinish()
                    t0 = time.perf_counter()
                    for _ in range(10):
                        renderer.render(view, proj, eye, viewport_width=640, viewport_height=360, default_fbo=int(fbo))
                    GL.glFinish()
                    return (time.perf_counter() - t0) * 100.0  # ms per frame

                ms_off = _bench_gl(False)
                ms_on = _bench_gl(True)
                err = GL.glGetError()
                self.assertEqual(err, GL.GL_NO_ERROR)
                print(f"[Minifázis 5 GL Frame] Auto-LOD OFF={ms_off:.2f} ms/frame | Auto-LOD ON={ms_on:.2f} ms/frame")
                self.assertLess(ms_on, ms_off)

                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
                GL.glDeleteFramebuffers(1, [fbo])
                GL.glDeleteTextures([color_tex])
                GL.glDeleteRenderbuffers(1, [depth_rbo])
            finally:
                renderer.clear()

    def test_02_shadow_frustum_culling_and_megavbo_120k(self):
        """Shadow pass culls objects outside light frustum while preserving shadows of off-camera casters; Mega-VBO accepts 75k-vert static mesh."""
        with tempfile.TemporaryDirectory() as tmpdir:
            usd_path = os.path.join(tmpdir, "shadow_cull_scene.usda")
            stage = Usd.Stage.CreateNew(usd_path)
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)

            # Ground plane at y=0
            _make_grid_mesh(stage, "/World/Ground", 10, 10, scale=20.0, offset=(0.0, 0.0, 0.0))
            # Caster A: inside SpotLight frustum at (0, 2, 0), will be OUTSIDE camera frustum when camera looks at (0, 0, 5)
            _make_box_mesh(stage, "/World/CasterInsideLight", center=(0.0, 2.0, -2.0), half=(1.2, 1.2, 1.2))
            # Caster B: far outside SpotLight frustum at (250, 2, 250)
            _make_box_mesh(stage, "/World/CasterOutsideLight", center=(250.0, 2.0, 250.0), half=(1.0, 1.0, 1.0))

            # Also add 4 small static meshes + 1 static 75k-vert mesh (25k quads = 75k+ tri verts) for Mega-VBO 120k test
            _make_grid_mesh(stage, "/World/Mega75k", 112, 112, scale=1.0, offset=(6.0, 0.5, 0.0))
            for k in range(4):
                _make_box_mesh(stage, f"/World/MegaSmall_{k}", center=(8.0 + k * 0.5, 0.5, 0.0), half=(0.1, 0.1, 0.1))

            # SpotLight above (0, 10, -2) pointing straight down -Y
            spot = UsdLux.SphereLight.Define(stage, "/World/SpotLight")
            spot.GetIntensityAttr().Set(800.0)
            spot_xf = UsdGeom.Xformable(spot)
            spot_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 10.0, -2.0))
            spot_xf.AddRotateXOp().Set(-90.0)
            shapi = UsdLux.ShapingAPI.Apply(spot.GetPrim())
            shapi.GetShapingConeAngleAttr().Set(35.0)
            stage.Save()

            renderer = UsdStageGLRenderer()
            try:
                renderer.enable_shadows = True
                renderer.lighting_mode = "Scene Lights"
                renderer.rebuild_from_stage(stage, 0.0)

                # Check Mega-VBO 120k threshold: Mega75k has 112*112*6 = 75,264 vertices (>60k, <=120k)
                renderer._ensure_mega_vbo()
                mega_paths = {renderer.batches[i].prim_path for i in renderer._mega_batch_set}
                self.assertIn("/World/Mega75k", mega_paths)

                # Move SpotLight to (0, 8, -8) pointing toward (0, 0, 0): local -Z rotated Y=180 then X=-45 -> (0, -0.707, +0.707)
                spot_xf.ClearXformOpOrder()
                spot_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 8.0, -8.0))
                spot_xf.AddRotateYOp().Set(180.0)
                spot_xf.AddRotateXOp().Set(-45.0)
                renderer.rebuild_from_stage(stage, 0.0)

                # Render with camera looking at Ground z=+3..+6 (Caster at z=-2 is outside camera frustum)
                fbo = GL.glGenFramebuffers(1)
                color_tex = GL.glGenTextures(1)
                depth_rbo = GL.glGenRenderbuffers(1)
                GL.glBindTexture(GL.GL_TEXTURE_2D, color_tex)
                GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, 320, 240, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, None)
                GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, depth_rbo)
                GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_DEPTH24_STENCIL8, 320, 240)
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
                GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, color_tex, 0)
                GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_STENCIL_ATTACHMENT, GL.GL_RENDERBUFFER, depth_rbo)

                eye = Gf.Vec3d(0, 6, 8)
                view = Gf.Matrix4d().SetLookAt(eye, Gf.Vec3d(0, 0, 2.5), Gf.Vec3d(0, 1, 0))
                fr = Gf.Frustum()
                fr.SetPerspective(35.0, 320.0 / 240.0, 0.1, 500.0)
                proj = fr.ComputeProjectionMatrix()

                renderer.render(view, proj, eye, viewport_width=320, viewport_height=240, default_fbo=int(fbo))
                cull_stats = getattr(renderer, "_last_shadow_cull_stats", {})
                print(f"[Minifázis 5 Shadow Cull] {cull_stats}")
                self.assertGreaterEqual(cull_stats.get("lights", 0), 1)
                self.assertGreaterEqual(cull_stats.get("culled_draws", 0), 1)
                self.assertGreaterEqual(cull_stats.get("drawn_draws", 0), 2)

                # Verify Headlight mode shadow pass also runs cleanly with 0 GL errors
                renderer.lighting_mode = "Headlight"
                renderer.invalidate_shadow_cache()
                renderer.render(view, proj, eye, viewport_width=320, viewport_height=240, default_fbo=int(fbo))
                self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)

                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
                GL.glDeleteFramebuffers(1, [fbo])
                GL.glDeleteTextures([color_tex])
                GL.glDeleteRenderbuffers(1, [depth_rbo])
            finally:
                renderer.clear()


if __name__ == "__main__":
    unittest.main()
