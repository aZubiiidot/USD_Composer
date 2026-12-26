"""Minifázis C verification: Persistent Static-Group SSBO, GPU/CPU Screen-Size Culling (Persp & Ortho), Shadow Texel Culling, Overlay Early-Out/Cache, and VRAM Release."""

from __future__ import annotations

import os
import struct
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

from usd_composer.renderer.pipeline import UsdStageGLRenderer  # noqa: E402
from usd_composer.renderer.math_culling import batch_screen_size_cull, is_ortho_projection  # noqa: E402


def _make_box(stage: Usd.Stage, path: str, half: float = 0.5, tx: float = 0.0, ty: float = 0.0, tz: float = 0.0) -> UsdGeom.Mesh:
    mesh = UsdGeom.Mesh.Define(stage, path)
    h = float(half)
    pts = [
        Gf.Vec3f(-h, -h, -h), Gf.Vec3f(h, -h, -h), Gf.Vec3f(h, h, -h), Gf.Vec3f(-h, h, -h),
        Gf.Vec3f(-h, -h, h), Gf.Vec3f(h, -h, h), Gf.Vec3f(h, h, h), Gf.Vec3f(-h, h, h),
    ]
    mesh.GetPointsAttr().Set(pts)
    mesh.GetFaceVertexCountsAttr().Set([4, 4, 4, 4, 4, 4])
    mesh.GetFaceVertexIndicesAttr().Set([
        0, 3, 2, 1,
        4, 5, 6, 7,
        0, 1, 5, 4,
        2, 3, 7, 6,
        1, 2, 6, 5,
        0, 4, 7, 3,
    ])
    xf = UsdGeom.Xformable(mesh)
    xf.AddTranslateOp().Set(Gf.Vec3d(tx, ty, tz))
    return mesh


def _read_indirect_prim_count(cmd_buf: int) -> int:
    GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, int(cmd_buf))
    raw = GL.glGetBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, 16)
    GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
    _, prim_cnt, _, _ = struct.unpack("<4I", bytes(raw))
    return int(prim_cnt)


class TestScreenSizeCullingAndOverlays(unittest.TestCase):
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
        assert cls._ctx.create(), "Failed to create OpenGL 4.5 Core context"
        assert cls._ctx.makeCurrent(cls._surf)

    @classmethod
    def tearDownClass(cls):
        cls._ctx.doneCurrent()

    def _create_fbo(self, w: int, h: int):
        fbo = int(GL.glGenFramebuffers(1))
        ctex = int(GL.glGenTextures(1))
        drbo = int(GL.glGenRenderbuffers(1))
        GL.glBindTexture(GL.GL_TEXTURE_2D, ctex)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, None)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, drbo)
        GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_DEPTH24_STENCIL8, w, h)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, ctex, 0)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_STENCIL_ATTACHMENT, GL.GL_RENDERBUFFER, drbo)
        return fbo, ctex, drbo

    def _delete_fbo(self, fbo: int, ctex: int, drbo: int):
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        GL.glDeleteFramebuffers(1, [fbo])
        GL.glDeleteTextures([ctex])
        GL.glDeleteRenderbuffers(1, [drbo])

    def test_01_persistent_static_ssbo_and_screen_size_cull_persp_and_ortho(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            usd_path = os.path.join(tmpdir, "cull_persp_ortho.usda")
            stage = Usd.Stage.CreateNew(usd_path)
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)

            # Large Hero mesh away from origin (radius ~3.46)
            _make_box(stage, "/World/HeroBox", half=2.0, tx=8.0, ty=0.0, tz=0.0)
            # Identical small meshes forming a persistent static group
            for k in range(8):
                _make_box(stage, f"/World/TinyStatic_{k}", half=0.02, tx=-2.0 + k * 0.5, ty=0.0, tz=0.0)

            inst = UsdGeom.PointInstancer.Define(stage, "/World/TinyInstancer")
            proto = _make_box(stage, "/World/TinyInstancer/ProtoCube", half=0.02)
            inst.GetPrototypesRel().SetTargets([proto.GetPath()])
            n_pi = 24
            inst.GetProtoIndicesAttr().Set([0] * n_pi)
            inst.GetPositionsAttr().Set([Gf.Vec3f(-3.0 + i * 0.25, 0.5, 0.0) for i in range(n_pi)])
            stage.Save()

            renderer = UsdStageGLRenderer()
            fbo, ctex, drbo = self._create_fbo(640, 400)
            try:
                renderer.use_cpp_usd_extract = False
                renderer.enable_shadows = False
                renderer.rebuild_from_stage(stage, 0.0)
                # Exclude TinyStatic batches from Mega-VBO so they form a persistent static group in _static_group_proxies
                for idx, b in enumerate(renderer.batches):
                    if b.prim_path.startswith("/World/TinyStatic_"):
                        renderer._mega_excluded.add(idx)

                while int(GL.glGetError()) != GL.GL_NO_ERROR:
                    pass

                # 1. Perspective FAR: distance=200m, fov=45 -> Tiny (half=0.02, r=0.0346) -> px_r ~ 0.084 px (< 2.5 px)
                eye_far = Gf.Vec3d(0.0, 0.0, 200.0)
                view_far = Gf.Matrix4d().SetLookAt(eye_far, Gf.Vec3d(0, 0, 0), Gf.Vec3d(0, 1, 0))
                fr_p = Gf.Frustum()
                fr_p.SetPerspective(45.0, 640.0 / 400.0, 0.1, 1000.0)
                proj_p = fr_p.ComputeProjectionMatrix()

                renderer.render(view_far, proj_p, eye_far, viewport_width=640, viewport_height=400, default_fbo=fbo)
                GL.glFinish()
                self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)

                # Persistent static group was built & cached in GLInstanceCuller
                self.assertGreaterEqual(len(renderer._static_group_proxies), 1)
                sig_after_first = renderer._static_groups_sig
                sg_entry = renderer._gl_culler._cache[next(iter(renderer._static_group_proxies.keys()))]
                self.assertEqual(_read_indirect_prim_count(sg_entry["cmd_buf"]), 0)

                # PointInstancer entry also culled by screen-size on GPU
                pi_batches = [b for b in renderer.batches if getattr(b, "instance_matrices", None) is not None and len(b.instance_matrices) > 0]
                self.assertEqual(len(pi_batches), 1)
                pi_entry = renderer._gl_culler._cache[id(pi_batches[0])]
                self.assertEqual(_read_indirect_prim_count(pi_entry["cmd_buf"]), 0)

                # Direct visible cache must keep HeroBox and exclude TinyStatic_*
                vis_paths = {b.prim_path for b, _ in renderer._last_visible_cache["visible_batches"]}
                self.assertIn("/World/HeroBox", vis_paths)
                self.assertNotIn("/World/TinyStatic_0", vis_paths)

                # Selected tiny mesh MUST NEVER be screen-size culled!
                renderer.render(
                    view_far, proj_p, eye_far,
                    selected_prim_path="/World/TinyStatic_0",
                    viewport_width=640, viewport_height=400, default_fbo=fbo,
                )
                GL.glFinish()
                vis_paths_sel = {b.prim_path for b, _ in renderer._last_visible_cache["visible_batches"]}
                self.assertIn("/World/TinyStatic_0", vis_paths_sel)
                self.assertGreaterEqual(_read_indirect_prim_count(sg_entry["cmd_buf"]), 1)

                # GPU Picking MUST NEVER screen-size cull: at distance=12m, TinyStatic_0 (r=0.0346) has px_r~1.4px (<2.5px -> culled by render, still ~2.8px wide -> picked!)
                eye_pick = Gf.Vec3d(-2.0, 0.0, 12.0)
                view_pick = Gf.Matrix4d().SetLookAt(eye_pick, Gf.Vec3d(-2.0, 0.0, 0.0), Gf.Vec3d(0, 1, 0))
                renderer.render(view_pick, proj_p, eye_pick, viewport_width=640, viewport_height=400, default_fbo=fbo)
                self.assertNotIn("/World/TinyStatic_0", {b.prim_path for b, _ in renderer._last_visible_cache["visible_batches"]})
                picked_set = renderer.pick_prims_in_rect(
                    0, 0, 640, 400, view_pick, proj_p, 640, 400, default_fbo=fbo
                )
                self.assertIn("/World/TinyStatic_0", picked_set)

                # 2. Perspective NEAR: distance=4m (all 8 boxes in [-2.0, +1.5] inside frustum half-width ~2.65) -> px_r ~ 4.18 px (> 2.5 px)
                eye_near = Gf.Vec3d(0.0, 0.0, 4.0)
                view_near = Gf.Matrix4d().SetLookAt(eye_near, Gf.Vec3d(0, 0, 0), Gf.Vec3d(0, 1, 0))
                renderer.render(view_near, proj_p, eye_near, viewport_width=640, viewport_height=400, default_fbo=fbo)
                GL.glFinish()
                self.assertEqual(renderer._static_groups_sig, sig_after_first)
                self.assertEqual(_read_indirect_prim_count(sg_entry["cmd_buf"]), 8)
                self.assertGreater(_read_indirect_prim_count(pi_entry["cmd_buf"]), 0)

                # 3. Orthographic Camera: eye at HUGE z=5000, testing BOTH zoomed-out (<2.5px) and zoomed-in (>2.5px)
                eye_ortho = Gf.Vec3d(0.0, 0.0, 5000.0)
                view_ortho = Gf.Matrix4d().SetLookAt(eye_ortho, Gf.Vec3d(0, 0, 0), Gf.Vec3d(0, 1, 0))

                fr_ortho_far = Gf.Frustum()
                fr_ortho_far.SetOrthographic(-320.0, 320.0, -200.0, 200.0, 1.0, 10000.0)
                proj_ortho_far = fr_ortho_far.ComputeProjectionMatrix()
                self.assertTrue(is_ortho_projection(np.array(proj_ortho_far, dtype=np.float64)))
                renderer.render(view_ortho, proj_ortho_far, eye_ortho, viewport_width=640, viewport_height=400, default_fbo=fbo)
                GL.glFinish()
                # radius=0.0346 * (1/200) * 200 = 0.0346 px < 2.5 px -> culled!
                self.assertEqual(_read_indirect_prim_count(sg_entry["cmd_buf"]), 0)
                self.assertEqual(_read_indirect_prim_count(pi_entry["cmd_buf"]), 0)

                fr_ortho_near = Gf.Frustum()
                fr_ortho_near.SetOrthographic(-3.2, 3.2, -2.0, 2.0, 1.0, 10000.0)
                proj_ortho_near = fr_ortho_near.ComputeProjectionMatrix()
                renderer.render(view_ortho, proj_ortho_near, eye_ortho, viewport_width=640, viewport_height=400, default_fbo=fbo)
                GL.glFinish()
                # Even at z=5000, radius=0.0346 * (1/2.0) * 200 = 3.46 px > 2.5 px -> VISIBLE!
                self.assertEqual(_read_indirect_prim_count(sg_entry["cmd_buf"]), 8)
                self.assertEqual(_read_indirect_prim_count(pi_entry["cmd_buf"]), n_pi)
                self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)
            finally:
                renderer.clear()
                self._delete_fbo(fbo, ctex, drbo)

    def test_02_shadow_texel_culling_ortho_and_perspective(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            usd_path = os.path.join(tmpdir, "shadow_texel_cull.usda")
            stage = Usd.Stage.CreateNew(usd_path)
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)

            _make_box(stage, "/World/Ground", half=25.0, tx=0.0, ty=-25.0, tz=0.0)
            # Normal 2m shadow caster
            _make_box(stage, "/World/NormalCaster", half=1.0, tx=0.0, ty=1.0, tz=0.0)
            # Close 0.16m caster right in front of perspective SpotLight (0.8m away from light -> huge in perspective!)
            _make_box(stage, "/World/CloseSpotCaster", half=0.08, tx=0.0, ty=4.2, tz=0.0)
            # Tiny 0.01m sub-texel speck inside both frustums at far distance
            _make_box(stage, "/World/SubTexelSpeck", half=0.005, tx=5.0, ty=0.1, tz=0.0)

            spot = UsdLux.SphereLight.Define(stage, "/World/SpotLight")
            spot.GetIntensityAttr().Set(500.0)
            s_xf = UsdGeom.Xformable(spot)
            s_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 5.0, 0.0))
            s_xf.AddRotateXOp().Set(-90.0)
            UsdLux.ShapingAPI.Apply(spot.GetPrim()).GetShapingConeAngleAttr().Set(40.0)
            stage.Save()

            renderer = UsdStageGLRenderer()
            fbo, ctex, drbo = self._create_fbo(256, 256)
            try:
                renderer.enable_shadows = True
                renderer.shadow_map_size = 1024  # tile_sz = 512
                renderer.shadow_texel_cull_factor = 1.5
                renderer.lighting_mode = "Scene Lights"
                renderer.rebuild_from_stage(stage, 0.0)

                eye = Gf.Vec3d(0.0, 4.0, 10.0)
                view = Gf.Matrix4d().SetLookAt(eye, Gf.Vec3d(0.0, 1.0, 0.0), Gf.Vec3d(0, 1, 0))
                fr = Gf.Frustum()
                fr.SetPerspective(45.0, 1.0, 0.1, 200.0)
                proj = fr.ComputeProjectionMatrix()

                # Exclude SubTexelSpeck & CloseSpotCaster from Mega-VBO so we can inspect/verify cleanly
                renderer.render(view, proj, eye, viewport_width=256, viewport_height=256, default_fbo=fbo)
                stats_spot = dict(getattr(renderer, "_last_shadow_cull_stats", {}))
                self.assertGreaterEqual(stats_spot.get("texel_culled_draws", 0), 1)
                self.assertGreaterEqual(stats_spot.get("drawn_draws", 0), 2)

                # Verify directly on light_cull_mask for DistantLight (ortho) & Headlight too
                renderer.lighting_mode = "Headlight"
                renderer.invalidate_shadow_cache()
                renderer.render(view, proj, eye, viewport_width=256, viewport_height=256, default_fbo=fbo)
                stats_head = dict(getattr(renderer, "_last_shadow_cull_stats", {}))
                self.assertGreaterEqual(stats_head.get("texel_culled_draws", 0), 1)
                self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)
            finally:
                renderer.clear()
                self._delete_fbo(fbo, ctex, drbo)

    def test_03_render_overlays_early_out_cache_and_vram_release(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            usd_path = os.path.join(tmpdir, "overlay_2500.usda")
            stage = Usd.Stage.CreateNew(usd_path)
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
            # 2500 batches + 1 light
            for i in range(2500):
                gx = (i % 50) * 1.5
                gz = (i // 50) * 1.5
                _make_box(stage, f"/World/Mesh_{i}", half=0.4, tx=gx, ty=0.0, tz=gz)
            dl = UsdLux.DistantLight.Define(stage, "/World/Sun")
            dl.GetIntensityAttr().Set(3.0)
            stage.Save()

            renderer = UsdStageGLRenderer()
            fbo, ctex, drbo = self._create_fbo(512, 512)
            try:
                renderer.rebuild_from_stage(stage, 0.0)
                eye = Gf.Vec3d(37.5, 40.0, 120.0)
                view = Gf.Matrix4d().SetLookAt(eye, Gf.Vec3d(37.5, 0.0, 37.5), Gf.Vec3d(0, 1, 0))
                fr = Gf.Frustum()
                fr.SetPerspective(45.0, 1.0, 0.1, 500.0)
                proj = fr.ComputeProjectionMatrix()

                renderer.render(view, proj, eye, viewport_width=512, viewport_height=512, default_fbo=fbo, render_overlays_now=False)

                # Early-out check in Smooth Shaded with no selection (both show_lights=False and show_lights=True)
                renderer.show_lights = False
                t0 = time.perf_counter()
                for _ in range(50):
                    renderer.render_overlays(view, proj, eye, draw_mode="Smooth Shaded", selected_prim_path=None, viewport_width=512, viewport_height=512, target_fbo=fbo)
                avg_no_lights_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
                self.assertLess(avg_no_lights_ms, 0.5)

                renderer.show_lights = True
                t1 = time.perf_counter()
                for _ in range(50):
                    renderer.render_overlays(view, proj, eye, draw_mode="Smooth Shaded", selected_prim_path=None, viewport_width=512, viewport_height=512, target_fbo=fbo)
                avg_with_lights_ms = (time.perf_counter() - t1) * 1000.0 / 50.0
                self.assertLess(avg_with_lights_ms, 1.0)

                # Selection outline still renders properly & reuses _last_visible_cache!
                renderer.render(view, proj, eye, selected_prim_path="/World/Mesh_0", viewport_width=512, viewport_height=512, default_fbo=fbo, render_overlays_now=False)
                self.assertIsNotNone(renderer._last_visible_cache)
                t2 = time.perf_counter()
                renderer.render_overlays(view, proj, eye, draw_mode="Smooth Shaded", selected_prim_path="/World/Mesh_0", viewport_width=512, viewport_height=512, target_fbo=fbo)
                sel_ms = (time.perf_counter() - t2) * 1000.0
                self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)
                print(f"[Minifázis C Overlays 2500 batches] no_lights={avg_no_lights_ms:.4f}ms | with_lights={avg_with_lights_ms:.4f}ms | sel_cached={sel_ms:.3f}ms")

                # Verify VRAM lifecycle: release_lookdev_vram() cleans _gl_culler, static proxies, and cache cleanly
                renderer.release_lookdev_vram(release_arrays=True)
                self.assertEqual(len(renderer._gl_culler._cache), 0)
                self.assertEqual(len(renderer._static_group_proxies), 0)
                self.assertIsNone(renderer._last_visible_cache)
                self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)
            finally:
                renderer.clear()
                self._delete_fbo(fbo, ctex, drbo)


if __name__ == "__main__":
    unittest.main()
