"""Tests for Miniphase D2 interactive camera navigation mode and lifecycle safety."""

from __future__ import annotations

import gc
import os
import time
import unittest
from unittest.mock import patch

import numpy as np
from OpenGL import GL
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QMouseEvent, QOpenGLContext, QOffscreenSurface, QSurfaceFormat, QWheelEvent
from PySide6.QtWidgets import QApplication
from pxr import Gf, Usd, UsdGeom, UsdLux

from usd_composer.renderer.geometry import RenderLightInfo, RenderPrimBatch
from usd_composer.renderer.pipeline import UsdStageGLRenderer
from usd_composer.renderer.textures import TextureManager
from usd_composer.ui.viewport.viewport_widget import GLViewportWidget


_APP = None


def _get_app() -> QApplication:
    global _APP
    if _APP is None:
        _APP = QApplication.instance() or QApplication([])
    return _APP


def _make_cube_arrays(size: float = 1.0):
    s = size * 0.5
    faces = [
        # +Z
        ((-s, -s, s), (s, -s, s), (s, s, s), (-s, s, s), (0.0, 0.0, 1.0)),
        # -Z
        ((s, -s, -s), (-s, -s, -s), (-s, s, -s), (s, s, -s), (0.0, 0.0, -1.0)),
        # +X
        ((s, -s, s), (s, -s, -s), (s, s, -s), (s, s, s), (1.0, 0.0, 0.0)),
        # -X
        ((-s, -s, -s), (-s, -s, s), (-s, s, s), (-s, s, -s), (-1.0, 0.0, 0.0)),
        # +Y
        ((-s, s, s), (s, s, s), (s, s, -s), (-s, s, -s), (0.0, 1.0, 0.0)),
        # -Y
        ((-s, -s, -s), (s, -s, -s), (s, -s, s), (-s, -s, s), (0.0, -1.0, 0.0)),
    ]
    pos = []
    nrm = []
    uv = []
    for p0, p1, p2, p3, n in faces:
        for tri in ((p0, p1, p2), (p0, p2, p3)):
            for p in tri:
                pos.append(p)
                nrm.append(n)
                uv.append((0.5, 0.5))
    return (
        np.asarray(pos, dtype=np.float32),
        np.asarray(nrm, dtype=np.float32),
        np.asarray(uv, dtype=np.float32),
    )


def _make_batch(
    prim_path: str,
    center: tuple[float, float, float],
    scale: float,
    *,
    opacity: float = 1.0,
    transmission: float = 0.0,
) -> RenderPrimBatch:
    pos, nrm, uv = _make_cube_arrays(scale)
    tmat = np.eye(4, dtype=np.float64)
    tmat[3, 0] = center[0]
    tmat[3, 1] = center[1]
    tmat[3, 2] = center[2]
    half = scale * 0.5
    c = np.asarray(center, dtype=np.float64)
    bmin = Gf.Vec3d(float(c[0] - half), float(c[1] - half), float(c[2] - half))
    bmax = Gf.Vec3d(float(c[0] + half), float(c[1] + half), float(c[2] + half))
    lbmin = Gf.Vec3d(-half, -half, -half)
    lbmax = Gf.Vec3d(half, half, half)
    n_verts = len(pos)
    tangents = np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (n_verts, 1))
    colors = np.ones((n_verts, 3), dtype=np.float32)
    wire_v = np.zeros((0, 3), dtype=np.float32)
    return RenderPrimBatch(
        prim_path=prim_path,
        transform_matrix=tmat,
        world_bbox_min=bmin,
        world_bbox_max=bmax,
        local_bbox_min=lbmin,
        local_bbox_max=lbmax,
        vertices=pos,
        smooth_normals=nrm,
        flat_normals=nrm,
        uvs=uv,
        tangents=tangents,
        colors=colors,
        wire_vertices=wire_v,
        base_color=(0.75, 0.55, 0.4),
        roughness=0.35,
        metallic=0.0,
        vertex_count=n_verts,
        face_count=n_verts // 3,
        opacity=opacity,
        transmission=transmission,
        thin_walled=False,
    )


class _OffscreenGLContext:
    def __init__(self, width: int = 320, height: int = 240):
        self.app = _get_app()
        fmt = QSurfaceFormat()
        fmt.setVersion(4, 5)
        fmt.setProfile(QSurfaceFormat.CoreProfile)
        fmt.setDepthBufferSize(24)
        self.surface = QOffscreenSurface()
        self.surface.setFormat(fmt)
        self.surface.create()
        self.ctx = QOpenGLContext()
        self.ctx.setFormat(fmt)
        if not self.ctx.create():
            raise RuntimeError("Failed to create OpenGL 4.5 offscreen context")
        self.ctx.makeCurrent(self.surface)
        self.fbo = int(GL.glGenFramebuffers(1))
        self.color_tex = int(GL.glGenTextures(1))
        self.depth_rb = int(GL.glGenRenderbuffers(1))
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.color_tex)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, width, height, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, None)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self.depth_rb)
        GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_DEPTH24_STENCIL8, width, height)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self.color_tex, 0)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_STENCIL_ATTACHMENT, GL.GL_RENDERBUFFER, self.depth_rb)
        GL.glViewport(0, 0, width, height)
        self.width = width
        self.height = height

    def cleanup(self):
        try:
            self.ctx.makeCurrent(self.surface)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            if self.fbo:
                GL.glDeleteFramebuffers(1, [self.fbo])
            if self.color_tex:
                GL.glDeleteTextures([self.color_tex])
            if self.depth_rb:
                GL.glDeleteRenderbuffers(1, [self.depth_rb])
            self.ctx.doneCurrent()
        except Exception:
            pass
        self.surface.destroy()


class TestInteractiveNavigation(unittest.TestCase):
    def setUp(self):
        self._prev_dds = TextureManager.AUTO_GENERATE_DDS_SIDECARS
        TextureManager.AUTO_GENERATE_DDS_SIDECARS = False

    def tearDown(self):
        TextureManager.AUTO_GENERATE_DDS_SIDECARS = self._prev_dds

    def test_timer_trigger_expiry_release_and_cleanup_gl(self):
        app = _get_app()
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Cube.Define(stage, "/World/Cube")
        UsdLux.DomeLight.Define(stage, "/World/Dome").GetIntensityAttr().Set(1.0)

        vp = GLViewportWidget()
        vp.resize(320, 240)
        vp.show()
        app.processEvents()
        vp.set_stage(stage)

        try:
            timer = getattr(vp, "_gl_interactive_timer", None)
            self.assertIsNotNone(timer)
            self.assertIs(timer.parent(), vp)
            self.assertTrue(timer.isSingleShot())
            self.assertEqual(timer.interval(), 150)
            self.assertFalse(vp.renderer.interactive_nav)

            # Trigger via wheelEvent (Alt + Wheel)
            pos_f = vp.rect().center().toPointF() if hasattr(vp.rect().center(), "toPointF") else vp.rect().center()
            we = QWheelEvent(
                pos_f,
                vp.mapToGlobal(vp.rect().center()).toPointF()
                if hasattr(vp.mapToGlobal(vp.rect().center()), "toPointF")
                else vp.mapToGlobal(vp.rect().center()),
                QPoint(0, 0),
                QPoint(0, 120),
                Qt.NoButton,
                Qt.AltModifier,
                Qt.NoScrollPhase,
                False,
            )
            vp.wheelEvent(we)
            self.assertTrue(vp.renderer.interactive_nav)
            self.assertTrue(timer.isActive())

            # Wait past 150 ms idle timeout -> restores interactive_nav = False
            deadline = time.perf_counter() + 0.6
            while vp.renderer.interactive_nav and time.perf_counter() < deadline:
                app.processEvents()
                time.sleep(0.02)
            self.assertFalse(vp.renderer.interactive_nav)
            self.assertFalse(timer.isActive())

            # Simulate Alt+LMB release immediately canceling timer & interactive_nav
            vp._trigger_gl_interactive_nav()
            vp._is_navigating = True
            self.assertTrue(vp.renderer.interactive_nav)
            self.assertTrue(timer.isActive())
            re = QMouseEvent(
                QMouseEvent.MouseButtonRelease,
                pos_f,
                Qt.LeftButton,
                Qt.NoButton,
                Qt.AltModifier,
            )
            vp.mouseReleaseEvent(re)
            self.assertFalse(vp.renderer.interactive_nav)
            self.assertFalse(timer.isActive())

            # Re-arm and confirm cleanup_gl stops timer cleanly
            vp._trigger_gl_interactive_nav()
            self.assertTrue(timer.isActive())
            vp.cleanup_gl()
            self.assertFalse(timer.isActive())
            self.assertFalse(vp.renderer.interactive_nav)
        finally:
            vp.close()
            app.processEvents()
            del vp
            gc.collect()

    def test_shadow_freeze_and_restore_scene_and_headlight(self):
        gl_env = _OffscreenGLContext(320, 240)
        r = UsdStageGLRenderer()
        try:
            r.use_cpp_gl_batch_draw = False
            r.enable_shadows = True
            r.shadow_map_size = 512
            r.shadow_mode = "PCSS"
            r.lighting_mode = "Scene Lights"
            r.batches = [
                _make_batch("/World/Floor", (0.0, -1.0, 0.0), 6.0),
                _make_batch("/World/Box", (0.0, 0.5, 0.0), 1.5),
            ]
            r._bbox_mins = np.stack([[b.world_bbox_min[0], b.world_bbox_min[1], b.world_bbox_min[2]] for b in r.batches]).astype(np.float32)
            r._bbox_maxs = np.stack([[b.world_bbox_max[0], b.world_bbox_max[1], b.world_bbox_max[2]] for b in r.batches]).astype(np.float32)
            r._scene_revision = 1
            r._xform_revision = 1
            r.shadow_shader.init_gl()
            for b in r.batches:
                r._ensure_batch_gpu_buffers(b)

            rect_light = RenderLightInfo(
                prim_path="/World/RectLight",
                light_type=2,
                position=(2.0, 4.0, 2.0),
                direction=(-0.35, -0.8, -0.35),
                color=(1.0, 1.0, 1.0),
                intensity=12.0,
                size=(1.5, 1.5),
                cast_shadows=True,
            )
            vp_rect = [0, 0, gl_env.width, gl_env.height]

            # 1. Scene Lights: frame 1 bakes atlas, interactive frame 2 freezes
            r.interactive_fast_mode = "Always On"
            r.interactive_nav = False
            res_sc1 = r._render_shadow_pass(
                Gf.Vec3d(0.0, 2.0, 8.0), gl_env.fbo, vp_rect, override_lights=([rect_light], True)
            )
            self.assertEqual(res_sc1[0][0], 1)
            hits_before = getattr(r, "_shadow_freeze_hits", 0)
            r.interactive_nav = True
            res_sc2 = r._render_shadow_pass(
                Gf.Vec3d(3.0, 2.5, 7.0), gl_env.fbo, vp_rect, override_lights=([rect_light], True)
            )
            self.assertEqual(getattr(r, "_shadow_freeze_hits", 0), hits_before + 1)
            self.assertTrue(np.allclose(res_sc1[1][0], res_sc2[1][0]))

            # 2. Headlight: frame 1 bakes for eye1, interactive frame with eye2 freezes to eye1 matrix, release updates to eye2
            r.interactive_nav = False
            r.lighting_mode = "Headlight"
            res_hl1 = r._render_shadow_pass(Gf.Vec3d(0.0, 2.0, 8.0), gl_env.fbo, vp_rect)
            self.assertEqual(res_hl1[0][0], 1)

            hl_hits_before = getattr(r, "_shadow_freeze_hits", 0)
            r.interactive_nav = True
            res_hl2 = r._render_shadow_pass(Gf.Vec3d(8.0, 5.0, 0.0), gl_env.fbo, vp_rect)
            self.assertEqual(getattr(r, "_shadow_freeze_hits", 0), hl_hits_before + 1)
            self.assertTrue(np.allclose(res_hl1[1][0], res_hl2[1][0]))

            r.interactive_nav = False
            res_hl3 = r._render_shadow_pass(Gf.Vec3d(8.0, 5.0, 0.0), gl_env.fbo, vp_rect)
            self.assertEqual(getattr(r, "_shadow_freeze_hits", 0), hl_hits_before + 1)
            self.assertFalse(np.allclose(res_hl1[1][0], res_hl3[1][0]))
            self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)
        finally:
            r.clear()
            gl_env.cleanup()

    def test_interactive_fast_shader_and_translucent_single_pass(self):
        gl_env = _OffscreenGLContext(320, 240)
        r = UsdStageGLRenderer()
        try:
            r.enable_shadows = True
            r.shadow_map_size = 512
            r.shadow_mode = "PCSS"
            r.enable_ltc_lights = True
            r.enable_ssr = True
            r.enable_ssgi = True
            r.enable_refraction = True
            r.enable_ao = False
            r.enable_aa = False
            r.ao_mode = "Off"
            r.lighting_mode = "Scene Lights"
            r.has_authored_lights = True
            r.scene_lights = [
                RenderLightInfo(
                    prim_path="/World/RectLight",
                    light_type=2,
                    position=(2.0, 4.0, 2.0),
                    direction=(-0.35, -0.8, -0.35),
                    color=(1.0, 0.95, 0.9),
                    intensity=15.0,
                    size=(1.5, 1.5),
                    cast_shadows=True,
                )
            ]

            floor = _make_batch("/World/Floor", (0.0, -1.2, 0.0), 6.0)
            glass_big = _make_batch("/World/GlassBig", (0.0, 0.3, 0.0), 1.4, opacity=0.45, transmission=0.8)
            # Small translucent cube at z=-10: scale=0.25 -> radius ~0.2165, dist ~15 -> ~4.2px radius at 240p FOV 45 (in [2.5, 6.0])
            glass_tiny = _make_batch("/World/GlassTiny", (0.0, 0.3, -10.0), 0.25, opacity=0.45, transmission=0.8)
            r.batches = [floor, glass_big, glass_tiny]
            r._bbox_mins = np.stack([[b.world_bbox_min[0], b.world_bbox_min[1], b.world_bbox_min[2]] for b in r.batches]).astype(np.float32)
            r._bbox_maxs = np.stack([[b.world_bbox_max[0], b.world_bbox_max[1], b.world_bbox_max[2]] for b in r.batches]).astype(np.float32)
            r._scene_revision = 1
            r._xform_revision = 1
            r._deferred_shaders_init()
            self.assertTrue(r.clustered_lighting_cs.is_valid)
            self.assertNotEqual(r.clustered_lighting_cs.locs.get("u_interactive_fast", -1), -1)

            eye = Gf.Vec3d(0.0, 1.0, 5.0)
            view_m = Gf.Matrix4d().SetLookAt(eye, Gf.Vec3d(0.0, 0.0, 0.0), Gf.Vec3d(0.0, 1.0, 0.0))
            fr = Gf.Frustum()
            fr.SetPerspective(45.0, float(gl_env.width) / float(gl_env.height), 0.1, 100.0)
            proj_m = fr.ComputeProjectionMatrix()

            # Verify C++ gl_batch_draw_translucent parity cleanly first (0 GL error)
            r.interactive_fast_mode = "Always On"
            r.use_cpp_gl_batch_draw = True
            for nav_flag in (False, True):
                r.interactive_nav = nav_flag
                r.render(view_m, proj_m, eye, "Smooth Shaded", None, gl_env.width, gl_env.height, gl_env.fbo)
                self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)

            # High quality baseline (interactive_nav = False): both translucent cubes + dual-pass + HiZ/SSR/refract
            r.use_cpp_gl_batch_draw = False
            r.interactive_nav = False
            with patch.object(r, "_run_hiz_depth_pass", wraps=r._run_hiz_depth_pass) as spy_hiz, patch.object(
                r, "_snapshot_hdr_mipmap", wraps=r._snapshot_hdr_mipmap
            ) as spy_mip:
                r.render(view_m, proj_m, eye, "Smooth Shaded", None, gl_env.width, gl_env.height, gl_env.fbo)
                self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)
                self.assertGreaterEqual(spy_hiz.call_count, 1)
                self.assertGreaterEqual(spy_mip.call_count, 2)  # refract snapshot + prev_hdr snapshot

            # Interactive mode (interactive_nav = True): Hi-Z/SSR/SSGI/refract skipped, tiny <6px translucent culled, single-pass
            r.interactive_nav = True
            cull_faces_called = []
            orig_cull_face = GL.glCullFace
            with patch.object(r, "_run_hiz_depth_pass", wraps=r._run_hiz_depth_pass) as spy_hiz, patch.object(
                r, "_run_ssr_ssgi_passes", wraps=r._run_ssr_ssgi_passes
            ) as spy_ssr, patch.object(
                r, "_snapshot_hdr_mipmap", wraps=r._snapshot_hdr_mipmap
            ) as spy_mip, patch.object(
                GL, "glCullFace", side_effect=lambda mode: (cull_faces_called.append(int(mode)), orig_cull_face(mode))
            ):
                r.render(view_m, proj_m, eye, "Smooth Shaded", None, gl_env.width, gl_env.height, gl_env.fbo)
                self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)
                self.assertEqual(spy_hiz.call_count, 0)
                self.assertEqual(spy_ssr.call_count, 0)
                self.assertEqual(spy_mip.call_count, 0)
                self.assertNotIn(int(GL.GL_FRONT), cull_faces_called)
                # GlassBig drawn once (back-cull frontface only); GlassTiny culled by 6.0px threshold
                self.assertEqual(cull_faces_called.count(int(GL.GL_BACK)), 1)

            # Restore interactive_nav = False -> dual-pass & full High quality immediately back
            r.interactive_nav = False
            cull_faces_restored = []
            with patch.object(r, "_run_hiz_depth_pass", wraps=r._run_hiz_depth_pass) as spy_hiz, patch.object(
                GL, "glCullFace", side_effect=lambda mode: (cull_faces_restored.append(int(mode)), orig_cull_face(mode))
            ):
                r.render(view_m, proj_m, eye, "Smooth Shaded", None, gl_env.width, gl_env.height, gl_env.fbo)
                self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)
                self.assertGreaterEqual(spy_hiz.call_count, 1)
                self.assertIn(int(GL.GL_FRONT), cull_faces_restored)
                self.assertEqual(cull_faces_restored.count(int(GL.GL_BACK)), 2)
        finally:
            r.clear()
            gl_env.cleanup()


if __name__ == "__main__":
    unittest.main()
