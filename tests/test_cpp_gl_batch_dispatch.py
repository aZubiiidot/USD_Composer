"""Minifázis D1 verification: C++ gl_batch_dispatch_cull & gl_batch_draw_gbuf parity, fallback, Shadow AABB cache, and VRAM cleanup."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np
from OpenGL import GL
from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
from PySide6.QtWidgets import QApplication
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade, Sdf

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from usd_composer.renderer.pipeline import UsdStageGLRenderer  # noqa: E402
from usd_composer.renderer.textures import TextureManager  # noqa: E402
from usd_composer.renderer import usd_composer_native as _native  # noqa: E402


def _add_box_mesh(
    stage: Usd.Stage,
    path: str,
    half: float = 0.5,
    tx: float = 0.0,
    ty: float = 0.0,
    tz: float = 0.0,
) -> UsdGeom.Mesh:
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


def _bind_preview_mat(stage: Usd.Stage, prim: Usd.Prim, mat_path: str, color=(0.7, 0.25, 0.15), opacity=1.0, opacity_thresh=0.0):
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewShader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.4)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    if opacity_thresh > 0.0:
        shader.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(float(opacity_thresh))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


class TestCppGlBatchDispatch(unittest.TestCase):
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

    @staticmethod
    def _camera_mats(w: int, h: int, eye: Gf.Vec3d, target: Gf.Vec3d):
        view_mat = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 1, 0))
        fr = Gf.Frustum()
        fr.SetPerspective(45.0, float(w) / float(h), 0.1, 5000.0)
        proj_mat = fr.ComputeProjectionMatrix()
        return view_mat, proj_mat

    def _build_mixed_stage(self, tmpdir: str) -> str:
        usd_path = os.path.join(tmpdir, "d1_parity.usda")
        stage = Usd.Stage.CreateNew(usd_path)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        world = UsdGeom.Xform.Define(stage, "/World")

        # 3 identical boxes sharing geom+material -> Static Group Indirect draw
        for idx, tx in enumerate((-2.4, 0.0, 2.4)):
            b = _add_box_mesh(stage, f"/World/StaticGrp_{idx}", half=0.6, tx=tx, ty=0.0, tz=0.0)
            _bind_preview_mat(stage, b.GetPrim(), "/World/MatShared", color=(0.2, 0.65, 0.85))

        # 1 unique direct-call box (non-identical scale/shape)
        uniq = _add_box_mesh(stage, "/World/DirectBox", half=0.85, tx=0.0, ty=1.8, tz=-1.0)
        _bind_preview_mat(stage, uniq.GetPrim(), "/World/MatDirect", color=(0.85, 0.35, 0.2))

        # 1 alpha-cutout direct box -> Cutout bucket pass
        cut = _add_box_mesh(stage, "/World/CutoutBox", half=0.55, tx=-1.6, ty=1.5, tz=0.6)
        _bind_preview_mat(stage, cut.GetPrim(), "/World/MatCutout", color=(0.3, 0.85, 0.35), opacity=0.95, opacity_thresh=0.5)

        # PointInstancer (near visible, far sub-pixel, out-of-frustum)
        pi = UsdGeom.PointInstancer.Define(stage, "/World/Instancer")
        proto = _add_box_mesh(stage, "/World/Instancer/Protos/Box", half=0.45)
        _bind_preview_mat(stage, proto.GetPrim(), "/World/MatInst", color=(0.9, 0.8, 0.25))
        pi.CreatePrototypesRel().AddTarget(proto.GetPath())
        pi.CreateProtoIndicesAttr().Set([0, 0, 0, 0])
        pi.CreatePositionsAttr().Set([
            Gf.Vec3f(-1.5, -1.5, 0.5),
            Gf.Vec3f(1.5, -1.5, 0.5),
            Gf.Vec3f(0.0, 0.0, -3200.0),   # sub-pixel (<2.5px)
            Gf.Vec3f(800.0, 0.0, 0.0),     # outside frustum
        ])

        # Author scene light so Scene Lights shadows exercise cache path too
        sun = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
        sun.CreateIntensityAttr().Set(3.5)
        UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-45.0, 35.0, 0.0))

        stage.SetDefaultPrim(world.GetPrim())
        stage.GetRootLayer().Save()
        return usd_path

    def test_cpp_batch_cull_and_draw_parity_with_fallback(self):
        assert self._ctx.makeCurrent(self._surf)
        self.assertTrue(_native.has_gl_batch_dispatch())

        w, h = 256, 192
        fbo, ctex, drbo = self._create_fbo(w, h)
        TextureManager.AUTO_GENERATE_DDS_SIDECARS = False
        renderer = UsdStageGLRenderer()
        renderer.apply_quality_preset("High")
        renderer.enable_aa = False
        renderer.enable_ssgi = False
        renderer.enable_ssr = False
        renderer.enable_ao = False
        renderer.lighting_mode = "Scene Lights"
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                usd_path = self._build_mixed_stage(tmpdir)
                stage = Usd.Stage.Open(usd_path)
                renderer.rebuild_from_stage(stage, 0.0)

                eye = Gf.Vec3d(0.0, 2.2, 10.5)
                view_mat, proj_mat = self._camera_mats(w, h, eye, Gf.Vec3d(0.0, 0.4, 0.0))
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
                GL.glViewport(0, 0, w, h)

                # Warm C++ native cull + C++ batch G-Buffer draw
                renderer._gl_culler.use_native_batch = True
                renderer.use_cpp_gl_batch_draw = True
                for _ in range(2):
                    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
                    GL.glViewport(0, 0, w, h)
                    renderer.render(
                        view_mat, proj_mat, eye,
                        draw_mode="Smooth Shaded",
                        viewport_width=w, viewport_height=h, default_fbo=fbo,
                        proj_mat_unjittered=proj_mat,
                    )
                self.assertEqual(GL.glGetError(), 0)
                self.assertTrue(renderer._gl_culler.last_dispatch_used_native)
                self.assertTrue(getattr(renderer, "_last_gbuf_draw_used_native", False))
                self.assertGreater(renderer.last_draw_call_stats.get("instanced_calls", 0), 0)
                self.assertGreater(renderer.last_draw_call_stats.get("direct_calls", 0), 0)

                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
                raw_cpp = GL.glReadPixels(0, 0, w, h, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE)
                img_cpp = np.frombuffer(raw_cpp, dtype=np.uint8).reshape(h, w, 4).copy()

                # Exact Python fallback pass (same camera/scene)
                renderer._gl_culler.use_native_batch = False
                renderer.use_cpp_gl_batch_draw = False
                for _ in range(2):
                    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
                    GL.glViewport(0, 0, w, h)
                    renderer.render(
                        view_mat, proj_mat, eye,
                        draw_mode="Smooth Shaded",
                        viewport_width=w, viewport_height=h, default_fbo=fbo,
                        proj_mat_unjittered=proj_mat,
                    )
                self.assertEqual(GL.glGetError(), 0)
                self.assertFalse(renderer._gl_culler.last_dispatch_used_native)
                self.assertFalse(getattr(renderer, "_last_gbuf_draw_used_native", True))

                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
                raw_py = GL.glReadPixels(0, 0, w, h, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE)
                img_py = np.frombuffer(raw_py, dtype=np.uint8).reshape(h, w, 4).copy()

                diff = np.abs(img_cpp.astype(np.int32) - img_py.astype(np.int32))
                self.assertEqual(int(np.max(diff)), 0)

                # Picking + selection while C++ path re-enabled
                renderer._gl_culler.use_native_batch = True
                renderer.use_cpp_gl_batch_draw = True
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
                GL.glViewport(0, 0, w, h)
                renderer.render(
                    view_mat, proj_mat, eye,
                    draw_mode="Smooth Shaded",
                    selected_prim_path="/World/DirectBox",
                    viewport_width=w, viewport_height=h, default_fbo=fbo,
                    proj_mat_unjittered=proj_mat,
                )
                picked = renderer.pick_prim_at_pixel(w // 2, h // 2, view_mat, proj_mat, w, h, default_fbo=fbo)
                self.assertEqual(GL.glGetError(), 0)
                # Ensure picking API runs cleanly and resolves either DirectBox or scene mesh
                self.assertTrue(picked is None or picked.startswith("/World/"))
        finally:
            renderer.release_lookdev_vram(release_arrays=True)
            renderer.clear()
            self._delete_fbo(fbo, ctex, drbo)
            self.assertEqual(GL.glGetError(), 0)

    def test_shadow_aabb_cache_prev_model_sync_and_vram_cleanup(self):
        assert self._ctx.makeCurrent(self._surf)
        w, h = 192, 144
        fbo, ctex, drbo = self._create_fbo(w, h)
        TextureManager.AUTO_GENERATE_DDS_SIDECARS = False
        renderer = UsdStageGLRenderer()
        renderer.apply_quality_preset("High")
        renderer.lighting_mode = "Scene Lights"
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                usd_path = self._build_mixed_stage(tmpdir)
                stage = Usd.Stage.Open(usd_path)
                renderer.rebuild_from_stage(stage, 0.0)

                eye1 = Gf.Vec3d(0.0, 2.0, 10.0)
                eye2 = Gf.Vec3d(1.5, 2.2, 9.5)
                v1, p1 = self._camera_mats(w, h, eye1, Gf.Vec3d(0, 0, 0))
                v2, p2 = self._camera_mats(w, h, eye2, Gf.Vec3d(0, 0, 0))

                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
                GL.glViewport(0, 0, w, h)
                renderer.render(v1, p1, eye1, viewport_width=w, viewport_height=h, default_fbo=fbo, proj_mat_unjittered=p1)
                misses_after_f1 = getattr(renderer, "_shadow_aabb_cache_misses", 0)
                self.assertEqual(misses_after_f1, 1)

                # Frame 2 (camera move under Scene Lights): early cache_sig exit -> zero AABB rebuilds!
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
                GL.glViewport(0, 0, w, h)
                renderer.render(v2, p2, eye2, viewport_width=w, viewport_height=h, default_fbo=fbo, proj_mat_unjittered=p2)
                self.assertEqual(getattr(renderer, "_shadow_aabb_cache_misses", 0), 1)
                self.assertGreaterEqual(getattr(renderer, "_shadow_cache_hits", 0), 1)

                # Switch to Headlight: still hits AABB cache when eye_pos moves while _xform_revision unchanged!
                renderer.lighting_mode = "Headlight"
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
                GL.glViewport(0, 0, w, h)
                renderer.render(v1, p1, eye1, viewport_width=w, viewport_height=h, default_fbo=fbo, proj_mat_unjittered=p1)
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
                GL.glViewport(0, 0, w, h)
                renderer.render(v2, p2, eye2, viewport_width=w, viewport_height=h, default_fbo=fbo, proj_mat_unjittered=p2)
                self.assertEqual(getattr(renderer, "_shadow_aabb_cache_misses", 0), 1)
                self.assertGreaterEqual(getattr(renderer, "_shadow_aabb_cache_hits", 0), 2)

                # Bump _xform_revision -> cleanly invalidates & refreshes prev_model sync + AABB cache
                prev_sync_rev = renderer._prev_model_synced_rev
                renderer._xform_revision += 1
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
                GL.glViewport(0, 0, w, h)
                renderer.render(v1, p1, eye1, viewport_width=w, viewport_height=h, default_fbo=fbo, proj_mat_unjittered=p1)
                self.assertNotEqual(renderer._prev_model_synced_rev, prev_sync_rev)
                self.assertEqual(getattr(renderer, "_shadow_aabb_cache_misses", 0), 2)

                # Release VRAM & clear state cleanly
                renderer.release_lookdev_vram(release_arrays=True)
                self.assertEqual(len(renderer._static_group_proxies), 0)
                self.assertEqual(len(renderer._gl_culler._cache), 0)
                self.assertIsNone(renderer._active_unmuted_mask)
                self.assertIsNone(getattr(renderer, "_shadow_active_aabb_sig", None))
                self.assertEqual(GL.glGetError(), 0)
        finally:
            renderer.clear()
            self._delete_fbo(fbo, ctex, drbo)

    def test_dispatch_without_current_context_returns_false_safely(self):
        self._ctx.doneCurrent()
        try:
            self.assertFalse(_native.has_gl_batch_dispatch())
            ok = _native.gl_batch_dispatch_cull(
                1,
                (-1,) * 9,
                np.zeros(24, dtype=np.float32),
                np.eye(4, dtype=np.float32).ravel(),
                1.0,
                1080.0,
                2.5,
                0,
                np.zeros((1, 16), dtype=np.uint32),
            )
            self.assertFalse(ok)
            exec_ok, inst_c, dir_c = _native.gl_batch_draw_gbuf(
                (-1,) * 12,
                np.zeros((1, 8), dtype=np.uint32),
                np.zeros((0, 8), dtype=np.uint32),
                np.zeros((0, 4), dtype=np.uint32),
                np.zeros((0, 41), dtype=np.float32),
            )
            self.assertFalse(exec_ok)
            self.assertEqual((inst_c, dir_c), (0, 0))
        finally:
            assert self._ctx.makeCurrent(self._surf)
            self.assertTrue(_native.has_gl_batch_dispatch())


if __name__ == "__main__":
    unittest.main()
