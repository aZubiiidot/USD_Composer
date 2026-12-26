"""Tests and benchmarks for GPU offloading, VAO/VBO caching, frustum culling, instancing, and GPU picking."""

import time
import unittest
import numpy as np
from pxr import Usd, UsdGeom, Gf, Sdf, Vt

from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
from OpenGL import GL

from usd_composer.ui.viewport.camera_controller import CameraController
from usd_composer.ui.viewport.hydra_viewport import HydraViewport
from usd_composer.ui.viewport.gl_renderer import (
    UsdStageGLRenderer,
    extract_frustum_planes,
    is_aabb_in_frustum,
)


def _get_qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class TestGPUOffloadingAndPerf(unittest.TestCase):
    def test_vectorized_mesh_extraction_tri_quad_ngon(self):
        stage = Usd.Stage.CreateInMemory()

        # 1. Pure triangle mesh
        tri_mesh = UsdGeom.Mesh.Define(stage, "/Tri")
        tri_mesh.GetPointsAttr().Set([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
        tri_mesh.GetFaceVertexCountsAttr().Set([3])
        tri_mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2])
        st_tri = UsdGeom.PrimvarsAPI(tri_mesh.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        st_tri.Set([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(0, 1)])

        # 2. Pure quad mesh (with faceVarying UVs)
        quad_mesh = UsdGeom.Mesh.Define(stage, "/Quad")
        quad_mesh.GetPointsAttr().Set([
            Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(1, 1, 0), Gf.Vec3f(0, 1, 0)
        ])
        quad_mesh.GetFaceVertexCountsAttr().Set([4])
        quad_mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2, 3])
        st_quad = UsdGeom.PrimvarsAPI(quad_mesh.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        st_quad.Set([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])

        # 3. Mixed n-gon mesh (tri + quad + pentagon)
        ngon_mesh = UsdGeom.Mesh.Define(stage, "/NGon")
        ngon_mesh.GetPointsAttr().Set([
            Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(1, 1, 0), Gf.Vec3f(0, 1, 0), Gf.Vec3f(-0.5, 0.5, 0)
        ])
        ngon_mesh.GetFaceVertexCountsAttr().Set([3, 5])
        ngon_mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2, 0, 1, 2, 3, 4])

        renderer = UsdStageGLRenderer()
        renderer.rebuild_from_stage(stage, 0.0)
        by_path = {b.prim_path: b for b in renderer.batches}

        self.assertEqual(len(by_path["/Tri"].vertices), 3)
        self.assertEqual(len(by_path["/Tri"].wire_vertices), 6)  # 3 edges * 2 pts
        self.assertEqual(len(by_path["/Quad"].vertices), 6)  # 2 triangles * 3 verts
        self.assertEqual(len(by_path["/Quad"].wire_vertices), 8)  # 4 perimeter edges * 2 pts (NO diagonal!)
        self.assertEqual(len(by_path["/Quad"].uvs), 6)
        self.assertEqual(len(by_path["/NGon"].vertices), 12)  # (1 + 3) triangles * 3 verts
        self.assertEqual(len(by_path["/NGon"].wire_vertices), 16)  # (3 + 5) edges * 2 pts

    def test_frustum_culling(self):
        cam = CameraController()
        cam.distance = 10.0
        cam.target = Gf.Vec3d(0.0, 0.0, 0.0)
        view_mat = cam.get_view_matrix()
        proj_mat = cam.get_projection_matrix(16.0 / 9.0)
        planes = extract_frustum_planes(view_mat, proj_mat)

        # Box at origin -> visible
        self.assertTrue(is_aabb_in_frustum(planes, Gf.Vec3d(-1, -1, -1), Gf.Vec3d(1, 1, 1)))
        # Box far behind camera -> culled
        eye = cam.get_eye_position()
        behind_dir = eye - cam.target
        behind_dir.Normalize()
        far_behind = eye + behind_dir * 50.0
        self.assertFalse(
            is_aabb_in_frustum(
                planes,
                far_behind - Gf.Vec3d(1, 1, 1),
                far_behind + Gf.Vec3d(1, 1, 1),
            )
        )
        # Box way off to the side -> culled
        self.assertFalse(is_aabb_in_frustum(planes, Gf.Vec3d(500, -1, -1), Gf.Vec3d(502, 1, 1)))

    def test_gpu_vao_instancing_and_picking_offscreen(self):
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
            self.skipTest("OpenGL offscreen context unavailable in this environment")

        try:
            stage = Usd.Stage.CreateInMemory()
            # Center cube directly at origin
            c_center = UsdGeom.Cube.Define(stage, "/World/CenterCube")
            c_center.GetSizeAttr().Set(2.0)

            # 24 additional identical cubes off-center to test shared GPU buffers + instancing
            for i in range(24):
                c = UsdGeom.Cube.Define(stage, f"/World/Cube_{i}")
                c.GetSizeAttr().Set(2.0)
                UsdGeom.XformCommonAPI(c).SetTranslate(Gf.Vec3d(5.0 + (i % 5) * 3.0, 0.0, (i // 5) * 3.0))

            renderer = UsdStageGLRenderer()
            t0 = time.perf_counter()
            renderer.rebuild_from_stage(stage, 0.0)
            rebuild_ms = (time.perf_counter() - t0) * 1000.0

            self.assertEqual(len(renderer.batches), 25)

            # Create an FBO to render into offscreen
            w, h = 256, 256
            fbo = int(GL.glGenFramebuffers(1))
            tex = int(GL.glGenTextures(1))
            rbo = int(GL.glGenRenderbuffers(1))
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
            GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, None)
            GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, tex, 0)
            GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, rbo)
            GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_DEPTH_COMPONENT24, w, h)
            GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_RENDERBUFFER, rbo)
            GL.glViewport(0, 0, w, h)
            GL.glEnable(GL.GL_DEPTH_TEST)

            cam = CameraController()
            cam.target = Gf.Vec3d(0.0, 0.0, 0.0)
            cam.distance = 6.0
            view_mat = cam.get_view_matrix()
            proj_mat = cam.get_projection_matrix(1.0)
            eye_pos = cam.get_eye_position()

            # Drain any pre-existing GL errors
            while GL.glGetError() != GL.GL_NO_ERROR:
                pass

            t1 = time.perf_counter()
            renderer.render(
                view_mat=view_mat,
                proj_mat=proj_mat,
                eye_pos=eye_pos,
                draw_mode="Smooth Shaded",
                selected_prim_path="/World/CenterCube",
                viewport_width=w,
                viewport_height=h,
                default_fbo=fbo,
            )
            render_ms = (time.perf_counter() - t1) * 1000.0
            self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)

            # All 25 identical cubes share either Mega-VBO or 1 GPUMeshBuffers entry in VRAM
            self.assertTrue(renderer._mega_built or len(renderer._gpu_mesh_cache) == 1)

            # GPU Color-ID picking at center pixel should hit /World/CenterCube
            picked = renderer.pick_prim_at_pixel(w // 2, h // 2, view_mat, proj_mat, w, h, default_fbo=fbo)
            self.assertEqual(picked, "/World/CenterCube")
            self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)
            self.assertEqual(len(renderer._gpu_mesh_cache), 1)
            shared_buf = next(iter(renderer._gpu_mesh_cache.values()))
            self.assertTrue(shared_buf.uploaded)
            self.assertGreater(shared_buf.vao_smooth, 0)

            # Cleanup GPU resources cleanly
            renderer.clear()
            renderer._flush_pending_gpu_deletes()
            self.assertEqual(len(renderer._gpu_mesh_cache), 0)
            self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)

            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            GL.glDeleteFramebuffers(1, [fbo])
            GL.glDeleteTextures(1, [tex])
            GL.glDeleteRenderbuffers(1, [rbo])

            print(f"[GPU Perf Smoke] 25 cubes: rebuild={rebuild_ms:.2f}ms, render={render_ms:.2f}ms")
        finally:
            ctx.doneCurrent()

    def test_hydra_viewport_hud_fps_counter(self):
        app = _get_qapp()
        vp = HydraViewport()
        vp.resize(320, 240)
        vp.show()
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Cube.Define(stage, "/World/Cube")
        vp.set_stage(stage)
        app.processEvents()
        vp.repaint()
        app.processEvents()
        hud_text = vp.hud_label.text()
        vp.close()
        self.assertIn("FPS:", hud_text)
        self.assertIn("ms)", hud_text)

    def test_pathtracer_adaptive_sampling_and_display_panel(self):
        app = _get_qapp()
        vp = HydraViewport()
        vp.resize(160, 120)
        vp.show()
        stage = Usd.Stage.CreateInMemory()
        cube = UsdGeom.Cube.Define(stage, "/World/Cube")
        cube.GetSizeAttr().Set(2.0)
        vp.set_stage(stage)
        vp.set_render_engine("RTX")
        app.processEvents()

        pt = vp.pathtracer
        pt.adaptive_sampling = True
        pt.adaptive_min_samples = 8
        pt.adaptive_threshold = 0.05
        pt.rtx_samples_per_frame = 2

        # Pump async BVH + progressive accumulation until convergence or cap
        for _ in range(80):
            vp.makeCurrent()
            vp.paintGL()
            GL.glFinish()
            vp.doneCurrent()
            app.processEvents()
            if pt.is_converged:
                break
            if pt.is_bvh_building():
                time.sleep(0.01)

        self.assertGreater(pt.sample_count, 0)
        self.assertTrue(pt.is_converged)
        self.assertLess(pt.sample_count, pt.max_samples)
        self.assertIn("(Converged)", vp.hud_render_label.text())

        # Display panel adaptive controls should stay synced and toggle cleanly
        panel = vp._get_display_settings_panel() if hasattr(vp, "_get_display_settings_panel") else None
        if panel is None:
            from usd_composer.ui.viewport.display_panel import ViewportDisplayPanel
            panel = ViewportDisplayPanel(vp)
        panel.sync_from_renderer()
        self.assertTrue(panel.chk_adaptive.isChecked())
        panel.chk_adaptive.setChecked(False)
        self.assertFalse(pt.adaptive_sampling)
        self.assertFalse(pt.is_converged)
        panel._reset_defaults()
        self.assertTrue(pt.adaptive_sampling)
        self.assertAlmostEqual(pt.adaptive_threshold, 0.015, places=4)
        vp.close()


if __name__ == "__main__":
    unittest.main()
