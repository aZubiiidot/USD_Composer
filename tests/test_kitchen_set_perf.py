"""Performance benchmarks and verification tests on Kitchen_set/Kitchen_set.usd."""

import os
import time
import unittest
from pxr import Usd, Gf

from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
from OpenGL import GL

from usd_composer.core.stage_cache import StageCache
from usd_composer.ui.viewport.camera_controller import CameraController
from usd_composer.ui.viewport.gl_renderer import UsdStageGLRenderer
from usd_composer.ui.scene_graph.outliner_tree import SceneGraphTree
from usd_composer.ui.inspector.ascii_inspector import AsciiInspector


def _get_qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


KITCHEN_SET_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "Kitchen_set", "Kitchen_set.usd")
)


@unittest.skipUnless(os.path.exists(KITCHEN_SET_PATH), "Kitchen_set.usd not present")
class TestKitchenSetPerformance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _get_qapp()
        cls.stage = Usd.Stage.Open(KITCHEN_SET_PATH)

    def test_renderer_rebuild_render_and_pick_kitchen_set(self):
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
            self.skipTest("OpenGL offscreen context unavailable")

        try:
            w, h = 800, 600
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

            renderer = UsdStageGLRenderer()
            t0 = time.perf_counter()
            renderer.rebuild_from_stage(self.stage, 0.0)
            rebuild_ms = (time.perf_counter() - t0) * 1000.0

            self.assertEqual(len(renderer.batches), 1788)

            cam = CameraController()
            cam.target = Gf.Vec3d(0, 100, 0)
            cam.distance = 600.0
            view_mat = cam.get_view_matrix()
            proj_mat = cam.get_projection_matrix(w / h)
            eye_pos = cam.get_eye_position()

            # Warmup frame (shader compile + VBO upload)
            renderer.render(view_mat, proj_mat, eye_pos, "Smooth Shaded", None, w, h, fbo)
            GL.glFinish()

            # Steady-state render benchmark
            times = []
            for _ in range(10):
                t1 = time.perf_counter()
                renderer.render(view_mat, proj_mat, eye_pos, "Smooth Shaded", None, w, h, fbo)
                GL.glFinish()
                times.append((time.perf_counter() - t1) * 1000.0)
            avg_render_ms = sum(times) / len(times)

            # GPU scissor picking benchmark
            t2 = time.perf_counter()
            hit = renderer.pick_prim_at_pixel(w // 2, h // 2, view_mat, proj_mat, w, h, default_fbo=fbo)
            pick_ms = (time.perf_counter() - t2) * 1000.0

            self.assertIsNotNone(hit)
            self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)
            # Content-addressed deduplication should share VRAM buffers across referenced props
            self.assertLess(len(renderer._gpu_mesh_cache), len(renderer.batches))

            print(
                f"\n[Kitchen_set Benchmark] rebuild={rebuild_ms:.1f}ms | "
                f"gpu_cache={len(renderer._gpu_mesh_cache)}/{len(renderer.batches)} | "
                f"steady_render={avg_render_ms:.2f}ms ({1000.0/avg_render_ms:.1f} FPS) | "
                f"pick={pick_ms:.2f}ms -> {hit}"
            )

            renderer.clear()
            renderer._flush_pending_gpu_deletes()
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            GL.glDeleteFramebuffers(1, [fbo])
            GL.glDeleteTextures(1, [tex])
            GL.glDeleteRenderbuffers(1, [rbo])
        finally:
            ctx.doneCurrent()

    def test_lazy_scene_graph_tree_kitchen_set(self):
        tree = SceneGraphTree()
        t0 = time.perf_counter()
        tree.set_stage(self.stage)
        tree_ms = (time.perf_counter() - t0) * 1000.0
        print(f"[Kitchen_set Benchmark] SceneGraphTree.set_stage (lazy): {tree_ms:.2f}ms")

        # Deep prim selection should populate on-demand and select cleanly
        deep_path = "/Kitchen_set/Arch_grp/Kitchen_1/Geom/Cabinets/Body/pPlane2"
        tree.select_prims([deep_path])
        self.assertEqual(tree.get_selected_prims(), [deep_path])

    def test_ascii_inspector_hidden_and_large_stage(self):
        insp = AsciiInspector(StageCache())
        # Hidden by default (never shown) -> set_stage should be near-instant
        t0 = time.perf_counter()
        insp.set_stage(self.stage)
        hidden_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(hidden_ms, 50.0)

        # Force refresh on large stage -> Selected Layer mode stays fast without ExportToString lag
        t1 = time.perf_counter()
        insp._refresh()
        refresh_ms = (time.perf_counter() - t1) * 1000.0
        self.assertGreater(len(insp.text_edit.toPlainText()), 0)
        self.assertLess(refresh_ms, 250.0)
        print(f"[Kitchen_set Benchmark] AsciiInspector hidden={hidden_ms:.2f}ms, safe_refresh={refresh_ms:.2f}ms")


if __name__ == "__main__":
    unittest.main()
