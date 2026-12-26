"""Tests for Minifázis 2.2: Zero-copy GPU Compute BLAS + TLAS Refit for deforming meshes."""

import os
import time
import unittest
import numpy as np
from OpenGL import GL
from pxr import Usd, UsdGeom, UsdLux, Gf
from PySide6.QtWidgets import QApplication

from usd_composer.ui.viewport.hydra_viewport import HydraViewport


class TestGpuBlasRefit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _build_deforming_mesh_stage(self) -> Usd.Stage:
        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/World/DeformQuad")
        mesh.CreateFaceVertexCountsAttr([3, 3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        pts_attr = mesh.CreatePointsAttr()
        # Frame 1: left half of XZ ground plane; Frame 2: right half of XZ ground plane
        pts_attr.Set([(-5.0, 0.0, 4.0), (-0.5, 0.0, 4.0), (-0.5, 0.0, -4.0), (-5.0, 0.0, -4.0)], 1.0)
        pts_attr.Set([(0.5, 0.0, 4.0), (5.0, 0.0, 4.0), (5.0, 0.0, -4.0), (0.5, 0.0, -4.0)], 2.0)

        light = UsdLux.DistantLight.Define(stage, "/World/Sun")
        light.CreateIntensityAttr(5.0)
        UsdGeom.XformCommonAPI(light).SetRotate(Gf.Vec3f(-35.0, 25.0, 0.0))
        return stage

    def test_gpu_blas_refit_preserves_buffers_and_updates_pose_both_backends(self):
        stage = self._build_deforming_mesh_stage()
        vp = HydraViewport()
        vp.resize(160, 120)
        vp.show()
        self.app.processEvents()
        try:
            vp.set_stage(stage)
            vp.set_render_engine("RTX")
            pt = vp.pathtracer
            pt.prefer_optix = False
            pt.rtx_enable_denoiser = False
            pt.rtx_samples_per_frame = 2

            for use_compute in (True, False):
                pt.prefer_compute = use_compute
                pt.mark_scene_dirty()
                vp.set_time_code(1.0)
                vp.makeCurrent()
                vp.paintGL()
                GL.glFinish()

                self.assertTrue(pt._use_tlas)
                self.assertIsNotNone(pt._refit_meta)
                buf_ids_before = tuple(pt._ssbo_bufs) if use_compute else tuple(pt._tbo_bufs)
                refit_before = pt._last_gpu_refit_count

                rt_w, rt_h = pt.last_rt_width, pt.last_rt_height
                latest_idx = 1 - pt._ping_idx
                GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 4)
                GL.glBindTexture(GL.GL_TEXTURE_2D, pt._tex_albedo[latest_idx])
                alb1 = np.frombuffer(
                    GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT),
                    dtype=np.float32,
                ).reshape(rt_h, rt_w, 4).copy()
                GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
                vp.doneCurrent()

                # Scrub to frame 2.0 -> should trigger GPU deformation + GPU Compute BLAS Refit
                vp.set_time_code(2.0)
                vp.makeCurrent()
                t0 = time.perf_counter()
                vp.paintGL()
                GL.glFinish()
                refit_ms = (time.perf_counter() - t0) * 1000.0

                buf_ids_after = tuple(pt._ssbo_bufs) if use_compute else tuple(pt._tbo_bufs)
                self.assertEqual(buf_ids_before, buf_ids_after, "BVH buffers must be refitted in-place without rebuild")
                self.assertEqual(pt._last_gpu_refit_count, refit_before + 1)

                latest_idx2 = 1 - pt._ping_idx
                GL.glBindTexture(GL.GL_TEXTURE_2D, pt._tex_albedo[latest_idx2])
                alb2 = np.frombuffer(
                    GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT),
                    dtype=np.float32,
                ).reshape(rt_h, rt_w, 4).copy()
                GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
                vp.doneCurrent()

                hits1 = alb1[..., 3] > 0.8
                hits2 = alb2[..., 3] > 0.8
                self.assertGreater(int(hits1.sum()), 50)
                self.assertGreater(int(hits2.sum()), 50)
                # Deformed quad moved from left to right, so hit masks must differ substantially
                diff_pixels = int(np.logical_xor(hits1, hits2).sum())
                self.assertGreater(diff_pixels, 50, f"Refit pose did not update rendered geometry (refit_ms={refit_ms:.2f})")
        finally:
            vp.close()

    def test_human_female_walk_gpu_blas_refit(self):
        usd_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "HumanFemale", "HumanFemale.walk.usd")
        if not os.path.isfile(usd_path):
            self.skipTest("HumanFemale.walk.usd asset not found")
        stage = Usd.Stage.Open(usd_path)
        vp = HydraViewport()
        vp.resize(160, 120)
        vp.show()
        self.app.processEvents()
        try:
            vp.set_stage(stage)
            vp.set_render_engine("RTX")
            pt = vp.pathtracer
            pt.prefer_optix = False
            pt.prefer_compute = True
            pt.rtx_enable_denoiser = False
            pt.rtx_samples_per_frame = 1

            vp.set_time_code(100.0)
            vp.makeCurrent()
            vp.paintGL()
            if getattr(pt, "_bvh_thread", None) is not None and pt._bvh_building:
                pt._bvh_thread.join(timeout=30.0)
            if pt._bvh_result is not None or not pt._ssbo_bufs:
                vp.paintGL()
            GL.glFinish()
            vp.doneCurrent()

            ssbo_before = tuple(pt._ssbo_bufs)
            refit_before = pt._last_gpu_refit_count

            t0 = time.perf_counter()
            for tc in (104.0, 108.0, 112.0):
                vp.set_time_code(tc)
                vp.makeCurrent()
                vp.paintGL()
                GL.glFinish()
                vp.doneCurrent()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            self.assertEqual(tuple(pt._ssbo_bufs), ssbo_before)
            self.assertEqual(pt._last_gpu_refit_count, refit_before + 3)
            self.assertLess(elapsed_ms, 2000.0)
        finally:
            vp.close()


if __name__ == "__main__":
    unittest.main()
