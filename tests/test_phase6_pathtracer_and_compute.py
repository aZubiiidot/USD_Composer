import os
import tempfile
import unittest
import numpy as np
from OpenGL import GL
from PIL import Image
from pxr import Usd, UsdGeom, UsdLux, UsdShade, Sdf, Gf
from PySide6.QtWidgets import QApplication

from usd_composer.renderer.geometry import RenderPrimBatch
from usd_composer.renderer.pathtracer import FlatBVHBuilder, GPUPathTracer
from usd_composer.renderer.textures import TextureManager
from usd_composer.ui.viewport.hydra_viewport import HydraViewport


class TestPhase6PathTracerAndCompute(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_proxy_autoswitch_and_hard_exclusion_with_muted(self):
        vp = HydraViewport()
        vp.resize(200, 150)
        vp.show()
        self.app.processEvents()
        try:
            stage = Usd.Stage.CreateInMemory()
            proxy_cube = UsdGeom.Cube.Define(stage, "/World/ProxyCube")
            proxy_cube.CreatePurposeAttr("proxy")
            muted_cube = UsdGeom.Cube.Define(stage, "/World/MutedCube")
            render_mesh = UsdGeom.Mesh.Define(stage, "/World/RenderTri")
            render_mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
            render_mesh.CreateFaceVertexCountsAttr([3])
            render_mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
            render_mesh.CreateSubdivisionSchemeAttr("none")
            render_mesh.CreatePurposeAttr("render")

            vp.set_stage(stage)
            vp.renderer.set_active_purposes({"proxy"})
            vp.renderer.set_locally_muted_prims({"/World/MutedCube"})
            if hasattr(vp, "btn_proxy"):
                vp.btn_proxy.setChecked(True)
            if hasattr(vp, "btn_render"):
                vp.btn_render.setChecked(False)

            vp.set_render_engine("RTX")
            self.assertNotIn("proxy", vp.renderer.active_purposes)
            self.assertIn("render", vp.renderer.active_purposes)
            if hasattr(vp, "btn_proxy"):
                self.assertFalse(vp.btn_proxy.isChecked())
            if hasattr(vp, "btn_render"):
                self.assertTrue(vp.btn_render.isChecked())

            vp.makeCurrent()
            ready = vp.pathtracer._rebuild_gpu_scene(vp.renderer, allow_async=False)
            self.assertTrue(ready)
            # Only the 1 unmuted render triangle should remain in BVH
            self.assertEqual(vp.pathtracer._num_tris, 1)
            vp.doneCurrent()
        finally:
            vp.close()

    def test_rect_area_light_and_dual_fbo_slots_and_compute_fallback(self):
        vp = HydraViewport()
        vp.resize(160, 120)
        vp.show()
        self.app.processEvents()
        try:
            stage = Usd.Stage.CreateInMemory()
            plane = UsdGeom.Mesh.Define(stage, "/World/Floor")
            plane.CreatePointsAttr([(-4, 0, 4), (4, 0, 4), (4, 0, -4), (-4, 0, -4)])
            plane.CreateFaceVertexCountsAttr([4])
            plane.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            rect = UsdLux.RectLight.Define(stage, "/World/AreaLight")
            rect.CreateWidthAttr(2.0)
            rect.CreateHeightAttr(2.0)
            rect.CreateIntensityAttr(15.0)
            UsdGeom.XformCommonAPI(rect).SetTranslate(Gf.Vec3d(0, 3, 0))
            UsdGeom.XformCommonAPI(rect).SetRotate(Gf.Vec3f(-90, 0, 0))

            vp.set_stage(stage)
            vp.set_render_engine("RTX")
            pt = vp.pathtracer
            pt.rtx_samples_per_frame = 1
            vp.makeCurrent()

            # Dual FBO slots: full (0) vs interactive (1) must stay cached separately without reallocating
            vp.paintGL()
            GL.glFinish()
            full_ids_1 = tuple(pt._fbo_slots[0]["fbo_ids"])
            pt.set_interactive_hold(True)
            vp.paintGL()
            GL.glFinish()
            inter_ids_1 = tuple(pt._fbo_slots[1]["fbo_ids"])
            pt.set_interactive_hold(False)
            vp.paintGL()
            GL.glFinish()
            full_ids_2 = tuple(pt._fbo_slots[0]["fbo_ids"])
            self.assertEqual(full_ids_1, full_ids_2)
            self.assertNotEqual(full_ids_1, inter_ids_1)

            # Verify RectLight light_type=2 & size are bound cleanly and Compute Shader compiles & runs too
            self.assertEqual(len(vp.renderer.scene_lights), 1)
            self.assertEqual(vp.renderer.scene_lights[0].light_type, 2)
            self.assertTrue(pt.compute_shader.ensure_compiled())
            pt.prefer_optix = False
            pt.prefer_compute = True
            pt.mark_scene_dirty()
            vp.paintGL()
            GL.glFinish()
            self.assertEqual(len(pt._ssbo_bufs), 5)
            self.assertGreater(pt.sample_count, 0)
            vp.doneCurrent()
        finally:
            vp.close()

    def test_texture_2d_array_supports_more_than_three_diffuse_textures(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            batches = []
            for i in range(5):
                tp = os.path.join(tmpdir, f"tex_{i}.png")
                col = (50 * i + 20, 200 - 30 * i, 120, 255)
                Image.new("RGBA", (16, 16), col).save(tp)
                verts = np.array([[i, 0, 0], [i + 0.5, 0, 0], [i, 0.5, 0]], dtype=np.float32)
                b = RenderPrimBatch(
                    prim_path=f"/World/M{i}",
                    vertices=verts,
                    smooth_normals=np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.float32),
                    flat_normals=np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.float32),
                    uvs=np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32),
                    wire_vertices=verts[:2],
                    base_color=(1.0, 1.0, 1.0),
                    roughness=0.5,
                    metallic=0.0,
                    transform_matrix=np.eye(4, dtype=np.float32),
                    world_bbox_min=Gf.Vec3d(i, 0, 0),
                    world_bbox_max=Gf.Vec3d(i + 0.5, 0.5, 0),
                    local_bbox_min=Gf.Vec3d(i, 0, 0),
                    local_bbox_max=Gf.Vec3d(i + 0.5, 0.5, 0),
                    tangents=np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0]], dtype=np.float32),
                    colors=np.ones((3, 3), dtype=np.float32),
                    diffuse_tex_path=tp,
                )
                batches.append(b)

            res = FlatBVHBuilder.build(batches, {"default"}, include_uvs=True)
            diff_paths = res[7]
            self.assertEqual(len(diff_paths), 5)

            vp = HydraViewport()
            vp.resize(64, 64)
            vp.show()
            try:
                vp.makeCurrent()
                arr_tid = TextureManager.get_texture_array(diff_paths)
                self.assertIsNotNone(arr_tid)
                self.assertTrue(GL.glIsTexture(int(arr_tid)))
                vp.doneCurrent()
            finally:
                vp.close()


if __name__ == "__main__":
    unittest.main()
