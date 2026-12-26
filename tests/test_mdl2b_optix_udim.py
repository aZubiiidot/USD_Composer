"""MDL-2B Tests: OptiX CUDA Per-Tile UDIM LUT, R8 Scalar Tiles, UV Xform, ORM, flip_tangent_v & Davinci RTX Renders."""

import os
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image
from OpenGL import GL

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _quad_batch(x0: float, x1: float, y0: float, y1: float, u0: float, v0: float, diff_path: str, udim_tiles: dict, **kw):
    from pxr import Gf
    from usd_composer.renderer.geometry import RenderPrimBatch
    verts = np.array([
        [x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0],
        [x0, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0],
    ], dtype=np.float32)
    norms = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (6, 1))
    tans = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (6, 1))
    cols = np.ones((6, 3), dtype=np.float32)
    uvs = np.array([
        [u0 + 0.1, v0 + 0.1], [u0 + 0.9, v0 + 0.1], [u0 + 0.9, v0 + 0.9],
        [u0 + 0.1, v0 + 0.1], [u0 + 0.9, v0 + 0.9], [u0 + 0.1, v0 + 0.9],
    ], dtype=np.float32)
    return RenderPrimBatch(
        prim_path=f"/World/Quad_{u0}_{v0}",
        transform_matrix=np.eye(4, dtype=np.float64),
        world_bbox_min=Gf.Vec3d(x0, y0, 0),
        world_bbox_max=Gf.Vec3d(x1, y1, 0),
        local_bbox_min=Gf.Vec3d(x0, y0, 0),
        local_bbox_max=Gf.Vec3d(x1, y1, 0),
        vertices=verts,
        smooth_normals=norms,
        flat_normals=norms,
        uvs=uvs,
        tangents=tans,
        colors=cols,
        wire_vertices=verts,
        base_color=(1.0, 1.0, 1.0),
        roughness=0.5,
        metallic=0.0,
        diffuse_tex_path=diff_path,
        udim_tiles=udim_tiles,
        double_sided=True,
        vertex_count=6,
        face_count=2,
        **kw,
    )


class TestMdl2bOptixUdim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        cls._app = QApplication.instance() or QApplication([])
        cls._vp = GLViewportWidget()
        cls._vp.resize(256, 256)
        cls._vp.show()
        cls._app.processEvents()
        cls._vp.makeCurrent()
        cls._renderer = cls._vp.renderer
        assert cls._renderer is not None

    @classmethod
    def tearDownClass(cls):
        try:
            cls._vp.makeCurrent()
            cls._renderer.cleanup()
        except Exception:
            pass
        cls._vp.close()

    def test_01_mat14_packing_and_metal_udim(self):
        from usd_composer.renderer.material_compiler import CompiledMaterialIR, TextureSlotTable
        with tempfile.TemporaryDirectory() as tmp:
            p1001 = os.path.join(tmp, "m.1001.png")
            p1011 = os.path.join(tmp, "m.1011.png")
            Image.new("L", (16, 16), 200).save(p1001)
            Image.new("L", (16, 16), 50).save(p1011)
            ir = CompiledMaterialIR(
                diffuse_tex_path=None,
                roughness_tex_path=p1001,
                metallic_tex_path=p1001,
                orm_tex_path=p1001,
                enable_orm_texture=True,
                flip_tangent_v=True,
                flip_tangent_u=True,
                uv_translate=(0.25, -0.5),
                uv_rotate=45.0,
                uv_scale=(2.0, 3.0),
            )
            m14 = ir.to_mat14(diff_slot=0, norm_slot=1, rough_slot=-1004, op_slot=-1, metal_slot=-1004, emission_slot=-1008)
            self.assertEqual(m14.shape, (14, 4))
            self.assertEqual(m14.dtype, np.float32)
            # Negative UDIM metal_slot preserved uncompressed in m14[12, 0]!
            self.assertEqual(int(round(float(m14[12, 0]))), -1004)
            self.assertAlmostEqual(float(m14[12, 1]), 0.25, places=4)
            self.assertAlmostEqual(float(m14[12, 2]), -0.5, places=4)
            self.assertAlmostEqual(float(m14[12, 3]), 45.0, places=4)
            self.assertAlmostEqual(float(m14[13, 0]), 2.0, places=4)
            self.assertAlmostEqual(float(m14[13, 1]), 3.0, places=4)
            # orm_mask = 1|2 = 3, enable_orm = 1.0
            self.assertEqual(int(round(float(m14[13, 2]))), 3)
            self.assertEqual(int(round(float(m14[13, 3]))), 1)
            flags = int(round(float(m14[5, 3])))
            self.assertTrue((flags & 8) != 0)
            self.assertTrue((flags & 16) != 0)
            self.assertTrue((flags & 32) != 0)

    def test_02_optix_synthetic_multitile_udim_row2_r8_uv_xform(self):
        from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine
        from usd_composer.renderer.pathtracer import GPUPathTracer, FlatBVHBuilder
        from usd_composer.renderer.optix_interop import is_optix_interop_available

        if not is_optix_interop_available():
            self.skipTest("OptiX interop not available on this host")

        self._vp.makeCurrent()
        self._vp.paintGL()
        r = self._renderer
        r.lighting_mode = "Default Lights"
        pt = self._vp.pathtracer
        pt.rtx_enable_restir = False

        eng = OptixPathTracerEngine()
        if not eng.ensure_initialized():
            self.skipTest(f"OptiX init skipped: {eng.last_error}")

        try:
            with tempfile.TemporaryDirectory() as tmp:
                p1001 = os.path.join(tmp, "albedo.1001.png")
                p1002 = os.path.join(tmp, "albedo.1002.png")
                p1011 = os.path.join(tmp, "albedo.1011.png")
                r1001 = os.path.join(tmp, "rough.1001.png")
                r1002 = os.path.join(tmp, "rough.1002.png")
                r1011 = os.path.join(tmp, "rough.1011.png")
                # Mixed resolutions (128x128, 64x64, 32x32) to prove per-tile mixed res in OptiX!
                Image.new("RGB", (128, 128), (245, 25, 25)).save(p1001)
                Image.new("RGB", (64, 64), (25, 245, 25)).save(p1002)
                Image.new("RGB", (32, 32), (25, 80, 245)).save(p1011)
                Image.new("L", (64, 64), 220).save(r1001)
                Image.new("L", (64, 64), 220).save(r1002)
                Image.new("L", (64, 64), 220).save(r1011)

                umap = {
                    os.path.normpath(os.path.abspath(p1001)): {1001: p1001, 1002: p1002, 1011: p1011},
                    os.path.normpath(os.path.abspath(r1001)): {1001: r1001, 1002: r1002, 1011: r1011},
                }
                batches = [
                    _quad_batch(-1.5, -0.5, -0.6, 0.6, 0.0, 0.0, p1001, umap, roughness_tex_path=r1001),  # Tile 1001 -> Red
                    _quad_batch(-0.5, 0.5, -0.6, 0.6, 1.0, 0.0, p1001, umap, roughness_tex_path=r1001),   # Tile 1002 -> Green
                    _quad_batch(0.5, 1.5, -0.6, 0.6, 0.0, 1.0, p1001, umap, roughness_tex_path=r1001),    # Tile 1011 (row2 col1) -> Blue
                ]

                ok, changed = eng.sync_scene(r, batches, {"default", "render"}, FlatBVHBuilder)
                self.assertTrue(ok)
                self.assertTrue(changed)
                self.assertTrue(eng._has_native_tiles)
                # Confirm mixed-resolution tiles + R8 scalar roughness were uploaded natively
                self.assertTrue(eng._scene_mgr.has_native_tile(f"{os.path.normpath(os.path.abspath(p1011))}|rgba8|c"))
                self.assertTrue(eng._scene_mgr.has_native_tile(f"{os.path.normpath(os.path.abspath(r1001))}|r8|c"))

                w, h = 192, 64
                pt._ensure_fbos(w, h)
                # Camera at (0, 0, 1.0): FOV 55, aspect 3 -> x span at z=0 is [-1.56, +1.56], framing all 3 UDIM quads
                view = np.array([
                    [1, 0, 0, 0],
                    [0, 1, 0, 0],
                    [0, 0, 1, 0],
                    [0, 0, -1.0, 1],
                ], dtype=np.float32)
                f = 1.0 / np.tan(np.radians(55.0) * 0.5)
                asp = float(w) / float(h)
                n, far = 0.05, 50.0
                proj = np.array([
                    [f / asp, 0, 0, 0],
                    [0, f, 0, 0],
                    [0, 0, (far + n) / (n - far), -1],
                    [0, 0, (2 * far * n) / (n - far), 0],
                ], dtype=np.float32)
                inv_v = np.linalg.inv(view).astype(np.float32)
                inv_p = np.linalg.inv(proj).astype(np.float32)

                pt.sample_count = 0
                for _ in range(4):
                    eng.render_frame(
                        r, pt, inv_v, inv_p, (0.0, 0.0, 1.0),
                        w, h, 2, False, 0, [], False, 0, 0, 0, 0, 0,
                    )
                    pt.sample_count += 2

                GL.glBindTexture(GL.GL_TEXTURE_2D, int(pt._tex_accum[0]))
                img = GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT)
                GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
                arr = np.frombuffer(img, dtype=np.float32).reshape(h, w, 4)
                self.assertFalse(np.isnan(arr).any())

                # Left center (~col w/6), Middle (~col w/2), Right (~col 5w/6), middle row h//2
                cy = h // 2
                left_rgb = arr[cy, w // 6, :3]
                mid_rgb = arr[cy, w // 2, :3]
                right_rgb = arr[cy, (5 * w) // 6, :3]

                self.assertGreater(left_rgb[0], left_rgb[1] * 2.0)
                self.assertGreater(left_rgb[0], left_rgb[2] * 2.0)
                self.assertGreater(mid_rgb[1], mid_rgb[0] * 2.0)
                self.assertGreater(mid_rgb[1], mid_rgb[2] * 2.0)
                self.assertGreater(right_rgb[2], right_rgb[0] * 2.0)
                self.assertGreater(right_rgb[2], right_rgb[1] * 1.5)
        finally:
            eng.cleanup()

    def test_03_davinci_assets_optix_udim_render(self):
        from pxr import Usd
        from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine
        from usd_composer.renderer.pathtracer import GPUPathTracer, FlatBVHBuilder
        from usd_composer.renderer.optix_interop import is_optix_interop_available

        if not is_optix_interop_available():
            self.skipTest("OptiX interop not available on this host")

        self._vp.makeCurrent()
        self._vp.paintGL()
        r = self._renderer
        r.lighting_mode = "Default Lights"
        pt = self._vp.pathtracer
        pt.rtx_enable_restir = False

        for name, rel in [
            ("BookOpen", "assets/Davinci/BookOpen/BookOpen.usd"),
            ("Hourglass", "assets/Davinci/Hourglass/Hourglass.usd"),
        ]:
            usd_path = os.path.join(ROOT, rel)
            if not os.path.exists(usd_path):
                continue
            stage = Usd.Stage.Open(usd_path)
            r.rebuild_from_stage(stage)
            self.assertAlmostEqual(float(r.stage_meters_per_unit), 0.01, places=5)

            eng = OptixPathTracerEngine()
            self.assertTrue(eng.ensure_initialized(), msg=eng.last_error)
            try:
                batches = list(r.batches)
                self.assertGreater(len(batches), 0)
                ok, _ = eng.sync_scene(r, batches, {"default", "render"}, FlatBVHBuilder)
                self.assertTrue(ok)
                if name == "BookOpen":
                    # Must have resolved multi-tile UDIM textures (up to row 2 tile 1011!)
                    self.assertTrue(eng._has_native_tiles)
                    self.assertGreater(len(eng._diff_paths), 1)
                w, h = 128, 128
                pt._ensure_fbos(w, h)
                pts = np.concatenate([b.vertices for b in batches if b.purpose != "proxy" and len(b.vertices) > 0], axis=0)
                c = pts.mean(axis=0)
                ext = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))) * 0.85
                eye = np.array([c[0], c[1] + ext * 0.3, c[2] + max(ext, 0.2)], dtype=np.float32)
                fwd = (c - eye); fwd /= (np.linalg.norm(fwd) + 1e-6)
                right = np.cross(fwd, np.array([0, 1, 0], dtype=np.float32)); right /= (np.linalg.norm(right) + 1e-6)
                up = np.cross(right, fwd)
                c2w = np.eye(4, dtype=np.float32)
                c2w[0, :3] = right
                c2w[1, :3] = up
                c2w[2, :3] = -fwd
                c2w[3, :3] = eye
                f = 1.0 / np.tan(np.radians(45.0) * 0.5)
                n, far = 0.01, max(ext * 20.0, 100.0)
                proj = np.array([
                    [f, 0, 0, 0],
                    [0, f, 0, 0],
                    [0, 0, (far + n) / (n - far), -1],
                    [0, 0, (2 * far * n) / (n - far), 0],
                ], dtype=np.float32)
                inv_p = np.linalg.inv(proj).astype(np.float32)

                pt.sample_count = 0
                act = eng.render_frame(
                    r, pt, c2w, inv_p, tuple(eye.tolist()),
                    w, h, 2, False, 0, [], False, 0, 0, 0, 0, 0,
                )
                self.assertGreater(act, 0)
                GL.glBindTexture(GL.GL_TEXTURE_2D, int(pt._tex_accum[0]))
                img = GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT)
                GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
                arr = np.frombuffer(img, dtype=np.float32).reshape(h, w, 4)
                self.assertFalse(np.isnan(arr).any())
                self.assertFalse(np.isinf(arr).any())
                self.assertGreater(float(arr[:, :, :3].max()), 0.02)
            finally:
                eng.cleanup()


if __name__ == "__main__":
    unittest.main()
