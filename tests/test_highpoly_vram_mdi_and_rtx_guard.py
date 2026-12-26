import os
import sys
import tempfile
import unittest
from PIL import Image
import numpy as np
from PySide6.QtWidgets import QApplication
from OpenGL import GL
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from usd_composer.renderer import usd_composer_native as _NATIVE
from usd_composer.renderer.geometry import RenderPrimBatch
from usd_composer.renderer.material_ssbo import MaterialSSBOManager
from usd_composer.renderer.optix_interop import is_optix_interop_available
from usd_composer.renderer.prim_extractors import cpp_has_openusd
from usd_composer.renderer.rtx_optix_engine import estimate_rtx_vram_requirement, get_cuda_mem_info
from usd_composer.renderer.textures import TextureManager
from usd_composer.ui.viewport.viewport_widget import GLViewportWidget


def _save_solid_png(path: str, size: int, rgba, mode: str = "RGBA"):
    arr = np.empty((size, size, 4 if mode == "RGBA" else 1), dtype=np.uint8)
    if mode == "L":
        arr[:, :, 0] = int(rgba)
        im = Image.fromarray(arr[:, :, 0], mode="L")
    else:
        arr[:, :] = rgba
        im = Image.fromarray(arr, mode="RGBA")
    im.save(path, compress_level=0)


def _dummy_batch(
    idx: int,
    diff_path=None,
    rough_path=None,
    opacity_path=None,
    udim_tiles=None,
    alpha_cutout: bool = False,
) -> RenderPrimBatch:
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    nrm = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    tan = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    return RenderPrimBatch(
        prim_path=f"/World/B_{idx}",
        transform_matrix=np.eye(4, dtype=np.float64),
        world_bbox_min=Gf.Vec3d(0, 0, 0),
        world_bbox_max=Gf.Vec3d(1, 1, 0),
        local_bbox_min=Gf.Vec3d(0, 0, 0),
        local_bbox_max=Gf.Vec3d(1, 1, 0),
        vertices=pts,
        smooth_normals=nrm,
        flat_normals=nrm,
        uvs=uv,
        tangents=tan,
        colors=np.ones_like(pts),
        wire_vertices=pts,
        base_color=(0.8, 0.8, 0.8),
        roughness=0.4,
        metallic=0.0,
        diffuse_tex_path=diff_path,
        roughness_tex_path=rough_path,
        opacity_tex_path=opacity_path,
        udim_tiles=udim_tiles,
        alpha_cutout=alpha_cutout,
        vertex_count=3,
        face_count=1,
    )


def _grab_rgb(vp: GLViewportWidget) -> np.ndarray:
    qimg = vp.grabFramebuffer().convertToFormat(vp.grabFramebuffer().Format.Format_RGBA8888)
    w, h = qimg.width(), qimg.height()
    ptr = qimg.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8, count=w * h * 4).reshape((h, w, 4)).copy()
    return arr[:, :, :3]


def _make_textured_quad_mesh(stage, path: str, pos_xyz, u_offset: float = 0.0, u_scale: float = 1.0):
    pts = np.array([
        [-0.45, -0.45, 0.0],
        [0.45, -0.45, 0.0],
        [0.45, 0.45, 0.0],
        [-0.45, 0.45, 0.0],
    ], dtype=np.float32)
    counts = np.array([4], dtype=np.int32)
    indices = np.array([0, 1, 2, 3], dtype=np.int32)
    uvs = np.array([
        [u_offset, 0.0],
        [u_offset + u_scale, 0.0],
        [u_offset + u_scale, 1.0],
        [u_offset, 1.0],
    ], dtype=np.float32)
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    m.CreateDoubleSidedAttr(True)
    m.CreatePointsAttr(pts)
    m.CreateFaceVertexCountsAttr(counts)
    m.CreateFaceVertexIndicesAttr(indices)
    m.AddTranslateOp().Set(Gf.Vec3d(*pos_xyz))
    UsdGeom.PrimvarsAPI(m.GetPrim()).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    ).Set(uvs)
    return m


class TestHighPolyVramMdiAndRtxGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication(sys.argv)

    @classmethod
    def tearDownClass(cls):
        import gc
        cls._app = None
        gc.collect()

    def setUp(self):
        self.assertTrue(cpp_has_openusd())
        self._orig_max_dim = TextureManager.VIEWPORT_MAX_DIM
        self._orig_budget = TextureManager.VRAM_TEXTURE_BUDGET_MB
        self._orig_bc = TextureManager.ENABLE_BLOCK_COMPRESSION
        self._vp = GLViewportWidget()
        self._vp.resize(400, 300)
        self._vp.show()
        self._app.processEvents()
        self._vp.makeCurrent()
        self._renderer = self._vp.renderer

    def tearDown(self):
        import gc
        from PySide6.QtCore import QCoreApplication, QEvent
        TextureManager.VIEWPORT_MAX_DIM = self._orig_max_dim
        TextureManager.VRAM_TEXTURE_BUDGET_MB = self._orig_budget
        TextureManager.ENABLE_BLOCK_COMPRESSION = self._orig_bc
        try:
            self._vp.doneCurrent()
        except Exception:
            pass
        self._vp.cleanup_gl()
        self._vp.close()
        self._vp.deleteLater()
        self._renderer = None
        self._vp = None
        self._app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self._app.processEvents()
        gc.collect()

    def test_01_multi_bucket_over_512_texture_split_and_lru(self):
        ssbo_mgr = MaterialSSBOManager()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                # 560 unique textures forces splitting across >= 2 array buckets (each <= min(512, gl_max_layers))
                tex_paths = []
                for i in range(560):
                    p = os.path.join(tmp, f"t_{i:04d}.png")
                    _save_solid_png(p, 64, ((i * 37) % 255, (i * 71) % 255, (i * 113) % 255, 255))
                    tex_paths.append(p)

                batches = [_dummy_batch(i, diff_path=p) for i, p in enumerate(tex_paths)]
                # Drain any stale GL error first
                while GL.glGetError() != GL.GL_NO_ERROR:
                    pass
                ssbo_mgr.build_and_upload(batches, show_textures=True)
                self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)

                st = ssbo_mgr.last_stats
                self.assertEqual(st["unique_texture_count"], 560)
                self.assertLessEqual(st["bucket_limit"], min(512, st["gl_max_array_texture_layers"]))
                self.assertGreaterEqual(st["num_buckets"], 2)
                self.assertTrue(all(cnt <= st["bucket_limit"] for cnt in st["bucket_layer_counts"]))
                self.assertEqual(sum(st["bucket_layer_counts"]), 560)
                self.assertEqual(len(ssbo_mgr.bucket_tex_arrays), st["num_buckets"])
                self.assertTrue(all(tid > 0 and GL.glIsTexture(tid) for tid in ssbo_mgr.bucket_tex_arrays))
                # Distinct bucket IDs referenced across batches
                self.assertGreaterEqual(len(set(ssbo_mgr.batch_bucket_ids)), 2)

                # Test LRU cache budget eviction directly
                TextureManager.VRAM_TEXTURE_BUDGET_MB = 256
                before_cnt = len(TextureManager._array_cache)
                TextureManager._evict_array_cache_if_needed(
                    next(iter(TextureManager._array_cache.keys()))[0],
                    300 * 1024 * 1024,
                    protect_tids={ssbo_mgr.bucket_tex_arrays[0]},
                )
                self.assertTrue(GL.glIsTexture(ssbo_mgr.bucket_tex_arrays[0]))
                self.assertLessEqual(len(TextureManager._array_cache), before_cnt)
        finally:
            ssbo_mgr.clear()

    def test_02_dynamic_vram_cap_200_600_and_bc4_bc7(self):
        ssbo_mgr = MaterialSSBOManager()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                # Part A: >200 (205) high-res 2048px textures -> auto 1024px cap + mandatory BC4/BC7
                # Use 205 identical copies of 205 distinct files generated cleanly from a single encoded PNG byte buffer
                master_2k = os.path.join(tmp, "_master_2k.png")
                _save_solid_png(master_2k, 2048, (180, 90, 40, 255), mode="RGBA")
                with open(master_2k, "rb") as _f:
                    raw_2k = _f.read()
                paths_205 = []
                for i in range(205):
                    p = os.path.join(tmp, f"hi2k_{i:04d}.png")
                    with open(p, "wb") as f:
                        f.write(raw_2k)
                    paths_205.append(p)

                TextureManager.VIEWPORT_MAX_DIM = 2048
                TextureManager.VRAM_TEXTURE_BUDGET_MB = 2048
                batches_205 = [_dummy_batch(i, diff_path=p) for i, p in enumerate(paths_205)]
                ssbo_mgr.build_and_upload(batches_205, show_textures=True)
                st_205 = ssbo_mgr.last_stats
                self.assertEqual(st_205["unique_texture_count"], 205)
                self.assertEqual(st_205["effective_res_cap"], 1024)
                self.assertTrue(st_205["force_bc"])
                self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)
                # Verify GL actually stored BC7 compressed format when supported
                tid0 = ssbo_mgr.bucket_tex_arrays[0]
                GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, tid0)
                w_gl = int(GL.glGetTexLevelParameteriv(GL.GL_TEXTURE_2D_ARRAY, 0, GL.GL_TEXTURE_WIDTH))
                fmt_gl = int(GL.glGetTexLevelParameteriv(GL.GL_TEXTURE_2D_ARRAY, 0, GL.GL_TEXTURE_INTERNAL_FORMAT))
                GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, 0)
                self.assertLessEqual(w_gl, 1024)
                self.assertEqual(fmt_gl, 0x8E8C, f"Expected GL_COMPRESSED_RGBA_BPTC_UNORM (BC7), got 0x{fmt_gl:X}")

                # Verify R8/BC4 path for single-channel grayscale array
                master_r8 = os.path.join(tmp, "_master_r8.png")
                _save_solid_png(master_r8, 512, 128, mode="L")
                tid_bc4 = TextureManager.get_texture_array([master_r8], max_dim=512, force_compressed=True)
                self.assertIsNotNone(tid_bc4)
                GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, int(tid_bc4))
                fmt_bc4 = int(GL.glGetTexLevelParameteriv(GL.GL_TEXTURE_2D_ARRAY, 0, GL.GL_TEXTURE_INTERNAL_FORMAT))
                GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, 0)
                self.assertEqual(fmt_bc4, 0x8DBB, f"Expected GL_COMPRESSED_RED_RGTC1 (BC4), got 0x{fmt_bc4:X}")

                # Part B: >600 (605) textures -> auto 512px cap + split across >= 2 buckets + BC7 (~0.35MB/layer)
                master_1k = os.path.join(tmp, "_master_1k.png")
                _save_solid_png(master_1k, 1024, (60, 140, 210, 255), mode="RGBA")
                with open(master_1k, "rb") as _f:
                    raw_1k = _f.read()
                paths_605 = []
                for i in range(605):
                    p = os.path.join(tmp, f"hi1k_{i:04d}.png")
                    with open(p, "wb") as f:
                        f.write(raw_1k)
                    paths_605.append(p)

                batches_605 = [_dummy_batch(i, diff_path=p) for i, p in enumerate(paths_605)]
                ssbo_mgr.build_and_upload(batches_605, show_textures=True)
                st_605 = ssbo_mgr.last_stats
                self.assertEqual(st_605["unique_texture_count"], 605)
                self.assertEqual(st_605["effective_res_cap"], 512)
                self.assertGreaterEqual(st_605["num_buckets"], 2)
                self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)
                GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, ssbo_mgr.bucket_tex_arrays[0])
                w_605 = int(GL.glGetTexLevelParameteriv(GL.GL_TEXTURE_2D_ARRAY, 0, GL.GL_TEXTURE_WIDTH))
                GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, 0)
                self.assertLessEqual(w_605, 512)
        finally:
            ssbo_mgr.clear()

    def test_03_bucketed_textured_mega_vbo_mdi_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            t_red = os.path.join(tmp, "red.png")
            t_green = os.path.join(tmp, "green.png")
            t_blue = os.path.join(tmp, "blue.png")
            t_op = os.path.join(tmp, "cutout_half.png")
            t_u1 = os.path.join(tmp, "udim_1001.png")
            t_u2 = os.path.join(tmp, "udim_1002.png")
            _save_solid_png(t_red, 64, (230, 40, 40, 255))
            _save_solid_png(t_green, 64, (40, 220, 60, 255))
            _save_solid_png(t_blue, 64, (40, 90, 235, 255))
            # Half white / half black opacity cutout mask
            op_arr = np.zeros((64, 64), dtype=np.uint8)
            op_arr[:, :32] = 255
            Image.fromarray(op_arr, mode="L").save(t_op, compress_level=0)
            _save_solid_png(t_u1, 64, (240, 210, 40, 255))
            _save_solid_png(t_u2, 64, (190, 40, 230, 255))

            st = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)

            def _make_mat(name: str, diff_file: str, op_file=None):
                mat = UsdShade.Material.Define(st, f"/World/Mats/{name}")
                sh = UsdShade.Shader.Define(st, f"/World/Mats/{name}/PBR")
                sh.CreateIdAttr("UsdPreviewSurface")
                sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
                sh.CreateOutput("surface", Sdf.ValueTypeNames.Token)
                mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")

                st_r = UsdShade.Shader.Define(st, f"/World/Mats/{name}/Primvar")
                st_r.CreateIdAttr("UsdPrimvarReader_float2")
                st_r.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
                st_r.CreateOutput("result", Sdf.ValueTypeNames.Float2)

                tex = UsdShade.Shader.Define(st, f"/World/Mats/{name}/DiffTex")
                tex.CreateIdAttr("UsdUVTexture")
                tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(diff_file))
                tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_r.ConnectableAPI(), "result")
                tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
                sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")

                if op_file is not None:
                    otex = UsdShade.Shader.Define(st, f"/World/Mats/{name}/OpTex")
                    otex.CreateIdAttr("UsdUVTexture")
                    otex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(op_file))
                    otex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_r.ConnectableAPI(), "result")
                    otex.CreateOutput("r", Sdf.ValueTypeNames.Float)
                    sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(otex.ConnectableAPI(), "r")
                    sh.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.5)
                return mat

            m_r = _make_mat("Red", t_red)
            m_g = _make_mat("Green", t_green)
            m_b = _make_mat("Blue", t_blue)
            m_cut = _make_mat("Cutout", t_green, op_file=t_op)
            m_udim = _make_mat("UDIM", os.path.join(tmp, "udim_<UDIM>.png"))

            # 6 opaque textured quads + 2 cutout quads + 2 UDIM quads (distinct geom_key via distinct positions or sizes -> 10 unique static textured meshes)
            specs = [
                (-1.5, 0.5, m_r, 0.0, 1.0),
                (-0.5, 0.5, m_g, 0.0, 1.0),
                (0.5, 0.5, m_b, 0.0, 1.0),
                (1.5, 0.5, m_r, 0.0, 1.0),
                (-1.5, -0.5, m_g, 0.0, 1.0),
                (-0.5, -0.5, m_b, 0.0, 1.0),
                (0.5, -0.5, m_cut, 0.0, 1.0),
                (1.5, -0.5, m_cut, 0.0, 1.0),
                (-1.0, 1.5, m_udim, 0.0, 2.0),  # spans tiles 1001 + 1002
                (1.0, 1.5, m_udim, 0.0, 2.0),
            ]
            for i, (px, py, mat, uo, us) in enumerate(specs):
                m = _make_textured_quad_mesh(st, f"/World/Quad_{i}", (px, py, 0.0), u_offset=uo, u_scale=us)
                # Ensure unique geom_key across meshes so Mega-VBO bakes them as unique static textured batches
                pts = m.GetPointsAttr().Get()
                pts[0] = Gf.Vec3f(float(pts[0][0]), float(pts[0][1]), float(i) * 0.001)
                m.GetPointsAttr().Set(pts)
                UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)

            dl = UsdLux.DistantLight.Define(st, "/World/Key")
            dl.CreateIntensityAttr(3.0)

            self._vp.set_render_engine("OpenGL")
            self._renderer.lighting_mode = "Headlight"
            self._renderer.aa_mode = "Off"
            self._vp.set_stage(st)
            self._vp.camera.position = Gf.Vec3d(0.0, 0.5, 6.0)
            self._vp.camera.target = Gf.Vec3d(0.0, 0.5, 0.0)
            self._vp.repaint()
            self._app.processEvents()
            img_mdi = _grab_rgb(self._vp)
            dc_stats = dict(self._renderer.last_draw_call_stats)
            self.assertGreaterEqual(dc_stats.get("mega_baked_batches", 0), 10)
            self.assertGreaterEqual(dc_stats.get("mega_tex_opaque_mdi_calls", 0), 1)
            self.assertGreaterEqual(dc_stats.get("mega_tex_cutout_mdi_calls", 0), 1)
            self.assertLessEqual(dc_stats.get("total_gbuf_draw_calls", 99), 6)
            self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)

            # Compare pixel parity against direct non-Mega bucket path
            self._renderer._mega_excluded = set(range(len(self._renderer.batches)))
            self._vp.repaint()
            self._app.processEvents()
            img_direct = _grab_rgb(self._vp)
            dc_direct = dict(self._renderer.last_draw_call_stats)
            self.assertEqual(dc_direct.get("mega_tex_opaque_mdi_calls", 0), 0)
            self.assertGreaterEqual(dc_direct.get("direct_calls", 0), 10)

            diff = np.abs(img_mdi.astype(np.int32) - img_direct.astype(np.int32))
            self.assertLess(float(diff.mean()), 0.5, f"Mean pixel diff too high: {diff.mean():.3f}")
            self.assertLessEqual(int(diff.max()), 3, f"Max pixel diff too high: {diff.max()}")
            # Verify scene actually rendered vivid textured + UDIM content
            self.assertGreater(float(img_mdi.std()), 15.0)

    def test_04_rtx_vram_guard_keeps_lod_and_hud_badge(self):
        free_b, total_b = get_cuda_mem_info()
        if is_optix_interop_available():
            self.assertGreater(total_b, 0)
            self.assertGreater(free_b, 0)
            self.assertLessEqual(free_b, total_b)

        # Verify >25M unique tris heuristic without needing 25M vertices in RAM
        class _DummyRend:
            batches = []
            active_purposes = {"default", "render"}
            last_dedup_stats = {"unique_orig_tris": 30_000_000}

        est_25m = estimate_rtx_vram_requirement(_DummyRend())
        self.assertTrue(est_25m["guard"])
        self.assertIn("25M", est_25m["reason"])

        # Live OpenGL Auto-LOD -> RTX VRAM Guard switch test
        st = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
        nx, ny = 126, 126  # 31,250 tris each -> 4 meshes = 125,000 tris > 100k budget
        gx, gy = np.meshgrid(np.linspace(-1, 1, nx, dtype=np.float32), np.linspace(-1, 1, ny, dtype=np.float32))
        pts_base = np.column_stack([gx.ravel(), gy.ravel(), np.sin(gx * 2.0).ravel() * 0.1]).astype(np.float32)
        idx_i = np.arange(nx * ny, dtype=np.int32).reshape(ny, nx)
        q0, q1, q2, q3 = idx_i[:-1, :-1].ravel(), idx_i[:-1, 1:].ravel(), idx_i[1:, 1:].ravel(), idx_i[1:, :-1].ravel()
        quad_idx = np.column_stack([q0, q1, q2, q0, q2, q3]).ravel()
        counts = np.full((len(q0),), 4, dtype=np.int32)
        for k in range(4):
            pts = pts_base.copy()
            pts[:, 0] += float(k) * 2.5
            pts[:, 2] += float(k) * 0.02
            m = UsdGeom.Mesh.Define(st, f"/World/Mesh_{k}")
            m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            m.CreatePointsAttr(pts)
            m.CreateFaceVertexCountsAttr(counts)
            m.CreateFaceVertexIndicesAttr(quad_idx)
        dl = UsdLux.DistantLight.Define(st, "/World/Sun")
        dl.CreateIntensityAttr(3.0)

        self._renderer.auto_lod_poly_budget = 100_000
        self._renderer.auto_lod_enabled = True
        self._vp.set_render_engine("OpenGL")
        self._vp.set_stage(st)
        self._vp.focus_selection()
        self._vp.repaint()
        self._app.processEvents()

        gl_stats = dict(self._renderer.last_dedup_stats)
        self.assertTrue(gl_stats.get("lod_applied", False))
        lod_tris = int(gl_stats["lod_total_tris"])
        orig_tris = int(gl_stats["unique_orig_tris"])
        self.assertLess(lod_tris, orig_tris)

        # Simulate VRAM pressure when switching to RTX -> must keep Auto-LOD + show HUD badge!
        self._vp.rtx_force_vram_guard = True
        self._vp.set_render_engine("RTX")
        if is_optix_interop_available():
            self._vp.pathtracer.rtx_enable_restir = False
        for _ in range(2):
            self._vp.repaint()
            self._app.processEvents()

        self.assertTrue(self._renderer.keep_lod_for_rtx)
        self.assertTrue(self._renderer.rtx_vram_guard_active)
        self.assertTrue(self._vp.hud_rtx_guard_label.isVisible())
        self.assertIn("RTX VRAM Guard Active", self._vp.hud_rtx_guard_label.text())
        if is_optix_interop_available():
            eng = self._vp.pathtracer._optix_engine
            self.assertIsNotNone(eng)
            self.assertTrue(eng.vram_guard_active)
            # Geometry was NOT inflated back to orig_tris!
            self.assertEqual(self._vp.pathtracer._num_tris, lod_tris)
            img_rtx = _grab_rgb(self._vp)
            self.assertGreater(float(img_rtx.max()), 10.0)

        self._vp.rtx_force_vram_guard = False
        self._vp.set_render_engine("OpenGL")
        self.assertFalse(self._vp.hud_rtx_guard_label.isVisible())


if __name__ == "__main__":
    unittest.main()
