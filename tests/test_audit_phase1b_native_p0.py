"""Audit Phase 1B regression tests for Native C++/CUDA/OptiX P0 fixes (P0-6 .. P0-10)."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from OpenGL import GL
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SDK_EXAMPLES = os.path.join(
    ROOT,
    "third_party",
    "MDL-SDK-2026.0.2-391700.2276-nt-x86-64",
    "examples",
    "mdl",
)


def _camera_mats(w: int, h: int, eye_z: float = 2.0, fov_deg: float = 55.0):
    view = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, -eye_z, 1],
        ],
        dtype=np.float32,
    )
    f = 1.0 / np.tan(np.radians(fov_deg) * 0.5)
    asp = float(w) / float(h)
    n, far = 0.05, 50.0
    proj = np.array(
        [
            [f / asp, 0, 0, 0],
            [0, f, 0, 0],
            [0, 0, (far + n) / (n - far), -1],
            [0, 0, (2 * far * n) / (n - far), 0],
        ],
        dtype=np.float32,
    )
    return np.linalg.inv(view).astype(np.float32), np.linalg.inv(proj).astype(np.float32)


def _make_full_quad_batch(mat_ir, name: str = "/World/Quad", u0: float = 0.05, u1: float = 0.95):
    from usd_composer.renderer.geometry import RenderPrimBatch

    verts = np.array(
        [
            [-1.5, -1.5, 0.0],
            [1.5, -1.5, 0.0],
            [1.5, 1.5, 0.0],
            [-1.5, -1.5, 0.0],
            [1.5, 1.5, 0.0],
            [-1.5, 1.5, 0.0],
        ],
        dtype=np.float32,
    )
    norms = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (6, 1))
    tans = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (6, 1))
    cols = np.ones((6, 3), dtype=np.float32)
    uvs = np.array(
        [
            [u0, 0.1],
            [u1, 0.1],
            [u1, 0.9],
            [u0, 0.1],
            [u1, 0.9],
            [u0, 0.9],
        ],
        dtype=np.float32,
    )
    b = RenderPrimBatch(
        prim_path=name,
        transform_matrix=np.eye(4, dtype=np.float64),
        world_bbox_min=Gf.Vec3d(-1.5, -1.5, 0.0),
        world_bbox_max=Gf.Vec3d(1.5, 1.5, 0.0),
        local_bbox_min=Gf.Vec3d(-1.5, -1.5, 0.0),
        local_bbox_max=Gf.Vec3d(1.5, 1.5, 0.0),
        vertices=verts,
        smooth_normals=norms,
        flat_normals=norms,
        uvs=uvs,
        tangents=tans,
        colors=cols,
        wire_vertices=verts,
        base_color=mat_ir.base_color,
        roughness=mat_ir.roughness,
        metallic=mat_ir.metallic,
        double_sided=True,
        vertex_count=6,
        face_count=2,
    )
    b.material_ir = mat_ir
    return b


def _read_gl_tex_rgba32f(tex_id: int) -> np.ndarray:
    GL.glBindTexture(GL.GL_TEXTURE_2D, int(tex_id))
    w = int(GL.glGetTexLevelParameteriv(GL.GL_TEXTURE_2D, 0, GL.GL_TEXTURE_WIDTH))
    h = int(GL.glGetTexLevelParameteriv(GL.GL_TEXTURE_2D, 0, GL.GL_TEXTURE_HEIGHT))
    raw = GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT)
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    return np.frombuffer(raw, dtype=np.float32).reshape(h, w, 4).copy()


class TestAuditPhase1bNativeP0(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        cls._app = QApplication.instance() or QApplication([])
        cls._vp = GLViewportWidget()
        cls._vp.resize(192, 192)
        cls._vp.show()
        cls._app.processEvents()
        cls._vp.makeCurrent()
        cls._renderer = cls._vp.renderer
        assert cls._renderer is not None

    @classmethod
    def tearDownClass(cls):
        try:
            cls._vp.makeCurrent()
            if cls._vp.pathtracer:
                cls._vp.pathtracer.cleanup()
            if cls._renderer:
                cls._renderer.cleanup()
        except Exception:
            pass
        cls._vp.close()

    def test_p0_7_upload_prototype_validation_and_packing(self):
        from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine

        self._vp.makeCurrent()
        eng = OptixPathTracerEngine()
        try:
            self.assertTrue(eng.ensure_initialized())
            mgr = eng._scene_mgr

            v4 = np.zeros((3, 4), dtype=np.float32)
            v4[0, :3] = (0.0, 0.0, 0.0)
            v4[1, :3] = (1.0, 0.0, 0.0)
            v4[2, :3] = (0.0, 1.0, 0.0)
            n4 = np.tile(np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float32), (3, 1))
            t4 = np.tile(np.array([[1.0, 0.0, 0.0, 1.0]], dtype=np.float32), (3, 1))
            uv1 = np.zeros((3, 2), dtype=np.float32)

            # Invalid material shapes must raise ValueError cleanly (no OOB / stack clobber)
            for bad_shape in ((8, 4), (10, 4), (13, 4), (9, 3), (14, 5)):
                bad_mats = np.zeros(bad_shape, dtype=np.float32)
                with self.assertRaises(ValueError, msg=f"Expected ValueError for mats shape {bad_shape}"):
                    mgr.upload_prototype(101, v4, n4, t4, bad_mats, 1, False, -1, None)

            # Invalid geometry/uv1 shapes must also raise ValueError cleanly
            with self.assertRaises(ValueError):
                mgr.upload_prototype(102, np.zeros((3, 3), dtype=np.float32), n4, t4, np.zeros((14, 4), dtype=np.float32), 1, False, -1, None)
            with self.assertRaises(ValueError):
                mgr.upload_prototype(103, v4, n4, t4, np.zeros((14, 4), dtype=np.float32), 1, False, -1, np.zeros((3, 1), dtype=np.float32))

            # Valid 9, 12, and 14 vec4 rows must upload cleanly
            for idx, rows in enumerate((9, 12, 14), start=1):
                mats = np.zeros((rows, 4), dtype=np.float32)
                mats[0, :3] = (0.5, 0.5, 0.5)
                mgr.upload_prototype(200 + idx, v4, n4, t4, mats, 1, False, -1, uv1)
            self.assertEqual(mgr.proto_count(), 3)
        finally:
            eng.cleanup()

    def test_p0_8_mesh_accel_and_usd_fast_extract_oob_bounds(self):
        from usd_composer.renderer import usd_composer_native as N
        from usd_composer.renderer.prim_extractors import openusd_stage_cache_id

        # 1. Direct mesh_accel OOB vertex index and negative/corrupt faceVertexCounts
        counts = np.array([-4, 4, 3], dtype=np.int32)
        indices = np.array([0, 1, 9999, -5, 0, 2], dtype=np.int32)
        tri_idx, wire_idx, fv_map = N.triangulate_mesh_arrays(counts, indices)
        self.assertGreater(len(tri_idx), 0)
        self.assertEqual(len(tri_idx), len(fv_map))

        pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        fn, flat_n, smooth_n = N.compute_tri_and_angle_normals(pts, np.array([0, 1, 999, -1, 0, 2], dtype=np.int32), False)
        self.assertEqual(fn.shape, (2, 3))
        self.assertTrue(np.isfinite(fn).all())
        self.assertTrue(np.isfinite(flat_n).all())
        self.assertTrue(np.isfinite(smooth_n).all())

        # 2. usd_fast_extract with corrupted USD mesh (OOB faceVertexIndices + negative faceVertexCounts)
        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/World/CorruptMesh")
        mesh.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
        mesh.CreateFaceVertexCountsAttr([3, -2, 3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, -10, 99999, 2])
        st_pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st_pv.Set([Gf.Vec2f(0.0, 0.0), Gf.Vec2f(1.0, 0.0), Gf.Vec2f(0.0, 1.0)])
        mesh.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 3)
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)

        with openusd_stage_cache_id(stage) as stage_id:
            extracted = N.usd_extract_stage_meshes(stage_id, float("nan"), ["/World/CorruptMesh"])
        meshes = extracted["meshes"]
        self.assertIn("/World/CorruptMesh", meshes)
        m = meshes["/World/CorruptMesh"]["proto"]
        self.assertTrue(np.isfinite(m["verts"]).all())
        self.assertTrue(np.isfinite(m["smooth_norms"]).all())
        self.assertTrue(np.isfinite(m["uvs"]).all())
        self.assertTrue(np.isfinite(m["tangents"]).all())

    def test_p0_6_prune_native_textures_and_render_no_uaf(self):
        from usd_composer.renderer import usd_composer_native as N
        from usd_composer.renderer.material_compiler import MaterialCompiler
        from usd_composer.renderer.pathtracer import FlatBVHBuilder
        from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine

        self._vp.makeCurrent()
        self._vp.paintGL()
        r = self._renderer
        pt = self._vp.pathtracer
        eng = OptixPathTracerEngine()
        try:
            self.assertTrue(eng.ensure_initialized())
            mgr = eng._scene_mgr
            with tempfile.TemporaryDirectory() as tmpdir:
                dds0 = os.path.join(tmpdir, "t0.dds")
                dds1 = os.path.join(tmpdir, "t1.dds")
                arr0 = np.full((32, 32, 4), 187, dtype=np.uint8)
                arr1 = np.full((32, 32, 4), 220, dtype=np.uint8)
                self.assertTrue(N.dds_encode_to_file(dds0, arr0, "bc7", True, True))
                self.assertTrue(N.dds_encode_to_file(dds1, arr1, "bc7", True, True))

                mgr.upload_native_tile_dds("k_keep", dds0, 64, False, False)
                mgr.upload_native_tile_dds("k_drop", dds1, 64, False, False)
                mgr.set_native_texture_table(["k_keep", "k_drop"], np.array([], dtype=np.int32))

                stage = Usd.Stage.CreateInMemory()
                mat = UsdShade.Material.Define(stage, "/M")
                pbr = UsdShade.Shader.Define(stage, "/M/PBR")
                pbr.CreateIdAttr("UsdPreviewSurface")
                pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.5, 0.5, 0.5))
                mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
                mesh = UsdGeom.Mesh.Define(stage, "/Q")
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
                mir = MaterialCompiler.compile_prim(r._get_material_resolver(), mesh.GetPrim(), Usd.TimeCode.Default(), stage)

                v4 = np.zeros((3, 4), dtype=np.float32)
                v4[0, :3] = (-1.0, -1.0, 0.0); v4[0, 3] = 0.5
                v4[1, :3] = (1.0, -1.0, 0.0); v4[1, 3] = 0.5
                v4[2, :3] = (0.0, 1.0, 0.0); v4[2, 3] = 0.5
                n4 = np.tile(np.array([[0.0, 0.0, 1.0, 0.5]], dtype=np.float32), (3, 1))
                t4 = np.tile(np.array([[1.0, 0.0, 0.0, 1.0]], dtype=np.float32), (3, 1))
                # Point diffuse slot to index 1 ("k_drop") deliberately, then prune "k_drop"
                mats14 = np.ascontiguousarray(mir.to_mat14(1, -1, -1, -1), dtype=np.float32)
                mgr.upload_prototype(9001, v4, n4, t4, mats14, 1, False, -1, None)
                mgr.update_instances(np.array([9001], dtype=np.uint64), np.eye(4, dtype=np.float32).reshape(1, 4, 4))

                w, h = 64, 64
                pt._ensure_fbos(w, h)
                inv_v, inv_p = _camera_mats(w, h, eye_z=2.0)

                pt.sample_count = 0
                eng.render_frame(r, pt, inv_v, inv_p, (0.0, 0.0, 2.0), w, h, 2, False, 0, [], False, 0, 0, 0, 0, 0)

                # Prune k_drop while prototype still points at slot 1 -> table entry must be zeroed after device sync
                pruned = mgr.prune_native_textures(["k_keep"])
                self.assertEqual(pruned, 1)
                self.assertFalse(mgr.has_native_tile("k_drop"))

                pt.sample_count = 1
                eng.render_frame(r, pt, inv_v, inv_p, (0.0, 0.0, 2.0), w, h, 2, False, 0, [], False, 0, 0, 0, 0, 0)
                col = _read_gl_tex_rgba32f(pt._tex_accum[0])
                self.assertTrue(np.isfinite(col).all())

                mgr.clear_native_textures()
                pt.sample_count = 2
                eng.render_frame(r, pt, inv_v, inv_p, (0.0, 0.0, 2.0), w, h, 2, False, 0, [], False, 0, 0, 0, 0, 0)
                col2 = _read_gl_tex_rgba32f(pt._tex_accum[0])
                self.assertTrue(np.isfinite(col2).all())

                mgr.clear_mdl_materials()
        finally:
            eng.cleanup()

    def test_p0_9_srgb_187_single_decode_across_all_4_paths(self):
        from usd_composer.renderer import usd_composer_native as N
        from usd_composer.renderer.material_compiler import MaterialCompiler
        from usd_composer.renderer.pathtracer import FlatBVHBuilder
        from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine

        # sRGB 187/255 = 0.73333 -> linear ~= 0.49693 (double sRGB would be ~0.18-0.21)
        expected_lin = ((187.0 / 255.0 + 0.055) / 1.055) ** 2.4

        with tempfile.TemporaryDirectory() as tmpdir:
            tex_srgb = os.path.join(tmpdir, "midgray.png")
            tex_udim_1001 = os.path.join(tmpdir, "midgray_udim.1001.png")
            mid_rgba = np.full((64, 64, 4), (187, 187, 187, 255), dtype=np.uint8)
            Image.fromarray(mid_rgba, mode="RGBA").save(tex_srgb)
            Image.fromarray(mid_rgba, mode="RGBA").save(tex_udim_1001)

            # Bake BC7_UNORM_SRGB sidecars to explicitly exercise hardware/DDS BCn paths
            sidecar_srgb = os.path.join(tmpdir, "midgray.dds")
            sidecar_udim = os.path.join(tmpdir, "midgray_udim.1001.dds")
            self.assertTrue(N.dds_encode_to_file(sidecar_srgb, mid_rgba, "bc7", True, True))
            self.assertTrue(N.dds_encode_to_file(sidecar_udim, mid_rgba, "bc7", True, True))
            self.assertEqual(int(N.dds_probe_header(sidecar_srgb)["dxgi_format"]), 99)

            # 1) OpenGL Deferred + 2) OptiX Standard UsdPreviewSurface
            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            mesh = UsdGeom.Mesh.Define(stage, "/World/Quad")
            mesh.CreatePointsAttr([(-1.5, -1.5, 0), (1.5, -1.5, 0), (1.5, 1.5, 0), (-1.5, 1.5, 0)])
            mesh.CreateNormalsAttr([(0, 0, 1)] * 4)
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            mesh.CreateFaceVertexCountsAttr([4])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            st_pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
            st_pv.Set([(0, 0), (1, 0), (1, 1), (0, 1)])

            mat = UsdShade.Material.Define(stage, "/World/Mat")
            pbr = UsdShade.Shader.Define(stage, "/World/Mat/PBR")
            pbr.CreateIdAttr("UsdPreviewSurface")
            pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
            pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
            st_rdr = UsdShade.Shader.Define(stage, "/World/Mat/ST")
            st_rdr.CreateIdAttr("UsdPrimvarReader_float2")
            st_rdr.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            tex = UsdShade.Shader.Define(stage, "/World/Mat/Diff")
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(tex_srgb))
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_rdr.ConnectableAPI(), "result")
            pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
            mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

            cam = UsdGeom.Camera.Define(stage, "/World/Cam")
            cam.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 2.2))

            self._vp.makeCurrent()
            self._vp.set_stage(stage)
            self._vp.set_render_engine("OpenGL")
            self._vp.camera.position = Gf.Vec3d(0.0, 0.0, 2.2)
            self._vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
            self._vp.repaint()
            self._app.processEvents()

            # Check OpenGL Deferred G-buffer attachment 0 (linear albedo.rgb)
            w_vp, h_vp = self._vp.width(), self._vp.height()
            GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, int(self._renderer._gbuf_fbo))
            GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT0)
            gl_px = GL.glReadPixels(w_vp // 2, h_vp // 2, 1, 1, GL.GL_RGBA, GL.GL_FLOAT)
            GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, 0)
            gl_alb = np.frombuffer(gl_px, dtype=np.float32)[:3]
            self.assertAlmostEqual(
                float(gl_alb.mean()),
                expected_lin,
                delta=0.04,
                msg=f"OpenGL Deferred albedo {gl_alb} != expected {expected_lin:.3f}",
            )

            # Check OptiX Standard linear albedo AOV
            pt = self._vp.pathtracer
            self._vp.set_render_engine("RTX")
            pt.rtx_enable_restir = False
            self._vp.repaint()
            self._app.processEvents()
            alb_arr = _read_gl_tex_rgba32f(pt._tex_albedo[0])
            th, tw = alb_arr.shape[:2]
            rtx_alb = alb_arr[th // 2, tw // 2, :3]
            self.assertAlmostEqual(
                float(rtx_alb.mean()),
                expected_lin,
                delta=0.04,
                msg=f"OptiX Standard albedo {rtx_alb} != expected {expected_lin:.3f}",
            )
            rtx_col = _read_gl_tex_rgba32f(pt._tex_accum[0])
            self.assertTrue(np.isfinite(rtx_col).all())

            # 3) OptiX MDL Single + 4) OptiX MDL UDIM
            mdl_single = os.path.join(tmpdir, "midgray_single.mdl")
            mdl_udim = os.path.join(tmpdir, "midgray_udim.mdl")
            for p_mdl, fname in ((mdl_single, "./midgray.png"), (mdl_udim, "./midgray_udim.<UDIM>.png")):
                with open(p_mdl, "w", encoding="utf-8") as f:
                    f.write(
                        'mdl 1.6;\n'
                        'import ::df::*;\n'
                        'import ::base::*;\n'
                        'import ::tex::*;\n'
                        'export material midgray_matte(\n'
                        f'    uniform texture_2d tex = texture_2d("{fname}", ::tex::gamma_srgb)\n'
                        ') = let {\n'
                        '    base::texture_return tr = base::file_texture(\n'
                        '        texture: tex,\n'
                        '        uvw: base::coordinate_source(base::texture_coordinate_uvw, 0)\n'
                        '    );\n'
                        '} in material(\n'
                        '    surface: material_surface(\n'
                        '        scattering: df::diffuse_reflection_bsdf(tint: tr.tint, roughness: 0.4)\n'
                        '    )\n'
                        ');\n'
                    )

            eng = OptixPathTracerEngine()
            try:
                self.assertTrue(eng.ensure_initialized())
                self._renderer.lighting_mode = "Default Lights"
                w, h = 96, 96
                pt._ensure_fbos(w, h)
                inv_v, inv_p = _camera_mats(w, h, eye_z=2.0)

                for label, mdl_path in (("MDL Single", mdl_single), ("MDL UDIM", mdl_udim)):
                    st_m = Usd.Stage.CreateInMemory()
                    UsdGeom.SetStageMetersPerUnit(st_m, 1.0)
                    q = UsdGeom.Mesh.Define(st_m, "/Quad")
                    m_prim = UsdShade.Material.Define(st_m, "/Mat")
                    sh = UsdShade.Shader.Define(st_m, "/Mat/MDL")
                    sh.SetSourceAsset(Sdf.AssetPath(mdl_path), "mdl")
                    sh.SetSourceAssetSubIdentifier("midgray_matte", "mdl")
                    sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
                    m_prim.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
                    UsdShade.MaterialBindingAPI.Apply(q.GetPrim()).Bind(m_prim)

                    mir = MaterialCompiler.compile_prim(
                        self._renderer._get_material_resolver(), q.GetPrim(), Usd.TimeCode.Default(), st_m
                    )
                    self.assertTrue(bool(mir.mdl_compiled_handle))
                    ok, _ = eng.sync_scene(
                        self._renderer, [_make_full_quad_batch(mir, f"/World/{label}")], {"default", "render"}, FlatBVHBuilder
                    )
                    self.assertTrue(ok)
                    pt.sample_count = 0
                    eng.render_frame(self._renderer, pt, inv_v, inv_p, (0.0, 0.0, 2.0), w, h, 2, False, 0, [], False, 0, 0, 0, 0, 0)
                    mdl_alb = _read_gl_tex_rgba32f(pt._tex_albedo[0])[h // 2, w // 2, :3]
                    mdl_col = _read_gl_tex_rgba32f(pt._tex_accum[0])
                    self.assertTrue(np.isfinite(mdl_col).all())
                    self.assertAlmostEqual(
                        float(mdl_alb.mean()),
                        expected_lin,
                        delta=0.04,
                        msg=f"{label} albedo {mdl_alb} != expected {expected_lin:.3f}",
                    )
            finally:
                eng.cleanup()

    def test_p0_10_mdl_distill_refcount_and_clean_exit(self):
        from usd_composer.renderer import usd_composer_native as N
        from usd_composer.renderer.mdl_parser import MdlSdkDistiller

        tut_mdl = os.path.join(SDK_EXAMPLES, "nvidia", "sdk_examples", "tutorials_distilling.mdl")
        if not os.path.isfile(tut_mdl):
            self.skipTest("MDL SDK tutorials_distilling.mdl not present")

        self.assertTrue(MdlSdkDistiller.ensure_initialized())
        # Repeated distill loop in current process
        for _ in range(25):
            d = N.mdl_distill_material(tut_mdl, "", {}, 1.0, 64, "transmissive_pbr")
            self.assertTrue(d["ok"])

        # Isolated child process to check nanobind refcount/type teardown exit status
        child_code = (
            "from usd_composer.renderer import usd_composer_native as N\n"
            "from usd_composer.renderer.mdl_parser import MdlSdkDistiller\n"
            f"tut = {tut_mdl!r}\n"
            "assert MdlSdkDistiller.ensure_initialized()\n"
            "for _ in range(10):\n"
            "    d = N.mdl_distill_material(tut, '', {}, 1.0, 32, 'transmissive_pbr')\n"
            "    assert d['ok']\n"
            "N.mdl_shutdown()\n"
        )
        env = dict(os.environ)
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONPATH"] = ROOT
        env["OCIO"] = ""
        res = subprocess.run(
            [sys.executable, "-s", "-B", "-c", child_code],
            env=env,
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(res.returncode, 0, msg=f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}")
        self.assertNotIn("nanobind: leaked", res.stderr)


if __name__ == "__main__":
    unittest.main()
