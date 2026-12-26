"""MDL-4B Tests: MB_CUDA_PTX Generator, mdl_tex_runtime.ptx UDIM Lookups & OptiX Direct Callables."""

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

SDK_EXAMPLE_MDL = os.path.join(
    ROOT,
    "third_party",
    "MDL-SDK-2026.0.2-391700.2276-nt-x86-64",
    "examples",
    "mdl",
)


def _camera_mats(w: int, h: int, eye_z: float = 2.0, fov_deg: float = 55.0):
    view = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, -eye_z, 1],
    ], dtype=np.float32)
    f = 1.0 / np.tan(np.radians(fov_deg) * 0.5)
    asp = float(w) / float(h)
    n, far = 0.05, 50.0
    proj = np.array([
        [f / asp, 0, 0, 0],
        [0, f, 0, 0],
        [0, 0, (far + n) / (n - far), -1],
        [0, 0, (2 * far * n) / (n - far), 0],
    ], dtype=np.float32)
    return np.linalg.inv(view).astype(np.float32), np.linalg.inv(proj).astype(np.float32)


def _quad_batch(x0: float, x1: float, y0: float, y1: float, mat_ir, u0: float = 0.0, u1: float = 1.0):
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
        [u0, 0.1], [u1, 0.1], [u1, 0.9],
        [u0, 0.1], [u1, 0.9], [u0, 0.9],
    ], dtype=np.float32)
    b = RenderPrimBatch(
        prim_path=f"/World/Quad_{abs(hash(mat_ir.mdl_compiled_handle or 'q')) & 0xffff}",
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
        base_color=mat_ir.base_color,
        roughness=mat_ir.roughness,
        metallic=mat_ir.metallic,
        double_sided=True,
        vertex_count=6,
        face_count=2,
    )
    b.material_ir = mat_ir
    return b


class TestMdl4bOptixMdlPtx(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget
        from usd_composer.renderer import usd_composer_native as ox
        from usd_composer.renderer.mdl_parser import MdlSdkDistiller
        from usd_composer.renderer.optix_interop import is_optix_interop_available

        if not getattr(ox, "has_mdl_sdk", lambda: False)():
            raise unittest.SkipTest("MDL SDK disabled")
        if not is_optix_interop_available():
            raise unittest.SkipTest("OptiX interop not available")

        MdlSdkDistiller.ensure_initialized([SDK_EXAMPLE_MDL])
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

    def test_01_mdl_generate_ptx_direct_callables_and_textures(self):
        from usd_composer.renderer import usd_composer_native as ox

        ox.mdl_add_search_path(SDK_EXAMPLE_MDL)
        r_proc = ox.mdl_distill_material(
            "::nvidia::sdk_examples::tutorials_distilling", "", {}, 1.0, 64, "transmissive_pbr"
        )
        r_tex = ox.mdl_distill_material(
            "::nvidia::sdk_examples::metal_single_diamond_plate", "", {}, 1.0, 64, "transmissive_pbr"
        )
        ptx_res = ox.mdl_generate_ptx([r_proc["compiled_handle"], r_tex["compiled_handle"]])
        self.assertTrue(ptx_res["ok"])
        self.assertIn("__direct_callable__uc_mdl_0_bsdf_init", ptx_res["callable_names"])
        self.assertIn("__direct_callable__uc_mdl_0_bsdf_sample", ptx_res["callable_names"])
        self.assertIn("__direct_callable__uc_mdl_0_bsdf_evaluate", ptx_res["callable_names"])
        self.assertIn("__direct_callable__uc_mdl_1_bsdf_init", ptx_res["callable_names"])
        self.assertGreater(len(ptx_res["ptx_code"]), 10000)
        self.assertGreaterEqual(len(ptx_res["textures"]), 1)

    def test_02_optix_render_custom_mdl_and_udim_textures(self):
        from pxr import Sdf, Usd, UsdGeom, UsdShade
        from usd_composer.renderer.material_compiler import MaterialCompiler
        from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine
        from usd_composer.renderer.pathtracer import GPUPathTracer, FlatBVHBuilder

        self._vp.makeCurrent()
        self._vp.paintGL()
        r = self._renderer
        r.lighting_mode = "Default Lights"
        pt = self._vp.pathtracer
        eng = OptixPathTracerEngine()
        try:
            self.assertTrue(eng.ensure_initialized())
            with tempfile.TemporaryDirectory() as tmpdir:
                red = np.zeros((64, 64, 4), dtype=np.uint8)
                red[:, :, 0] = 230
                red[:, :, 1] = 20
                red[:, :, 2] = 20
                red[:, :, 3] = 255
                green = np.zeros((64, 64, 4), dtype=np.uint8)
                green[:, :, 0] = 20
                green[:, :, 1] = 230
                green[:, :, 2] = 20
                green[:, :, 3] = 255
                Image.fromarray(red, mode="RGBA").save(os.path.join(tmpdir, "udim_albedo.1001.png"))
                Image.fromarray(green, mode="RGBA").save(os.path.join(tmpdir, "udim_albedo.1002.png"))

                mdl_path = os.path.join(tmpdir, "custom_udim_mat.mdl")
                with open(mdl_path, "w", encoding="utf-8") as f:
                    f.write(
                        'mdl 1.6;\n'
                        'import ::df::*;\n'
                        'import ::base::*;\n'
                        'import ::tex::*;\n'
                        'export material custom_udim_matte(\n'
                        '    uniform texture_2d tex = texture_2d("./udim_albedo.<UDIM>.png", ::tex::gamma_srgb)\n'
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

                stage = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageMetersPerUnit(stage, 1.0)
                mesh = UsdGeom.Mesh.Define(stage, "/Quad")
                mat = UsdShade.Material.Define(stage, "/MatUdim")
                sh = UsdShade.Shader.Define(stage, "/MatUdim/MDL")
                sh.SetSourceAsset(Sdf.AssetPath(mdl_path), "mdl")
                sh.SetSourceAssetSubIdentifier("custom_udim_matte", "mdl")
                sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
                mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

                mat_ir = MaterialCompiler.compile_prim(
                    r._get_material_resolver(), mesh.GetPrim(), Usd.TimeCode.Default(), stage
                )
                self.assertIsNotNone(mat_ir)
                self.assertTrue(bool(mat_ir.mdl_compiled_handle))

                batches = [_quad_batch(-1.6, 1.6, -0.8, 0.8, mat_ir, u0=0.05, u1=1.95)]
                ok, changed = eng.sync_scene(r, batches, {"default", "render"}, FlatBVHBuilder)
                self.assertTrue(ok)
                self.assertTrue(changed)
                self.assertGreaterEqual(eng._mdl_handle_to_slot.get(mat_ir.mdl_compiled_handle, -1), 0)

                w, h = 192, 96
                pt._ensure_fbos(w, h)
                inv_v, inv_p = _camera_mats(w, h, eye_z=2.0)

                # Test both standard path tracer (mode=0) AND ReSTIR delegation (enable_restir=True)
                for enable_restir in (False, True):
                    pt.sample_count = 0
                    for _ in range(3):
                        eng.render_frame(
                            r, pt, inv_v, inv_p, (0.0, 0.0, 2.0),
                            w, h, 2, enable_restir, 0, [], False, 0, 0, 0, 0, 0,
                        )
                        pt.sample_count += 2

                    GL.glBindTexture(GL.GL_TEXTURE_2D, int(pt._tex_accum[0]))
                    img = GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
                    arr = np.frombuffer(img, dtype=np.float32).reshape(h, w, 4)
                    self.assertFalse(np.isnan(arr).any())

                    cy = h // 2
                    left_rgb = arr[cy - 6:cy + 6, int(w * 0.25):int(w * 0.38), :3].mean(axis=(0, 1))
                    right_rgb = arr[cy - 6:cy + 6, int(w * 0.62):int(w * 0.75), :3].mean(axis=(0, 1))
                    self.assertGreater(
                        left_rgb[0], left_rgb[1] * 2.0,
                        f"restir={enable_restir}: expected red tile 1001 on left, got {left_rgb}",
                    )
                    self.assertGreater(
                        right_rgb[1], right_rgb[0] * 2.0,
                        f"restir={enable_restir}: expected green tile 1002 on right, got {right_rgb}",
                    )
        finally:
            eng.cleanup()

    def test_03_optix_render_procedural_and_textured_sdk_mdl(self):
        from pxr import Sdf, Usd, UsdGeom, UsdShade
        from usd_composer.renderer.material_compiler import MaterialCompiler
        from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine
        from usd_composer.renderer.pathtracer import GPUPathTracer, FlatBVHBuilder

        self._vp.makeCurrent()
        self._vp.paintGL()
        r = self._renderer
        r.lighting_mode = "Default Lights"
        pt = self._vp.pathtracer
        eng = OptixPathTracerEngine()
        try:
            self.assertTrue(eng.ensure_initialized())
            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)

            m1 = UsdGeom.Mesh.Define(stage, "/ProcQuad")
            mat1 = UsdShade.Material.Define(stage, "/ProcMat")
            sh1 = UsdShade.Shader.Define(stage, "/ProcMat/MDL")
            sh1.SetSourceAsset(
                Sdf.AssetPath(os.path.join(SDK_EXAMPLE_MDL, "nvidia", "sdk_examples", "tutorials_distilling.mdl")),
                "mdl",
            )
            sh1.SetSourceAssetSubIdentifier("example_distilling1", "mdl")
            sh1.CreateOutput("out", Sdf.ValueTypeNames.Token)
            mat1.CreateSurfaceOutput("mdl").ConnectToSource(sh1.ConnectableAPI(), "out")
            UsdShade.MaterialBindingAPI.Apply(m1.GetPrim()).Bind(mat1)

            m2 = UsdGeom.Mesh.Define(stage, "/PlateQuad")
            mat2 = UsdShade.Material.Define(stage, "/PlateMat")
            sh2 = UsdShade.Shader.Define(stage, "/PlateMat/MDL")
            sh2.SetSourceAsset(
                Sdf.AssetPath(os.path.join(SDK_EXAMPLE_MDL, "nvidia", "sdk_examples", "metal_single_diamond_plate.mdl")),
                "mdl",
            )
            sh2.SetSourceAssetSubIdentifier("single_diamond_plate", "mdl")
            sh2.CreateOutput("out", Sdf.ValueTypeNames.Token)
            mat2.CreateSurfaceOutput("mdl").ConnectToSource(sh2.ConnectableAPI(), "out")
            UsdShade.MaterialBindingAPI.Apply(m2.GetPrim()).Bind(mat2)

            res_mat = r._get_material_resolver()
            ir1 = MaterialCompiler.compile_prim(res_mat, m1.GetPrim(), Usd.TimeCode.Default(), stage)
            ir2 = MaterialCompiler.compile_prim(res_mat, m2.GetPrim(), Usd.TimeCode.Default(), stage)
            self.assertTrue(bool(ir1 and ir1.mdl_compiled_handle))
            self.assertTrue(bool(ir2 and ir2.mdl_compiled_handle))

            batches = [
                _quad_batch(-1.5, -0.1, -0.7, 0.7, ir1, u0=0.0, u1=2.0),
                _quad_batch(0.1, 1.5, -0.7, 0.7, ir2, u0=0.0, u1=2.0),
            ]
            ok, changed = eng.sync_scene(r, batches, {"default", "render"}, FlatBVHBuilder)
            self.assertTrue(ok)
            self.assertTrue(changed)
            self.assertGreaterEqual(eng._mdl_handle_to_slot.get(ir1.mdl_compiled_handle, -1), 0)
            self.assertGreaterEqual(eng._mdl_handle_to_slot.get(ir2.mdl_compiled_handle, -1), 0)

            w, h = 192, 96
            pt._ensure_fbos(w, h)
            inv_v, inv_p = _camera_mats(w, h, eye_z=2.0)

            pt.sample_count = 0
            for _ in range(4):
                eng.render_frame(
                    r, pt, inv_v, inv_p, (0.0, 0.0, 2.0),
                    w, h, 2, False, 0, [], False, 0, 0, 0, 0, 0,
                )
                pt.sample_count += 2

            GL.glBindTexture(GL.GL_TEXTURE_2D, int(pt._tex_accum[0]))
            img = GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            arr = np.frombuffer(img, dtype=np.float32).reshape(h, w, 4)
            self.assertFalse(np.isnan(arr).any())

            left_patch = arr[h // 4:(3 * h) // 4, w // 8:(3 * w) // 8, :3]
            right_patch = arr[h // 4:(3 * h) // 4, (5 * w) // 8:(7 * w) // 8, :3]
            self.assertGreater(float(left_patch.mean()), 0.03)
            self.assertGreater(float(right_patch.mean()), 0.02)
            self.assertGreater(float(right_patch.std()), 0.01)
        finally:
            eng.cleanup()


if __name__ == "__main__":
    unittest.main()
