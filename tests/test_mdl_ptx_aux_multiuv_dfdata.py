"""Minifazis 3A Tests: Texture_shape_bsdf_data 3D LUT + Multi-UV (st0/st1) + bsdf_auxiliary AOV & OIDN."""

import os
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image
from OpenGL import GL

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _clean_env() -> dict:
    env = os.environ.copy()
    path_parts = [
        p for p in env.get("PATH", "").split(os.pathsep)
        if p and ("houdini" not in p.lower()) and ("side effects" not in p.lower()) and ("hfs" not in p.lower())
    ]
    env["PATH"] = os.pathsep.join(path_parts)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONPATH"] = ""
    env["OCIO"] = ""
    return env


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


def _read_rgba_tex(tex_id: int, w: int, h: int) -> np.ndarray:
    GL.glBindTexture(GL.GL_TEXTURE_2D, int(tex_id))
    raw = GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT)
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    return np.frombuffer(raw, dtype=np.float32).reshape(h, w, 4).copy()


class TestMdlPtxAuxMultiUvDfData(unittest.TestCase):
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

        MdlSdkDistiller.ensure_initialized([])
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
            cls._renderer.cleanup()
        except Exception:
            pass
        cls._vp.close()

    def test_01_sheen_bsdf_3d_lut_and_aux_offset(self):
        """sheen_bsdf produces Texture_shape_bsdf_data (shape=4) 3D LUT + bsdf_auxiliary (+4) and renders cleanly."""
        from pxr import Sdf, Usd, UsdGeom, UsdShade
        from usd_composer.renderer import usd_composer_native as ox
        from usd_composer.renderer.material_compiler import MaterialCompiler
        from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine
        from usd_composer.renderer.pathtracer import FlatBVHBuilder
        from tests.test_mdl4b_optix_mdl_ptx import _quad_batch

        self._vp.makeCurrent()
        self._vp.paintGL()
        r = self._renderer
        r.lighting_mode = "Default Lights"
        pt = self._vp.pathtracer

        with tempfile.TemporaryDirectory() as tmpdir:
            mdl_path = os.path.join(tmpdir, "sheen_lut_mat.mdl")
            with open(mdl_path, "w", encoding="utf-8") as f:
                f.write(
                    "mdl 1.6;\n"
                    "import ::df::*;\n"
                    "export material sheen_velvet() = material(\n"
                    "    surface: material_surface(\n"
                    "        scattering: df::sheen_bsdf(\n"
                    "            roughness: 0.45,\n"
                    "            tint: color(0.85, 0.15, 0.20),\n"
                    "            multiscatter_tint: color(0.75, 0.20, 0.25)\n"
                    "        )\n"
                    "    )\n"
                    ");\n"
                )

            d_res = ox.mdl_distill_material(mdl_path, "sheen_velvet", {}, 1.0, 64, "transmissive_pbr")
            self.assertTrue(d_res["ok"], d_res.get("error"))
            ptx_res = ox.mdl_generate_ptx([d_res["compiled_handle"]])
            self.assertTrue(ptx_res["ok"], ptx_res.get("error"))
            self.assertGreaterEqual(len(ptx_res["textures"]), 1)
            df_texs = [t for t in ptx_res["textures"] if int(t["shape"]) == 4]
            self.assertGreaterEqual(len(df_texs), 1, f"Expected Texture_shape_bsdf_data (shape=4): {ptx_res['textures']}")
            self.assertGreater(df_texs[0]["df_rx"], 0)
            self.assertGreater(df_texs[0]["df_ry"], 0)
            self.assertGreater(df_texs[0]["df_rz"], 0)
            self.assertIn(df_texs[0]["df_channels"], (1, 4))

            slot0 = ptx_res["slots"][0]
            self.assertTrue(slot0["has_bsdf_aux"])
            self.assertEqual(slot0["bsdf_aux_func_index"], slot0["bsdf_func_index"] + 4)

            st = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageMetersPerUnit(st, 1.0)
            mesh = UsdGeom.Mesh.Define(st, "/Quad")
            mat = UsdShade.Material.Define(st, "/MatSheen")
            sh = UsdShade.Shader.Define(st, "/MatSheen/MDL")
            sh.SetSourceAsset(Sdf.AssetPath(mdl_path), "mdl")
            sh.SetSourceAssetSubIdentifier("sheen_velvet", "mdl")
            sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
            mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

            mat_ir = MaterialCompiler.compile_prim(r._get_material_resolver(), mesh.GetPrim(), Usd.TimeCode.Default(), st)
            self.assertIsNotNone(mat_ir)

            eng = OptixPathTracerEngine()
            try:
                self.assertTrue(eng.ensure_initialized())
                batches = [_quad_batch(-1.2, 1.2, -1.2, 1.2, mat_ir)]
                ok, changed = eng.sync_scene(r, batches, {"default", "render"}, FlatBVHBuilder)
                self.assertTrue(ok and changed)

                w, h = 128, 128
                pt._ensure_fbos(w, h)
                inv_v, inv_p = _camera_mats(w, h, eye_z=2.0)
                for enable_restir in (False, True):
                    pt.sample_count = 0
                    for _ in range(3):
                        eng.render_frame(
                            r, pt, inv_v, inv_p, (0.0, 0.0, 2.0),
                            w, h, 2, enable_restir, 0, [], False, 0, 0, 0, 0, 0,
                        )
                        pt.sample_count += 2
                    arr = _read_rgba_tex(pt._tex_accum[0], w, h)
                    self.assertFalse(np.isnan(arr).any())
                    center = arr[44:84, 44:84, :3].mean(axis=(0, 1))
                    self.assertGreater(center[0], 0.02, f"sheen render dark: {center}")
                    self.assertGreater(center[0], center[1] * 1.5, f"expected reddish sheen tint: {center}")
            finally:
                eng.cleanup()

    def test_02_multi_uv_st0_vs_st1_stage_and_fallback(self):
        """Dual-UV MDL shader reading texture_space=1 actually samples st1 (GREEN) and falls back to st0 (RED) if st1 missing."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
        from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine
        from usd_composer.renderer.pathtracer import FlatBVHBuilder

        self._vp.makeCurrent()
        self._vp.paintGL()
        r = self._renderer
        pt = self._vp.pathtracer

        with tempfile.TemporaryDirectory() as tmpdir:
            # Left half (u < 0.5) = RED, Right half (u > 0.5) = GREEN
            split = np.zeros((32, 64, 4), dtype=np.uint8)
            split[:, :32, :] = [235, 15, 15, 255]
            split[:, 32:, :] = [15, 235, 15, 255]
            tex_p = os.path.join(tmpdir, "split_rg.png")
            Image.fromarray(split, mode="RGBA").save(tex_p)

            mdl_p = os.path.join(tmpdir, "uv1_mat.mdl")
            with open(mdl_p, "w", encoding="utf-8") as f:
                f.write(
                    "mdl 1.6;\n"
                    "import ::df::*;\n"
                    "import ::base::*;\n"
                    "import ::tex::*;\n"
                    "export material uv1_reader() = let {\n"
                    "    base::texture_return tr = base::file_texture(\n"
                    '        texture: texture_2d("./split_rg.png", ::tex::gamma_srgb),\n'
                    "        uvw: base::coordinate_source(base::texture_coordinate_uvw, 1)\n"
                    "    );\n"
                    "} in material(\n"
                    "    surface: material_surface(\n"
                    "        scattering: df::diffuse_reflection_bsdf(tint: tr.tint, roughness: 0.5)\n"
                    "    )\n"
                    ");\n"
                )

            def _render_stage(with_st1: bool) -> np.ndarray:
                st = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
                UsdGeom.SetStageMetersPerUnit(st, 1.0)
                mesh = UsdGeom.Mesh.Define(st, "/World/Quad")
                mesh.CreatePointsAttr([(-1.2, -1.2, 0), (1.2, -1.2, 0), (1.2, 1.2, 0), (-1.2, 1.2, 0)])
                mesh.CreateFaceVertexCountsAttr([4])
                mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
                mesh.CreateNormalsAttr([(0, 0, 1)] * 4)
                pv_api = UsdGeom.PrimvarsAPI(mesh)
                pv_api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
                    [(0.15, 0.5)] * 4  # LEFT half -> RED
                )
                if with_st1:
                    pv_api.CreatePrimvar("st1", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
                        [(0.85, 0.5)] * 4  # RIGHT half -> GREEN
                    )
                mat = UsdShade.Material.Define(st, "/World/MatUv1")
                sh = UsdShade.Shader.Define(st, "/World/MatUv1/MDL")
                sh.SetSourceAsset(Sdf.AssetPath(mdl_p), "mdl")
                sh.SetSourceAssetSubIdentifier("uv1_reader", "mdl")
                sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
                mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

                self._vp.set_stage(st)
                r.lighting_mode = "Default Lights"
                eng = OptixPathTracerEngine()
                try:
                    self.assertTrue(eng.ensure_initialized())
                    ok, _ = eng.sync_scene(r, r.batches, {"default", "render"}, FlatBVHBuilder)
                    self.assertTrue(ok)
                    w, h = 128, 128
                    pt._ensure_fbos(w, h)
                    inv_v, inv_p = _camera_mats(w, h, eye_z=2.0)
                    pt.sample_count = 0
                    for _ in range(3):
                        eng.render_frame(
                            r, pt, inv_v, inv_p, (0.0, 0.0, 2.0),
                            w, h, 2, False, 0, [], False, 0, 0, 0, 0, 0,
                        )
                        pt.sample_count += 2
                    arr = _read_rgba_tex(pt._tex_accum[0], w, h)
                    return arr[44:84, 44:84, :3].mean(axis=(0, 1))
                finally:
                    eng.cleanup()

            rgb_with_st1 = _render_stage(with_st1=True)
            self.assertGreater(rgb_with_st1[1], rgb_with_st1[0] * 2.5, f"Expected GREEN from st1, got {rgb_with_st1}")

            rgb_fallback_st0 = _render_stage(with_st1=False)
            self.assertGreater(rgb_fallback_st0[0], rgb_fallback_st0[1] * 2.5, f"Expected RED fallback from st0, got {rgb_fallback_st0}")

    def test_03_bsdf_auxiliary_albedo_normal_aov_with_oidn(self):
        """bsdf_auxiliary writes perturbed world normal & colored albedo AOVs cleanly into OIDN denoiser buffers."""
        from pxr import Sdf, Usd, UsdGeom, UsdShade
        from usd_composer.renderer.material_compiler import MaterialCompiler
        from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine
        from usd_composer.renderer.pathtracer import FlatBVHBuilder
        from tests.test_mdl4b_optix_mdl_ptx import _quad_batch

        self._vp.makeCurrent()
        self._vp.paintGL()
        r = self._renderer
        r.lighting_mode = "Default Lights"
        pt = self._vp.pathtracer

        with tempfile.TemporaryDirectory() as tmpdir:
            # Tilted tangent-space normal map so geometry.normal perturbation affects aux.normal
            norm_img = np.zeros((64, 64, 4), dtype=np.uint8)
            norm_img[:, :32, :] = [180, 128, 235, 255]
            norm_img[:, 32:, :] = [75, 160, 235, 255]
            Image.fromarray(norm_img, mode="RGBA").save(os.path.join(tmpdir, "nrm_split.png"))

            mdl_p = os.path.join(tmpdir, "aux_mat.mdl")
            with open(mdl_p, "w", encoding="utf-8") as f:
                f.write(
                    "mdl 1.6;\n"
                    "import ::df::*;\n"
                    "import ::base::*;\n"
                    "import ::tex::*;\n"
                    "export material aux_probe() = let {\n"
                    "    float3 n_bump = base::tangent_space_normal_texture(\n"
                    '        texture: texture_2d("./nrm_split.png", ::tex::gamma_linear),\n'
                    "        factor: 1.0,\n"
                    "        uvw: base::coordinate_source(base::texture_coordinate_uvw, 0)\n"
                    "    );\n"
                    "} in material(\n"
                    "    surface: material_surface(\n"
                    "        scattering: df::diffuse_reflection_bsdf(\n"
                    "            tint: color(0.12, 0.78, 0.25),\n"
                    "            roughness: 0.4\n"
                    "        )\n"
                    "    ),\n"
                    "    geometry: material_geometry(normal: n_bump)\n"
                    ");\n"
                )

            st = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageMetersPerUnit(st, 1.0)
            mesh = UsdGeom.Mesh.Define(st, "/Quad")
            mat = UsdShade.Material.Define(st, "/MatAux")
            sh = UsdShade.Shader.Define(st, "/MatAux/MDL")
            sh.SetSourceAsset(Sdf.AssetPath(mdl_p), "mdl")
            sh.SetSourceAssetSubIdentifier("aux_probe", "mdl")
            sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
            mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

            mat_ir = MaterialCompiler.compile_prim(r._get_material_resolver(), mesh.GetPrim(), Usd.TimeCode.Default(), st)
            self.assertIsNotNone(mat_ir)

            eng = OptixPathTracerEngine()
            try:
                self.assertTrue(eng.ensure_initialized())
                batches = [_quad_batch(-1.2, 1.2, -1.2, 1.2, mat_ir)]
                ok, _ = eng.sync_scene(r, batches, {"default", "render"}, FlatBVHBuilder)
                self.assertTrue(ok)

                w, h = 128, 128
                pt._ensure_fbos(w, h)
                inv_v, inv_p = _camera_mats(w, h, eye_z=2.0)
                pt.sample_count = 0
                for _ in range(3):
                    eng.render_frame(
                        r, pt, inv_v, inv_p, (0.0, 0.0, 2.0),
                        w, h, 2, False, 0, [], False, 0, 0, 0, 0, 0,
                    )
                    pt.sample_count += 2

                # Check Albedo & Normal AOVs written by bsdf_auxiliary
                alb_arr = _read_rgba_tex(pt._tex_albedo[0], w, h)
                nrm_arr = _read_rgba_tex(pt._tex_gbuf[0], w, h)
                self.assertFalse(np.isnan(alb_arr).any())
                self.assertFalse(np.isnan(nrm_arr).any())

                alb_center = alb_arr[44:84, 44:84, :3].mean(axis=(0, 1))
                self.assertGreater(alb_center[1], 0.55, f"Expected green auxiliary albedo, got {alb_center}")
                self.assertGreater(alb_center[1], alb_center[0] * 3.0, f"Expected strong G>R in auxiliary albedo: {alb_center}")

                # Left vs right half normals must differ due to split tangent-space normal map in aux.normal
                n_left = nrm_arr[48:80, 36:56, :3].mean(axis=(0, 1)) * 2.0 - 1.0
                n_right = nrm_arr[48:80, 72:92, :3].mean(axis=(0, 1)) * 2.0 - 1.0
                self.assertGreater(n_left[2], 0.5)
                self.assertGreater(n_right[2], 0.5)
                self.assertGreater(float(np.linalg.norm(n_left - n_right)), 0.15, f"Expected distinct left/right aux normals: {n_left} vs {n_right}")

                # Run OIDN denoiser over rendered color + auxiliary AOVs
                if pt.oidn_denoiser.is_cuda_shared_supported() and pt._oidn_tex:
                    denoise_ok = eng.denoise_to_gl_zero_copy(pt.oidn_denoiser, pt._oidn_tex, w, h)
                    self.assertTrue(denoise_ok)
                    den_arr = _read_rgba_tex(pt._oidn_tex, w, h)
                    self.assertFalse(np.isnan(den_arr).any())
                    self.assertGreater(float(den_arr[44:84, 44:84, :3].mean()), 0.02)
            finally:
                eng.cleanup()

    def test_04_subproc_zero_leak_exit(self):
        """Subprocess running 3A compilation + PTX + cleanup exits cleanly with code 0 and zero nanobind leaks."""
        code = f'''
import os, sys, tempfile
sys.path.insert(0, {ROOT!r})
import usd_composer.schemas
from usd_composer.renderer import usd_composer_native as ox
from usd_composer.renderer.mdl_parser import MdlSdkDistiller

MdlSdkDistiller.ensure_initialized([])
with tempfile.TemporaryDirectory() as d:
    mp = os.path.join(d, "sub_sheen.mdl")
    with open(mp, "w", encoding="utf-8") as f:
        f.write(
            "mdl 1.6;\\nimport ::df::*;\\n"
            "export material s() = material(surface: material_surface("
            "scattering: df::sheen_bsdf(roughness: 0.3, tint: color(0.7, 0.2, 0.2), multiscatter_tint: color(0.5, 0.2, 0.2))));\\n"
        )
    r = ox.mdl_distill_material(mp, "s", {{}}, 1.0, 64, "transmissive_pbr")
    assert r["ok"]
    p = ox.mdl_generate_ptx([r["compiled_handle"]])
    assert p["ok"]
    assert p["slots"][0]["has_bsdf_aux"]
    assert any(int(t["shape"]) == 4 for t in p["textures"])
print("3A_SUBPROC_OK")
'''
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            env=_clean_env(),
            capture_output=True,
            text=True,
            timeout=90,
        )
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        self.assertEqual(proc.returncode, 0, f"Subproc exited {proc.returncode}:\n{combined}")
        self.assertNotIn("nanobind: leaked", combined)
        self.assertIn("3A_SUBPROC_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
