"""Minifazis 3B Tests: Class-Compiled ITarget_argument_block Live MDL Parameter Updates Without PTX/OptiX Relink."""

import os
import subprocess
import sys
import tempfile
import time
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


class TestMdlLiveArgBlock(unittest.TestCase):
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

    def test_01_live_scalar_color_update_no_relink(self):
        """Updating diffuse_color & roughness updates GPU arg_block live without PTX/OptiX relink."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
        from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine
        from usd_composer.renderer.pathtracer import FlatBVHBuilder

        self._vp.makeCurrent()
        self._vp.paintGL()
        r = self._renderer
        pt = self._vp.pathtracer

        with tempfile.TemporaryDirectory() as tmpdir:
            mdl_p = os.path.join(tmpdir, "live_param_mat.mdl")
            with open(mdl_p, "w", encoding="utf-8") as f:
                f.write(
                    "mdl 1.6;\n"
                    "import ::df::*;\n"
                    "export material param_pbr(\n"
                    "    color diffuse_color = color(0.85, 0.08, 0.08),\n"
                    "    float roughness = 0.75,\n"
                    "    bool use_custom = true\n"
                    ") = material(\n"
                    "    surface: material_surface(\n"
                    "        scattering: df::microfacet_ggx_smith_bsdf(\n"
                    "            roughness_u: roughness,\n"
                    "            roughness_v: roughness,\n"
                    "            tint: use_custom ? diffuse_color : color(0.5, 0.5, 0.5),\n"
                    "            mode: df::scatter_reflect\n"
                    "        )\n"
                    "    )\n"
                    ");\n"
                )

            st = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
            UsdGeom.SetStageMetersPerUnit(st, 1.0)
            mesh = UsdGeom.Mesh.Define(st, "/World/Quad")
            mesh.CreatePointsAttr([(-1.2, -1.2, 0), (1.2, -1.2, 0), (1.2, 1.2, 0), (-1.2, 1.2, 0)])
            mesh.CreateFaceVertexCountsAttr([4])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            mesh.CreateNormalsAttr([(0, 0, 1)] * 4)
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
                [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
            )
            mat = UsdShade.Material.Define(st, "/World/MatLive")
            sh = UsdShade.Shader.Define(st, "/World/MatLive/MDL")
            sh.SetSourceAsset(Sdf.AssetPath(mdl_p), "mdl")
            sh.SetSourceAssetSubIdentifier("param_pbr", "mdl")
            in_col = sh.CreateInput("diffuse_color", Sdf.ValueTypeNames.Color3f)
            in_col.Set(Gf.Vec3f(0.90, 0.05, 0.05))
            in_rgh = sh.CreateInput("roughness", Sdf.ValueTypeNames.Float)
            in_rgh.Set(0.75)
            in_bool = sh.CreateInput("use_custom", Sdf.ValueTypeNames.Bool)
            in_bool.Set(True)
            sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
            mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

            self._vp.set_stage(st)
            r.lighting_mode = "Default Lights"
            eng = OptixPathTracerEngine()
            try:
                self.assertTrue(eng.ensure_initialized())
                ok, changed = eng.sync_scene(r, r.batches, {"default", "render"}, FlatBVHBuilder)
                self.assertTrue(ok and changed)
                build_count_0 = eng.mdl_pipeline_build_count
                self.assertEqual(build_count_0, 1)

                w, h = 128, 128
                pt._ensure_fbos(w, h)
                inv_v, inv_p = _camera_mats(w, h, eye_z=2.0)

                def _render_and_sample() -> tuple[np.ndarray, np.ndarray]:
                    pt.sample_count = 0
                    for _ in range(3):
                        eng.render_frame(
                            r, pt, inv_v, inv_p, (0.0, 0.0, 2.0),
                            w, h, 2, False, 0, [], False, 0, 0, 0, 0, 0,
                        )
                        pt.sample_count += 2
                    col_arr = _read_rgba_tex(pt._tex_accum[0], w, h)
                    alb_arr = _read_rgba_tex(pt._tex_albedo[0], w, h)
                    self.assertFalse(np.isnan(col_arr).any())
                    self.assertFalse(np.isnan(alb_arr).any())
                    return (
                        col_arr[44:84, 44:84, :3].mean(axis=(0, 1)),
                        alb_arr[44:84, 44:84, :3].mean(axis=(0, 1)),
                    )

                col_red, alb_red = _render_and_sample()
                self.assertGreater(col_red[0], col_red[2] * 2.5, f"Expected RED render initially, got {col_red}")
                self.assertGreater(alb_red[0], alb_red[2] * 2.5, f"Expected RED aux albedo initially, got {alb_red}")

                # Live USD parameter update (red -> blue, roughness 0.75 -> 0.12)
                in_col.Set(Gf.Vec3f(0.05, 0.12, 0.92))
                in_rgh.Set(0.12)
                r.rebuild_from_stage(st)
                t0 = time.perf_counter()
                ok2, changed2 = eng.sync_scene(r, r.batches, {"default", "render"}, FlatBVHBuilder)
                sync_ms = (time.perf_counter() - t0) * 1000.0
                self.assertTrue(ok2 and changed2)
                self.assertEqual(
                    eng.mdl_pipeline_build_count,
                    build_count_0,
                    f"Expected 0 MDL PTX/pipeline rebuilds on scalar/color update, got {eng.mdl_pipeline_build_count}",
                )
                print(
                    f"[3B Benchmark] live arg_block update_ms={eng.last_arg_block_update_ms:.3f} ms, "
                    f"full sync_scene_ms={sync_ms:.3f} ms"
                )

                col_blue, alb_blue = _render_and_sample()
                self.assertGreater(col_blue[2], col_blue[0] * 2.5, f"Expected BLUE render after live update, got {col_blue}")
                self.assertGreater(alb_blue[2], alb_blue[0] * 2.5, f"Expected BLUE aux albedo after live update, got {alb_blue}")
            finally:
                eng.cleanup()

    def test_02_structural_texture_change_triggers_relink_fallback(self):
        """Changing a texture or subIdentifier falls back cleanly to full PTX compile + pipeline relink."""
        from pxr import Sdf, Usd, UsdGeom, UsdShade
        from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine
        from usd_composer.renderer.pathtracer import FlatBVHBuilder

        self._vp.makeCurrent()
        self._vp.paintGL()
        r = self._renderer
        pt = self._vp.pathtracer

        with tempfile.TemporaryDirectory() as tmpdir:
            tex_green = os.path.join(tmpdir, "green.png")
            tex_magenta = os.path.join(tmpdir, "magenta.png")
            Image.fromarray(np.full((16, 16, 4), [20, 220, 30, 255], dtype=np.uint8), mode="RGBA").save(tex_green)
            Image.fromarray(np.full((16, 16, 4), [220, 20, 220, 255], dtype=np.uint8), mode="RGBA").save(tex_magenta)

            mdl_p = os.path.join(tmpdir, "tex_param_mat.mdl")
            with open(mdl_p, "w", encoding="utf-8") as f:
                f.write(
                    "mdl 1.6;\n"
                    "import ::df::*;\n"
                    "import ::base::*;\n"
                    "import ::tex::*;\n"
                    "export material tex_mat(\n"
                    '    uniform texture_2d albedo_tex = texture_2d("./green.png", ::tex::gamma_srgb)\n'
                    ") = let {\n"
                    "    base::texture_return tr = base::file_texture(\n"
                    "        texture: albedo_tex,\n"
                    "        uvw: base::coordinate_source(base::texture_coordinate_uvw, 0)\n"
                    "    );\n"
                    "} in material(\n"
                    "    surface: material_surface(\n"
                    "        scattering: df::diffuse_reflection_bsdf(tint: tr.tint, roughness: 0.4)\n"
                    "    )\n"
                    ");\n"
                )

            st = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
            UsdGeom.SetStageMetersPerUnit(st, 1.0)
            mesh = UsdGeom.Mesh.Define(st, "/World/Quad")
            mesh.CreatePointsAttr([(-1.2, -1.2, 0), (1.2, -1.2, 0), (1.2, 1.2, 0), (-1.2, 1.2, 0)])
            mesh.CreateFaceVertexCountsAttr([4])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            mesh.CreateNormalsAttr([(0, 0, 1)] * 4)
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
                [(0.5, 0.5)] * 4
            )
            mat = UsdShade.Material.Define(st, "/World/MatTex")
            sh = UsdShade.Shader.Define(st, "/World/MatTex/MDL")
            sh.SetSourceAsset(Sdf.AssetPath(mdl_p), "mdl")
            sh.SetSourceAssetSubIdentifier("tex_mat", "mdl")
            in_tex = sh.CreateInput("albedo_tex", Sdf.ValueTypeNames.Asset)
            in_tex.Set(Sdf.AssetPath(tex_green))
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
                build0 = eng.mdl_pipeline_build_count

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
                g_rgb = _read_rgba_tex(pt._tex_accum[0], w, h)[44:84, 44:84, :3].mean(axis=(0, 1))
                self.assertGreater(g_rgb[1], g_rgb[0] * 2.0, f"Expected GREEN initially: {g_rgb}")

                # Swap texture parameter -> structural change -> must relink & render MAGENTA
                in_tex.Set(Sdf.AssetPath(tex_magenta))
                r.rebuild_from_stage(st)
                ok2, _ = eng.sync_scene(r, r.batches, {"default", "render"}, FlatBVHBuilder)
                self.assertTrue(ok2)
                self.assertEqual(eng.mdl_pipeline_build_count, build0 + 1)

                pt.sample_count = 0
                for _ in range(3):
                    eng.render_frame(
                        r, pt, inv_v, inv_p, (0.0, 0.0, 2.0),
                        w, h, 2, False, 0, [], False, 0, 0, 0, 0, 0,
                    )
                    pt.sample_count += 2
                m_rgb = _read_rgba_tex(pt._tex_accum[0], w, h)[44:84, 44:84, :3].mean(axis=(0, 1))
                self.assertGreater(m_rgb[0], m_rgb[1] * 2.0, f"Expected MAGENTA red channel after relink: {m_rgb}")
                self.assertGreater(m_rgb[2], m_rgb[1] * 2.0, f"Expected MAGENTA blue channel after relink: {m_rgb}")
            finally:
                eng.cleanup()

    def test_03_subproc_zero_leak_exit(self):
        """Subprocess running 3B class-compilation + arg_block update exits 0 with zero nanobind leaks."""
        code = f'''
import os, sys, tempfile
sys.path.insert(0, {ROOT!r})
import usd_composer.schemas
from usd_composer.renderer import usd_composer_native as ox
from usd_composer.renderer.mdl_parser import MdlSdkDistiller

MdlSdkDistiller.ensure_initialized([])
with tempfile.TemporaryDirectory() as d:
    mp = os.path.join(d, "sub_live.mdl")
    with open(mp, "w", encoding="utf-8") as f:
        f.write(
            "mdl 1.6;\\nimport ::df::*;\\n"
            "export material live_m(color c = color(1.0, 0.0, 0.0), float r = 0.5) = "
            "material(surface: material_surface(scattering: df::diffuse_reflection_bsdf(tint: c, roughness: r)));\\n"
        )
    res = ox.mdl_distill_material(mp, "live_m", {{"c": (1.0, 0.0, 0.0), "r": 0.5}}, 1.0, 64, "transmissive_pbr")
    assert res["ok"]
    h = res["compiled_handle"]
    ptx = ox.mdl_generate_ptx([h])
    assert ptx["ok"]
    assert ptx["slots"][0]["arg_block_size"] > 0
    assert ox.mdl_supports_arg_block_params(h, ["c", "r"])
    assert not ox.mdl_supports_arg_block_params(h, ["nonexistent_param"])
    b = ox.mdl_update_material_arguments(h, {{"c": (0.0, 0.0, 1.0), "r": 0.1}})
    assert isinstance(b, bytes) and len(b) == ptx["slots"][0]["arg_block_size"]
    assert ox.mdl_update_material_arguments(h, {{"nonexistent_param": 1.0}}) is None
print("3B_SUBPROC_OK")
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
        self.assertIn("3B_SUBPROC_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
