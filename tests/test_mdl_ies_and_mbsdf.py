"""Minifazis 3C Tests: .ies light profiles (df_light_profile_*) & .mbsdf measured BSDFs (df_bsdf_measurement_*)."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import numpy as np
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


def _tilted_quad_batch(half_w: float, half_h: float, mat_ir, tilt_y_deg: float = 0.0, tag: str = "q"):
    from pxr import Gf
    from usd_composer.renderer.geometry import RenderPrimBatch

    rad = np.radians(tilt_y_deg)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    # Rotate around Y so tilt_y_deg=0 faces +Z, tilt_y_deg=60 tilts normal to (0.866, 0, 0.5).
    base_pts = np.array([
        [-half_w, -half_h, 0.0], [half_w, -half_h, 0.0], [half_w, half_h, 0.0],
        [-half_w, -half_h, 0.0], [half_w, half_h, 0.0], [-half_w, half_h, 0.0],
    ], dtype=np.float32)
    verts = np.stack([base_pts[:, 0] * c, base_pts[:, 1], -base_pts[:, 0] * s], axis=1).astype(np.float32)
    norms = np.tile(np.array([[s, 0.0, c]], dtype=np.float32), (6, 1))
    tans = np.tile(np.array([[c, 0.0, -s]], dtype=np.float32), (6, 1))
    cols = np.ones((6, 3), dtype=np.float32)
    uvs = np.array([
        [0.0, 0.0], [1.0, 0.0], [1.0, 1.0],
        [0.0, 0.0], [1.0, 1.0], [0.0, 1.0],
    ], dtype=np.float32)

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    b = RenderPrimBatch(
        prim_path=f"/World/Quad_{tag}_{abs(hash(mat_ir.mdl_compiled_handle or tag)) & 0xffff}",
        transform_matrix=np.eye(4, dtype=np.float64),
        world_bbox_min=Gf.Vec3d(float(bmin[0]), float(bmin[1]), float(bmin[2])),
        world_bbox_max=Gf.Vec3d(float(bmax[0]), float(bmax[1]), float(bmax[2])),
        local_bbox_min=Gf.Vec3d(float(bmin[0]), float(bmin[1]), float(bmin[2])),
        local_bbox_max=Gf.Vec3d(float(bmax[0]), float(bmax[1]), float(bmax[2])),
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


def _write_directional_spotlight_ies(path: str) -> None:
    """Write a narrow directional LM-63-1991 IES file peaking along +normal (theta=165..180 deg) and 0 for theta <= 135 deg."""
    thetas = [0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 175, 180]
    phis = [0, 90, 180, 270, 360]
    candela_profile = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 150.0, 700.0, 950.0, 1000.0]

    lines = [
        "IESNA91",
        "[TEST] USDComposer Spotlight 3C",
        "[MANUFAC] TestSuite",
        "TILT=NONE",
        "1 -1 1 14 5 1 2 0.1 0.1 0.0",
        "1.0 1.0 0.0",
        " ".join(f"{t:.1f}" for t in thetas),
        " ".join(f"{p:.1f}" for p in phis),
    ]
    row = " ".join(f"{c:.1f}" for c in candela_profile)
    for _ in phis:
        lines.append(row)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


class TestMdlIesAndMbsdf(unittest.TestCase):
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
            cls._renderer.cleanup_gl()
        except Exception:
            pass
        cls._vp.close()

    def test_01_ies_light_profile_extraction_and_directional_edf(self):
        """IES profile loads into CUDA 2D texture + CDF and drives directional df::measured_edf emission."""
        from pxr import Sdf, Usd, UsdGeom, UsdShade
        from usd_composer.renderer import usd_composer_native as ox
        from usd_composer.renderer.material_compiler import MaterialCompiler
        from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine
        from usd_composer.renderer.pathtracer import FlatBVHBuilder

        self._vp.makeCurrent()
        self._vp.paintGL()
        r = self._renderer
        r.lighting_mode = "Scene Lights"
        pt = self._vp.pathtracer

        sdk_ies = os.path.join(
            ROOT,
            "third_party",
            "MDL-SDK-2026.0.2-391700.2276-nt-x86-64",
            "examples",
            "mdl",
            "nvidia",
            "sdk_examples",
            "resources",
            "example_modules.ies",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ies_path = os.path.join(tmpdir, "spot.ies")
            _write_directional_spotlight_ies(ies_path)
            if os.path.isfile(sdk_ies):
                shutil.copy2(sdk_ies, os.path.join(tmpdir, "rimlight.ies"))

            mdl_path = os.path.join(tmpdir, "ies_emitter.mdl")
            mdl_src = (
                "mdl 1.7;\n"
                "import ::df::*;\n"
                "export material spot_emitter(\n"
                '    uniform light_profile prof = light_profile("./spot.ies")\n'
                ") = material(\n"
                "    surface: material_surface(\n"
                "        scattering: df::diffuse_reflection_bsdf(tint: color(0.0)),\n"
                "        emission: material_emission(\n"
                "            emission: df::measured_edf(\n"
                "                profile: prof,\n"
                "                global_distribution: false,\n"
                "                multiplier: 10.0 / df::light_profile_power(prof)\n"
                "            ),\n"
                "            intensity: color(1.0, 0.9, 0.8)\n"
                "        )\n"
                "    )\n"
                ");\n"
            )
            if os.path.isfile(os.path.join(tmpdir, "rimlight.ies")):
                mdl_src += (
                    "export material rim_emitter(\n"
                    '    uniform light_profile prof = light_profile("./rimlight.ies")\n'
                    ") = material(\n"
                    "    surface: material_surface(\n"
                    "        scattering: df::diffuse_reflection_bsdf(tint: color(0.0)),\n"
                    "        emission: material_emission(\n"
                    "            emission: df::measured_edf(\n"
                    "                profile: prof,\n"
                    "                global_distribution: false,\n"
                    "                multiplier: 10.0 / df::light_profile_power(prof)\n"
                    "            ),\n"
                    "            intensity: color(1.0)\n"
                    "        )\n"
                    "    )\n"
                    ");\n"
                )
            with open(mdl_path, "w", encoding="utf-8") as f:
                f.write(mdl_src)

            # 1) PTX extraction metadata verification (also check rimlight with res_phi=1 if present)
            d_spot = ox.mdl_distill_material(mdl_path, "spot_emitter", {}, 1.0, 64, "transmissive_pbr")
            self.assertTrue(d_spot["ok"], d_spot.get("error"))
            handles = [d_spot["compiled_handle"]]
            if os.path.isfile(os.path.join(tmpdir, "rimlight.ies")):
                d_rim = ox.mdl_distill_material(mdl_path, "rim_emitter", {}, 1.0, 64, "transmissive_pbr")
                self.assertTrue(d_rim["ok"], d_rim.get("error"))
                handles.append(d_rim["compiled_handle"])

            ptx_res = ox.mdl_generate_ptx(handles)
            self.assertTrue(ptx_res["ok"], ptx_res.get("error"))
            lps = ptx_res["light_profiles"]
            self.assertGreaterEqual(len(lps), 1, f"Expected >=1 light_profiles: {lps}")
            spot_lp = next((lp for lp in lps if lp["valid"] and int(lp["res_theta"]) >= 14), None)
            self.assertIsNotNone(spot_lp, f"Spot light profile metadata missing: {lps}")
            self.assertGreaterEqual(int(spot_lp["index"]), 1)
            self.assertGreater(spot_lp["total_power"], 0.0)
            self.assertGreater(spot_lp["candela_multiplier"], 0.0)
            self.assertGreater(spot_lp["res_phi"], 1)
            self.assertTrue(ptx_res["slots"][0]["has_emission_edf"])

            # 2) OptiX render: on-axis (theta=0 deg) vs tilted (theta=60 deg)
            st = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageMetersPerUnit(st, 1.0)
            mesh = UsdGeom.Mesh.Define(st, "/Quad")
            mat = UsdShade.Material.Define(st, "/MatSpot")
            sh = UsdShade.Shader.Define(st, "/MatSpot/MDL")
            sh.SetSourceAsset(Sdf.AssetPath(mdl_path), "mdl")
            sh.SetSourceAssetSubIdentifier("spot_emitter", "mdl")
            sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
            mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

            mat_ir = MaterialCompiler.compile_prim(r._get_material_resolver(), mesh.GetPrim(), Usd.TimeCode.Default(), st)
            self.assertIsNotNone(mat_ir)

            eng = OptixPathTracerEngine()
            try:
                self.assertTrue(eng.ensure_initialized())
                w, h = 128, 128
                pt._ensure_fbos(w, h)
                inv_v, inv_p = _camera_mats(w, h, eye_z=2.0)

                # On-axis: normal=(0,0,1), k1=(0,0,1) => theta=0 deg (cone center)
                ok, _ = eng.sync_scene(r, [_tilted_quad_batch(1.2, 1.2, mat_ir, tilt_y_deg=0.0, tag="on")], {"default", "render"}, FlatBVHBuilder)
                self.assertTrue(ok)
                pt.sample_count = 0
                for _ in range(2):
                    eng.render_frame(r, pt, inv_v, inv_p, (0.0, 0.0, 2.0), w, h, 2, False, 0, [], False, 0, 0, 0, 0, 0)
                    pt.sample_count += 2
                arr_on = _read_rgba_tex(pt._tex_accum[0], w, h)
                self.assertFalse(np.isnan(arr_on).any())
                on_center = arr_on[48:80, 48:80, :3].mean(axis=(0, 1))

                # Off-axis: tilted 60 deg around Y (still front-facing dot(N,-rd)=0.5), theta=60 deg => outside IES cone
                ok, _ = eng.sync_scene(r, [_tilted_quad_batch(1.2, 1.2, mat_ir, tilt_y_deg=60.0, tag="off")], {"default", "render"}, FlatBVHBuilder)
                self.assertTrue(ok)
                pt.sample_count = 0
                for _ in range(2):
                    eng.render_frame(r, pt, inv_v, inv_p, (0.0, 0.0, 2.0), w, h, 2, False, 0, [], False, 0, 0, 0, 0, 0)
                    pt.sample_count += 2
                arr_off = _read_rgba_tex(pt._tex_accum[0], w, h)
                self.assertFalse(np.isnan(arr_off).any())
                off_center = arr_off[48:80, 48:80, :3].mean(axis=(0, 1))

                self.assertGreater(float(on_center[0]), 0.15, f"On-axis IES emitter too dark: {on_center}")
                self.assertGreater(float(on_center[0]), float(on_center[2]) * 1.15, f"Expected warm (1.0,0.9,0.8) tint: {on_center}")
                self.assertLess(
                    float(off_center[0]),
                    float(on_center[0]) * 0.10,
                    f"IES emission should attenuate strongly at 60 deg: on={on_center}, off={off_center}",
                )
            finally:
                eng.cleanup()

    def test_02_mbsdf_measurement_optix_render_and_albedo_aov(self):
        """Real .mbsdf carpaint renders red directional lobe on GPU and populates bsdf_auxiliary Albedo AOV."""
        from pxr import Sdf, Usd, UsdGeom, UsdShade
        from usd_composer.renderer import usd_composer_native as ox
        from usd_composer.renderer.material_compiler import MaterialCompiler
        from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine
        from usd_composer.renderer.pathtracer import FlatBVHBuilder

        sdk_mbsdf = os.path.join(
            ROOT,
            "third_party",
            "MDL-SDK-2026.0.2-391700.2276-nt-x86-64",
            "examples",
            "mdl",
            "nvidia",
            "sdk_examples",
            "resources",
            "carpaint_red.mbsdf",
        )
        if not os.path.isfile(sdk_mbsdf):
            self.skipTest(f"Missing MDL SDK carpaint_red.mbsdf at {sdk_mbsdf}")

        self._vp.makeCurrent()
        self._vp.paintGL()
        r = self._renderer
        r.lighting_mode = "Default Lights"
        pt = self._vp.pathtracer

        with tempfile.TemporaryDirectory() as tmpdir:
            shutil.copy2(sdk_mbsdf, os.path.join(tmpdir, "carpaint_red.mbsdf"))
            mdl_path = os.path.join(tmpdir, "mbsdf_mat.mdl")
            with open(mdl_path, "w", encoding="utf-8") as f:
                f.write(
                    "mdl 1.7;\n"
                    "import ::df::*;\n"
                    "export material red_carpaint(\n"
                    '    uniform bsdf_measurement m = bsdf_measurement("./carpaint_red.mbsdf")\n'
                    ") = material(\n"
                    "    surface: material_surface(\n"
                    "        scattering: df::measured_bsdf(\n"
                    "            measurement: m,\n"
                    "            multiplier: 1.0,\n"
                    "            mode: df::scatter_reflect\n"
                    "        )\n"
                    "    )\n"
                    ");\n"
                )

            d_res = ox.mdl_distill_material(mdl_path, "red_carpaint", {}, 1.0, 64, "transmissive_pbr")
            self.assertTrue(d_res["ok"], d_res.get("error"))
            ptx_res = ox.mdl_generate_ptx([d_res["compiled_handle"]])
            self.assertTrue(ptx_res["ok"], ptx_res.get("error"))

            bms = ptx_res["bsdf_measurements"]
            self.assertGreaterEqual(len(bms), 1, f"Expected >=1 bsdf_measurements: {bms}")
            bm = bms[0]
            self.assertGreaterEqual(int(bm["index"]), 1)
            refl = bm["reflection"]
            self.assertTrue(refl["has_data"])
            self.assertEqual(refl["num_channels"], 3)
            self.assertGreater(refl["res_theta"], 0)
            self.assertGreater(refl["res_phi"], 0)
            self.assertGreater(refl["max_albedo"], 0.0)

            st = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageMetersPerUnit(st, 1.0)
            mesh = UsdGeom.Mesh.Define(st, "/Quad")
            mat = UsdShade.Material.Define(st, "/MatCarpaint")
            sh = UsdShade.Shader.Define(st, "/MatCarpaint/MDL")
            sh.SetSourceAsset(Sdf.AssetPath(mdl_path), "mdl")
            sh.SetSourceAssetSubIdentifier("red_carpaint", "mdl")
            sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
            mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

            mat_ir = MaterialCompiler.compile_prim(r._get_material_resolver(), mesh.GetPrim(), Usd.TimeCode.Default(), st)
            self.assertIsNotNone(mat_ir)

            eng = OptixPathTracerEngine()
            try:
                self.assertTrue(eng.ensure_initialized())
                ok, changed = eng.sync_scene(r, [_tilted_quad_batch(1.2, 1.2, mat_ir, tilt_y_deg=0.0, tag="car")], {"default", "render"}, FlatBVHBuilder)
                self.assertTrue(ok and changed)

                w, h = 128, 128
                pt._ensure_fbos(w, h)
                inv_v, inv_p = _camera_mats(w, h, eye_z=2.0)

                for enable_restir in (False, True):
                    pt.sample_count = 0
                    for _ in range(4):
                        eng.render_frame(r, pt, inv_v, inv_p, (0.0, 0.0, 2.0), w, h, 2, enable_restir, 0, [], False, 0, 0, 0, 0, 0)
                        pt.sample_count += 2
                    arr = _read_rgba_tex(pt._tex_accum[0], w, h)
                    self.assertFalse(np.isnan(arr).any())
                    center = arr[44:84, 44:84, :3].mean(axis=(0, 1))
                    self.assertGreater(float(center[0]), 0.015, f"MBSDF carpaint dark (restir={enable_restir}): {center}")
                    self.assertGreater(
                        float(center[0]),
                        float(center[1]) * 1.4,
                        f"Expected reddish MBSDF reflection (restir={enable_restir}): {center}",
                    )

                alb = _read_rgba_tex(pt._tex_albedo[0], w, h)
                self.assertFalse(np.isnan(alb).any())
                alb_center = alb[44:84, 44:84, :3].mean(axis=(0, 1))
                # df_bsdf_measurement_albedos returns directional/global scalar max albedo [refl_dir, refl_max, ...]
                self.assertGreater(float(alb_center[0]), 0.05, f"MBSDF auxiliary albedo dark: {alb_center}")
                self.assertLessEqual(
                    float(alb_center[0]),
                    float(refl["max_albedo"]) + 1e-3,
                    f"MBSDF directional albedo exceeded max_albedo ({refl['max_albedo']}): {alb_center}",
                )
            finally:
                eng.cleanup()

    def test_03_isolated_subprocess_exit_zero_and_zero_nanobind_leaks(self):
        """Fresh subprocess running IES + MBSDF OptiX cleanup exits 0 with zero nanobind leaks."""
        script = (
            "import os, shutil, tempfile, numpy as np\n"
            "from PySide6.QtWidgets import QApplication\n"
            "from pxr import Sdf, Usd, UsdGeom, UsdShade\n"
            "from usd_composer.ui.viewport.viewport_widget import GLViewportWidget\n"
            "from usd_composer.renderer.mdl_parser import MdlSdkDistiller\n"
            "from usd_composer.renderer.material_compiler import MaterialCompiler\n"
            "from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine\n"
            "from usd_composer.renderer.pathtracer import FlatBVHBuilder\n"
            "from tests.test_mdl_ies_and_mbsdf import _camera_mats, _tilted_quad_batch, _write_directional_spotlight_ies\n"
            "MdlSdkDistiller.ensure_initialized([])\n"
            "app = QApplication([])\n"
            "vp = GLViewportWidget(); vp.resize(96, 96); vp.show(); app.processEvents(); vp.makeCurrent()\n"
            "r = vp.renderer; r.lighting_mode = 'Default Lights'; pt = vp.pathtracer\n"
            "sdk_mbsdf = os.path.join('third_party','MDL-SDK-2026.0.2-391700.2276-nt-x86-64','examples','mdl','nvidia','sdk_examples','resources','carpaint_red.mbsdf')\n"
            "with tempfile.TemporaryDirectory() as d:\n"
            "    _write_directional_spotlight_ies(os.path.join(d, 'spot.ies'))\n"
            "    shutil.copy2(sdk_mbsdf, os.path.join(d, 'carpaint_red.mbsdf'))\n"
            "    mdl_p = os.path.join(d, 'both.mdl')\n"
            "    with open(mdl_p, 'w') as f:\n"
            "        f.write('mdl 1.7; import ::df::*; export material both_m() = material(surface: material_surface(scattering: df::measured_bsdf(measurement: bsdf_measurement(\"./carpaint_red.mbsdf\")), emission: material_emission(emission: df::measured_edf(profile: light_profile(\"./spot.ies\"), global_distribution: false), intensity: color(0.2))));')\n"
            "    st = Usd.Stage.CreateInMemory(); UsdGeom.SetStageMetersPerUnit(st, 1.0)\n"
            "    mesh = UsdGeom.Mesh.Define(st, '/Q'); mat = UsdShade.Material.Define(st, '/M')\n"
            "    sh = UsdShade.Shader.Define(st, '/M/MDL'); sh.SetSourceAsset(Sdf.AssetPath(mdl_p), 'mdl'); sh.SetSourceAssetSubIdentifier('both_m', 'mdl')\n"
            "    sh.CreateOutput('out', Sdf.ValueTypeNames.Token); mat.CreateSurfaceOutput('mdl').ConnectToSource(sh.ConnectableAPI(), 'out')\n"
            "    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)\n"
            "    mir = MaterialCompiler.compile_prim(r._get_material_resolver(), mesh.GetPrim(), Usd.TimeCode.Default(), st)\n"
            "    eng = OptixPathTracerEngine(); assert eng.ensure_initialized()\n"
            "    eng.sync_scene(r, [_tilted_quad_batch(1.0, 1.0, mir)], {'default','render'}, FlatBVHBuilder)\n"
            "    pt._ensure_fbos(64, 64); iv, ip = _camera_mats(64, 64)\n"
            "    eng.render_frame(r, pt, iv, ip, (0,0,2), 64, 64, 2, False, 0, [], False, 0, 0, 0, 0, 0)\n"
            "    eng.cleanup(); vp.close()\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            env=_clean_env(),
            capture_output=True,
            text=True,
            timeout=90,
        )
        self.assertEqual(proc.returncode, 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
        self.assertNotIn("nanobind: leaked", proc.stderr)


if __name__ == "__main__":
    unittest.main()
