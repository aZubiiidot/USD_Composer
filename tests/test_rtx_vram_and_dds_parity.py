"""Phase 1 & 2 tests: DDS sidecar completeness (LA, non-square, custom MDL, OmniPBR),
8 GB VRAM guard with real screen AOV/OIDN accounting, immediate free_restir_buffers()
when ReSTIR=False, slim OptiX FBOs, and deferred Auto OIDN scheduling.
"""

from __future__ import annotations

import gc
import os
import shutil
import sys
import tempfile
import time
import unittest

import numpy as np
from PIL import Image
from OpenGL import GL
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from usd_composer.core.preferences import PreferencesManager, apply_runtime_preferences
from usd_composer.renderer import usd_composer_native as _NATIVE
from usd_composer.renderer.optix_interop import is_optix_interop_available
from usd_composer.renderer.rtx_optix_engine import estimate_rtx_vram_requirement, get_cuda_mem_info
from usd_composer.renderer.textures import TextureManager
from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

_PREFS_TMPDIR = None
_ORIG_PREFS_ENV = None


def setUpModule():
    global _PREFS_TMPDIR, _ORIG_PREFS_ENV
    from usd_composer.core.preferences import _default_project_prefs_path

    _ORIG_PREFS_ENV = os.environ.get("USD_COMPOSER_PREFS_PATH")
    _PREFS_TMPDIR = tempfile.TemporaryDirectory()
    tmp_prefs = os.path.join(_PREFS_TMPDIR.name, "preferences.json")
    live_prefs = _default_project_prefs_path()
    if os.path.isfile(live_prefs):
        shutil.copy2(live_prefs, tmp_prefs)
    os.environ["USD_COMPOSER_PREFS_PATH"] = tmp_prefs
    PreferencesManager._instance = None


def tearDownModule():
    if _ORIG_PREFS_ENV is None:
        os.environ.pop("USD_COMPOSER_PREFS_PATH", None)
    else:
        os.environ["USD_COMPOSER_PREFS_PATH"] = _ORIG_PREFS_ENV
    PreferencesManager._instance = None
    if _PREFS_TMPDIR is not None:
        _PREFS_TMPDIR.cleanup()


def _bind_mdl_material(
    stage: Usd.Stage,
    mesh_prim: Usd.Prim,
    mat_path: str,
    mdl_asset: str,
    sub_id: str,
    inputs: dict,
) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, mat_path)
    sh = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
    sh.SetSourceAsset(Sdf.AssetPath(mdl_asset), "mdl")
    if sub_id:
        sh.SetSourceAssetSubIdentifier(sub_id, "mdl")
    sh.GetPrim().CreateAttribute("info:mdl:sourceAsset", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(mdl_asset))
    if sub_id:
        sh.GetPrim().CreateAttribute("info:mdl:sourceAsset:subIdentifier", Sdf.ValueTypeNames.Token).Set(sub_id)
    for k, (vtype, val) in inputs.items():
        sh.CreateInput(k, vtype).Set(val)
    mdl_out = mat.CreateSurfaceOutput("mdl")
    mdl_out.ConnectToSource(sh.ConnectableAPI(), "out")
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh_prim).Bind(mat)
    return mat


class TestRtxVramAndDdsParity(unittest.TestCase):
    _app = None
    _vp = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication(sys.argv[:1])
        cls._vp = GLViewportWidget()
        cls._vp.resize(320, 240)
        cls._vp.show()
        cls._app.processEvents()

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._vp is not None:
            cls._vp.close()
            cls._app.processEvents()
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            cls._app.processEvents()
            cls._vp = None
        gc.collect()

    def test_01_la_png_and_nonsquare_1024x512_sidecar_dds(self) -> None:
        if _NATIVE is None or not hasattr(_NATIVE, "dds_encode_to_file"):
            self.skipTest("Native DDS encoder unavailable")

        self._vp.makeCurrent()
        try:
            with tempfile.TemporaryDirectory() as td:
                # 1) 2-channel Gray+Alpha (LA) PNG must succeed cleanly for both color and scalar roles
                la_path = os.path.join(td, "leaf_gray_alpha.png")
                la_arr = np.zeros((128, 128, 2), dtype=np.uint8)
                la_arr[:, :, 0] = 192
                la_arr[:, :64, 1] = 255
                la_arr[:, 64:, 1] = 0
                Image.fromarray(la_arr, mode="LA").save(la_path)

                la_dds = TextureManager.resolve_or_bake_sidecar_dds(la_path, role="color", is_srgb=False)
                self.assertIsNotNone(la_dds, "LA (nch=2) PNG must produce color BC7 .dds")
                self.assertTrue(os.path.isfile(la_dds))
                self.assertEqual(int(_NATIVE.dds_probe_header(la_dds)["dxgi_format"]), 98)

                la_sc_dds = TextureManager.resolve_or_bake_sidecar_dds(la_path, role="scalar", is_srgb=False)
                self.assertIsNotNone(la_sc_dds, "LA (nch=2) PNG must produce scalar BC4 .dds")
                self.assertTrue(os.path.isfile(la_sc_dds))
                self.assertEqual(int(_NATIVE.dds_probe_header(la_sc_dds)["dxgi_format"]), 80)

                # 2) Non-square 1024x512 PNG must reuse its .dds sidecar directly in GL_TEXTURE_2D_ARRAY (0 hybrid re-encode!)
                ns_path = os.path.join(td, "atlas_1024x512.png")
                ns_arr = np.zeros((512, 1024, 4), dtype=np.uint8)
                ns_arr[:, :512, :] = (210, 80, 40, 255)
                ns_arr[:, 512:, :] = (40, 180, 90, 255)
                Image.fromarray(ns_arr, mode="RGBA").save(ns_path)

                tid = TextureManager.get_texture_array([ns_path], max_dim=2048, role="color", is_srgb=False)
                self.assertIsNotNone(tid)
                self.assertGreater(int(tid), 0)
                st = dict(getattr(TextureManager, "last_array_upload_stats", {}) or {})
                self.assertTrue(st.get("dds_fast_path"), f"Expected DDS fast-path for 1024x512, got {st}")
                self.assertEqual(int(st.get("dds_hybrid_encoded_layers", -1)), 0, f"Unexpected CPU re-encode: {st}")
                self.assertEqual(int(st.get("width", 0)), 1024)
                self.assertEqual(int(st.get("height", 0)), 512)
                self.assertTrue(os.path.isfile(os.path.join(td, "atlas_1024x512.dds")))
                self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)
        finally:
            self._vp.doneCurrent()

    def test_02_custom_mdl_and_omnipbr_dds_sidecars_in_opengl_and_rtx(self) -> None:
        if _NATIVE is None or not getattr(_NATIVE, "has_mdl_sdk", lambda: False)():
            self.skipTest("MDL SDK unavailable")

        with tempfile.TemporaryDirectory() as td:
            opbr_diff = os.path.join(td, "opbr_diff.png")
            opbr_norm = os.path.join(td, "opbr_norm.png")
            opbr_opac = os.path.join(td, "opbr_opac.png")
            cust_col = os.path.join(td, "custom_leaf_col.png")
            cust_op = os.path.join(td, "custom_leaf_cutout.png")

            Image.new("RGBA", (64, 64), (180, 120, 60, 255)).save(opbr_diff)
            Image.new("RGB", (64, 64), (128, 128, 255)).save(opbr_norm)
            Image.new("L", (64, 64), 220).save(opbr_opac)
            Image.new("RGBA", (64, 64), (60, 190, 80, 255)).save(cust_col)
            op_img = np.full((64, 64), 255, dtype=np.uint8)
            op_img[:16, :] = 0
            Image.fromarray(op_img, mode="L").save(cust_op)

            custom_mdl = os.path.join(td, "CustomLeafSurface.mdl")
            with open(custom_mdl, "w", encoding="utf-8") as f:
                f.write(
                    'mdl 1.6;\n'
                    'import ::df::*;\n'
                    'import ::base::*;\n'
                    'import ::tex::*;\n'
                    'export material CustomLeafSurface(\n'
                    '    uniform texture_2d leaf_col = texture_2d("./custom_leaf_col.png", ::tex::gamma_srgb),\n'
                    '    uniform texture_2d leaf_cut = texture_2d("./custom_leaf_cutout.png", ::tex::gamma_linear),\n'
                    '    uniform color tint_mul = color(0.9, 1.0, 0.9)\n'
                    ') = let {\n'
                    '    base::texture_return tc = base::file_texture(\n'
                    '        texture: leaf_col,\n'
                    '        uvw: base::coordinate_source(base::texture_coordinate_uvw, 0)\n'
                    '    );\n'
                    '    base::texture_return to = base::file_texture(\n'
                    '        texture: leaf_cut,\n'
                    '        uvw: base::coordinate_source(base::texture_coordinate_uvw, 0)\n'
                    '    );\n'
                    '} in material(\n'
                    '    surface: material_surface(\n'
                    '        scattering: df::diffuse_reflection_bsdf(tint: tc.tint * tint_mul, roughness: 0.45)\n'
                    '    ),\n'
                    '    geometry: material_geometry(cutout_opacity: to.mono)\n'
                    ');\n'
                )

            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
            UsdLux.DistantLight.Define(stage, "/World/Sun").CreateIntensityAttr(3.0)

            def _make_quad(name: str, cx: float) -> Usd.Prim:
                m = UsdGeom.Mesh.Define(stage, f"/World/{name}")
                m.CreatePointsAttr([
                    Gf.Vec3f(cx - 0.8, -0.8, 0.0),
                    Gf.Vec3f(cx + 0.8, -0.8, 0.0),
                    Gf.Vec3f(cx + 0.8, 0.8, 0.0),
                    Gf.Vec3f(cx - 0.8, 0.8, 0.0),
                ])
                m.CreateNormalsAttr([Gf.Vec3f(0.0, 0.0, 1.0)] * 4)
                m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                m.CreateFaceVertexCountsAttr([4])
                m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
                st = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
                st.Set([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
                return m.GetPrim()

            q_opbr = _make_quad("QuadOmniPBR", -1.2)
            _bind_mdl_material(stage, q_opbr, "/World/MatOmni", "OmniPBR.mdl", "OmniPBR", {
                "diffuse_texture": (Sdf.ValueTypeNames.Asset, Sdf.AssetPath(opbr_diff)),
                "normalmap_texture": (Sdf.ValueTypeNames.Asset, Sdf.AssetPath(opbr_norm)),
                "opacity_texture": (Sdf.ValueTypeNames.Asset, Sdf.AssetPath(opbr_opac)),
                "enable_opacity": (Sdf.ValueTypeNames.Bool, True),
                "enable_opacity_texture": (Sdf.ValueTypeNames.Bool, True),
            })

            q_cust = _make_quad("QuadCustomLeaf", 1.2)
            _bind_mdl_material(stage, q_cust, "/World/MatCustom", custom_mdl, "CustomLeafSurface", {})

            self._vp.makeCurrent()
            try:
                self._vp.set_render_engine("OpenGL")
                self._vp.set_stage(stage)
                self._vp.camera.position = Gf.Vec3d(0.0, 0.0, 5.0)
                self._vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
                self._vp.repaint()
                self._app.processEvents()
                TextureManager.wait_pending_dds_sidecars(timeout=15.0)

                # Even in OpenGL High, OmniPBR AND CustomLeafSurface source PNGs must have .dds sidecars
                for src in (opbr_diff, opbr_norm, opbr_opac, cust_col, cust_op):
                    self.assertTrue(
                        os.path.isfile(TextureManager.get_sidecar_dds_path(src)),
                        f"Missing .dds sidecar in OpenGL High for {src}",
                    )

                if is_optix_interop_available():
                    self._vp.set_render_engine("RTX")
                    self._vp.pathtracer.rtx_enable_restir = False
                    self._vp.repaint()
                    self._app.processEvents()
                    qimg = self._vp.grabFramebuffer().convertToFormat(self._vp.grabFramebuffer().Format.Format_RGBA8888)
                    arr = np.frombuffer(
                        qimg.constBits(), dtype=np.uint8, count=qimg.width() * qimg.height() * 4
                    ).reshape((qimg.height(), qimg.width(), 4)).copy()
                    self.assertGreater(float(arr[:, :, :3].mean()), 0.5)
                self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)
            finally:
                self._vp.doneCurrent()

    def test_03_preferences_runtime_sync(self) -> None:
        prefs = PreferencesManager.get_instance()
        old_auto = prefs.get("viewport.auto_generate_dds_sidecars", True)
        old_dim = prefs.get("viewport.dds_sidecar_max_dim", 2048)
        try:
            prefs.set("viewport.auto_generate_dds_sidecars", False, save_now=False)
            prefs.set("viewport.dds_sidecar_max_dim", 1024, save_now=False)
            apply_runtime_preferences(prefs)
            self.assertFalse(TextureManager.AUTO_GENERATE_DDS_SIDECARS)
            self.assertEqual(TextureManager.DDS_SIDECAR_MAX_DIM, 1024)
        finally:
            prefs.set("viewport.auto_generate_dds_sidecars", old_auto, save_now=False)
            prefs.set("viewport.dds_sidecar_max_dim", old_dim, save_now=False)
            apply_runtime_preferences(prefs)

    def test_04_vram_guard_2591x1192_dpr_and_free_restir_and_deferred_oidn(self) -> None:
        # 1) Realistic screen AOV + OIDN estimate for 3238x1490 (2591x1192 @ 1.25x DPR)
        class _DummyRend:
            batches = []
            active_purposes = {"default", "render"}
            last_dedup_stats = {"unique_orig_tris": 100_000}
            _last_vp_size = (3238, 1490)

        v_restir = estimate_rtx_vram_requirement(
            _DummyRend(),
            viewport_size=(3238, 1490),
            enable_restir=True,
            denoiser_mode="auto",
        )
        v_norestir = estimate_rtx_vram_requirement(
            _DummyRend(),
            viewport_size=(3238, 1490),
            enable_restir=False,
            denoiser_mode="auto",
        )
        self.assertGreater(v_restir["aov_bytes"], 1_500_000_000, f"Expected real screen AOV estimate >1.5GB, got {v_restir}")
        self.assertLess(v_norestir["aov_bytes"], v_restir["aov_bytes"] * 0.5)
        self.assertGreater(v_restir["oidn_est_bytes"], 1_000_000_000)

        if not is_optix_interop_available():
            self.skipTest("OptiX interop unavailable")

        # 2) Deferred Auto OIDN at sample 4 + immediate free_restir_buffers() on ReSTIR=False
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        cube = UsdGeom.Cube.Define(stage, "/World/Box")
        cube.CreateSizeAttr(1.5)
        UsdLux.DistantLight.Define(stage, "/World/Sun").CreateIntensityAttr(3.0)

        self._vp.makeCurrent()
        try:
            self._vp.resize(320, 240)
            self._app.processEvents()
            self._vp.set_stage(stage)
            self._vp.set_render_engine("RTX")
            pt = self._vp.pathtracer
            pt.max_samples = 16
            pt.rtx_samples_per_frame = 2
            pt.rtx_enable_denoiser = True
            pt.rtx_denoiser_mode = "auto"
            pt.rtx_enable_restir = True
            self._app.processEvents()
            self._vp._cancel_gl_convergence()
            if hasattr(self._vp, "_pt_progressive_timer") and self._vp._pt_progressive_timer is not None:
                self._vp._pt_progressive_timer.stop()
            pt.reset_accumulation()

            # Accumulate up to sample 4 (progressive): Auto OIDN must stay deferred (-1), SVGF handles it
            self._vp.makeCurrent()
            for _ in range(2):
                self._vp.paintGL()
            GL.glFinish()
            if hasattr(self._vp, "_pt_progressive_timer") and self._vp._pt_progressive_timer is not None:
                self._vp._pt_progressive_timer.stop()
            self.assertEqual(pt.sample_count, 4)
            self.assertEqual(
                pt._oidn_last_submitted_sample,
                -1,
                "Auto denoiser must defer OIDN during progressive samples (must not run at sample 4)",
            )

            eng = pt._optix_engine
            self.assertIsNotNone(eng)
            u_restir_on = dict(eng._scene_mgr.get_vram_usage() or {})
            rt_px = max(1, int(pt.last_rt_width) * int(pt.last_rt_height))
            per_px_restir = u_restir_on["aov_bytes"] / float(rt_px)
            # Phase 2 compressed AOV + SVGF + ReSTIR (ReSTIRSurface=64B, ReSTIRGI=48B, fp16 aux) < 500 B/px (down from 672 B/px!)
            self.assertLess(per_px_restir, 500.0, f"Expected compressed CUDA AOV <500 B/px, got {per_px_restir:.1f}")

            # Verify live VRAM never hit 0.0 MB free
            free_now, _ = get_cuda_mem_info()
            self.assertGreater(free_now, 0)

            # Toggle ReSTIR OFF -> render_frame immediately calls free_restir_buffers()
            pt.rtx_enable_restir = False
            pt.reset_accumulation()
            self._vp.makeCurrent()
            self._vp.paintGL()
            GL.glFinish()
            if hasattr(self._vp, "_pt_progressive_timer") and self._vp._pt_progressive_timer is not None:
                self._vp._pt_progressive_timer.stop()
            u_restir_off = dict(eng._scene_mgr.get_vram_usage() or {})
            self.assertLess(
                u_restir_off["aov_bytes"],
                u_restir_on["aov_bytes"] * 0.4,
                f"ReSTIR buffers were not freed immediately: on={u_restir_on['aov_bytes']} off={u_restir_off['aov_bytes']}",
            )
            self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)
        finally:
            self._vp.doneCurrent()

    def test_05_phase3_mdl_cutout_fast_paths_and_adaptive_spf_and_keep_lod(self) -> None:
        if not is_optix_interop_available():
            self.skipTest("OptiX interop unavailable")
        if _NATIVE is None or not getattr(_NATIVE, "has_mdl_sdk", lambda: False)():
            self.skipTest("MDL SDK unavailable")

        with tempfile.TemporaryDirectory() as td:
            # 1) CustomLeafSurface: 50% cutout (black top/bottom half) over solid RED background
            cust_col = os.path.join(td, "leaf_col.png")
            cust_cut = os.path.join(td, "leaf_cut.png")
            Image.new("RGBA", (64, 64), (40, 220, 70, 255)).save(cust_col)
            cut_arr = np.zeros((64, 64), dtype=np.uint8)
            cut_arr[32:, :] = 255
            Image.fromarray(cut_arr, mode="L").save(cust_cut)

            custom_mdl = os.path.join(td, "CustomLeafFast.mdl")
            with open(custom_mdl, "w", encoding="utf-8") as f:
                f.write(
                    'mdl 1.6;\n'
                    'import ::df::*;\n'
                    'import ::base::*;\n'
                    'import ::tex::*;\n'
                    'export material CustomLeafFast(\n'
                    '    uniform texture_2d leaf_col = texture_2d("./leaf_col.png", ::tex::gamma_srgb),\n'
                    '    uniform texture_2d leaf_cut = texture_2d("./leaf_cut.png", ::tex::gamma_linear),\n'
                    '    uniform color tint_mul = color(1.0, 1.0, 1.0)\n'
                    ') = let {\n'
                    '    base::texture_return tc = base::file_texture(\n'
                    '        texture: leaf_col,\n'
                    '        uvw: base::coordinate_source(base::texture_coordinate_uvw, 0)\n'
                    '    );\n'
                    '    base::texture_return to = base::file_texture(\n'
                    '        texture: leaf_cut,\n'
                    '        uvw: base::coordinate_source(base::texture_coordinate_uvw, 0)\n'
                    '    );\n'
                    '} in material(\n'
                    '    surface: material_surface(\n'
                    '        scattering: df::diffuse_reflection_bsdf(tint: tc.tint * tint_mul, roughness: 0.4)\n'
                    '    ),\n'
                    '    geometry: material_geometry(cutout_opacity: to.mono)\n'
                    ');\n'
                )

            # 2) CustomThresholdCutout: mono_luminance (180/255 -> ~0.46..0.71) + live arg_block opacity_threshold toggle (0.3 -> 0.85)
            thresh_opac = os.path.join(td, "thresh_half_opac.png")
            Image.new("RGBA", (64, 64), (180, 180, 180, 180)).save(thresh_opac)
            thresh_mdl = os.path.join(td, "CustomThresholdCutout.mdl")
            with open(thresh_mdl, "w", encoding="utf-8") as f:
                f.write(
                    'mdl 1.6;\n'
                    'import ::df::*;\n'
                    'import ::base::*;\n'
                    'import ::tex::*;\n'
                    'export material CustomThresholdCutout(\n'
                    '    uniform texture_2d op_tex = texture_2d("./thresh_half_opac.png", ::tex::gamma_linear),\n'
                    '    uniform float opacity_threshold = 0.3,\n'
                    '    uniform color base_col = color(0.02, 0.15, 0.95)\n'
                    ') = let {\n'
                    '    base::texture_return to = base::file_texture(\n'
                    '        texture: op_tex,\n'
                    '        uvw: base::coordinate_source(base::texture_coordinate_uvw, 0),\n'
                    '        mono_source: base::mono_luminance\n'
                    '    );\n'
                    '} in material(\n'
                    '    surface: material_surface(\n'
                    '        scattering: df::diffuse_reflection_bsdf(tint: base_col, roughness: 0.4)\n'
                    '    ),\n'
                    '    geometry: material_geometry(\n'
                    '        cutout_opacity: (to.mono >= opacity_threshold) ? 1.0f : 0.0f\n'
                    '    )\n'
                    ');\n'
                )

            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
            sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
            sun.CreateIntensityAttr(0.9)

            def _make_rect(name: str, x0: float, x1: float, y0: float, y1: float, z: float) -> Usd.Prim:
                m = UsdGeom.Mesh.Define(stage, f"/World/{name}")
                m.CreatePointsAttr([
                    Gf.Vec3f(x0, y0, z),
                    Gf.Vec3f(x1, y0, z),
                    Gf.Vec3f(x1, y1, z),
                    Gf.Vec3f(x0, y1, z),
                ])
                m.CreateNormalsAttr([Gf.Vec3f(0.0, 0.0, 1.0)] * 4)
                m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                m.CreateFaceVertexCountsAttr([4])
                m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
                st = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
                st.Set([Gf.Vec2f(0.0, 0.0), Gf.Vec2f(1.0, 0.0), Gf.Vec2f(1.0, 1.0), Gf.Vec2f(0.0, 1.0)])
                return m.GetPrim()

            bg_quad = _make_rect("RedBG", -4.0, 4.0, -3.0, 3.0, -1.0)
            _bind_mdl_material(stage, bg_quad, "/World/MatRedBG", "OmniPBR.mdl", "OmniPBR", {
                "diffuse_color_constant": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.95, 0.02, 0.02)),
            })

            leaf_quad = _make_rect("LeafQuad", -1.9, -0.3, -0.9, 0.9, 0.0)
            _bind_mdl_material(stage, leaf_quad, "/World/MatLeafFast", custom_mdl, "CustomLeafFast", {})

            thresh_quad = _make_rect("ThreshQuad", 0.3, 1.9, -0.9, 0.9, 0.0)
            _bind_mdl_material(stage, thresh_quad, "/World/MatThreshOpac", thresh_mdl, "CustomThresholdCutout", {
                "opacity_threshold": (Sdf.ValueTypeNames.Float, 0.3),
            })

            def _grab_rgba() -> np.ndarray:
                qimg = self._vp.grabFramebuffer().convertToFormat(self._vp.grabFramebuffer().Format.Format_RGBA8888)
                return np.frombuffer(
                    qimg.constBits(), dtype=np.uint8, count=qimg.width() * qimg.height() * 4
                ).reshape((qimg.height(), qimg.width(), 4)).copy()

            self._vp.makeCurrent()
            try:
                self._vp.resize(320, 240)
                self._app.processEvents()
                self._vp.set_stage(stage)
                self._vp.camera.yaw = 0.0
                self._vp.camera.pitch = 0.0
                self._vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
                self._vp.camera.distance = 16.0

                # Verify GL -> RTX keep_lod_for_rtx / >2M tris guard (+0 stage_rebuild_count)
                self._vp.set_render_engine("OpenGL")
                self._vp.renderer.auto_lod_enabled = True
                self._vp.keep_lod_for_rtx = True
                self._vp.renderer.last_dedup_stats = {"lod_applied": True, "unique_orig_tris": 2_500_000}
                rc_before = int(self._vp.renderer.stage_rebuild_count)
                self._vp.set_render_engine("RTX")
                self.assertEqual(
                    int(self._vp.renderer.stage_rebuild_count),
                    rc_before,
                    "GL->RTX with keep_lod_for_rtx / >2M tris must NOT trigger synchronous rebuild_from_stage",
                )
                self._vp.keep_lod_for_rtx = False
                self._vp.renderer.keep_lod_for_rtx = False

                pt = self._vp.pathtracer
                pt.max_samples = 16
                pt.rtx_enable_restir = True
                pt.rtx_enable_denoiser = False
                self._vp._cancel_gl_convergence()
                if hasattr(self._vp, "_pt_progressive_timer") and self._vp._pt_progressive_timer is not None:
                    self._vp._pt_progressive_timer.stop()

                # Adaptive spf=1 when last GPU frame > 50 ms even if rtx_samples_per_frame == 4
                pt.rtx_samples_per_frame = 4
                pt._last_gpu_ms = 65.0
                pt.reset_accumulation()
                self._vp.makeCurrent()
                self._vp.paintGL()
                GL.glFinish()
                if hasattr(self._vp, "_pt_progressive_timer") and self._vp._pt_progressive_timer is not None:
                    self._vp._pt_progressive_timer.stop()
                self.assertEqual(pt.sample_count, 1, "Adaptive spf must cap heavy/slow frame (>50ms) to 1 sample")
                pt.rtx_samples_per_frame = 1

                # Accumulate a few more clean samples for sharp cutout parity
                for _ in range(3):
                    self._vp.paintGL()
                GL.glFinish()
                if hasattr(self._vp, "_pt_progressive_timer") and self._vp._pt_progressive_timer is not None:
                    self._vp._pt_progressive_timer.stop()

                img1 = _grab_rgba()
                h, w, _ = img1.shape
                # Left half (LeafQuad x=80..128): cutout reveals RED background hole AND opaque half shows GREEN leaf
                left_roi = img1[h // 4 : (3 * h) // 4, w // 4 : (2 * w) // 5, :3]
                has_red_hole = int(np.sum((left_roi[:, :, 0] > 110) & (left_roi[:, :, 1] < 95))) > 50
                has_green_leaf = int(np.sum((left_roi[:, :, 1] > 110) & (left_roi[:, :, 0] < 60))) > 50
                self.assertTrue(
                    has_red_hole and has_green_leaf,
                    f"CustomLeafFast 2D cutout must show green leaf and red hole (min/max RGB={left_roi.min(axis=(0,1))}/{left_roi.max(axis=(0,1))})",
                )

                # Right half (ThreshQuad x=220..300): opacity_threshold=0.3 -> solid BLUE
                right_roi = img1[(3 * h) // 10 : (2 * h) // 5, (3 * w) // 5 : (7 * w) // 10, :3]
                self.assertGreater(
                    float(right_roi[:, :, 2].mean()),
                    float(right_roi[:, :, 0].mean()) + 20.0,
                    f"Expected CustomThresholdCutout (threshold=0.3) to look blue, got RGB mean {right_roi.mean(axis=(0,1))}",
                )

                # Update live arg_block opacity_threshold=0.85 WITHOUT PTX relink -> becomes cutout -> RED background!
                eng = pt._optix_engine
                self.assertIsNotNone(eng)
                omni_handle = None
                for batch in self._vp.renderer.batches:
                    mir = getattr(batch, "material_ir", None)
                    h_cand = str(getattr(mir, "mdl_compiled_handle", "") or getattr(batch, "mdl_compiled_handle", "") or "")
                    if h_cand and h_cand in eng._mdl_arg_param_sets and "opacity_threshold" in eng._mdl_arg_param_sets[h_cand]:
                        omni_handle = h_cand
                        break
                self.assertIsNotNone(omni_handle, f"Could not find CustomThresholdCutout handle in {list(eng._mdl_arg_param_sets.keys())}")
                updated = eng.update_mdl_material_params(omni_handle, {"opacity_threshold": 0.85})
                self.assertTrue(updated, "Expected live arg_block update for opacity_threshold=0.85")
                pt.reset_accumulation()
                self._vp.makeCurrent()
                for _ in range(3):
                    self._vp.paintGL()
                GL.glFinish()
                if hasattr(self._vp, "_pt_progressive_timer") and self._vp._pt_progressive_timer is not None:
                    self._vp._pt_progressive_timer.stop()

                img2 = _grab_rgba()
                right_roi2 = img2[(3 * h) // 10 : (2 * h) // 5, (3 * w) // 5 : (7 * w) // 10, :3]
                self.assertGreater(
                    float(right_roi2[:, :, 0].mean()),
                    float(right_roi2[:, :, 2].mean()) + 20.0,
                    f"Expected CustomThresholdCutout (threshold=0.85) to cut out to RED background, got RGB mean {right_roi2.mean(axis=(0,1))}",
                )
                self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)
            finally:
                self._vp.set_render_engine("OpenGL")
                self._vp.doneCurrent()

    def test_06_phase4_pointinstancer_multidraw_indirect_and_scope_visibility_parity(self) -> None:
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdLux.DistantLight.Define(stage, "/World/Sun").CreateIntensityAttr(3.0)

        scope = UsdGeom.Scope.Define(stage, "/World/Prototypes")
        UsdGeom.Imageable(scope).CreateVisibilityAttr(UsdGeom.Tokens.invisible)

        proto_paths = []
        for idx in range(8):
            m = UsdGeom.Mesh.Define(stage, f"/World/Prototypes/Leaf{idx}")
            s = 0.28 + 0.01 * idx
            m.CreatePointsAttr([
                Gf.Vec3f(-s, -s, 0.0),
                Gf.Vec3f(s, -s, 0.0),
                Gf.Vec3f(s, s, 0.0),
                Gf.Vec3f(-s, s, 0.0),
            ])
            m.CreateNormalsAttr([Gf.Vec3f(0.0, 0.0, 1.0)] * 4)
            m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            m.CreateFaceVertexCountsAttr([4])
            m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            st = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
            st.Set([Gf.Vec2f(0.0, 0.0), Gf.Vec2f(1.0, 0.0), Gf.Vec2f(1.0, 1.0), Gf.Vec2f(0.0, 1.0)])
            proto_paths.append(m.GetPath())

        hidden = UsdGeom.Mesh.Define(stage, "/World/Prototypes/HiddenProto")
        hidden.CreatePointsAttr([
            Gf.Vec3f(-0.3, -0.3, 0.0),
            Gf.Vec3f(0.3, -0.3, 0.0),
            Gf.Vec3f(0.3, 0.3, 0.0),
            Gf.Vec3f(-0.3, 0.3, 0.0),
        ])
        hidden.CreateFaceVertexCountsAttr([4])
        hidden.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        UsdGeom.Imageable(hidden).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        proto_paths.append(hidden.GetPath())

        pi = UsdGeom.PointInstancer.Define(stage, "/World/Scatter")
        pi.CreatePrototypesRel().SetTargets(proto_paths)
        proto_indices = [i % 9 for i in range(36)]
        positions = [
            Gf.Vec3f(-2.5 + (i % 6) * 1.0, -1.5 + (i // 6) * 0.6, 0.0)
            for i in range(36)
        ]
        pi.CreateProtoIndicesAttr(proto_indices)
        pi.CreatePositionsAttr(positions)

        self._vp.makeCurrent()
        try:
            self._vp.resize(320, 240)
            self._app.processEvents()
            self._vp.set_render_engine("OpenGL")
            self._vp.renderer.screen_size_culling_min_px = 0.0
            self._vp.camera.yaw = 0.0
            self._vp.camera.pitch = 0.0
            self._vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
            self._vp.camera.distance = 18.0

            # Check Python vs C++ visibility parity on invisible Scope prototypes
            orig_cpp = bool(self._vp.renderer.use_cpp_usd_extract)
            try:
                self._vp.renderer.use_cpp_usd_extract = False
                self._vp.set_stage(stage)
                py_batches = [b for b in self._vp.renderer.batches if getattr(b, "instance_matrices", None) is not None]
                self.assertEqual(len(py_batches), 8, f"Python extractor should keep 8 visible protos under invisible Scope, got {len(py_batches)}")
                self.assertFalse(any("HiddenProto" in str(b.prim_path) for b in py_batches))

                if orig_cpp:
                    self._vp.renderer.use_cpp_usd_extract = True
                    self._vp.renderer.rebuild_from_stage(stage, 0.0)
                    cpp_batches = [b for b in self._vp.renderer.batches if getattr(b, "instance_matrices", None) is not None]
                    self.assertEqual(len(cpp_batches), len(py_batches))
                    self.assertFalse(any("HiddenProto" in str(b.prim_path) for b in cpp_batches))
            finally:
                self._vp.renderer.use_cpp_usd_extract = orig_cpp

            # Render OpenGL and verify bucketed MultiDrawIndirect collapse (>= 4 protos -> 1 MDI draw)
            self._vp.makeCurrent()
            self._vp.paintGL()
            GL.glFinish()
            stats = dict(self._vp.renderer.last_draw_call_stats or {})
            self.assertGreaterEqual(int(stats.get("inst_mega_opaque_mdi_calls", 0)), 1, f"Expected inst_mega MDI draw, got {stats}")
            self.assertGreaterEqual(len(self._vp.renderer._inst_mega_buckets), 1)
            self.assertLessEqual(int(stats.get("total_gbuf_draw_calls", 99)), 4, f"Expected collapsed gbuf draws, got {stats}")

            qimg = self._vp.grabFramebuffer().convertToFormat(self._vp.grabFramebuffer().Format.Format_RGBA8888)
            arr = np.frombuffer(
                qimg.constBits(), dtype=np.uint8, count=qimg.width() * qimg.height() * 4
            ).reshape((qimg.height(), qimg.width(), 4)).copy()
            self.assertGreater(float(arr[:, :, :3].max()), 40.0)

            self._vp.renderer.release_lookdev_vram()
            self.assertEqual(len(self._vp.renderer._inst_mega_buckets), 0)
            self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)
        finally:
            self._vp.doneCurrent()

    def test_07_benchmark_300_proto_3000_inst_mdl_cutout_hdr_dome(self) -> None:
        if not is_optix_interop_available():
            self.skipTest("OptiX interop unavailable")
        if _NATIVE is None or not getattr(_NATIVE, "has_mdl_sdk", lambda: False)():
            self.skipTest("MDL SDK unavailable")

        import OpenImageIO as oiio

        with tempfile.TemporaryDirectory() as td:
            png_paths = []
            col_pngs = []
            cut_pngs = []
            # 12 distinct PNG pairs + 12 diffuse PNGs baked & shared across 30 MDL materials -> 300 protos -> 3,000 instances
            cut_arr = np.zeros((64, 64), dtype=np.uint8)
            cut_arr[16:, :] = 255
            for i in range(12):
                cp = os.path.join(td, f"leaf_col_{i:02d}.png")
                op = os.path.join(td, f"leaf_cut_{i:02d}.png")
                Image.new("RGBA", (64, 64), (40 + i * 15, 170 - i * 5, 65 + i * 8, 255)).save(cp)
                Image.fromarray(cut_arr, mode="L").save(op)
                col_pngs.append(cp)
                cut_pngs.append(op)
                png_paths.extend([cp, op])

            custom_mdl = os.path.join(td, "BenchLeafSurface.mdl")
            with open(custom_mdl, "w", encoding="utf-8") as f:
                f.write(
                    'mdl 1.6;\n'
                    'import ::df::*;\n'
                    'import ::base::*;\n'
                    'import ::tex::*;\n'
                    'export material BenchLeafSurface(\n'
                    '    uniform texture_2d leaf_col = texture_2d("./leaf_col_00.png", ::tex::gamma_srgb),\n'
                    '    uniform texture_2d leaf_cut = texture_2d("./leaf_cut_00.png", ::tex::gamma_linear)\n'
                    ') = let {\n'
                    '    base::texture_return tc = base::file_texture(\n'
                    '        texture: leaf_col,\n'
                    '        uvw: base::coordinate_source(base::texture_coordinate_uvw, 0)\n'
                    '    );\n'
                    '    base::texture_return to = base::file_texture(\n'
                    '        texture: leaf_cut,\n'
                    '        uvw: base::coordinate_source(base::texture_coordinate_uvw, 0)\n'
                    '    );\n'
                    '} in material(\n'
                    '    surface: material_surface(\n'
                    '        scattering: df::diffuse_reflection_bsdf(tint: tc.tint, roughness: 0.45)\n'
                    '    ),\n'
                    '    geometry: material_geometry(cutout_opacity: to.mono)\n'
                    ');\n'
                )

            exr_path = os.path.join(td, "bench_dome_2k.exr")
            h_exr, w_exr = 1024, 2048
            rng = np.random.default_rng(7)
            hdr = rng.uniform(0.08, 0.30, size=(h_exr, w_exr, 3)).astype(np.float32)
            hdr[h_exr // 3 - 8 : h_exr // 3 + 8, w_exr // 2 - 8 : w_exr // 2 + 8] = np.array([18.0, 15.0, 12.0], dtype=np.float32)
            out = oiio.ImageOutput.create(exr_path)
            spec = oiio.ImageSpec(w_exr, h_exr, 3, oiio.FLOAT)
            spec.attribute("compression", "none")
            out.open(exr_path, spec)
            out.write_image(hdr)
            out.close()

            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
            dome = UsdLux.DomeLight.Define(stage, "/World/EnvDome")
            dome.CreateTextureFileAttr(Sdf.AssetPath(exr_path))
            dome.CreateIntensityAttr(1.0)

            scope = UsdGeom.Scope.Define(stage, "/World/Prototypes")
            UsdGeom.Imageable(scope).CreateVisibilityAttr(UsdGeom.Tokens.invisible)

            mat_prims = []
            for m_idx in range(30):
                mat_path = f"/World/Looks/Mat_{m_idx:02d}"
                mat = UsdShade.Material.Define(stage, mat_path)
                sh = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
                ti = m_idx % 12
                if m_idx < 10:
                    sh.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
                    sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
                    sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(col_pngs[ti]))
                elif m_idx < 20:
                    sh.SetSourceAsset(Sdf.AssetPath("OmniPBR_Opacity.mdl"), "mdl")
                    sh.SetSourceAssetSubIdentifier("OmniPBR_Opacity", "mdl")
                    sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(col_pngs[ti]))
                    sh.CreateInput("opacity_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(cut_pngs[ti]))
                    sh.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True)
                    sh.CreateInput("enable_opacity_texture", Sdf.ValueTypeNames.Bool).Set(True)
                    sh.CreateInput("opacity_threshold", Sdf.ValueTypeNames.Float).Set(0.45)
                else:
                    sh.SetSourceAsset(Sdf.AssetPath(custom_mdl), "mdl")
                    sh.SetSourceAssetSubIdentifier("BenchLeafSurface", "mdl")
                    sh.CreateInput("leaf_col", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(col_pngs[ti]))
                    sh.CreateInput("leaf_cut", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(cut_pngs[ti]))
                mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
                mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
                mat_prims.append(mat)

            proto_paths = []
            for p_idx in range(300):
                mp = UsdGeom.Mesh.Define(stage, f"/World/Prototypes/Leaf_{p_idx:03d}")
                s = 0.16 + 0.0002 * p_idx
                mp.CreatePointsAttr([
                    Gf.Vec3f(-s, -s, 0.0),
                    Gf.Vec3f(s, -s, 0.0),
                    Gf.Vec3f(s, s, 0.0),
                    Gf.Vec3f(-s, s, 0.0),
                ])
                mp.CreateNormalsAttr([Gf.Vec3f(0.0, 0.0, 1.0)] * 4)
                mp.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                mp.CreateFaceVertexCountsAttr([4])
                mp.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
                st = UsdGeom.PrimvarsAPI(mp).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
                st.Set([Gf.Vec2f(0.0, 0.0), Gf.Vec2f(1.0, 0.0), Gf.Vec2f(1.0, 1.0), Gf.Vec2f(0.0, 1.0)])
                UsdShade.MaterialBindingAPI.Apply(mp.GetPrim()).Bind(mat_prims[p_idx % 30])
                proto_paths.append(mp.GetPath())

            n_inst = 3000
            pi = UsdGeom.PointInstancer.Define(stage, "/World/ForestScatter")
            pi.CreatePrototypesRel().SetTargets(proto_paths)
            pi.CreateProtoIndicesAttr([i % 300 for i in range(n_inst)])
            cols = 60
            pi.CreatePositionsAttr([
                Gf.Vec3f(-12.0 + (i % cols) * 0.4, -5.0 + (i // cols) * 0.2, -0.001 * (i % 50))
                for i in range(n_inst)
            ])

            self._vp.makeCurrent()
            try:
                self._vp.resize(1920, 1080)
                self._app.processEvents()
                self._vp.set_render_engine("OpenGL")
                self._vp.keep_lod_for_rtx = True
                self._vp.renderer.screen_size_culling_min_px = 0.0

                self._vp.set_stage(stage)
                self._vp.camera.yaw = 0.0
                self._vp.camera.pitch = 0.0
                self._vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
                self._vp.camera.distance = 36.0
                self._vp.makeCurrent()
                t_gl0 = time.perf_counter()
                self._vp.paintGL()
                GL.glFinish()
                gl_ms = (time.perf_counter() - t_gl0) * 1000.0

                stats = dict(self._vp.renderer.last_draw_call_stats or {})
                mdi_calls = int(stats.get("inst_mega_opaque_mdi_calls", 0)) + int(stats.get("inst_mega_cutout_mdi_calls", 0))
                self.assertGreaterEqual(mdi_calls, 1, f"Expected MultiDrawIndirect on 300 protos, got {stats}")
                self.assertLess(int(stats.get("total_gbuf_draw_calls", 999)), 40, f"Expected <40 total gbuf draws on 300 protos, got {stats}")

                TextureManager.wait_pending_dds_sidecars(timeout=20.0)
                missing_dds = [p for p in png_paths if not os.path.isfile(TextureManager.get_sidecar_dds_path(p))]
                self.assertEqual(missing_dds, [], f"Missing DDS sidecars: {missing_dds[:4]}")

                rc_before = int(self._vp.renderer.stage_rebuild_count)
                t_sw0 = time.perf_counter()
                self._vp.set_render_engine("RTX")
                switch_ms = (time.perf_counter() - t_sw0) * 1000.0
                self.assertEqual(int(self._vp.renderer.stage_rebuild_count), rc_before, "GL->RTX switch triggered rebuild!")

                pt = self._vp.pathtracer
                pt.max_samples = 16
                pt.rtx_enable_restir = True
                pt.rtx_denoiser_mode = "auto"
                pt.rtx_enable_denoiser = True
                self._vp._cancel_gl_convergence()
                if hasattr(self._vp, "_pt_progressive_timer") and self._vp._pt_progressive_timer is not None:
                    self._vp._pt_progressive_timer.stop()
                pt.reset_accumulation()

                self._vp.makeCurrent()
                t_f1 = time.perf_counter()
                self._vp.paintGL()
                GL.glFinish()
                f1_ms = (time.perf_counter() - t_f1) * 1000.0
                if hasattr(self._vp, "_pt_progressive_timer") and self._vp._pt_progressive_timer is not None:
                    self._vp._pt_progressive_timer.stop()

                steady_times = []
                for _ in range(4):
                    t_fn = time.perf_counter()
                    self._vp.paintGL()
                    GL.glFinish()
                    steady_times.append((time.perf_counter() - t_fn) * 1000.0)
                    if hasattr(self._vp, "_pt_progressive_timer") and self._vp._pt_progressive_timer is not None:
                        self._vp._pt_progressive_timer.stop()
                steady_med_ms = float(np.median(steady_times))
                free_vram, total_vram = get_cuda_mem_info()
                print(
                    f"[BENCH 300p x 3000i 1080p HDR] GL={gl_ms:.1f}ms draws={stats.get('total_gbuf_draw_calls')} "
                    f"(MDI={mdi_calls}) | switch={switch_ms:.1f}ms | RTX f1={f1_ms:.1f}ms "
                    f"steady_med={steady_med_ms:.1f}ms | CUDA free={free_vram/(1024**2):.0f}MB/{total_vram/(1024**2):.0f}MB"
                )
                self.assertGreater(free_vram, 0)
                self.assertLess(steady_med_ms, 150.0, f"Expected RTX steady median <150ms, got {steady_med_ms:.1f}ms")
                self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)
            finally:
                self._vp.keep_lod_for_rtx = False
                self._vp.set_render_engine("OpenGL")
                self._vp.resize(320, 240)
                self._app.processEvents()
                self._vp.doneCurrent()


if __name__ == "__main__":
    unittest.main()
