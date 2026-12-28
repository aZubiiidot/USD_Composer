"""Package 5A regression tests: DDS cap stale/re-bake parity, RTX VRAM VIEWPORT_MAX_DIM cap, and RTX Show menu parity."""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from usd_composer.core.preferences import PreferencesManager, apply_runtime_preferences
from usd_composer.renderer import usd_composer_native as _NATIVE
from usd_composer.renderer.optix_interop import is_optix_interop_available
from usd_composer.renderer.rtx_optix_engine import estimate_rtx_vram_requirement
from usd_composer.renderer.textures import TextureManager


def _clean_env() -> dict:
    env = os.environ.copy()
    parts = [
        p
        for p in env.get("PATH", "").split(os.pathsep)
        if "houdini" not in p.lower() and "side effects" not in p.lower()
    ]
    env["PATH"] = os.pathsep.join(parts)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONPATH"] = ""
    env["OCIO"] = ""
    env["USD_COMPOSER_SUPPRESS_SAVE_PROMPT"] = "1"
    return env


_RTX_SHOW_PARITY_CHILD = r"""
import gc
import os
import tempfile
import numpy as np
from PIL import Image
from OpenGL import GL
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, UsdSkel

from usd_composer.renderer import usd_composer_native as _NATIVE
from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

app = QApplication.instance() or QApplication([])

def _grab_rgb(vp: GLViewportWidget) -> np.ndarray:
    img = vp.grabFramebuffer().convertToFormat(QImage.Format_RGB888)
    w, h = img.width(), img.height()
    bpl = img.bytesPerLine()
    raw = np.frombuffer(img.constBits(), dtype=np.uint8).reshape(h, bpl)
    return raw[:, : w * 3].reshape(h, w, 3).astype(np.float32).copy()

with tempfile.TemporaryDirectory() as tmpdir:
    # Build high-contrast red/cyan checkerboard PNG so textured vs untextured is unambiguous.
    tex_path = os.path.join(tmpdir, "checker_rgba.png")
    chk = np.zeros((256, 256, 4), dtype=np.uint8)
    yy, xx = np.mgrid[0:256, 0:256]
    cells = ((xx // 32) + (yy // 32)) % 2
    chk[cells == 0] = [235, 35, 35, 255]
    chk[cells == 1] = [25, 210, 235, 255]
    Image.fromarray(chk, mode="RGBA").save(tex_path)

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    quad = UsdGeom.Mesh.Define(stage, "/World/TexturedQuad")
    quad.CreatePointsAttr([(-1.2, -1.2, 0.0), (1.2, -1.2, 0.0), (1.2, 1.2, 0.0), (-1.2, 1.2, 0.0)])
    quad.CreateNormalsAttr([(0.0, 0.0, 1.0)] * 4)
    quad.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    quad.CreateFaceVertexCountsAttr([4])
    quad.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    st_pv = UsdGeom.PrimvarsAPI(quad).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st_pv.Set([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])

    mat = UsdShade.Material.Define(stage, "/World/Mat")
    pbr = UsdShade.Shader.Define(stage, "/World/Mat/PBR")
    pbr.CreateIdAttr("UsdPreviewSurface")
    # Constant mid-gray fallback when Textures=False vs vibrant red/cyan checkerboard when Textures=True.
    tex_sh = UsdShade.Shader.Define(stage, "/World/Mat/DiffTex")
    tex_sh.CreateIdAttr("UsdUVTexture")
    tex_sh.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(tex_path))
    tex_sh.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    st_rdr = UsdShade.Shader.Define(stage, "/World/Mat/ST")
    st_rdr.CreateIdAttr("UsdPrimvarReader_float2")
    st_rdr.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex_sh.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_rdr.ConnectableAPI(), "result")
    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex_sh.ConnectableAPI(), "rgb")
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.7)
    pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(quad.GetPrim()).Bind(mat)

    skel_root = UsdSkel.Root.Define(stage, "/World/SkelRoot")
    skel = UsdSkel.Skeleton.Define(stage, "/World/SkelRoot/Skel")
    skel.CreateJointsAttr(["Root", "Root/Tip"])
    skel.CreateBindTransformsAttr([Gf.Matrix4d(1.0), Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 0.8, 0.0))])
    skel.CreateRestTransformsAttr([Gf.Matrix4d(1.0), Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 0.8, 0.0))])

    key = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
    key.CreateIntensityAttr(4.0)
    UsdGeom.XformCommonAPI(key).SetRotate(Gf.Vec3f(-25.0, 15.0, 0.0))
    dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
    dome.CreateColorAttr(Gf.Vec3f(0.15, 0.25, 0.45))
    dome.CreateIntensityAttr(1.0)

    vp = GLViewportWidget()
    vp.resize(256, 256)
    vp.show()
    app.processEvents()

    try:
        vp.makeCurrent()
        vp.set_stage(stage)
        vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
        vp.camera.distance = 3.0
        vp.camera.yaw = 0.0
        vp.camera.pitch = 0.0
        vp.set_render_engine("RTX")

        pt = vp.pathtracer

        def _render_rtx_frames(n: int = 3):
            for _ in range(n):
                vp.makeCurrent()
                vp.paintGL()
                app.processEvents()

        _render_rtx_frames(2)
        optix = getattr(pt, "_optix_engine", None)
        assert optix is not None and optix._initialized, "OptiX engine must be initialized in RTX mode"

        # 1) Textured render (show_textures=True, show_meshes=True)
        vp._show_menu_checks["Textures"].setChecked(True)
        vp._show_menu_checks["Meshes"].setChecked(True)
        vp._show_menu_checks["Lights"].setChecked(False)
        vp.show_grid = False
        vp.renderer.show_bboxes = False
        vp.renderer.show_skeletons = False
        _render_rtx_frames(4)
        img_tex = _grab_rgb(vp)
        assert np.isfinite(img_tex).all(), "Textured RTX output contains non-finite values"
        c_tex = img_tex[72:184, 72:184, :]
        assert float(c_tex.std()) > 15.0, f"Expected checkerboard texture variance in RTX, got {c_tex.std():.2f}"

        # 2) Toggle show_textures=False via Show menu -> must reset sample_count & render flat scalar material
        vp._show_menu_checks["Textures"].setChecked(False)
        assert pt.sample_count == 0, f"Expected Textures toggle to reset accumulation, got {pt.sample_count}"
        _render_rtx_frames(3)
        img_notex = _grab_rgb(vp)
        assert np.isfinite(img_notex).all(), "Textureless RTX output contains non-finite values"
        c_notex = img_notex[72:184, 72:184, :]
        diff_tex = float(np.abs(c_tex - c_notex).mean())
        assert diff_tex > 15.0, f"Expected measurable difference with show_textures=False, got {diff_tex:.2f}"
        assert float(c_notex.std()) < float(c_tex.std()) * 0.45, (
            f"Expected uniform scalar surface without textures: tex_std={c_tex.std():.2f}, notex_std={c_notex.std():.2f}"
        )
        vp._show_menu_checks["Textures"].setChecked(True)

        # 3) Toggle show_meshes=False -> mesh disappears (zero ray hits & uniform background)
        vp._show_menu_checks["Meshes"].setChecked(False)
        assert pt.sample_count == 0, f"Expected Meshes toggle to reset accumulation, got {pt.sample_count}"
        _render_rtx_frames(3)
        img_nomesh = _grab_rgb(vp)
        assert np.isfinite(img_nomesh).all(), "Meshes-off RTX output contains non-finite values"
        GL.glBindTexture(GL.GL_TEXTURE_2D, int(pt._tex_gbuf[0]))
        gw = int(GL.glGetTexLevelParameteriv(GL.GL_TEXTURE_2D, 0, GL.GL_TEXTURE_WIDTH))
        gh = int(GL.glGetTexLevelParameteriv(GL.GL_TEXTURE_2D, 0, GL.GL_TEXTURE_HEIGHT))
        gbuf_nm = np.frombuffer(GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32).reshape(gh, gw, 4)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        assert float(gbuf_nm[..., 3].max()) < 0.0, f"Expected zero OptiX hits when Meshes=False, max hit_t={gbuf_nm[..., 3].max()}"
        diff_mesh = float(np.abs(c_tex - img_nomesh[72:184, 72:184, :]).mean())
        assert diff_mesh > 20.0, f"Expected mesh to disappear with show_meshes=False, diff={diff_mesh:.2f}"
        assert float(img_nomesh[72:184, 72:184, :].std()) < 4.0, (
            f"Expected uniform background where mesh was hidden, got std={img_nomesh[72:184, 72:184, :].std():.2f}"
        )
        vp._show_menu_checks["Meshes"].setChecked(True)
        vp._show_menu_checks["Lights"].setChecked(True)

        # 4) Toggle show_dome_background -> resets pathtracer sample_count
        _render_rtx_frames(2)
        assert pt.sample_count > 0
        vp._show_menu_checks["Dome Light As Background"].setChecked(True)
        assert pt.sample_count == 0, f"Expected Dome BG toggle to reset accumulation, got {pt.sample_count}"
        vp._show_menu_checks["Dome Light As Background"].setChecked(False)
        assert pt.sample_count == 0

        # 5) Overlays in RTX paintGL: Grid + Bounding Boxes + Skeletons + Selection Highlight (0 GL error)
        vp.show_grid = True
        vp._show_menu_checks["Bounding Boxes"].setChecked(True)
        vp._show_menu_checks["Skeletons"].setChecked(True)
        vp._show_menu_checks["Lights"].setChecked(False)  # Skeletons must still draw when Lights=False
        vp.selected_prim_paths = ["/World/TexturedQuad"]
        vp.selected_prim_path = "/World/TexturedQuad"

        vp.makeCurrent()
        while int(GL.glGetError()) != GL.GL_NO_ERROR:
            pass
        vp.paintGL()
        err = int(GL.glGetError())
        assert err == int(GL.GL_NO_ERROR), f"Expected GL_NO_ERROR with RTX Grid/BBox/Skeleton overlays, got 0x{err:X}"

        # 6) Direct MDL PTX disable_textures check via viewport stage render (when MDL SDK is compiled)
        if _NATIVE is not None and hasattr(_NATIVE, "has_mdl_sdk") and _NATIVE.has_mdl_sdk():
            mdl_file = os.path.join(tmpdir, "checker_mat.mdl")
            with open(mdl_file, "w", encoding="utf-8") as mf:
                mf.write(
                    'mdl 1.6;\n'
                    'import ::df::*;\n'
                    'import ::base::*;\n'
                    'import ::tex::*;\n'
                    'export material mdl_chk(\n'
                    '    uniform texture_2d tex = texture_2d("./checker_rgba.png", ::tex::gamma_srgb)\n'
                    ') = let {\n'
                    '    base::texture_return tr = base::file_texture(\n'
                    '        texture: tex,\n'
                    '        uvw: base::coordinate_source(base::texture_coordinate_uvw, 0)\n'
                    '    );\n'
                    '} in material(\n'
                    '    surface: material_surface(\n'
                    '        scattering: df::diffuse_reflection_bsdf(tint: tr.tint, roughness: 0.5)\n'
                    '    )\n'
                    ');\n'
                )
            st_m = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(st_m, UsdGeom.Tokens.y)
            UsdGeom.SetStageMetersPerUnit(st_m, 1.0)
            q_m = UsdGeom.Mesh.Define(st_m, "/World/MdlQuad")
            q_m.CreatePointsAttr([(-1.2, -1.2, 0.0), (1.2, -1.2, 0.0), (1.2, 1.2, 0.0), (-1.2, 1.2, 0.0)])
            q_m.CreateNormalsAttr([(0.0, 0.0, 1.0)] * 4)
            q_m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            q_m.CreateFaceVertexCountsAttr([4])
            q_m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            st_pv2 = UsdGeom.PrimvarsAPI(q_m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
            st_pv2.Set([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
            m_prim = UsdShade.Material.Define(st_m, "/World/MdlMat")
            sh_m = UsdShade.Shader.Define(st_m, "/World/MdlMat/MDL")
            sh_m.SetSourceAsset(Sdf.AssetPath(mdl_file), "mdl")
            sh_m.SetSourceAssetSubIdentifier("mdl_chk", "mdl")
            sh_m.CreateOutput("out", Sdf.ValueTypeNames.Token)
            m_prim.CreateSurfaceOutput("mdl").ConnectToSource(sh_m.ConnectableAPI(), "out")
            UsdShade.MaterialBindingAPI.Apply(q_m.GetPrim()).Bind(m_prim)
            key2 = UsdLux.DistantLight.Define(st_m, "/World/KeyLight")
            key2.CreateIntensityAttr(4.0)
            UsdGeom.XformCommonAPI(key2).SetRotate(Gf.Vec3f(-25.0, 15.0, 0.0))

            vp.set_stage(st_m)
            vp.show_grid = False
            vp._show_menu_checks["Bounding Boxes"].setChecked(False)
            vp._show_menu_checks["Skeletons"].setChecked(False)

            vp._show_menu_checks["Textures"].setChecked(True)
            _render_rtx_frames(3)
            img_mdl_on = _grab_rgb(vp)[72:184, 72:184, :]

            vp._show_menu_checks["Textures"].setChecked(False)
            assert pt.sample_count == 0
            _render_rtx_frames(3)
            img_mdl_off = _grab_rgb(vp)[72:184, 72:184, :]

            assert np.isfinite(img_mdl_on).all() and np.isfinite(img_mdl_off).all()
            diff_mdl = float(np.abs(img_mdl_on - img_mdl_off).mean())
            assert diff_mdl > 15.0, f"Expected MDL show_textures toggle to change render: diff={diff_mdl:.2f}"
            assert float(img_mdl_off.std()) < float(img_mdl_on.std()) * 0.45, (
                f"Expected flat untextured MDL when Textures=False: on_std={img_mdl_on.std():.2f}, off_std={img_mdl_off.std():.2f}"
            )

        print("RTX_SHOW_PARITY_OK")
    finally:
        vp.cleanup_gl()
        vp.close()
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        del vp
        gc.collect()
"""


class TestPackage5ATexResAndRtxShow(unittest.TestCase):
    def test_01_sidecar_dds_resolution_cap_rebake_and_cache_hit(self) -> None:
        if _NATIVE is None or not hasattr(_NATIVE, "dds_probe_header") or not hasattr(_NATIVE, "dds_encode_to_file"):
            self.skipTest("Native DDS codec unavailable")

        old_cap = TextureManager.VIEWPORT_MAX_DIM
        old_dds = TextureManager.DDS_SIDECAR_MAX_DIM
        old_auto = TextureManager.AUTO_GENERATE_DDS_SIDECARS
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                src_png = os.path.join(tmpdir, "test_4k.png")
                img_arr = np.zeros((4096, 4096, 3), dtype=np.uint8)
                img_arr[:2048, :2048] = [210, 60, 40]
                img_arr[2048:, 2048:] = [40, 140, 220]
                Image.fromarray(img_arr, mode="RGB").save(src_png)

                TextureManager.AUTO_GENERATE_DDS_SIDECARS = True

                # 1) Bake at 1024 cap
                TextureManager.DDS_SIDECAR_MAX_DIM = 1024
                TextureManager.VIEWPORT_MAX_DIM = 1024
                TextureManager.invalidate_resolution_caches()
                dds_1k = TextureManager.resolve_or_bake_sidecar_dds(src_png, role="color", is_srgb=False)
                self.assertIsNotNone(dds_1k)
                hdr1 = _NATIVE.dds_probe_header(dds_1k)
                self.assertTrue(hdr1.get("valid"))
                self.assertEqual((int(hdr1["width"]), int(hdr1["height"])), (1024, 1024))
                self.assertTrue(TextureManager.is_dds_fresh_for_cap(dds_1k, src_png, allowed_dxgi=(98, 99)))

                # Cache hit at unchanged cap (must not re-decode)
                with mock.patch.object(TextureManager, "_decode_image_for_dds", side_effect=AssertionError("Unexpected re-bake")):
                    dds_1k_hit = TextureManager.resolve_or_bake_sidecar_dds(src_png, role="color", is_srgb=False)
                    self.assertEqual(dds_1k_hit, dds_1k)

                # 2) Raise cap to 2048 -> stale + re-bake to 2048
                TextureManager.DDS_SIDECAR_MAX_DIM = 2048
                TextureManager.VIEWPORT_MAX_DIM = 2048
                TextureManager.invalidate_resolution_caches()
                self.assertIsNone(TextureManager.is_dds_fresh_for_cap(dds_1k, src_png, allowed_dxgi=(98, 99)))
                self.assertEqual(TextureManager.probe_image_info(src_png)[:2], (4096, 4096))

                dds_2k = TextureManager.resolve_or_bake_sidecar_dds(src_png, role="color", is_srgb=False)
                hdr2 = _NATIVE.dds_probe_header(dds_2k)
                self.assertEqual((int(hdr2["width"]), int(hdr2["height"])), (2048, 2048))

                # Fast perf guard at 2048: existing 2048 sidecar must NOT probe source image dimensions
                with mock.patch.object(TextureManager, "_probe_source_dimensions", side_effect=AssertionError("Should skip source probe")):
                    self.assertTrue(TextureManager.is_dds_fresh_for_cap(dds_2k, src_png, allowed_dxgi=(98, 99)))

                # 3) Raise cap to 4096 -> stale + re-bake to 4096 + cache hit
                TextureManager.DDS_SIDECAR_MAX_DIM = 4096
                TextureManager.VIEWPORT_MAX_DIM = 4096
                TextureManager.invalidate_resolution_caches()
                self.assertIsNone(TextureManager.is_dds_fresh_for_cap(dds_2k, src_png, allowed_dxgi=(98, 99)))
                dds_4k = TextureManager.resolve_or_bake_sidecar_dds(src_png, role="color", is_srgb=False)
                hdr4 = _NATIVE.dds_probe_header(dds_4k)
                self.assertEqual((int(hdr4["width"]), int(hdr4["height"])), (4096, 4096))

                with mock.patch.object(TextureManager, "_decode_image_for_dds", side_effect=AssertionError("Unexpected 4K re-bake")):
                    self.assertEqual(TextureManager.resolve_or_bake_sidecar_dds(src_png, role="color", is_srgb=False), dds_4k)

                # 4) Native (0) mode invalidates smaller 2048 sidecar via apply_runtime_preferences
                TextureManager.DDS_SIDECAR_MAX_DIM = 2048
                TextureManager.VIEWPORT_MAX_DIM = 2048
                TextureManager.invalidate_resolution_caches()
                _NATIVE.dds_encode_to_file(
                    dds_2k,
                    np.full((2048, 2048, 4), 128, dtype=np.uint8),
                    "bc7",
                    False,
                    True,
                )
                prefs = PreferencesManager.get_instance()
                old_pref_dds = prefs.get("viewport.dds_sidecar_max_dim", 2048)
                try:
                    prefs.set("viewport.dds_sidecar_max_dim", "Native", save_now=False)
                    apply_runtime_preferences(prefs)
                    self.assertEqual(TextureManager.DDS_SIDECAR_MAX_DIM, 0)
                    self.assertIsNone(TextureManager.is_dds_fresh_for_cap(dds_2k, src_png, allowed_dxgi=(98, 99)))
                finally:
                    prefs.set("viewport.dds_sidecar_max_dim", old_pref_dds, save_now=False)
                    apply_runtime_preferences(prefs)
        finally:
            TextureManager.VIEWPORT_MAX_DIM = old_cap
            TextureManager.DDS_SIDECAR_MAX_DIM = old_dds
            TextureManager.AUTO_GENERATE_DDS_SIDECARS = old_auto
            TextureManager.invalidate_resolution_caches()

    def test_02_estimate_rtx_vram_requirement_honors_viewport_max_dim(self) -> None:
        class _DummyBatch:
            purpose = "render"
            vertices = np.zeros((3, 3), dtype=np.float32)
            normal_tex_path = None
            roughness_tex_path = None
            metallic_tex_path = None
            opacity_tex_path = None
            emission_tex_path = None
            orm_tex_path = None
            enable_orm_texture = False

            def __init__(self, idx: int):
                self.diffuse_tex_path = f"C:/fake_tex_{idx}.png"

        class _DummyRenderer:
            batches = [_DummyBatch(i) for i in range(10)]
            active_purposes = {"default", "render"}
            last_dedup_stats = {"unique_orig_tris": 1000}
            _last_vp_size = (1280, 720)

        old_cap = TextureManager.VIEWPORT_MAX_DIM
        try:
            # Ample 8 GB VRAM: tex_res_cap must follow VIEWPORT_MAX_DIM (1024 / 2048 / 4096) and stay consistent with est_bytes.
            with mock.patch("usd_composer.renderer.rtx_optix_engine.get_cuda_mem_info", return_value=(8 * 1024**3, 8 * 1024**3)):
                ests = {}
                for cap in (1024, 2048, 4096):
                    TextureManager.VIEWPORT_MAX_DIM = cap
                    est = estimate_rtx_vram_requirement(_DummyRenderer(), viewport_size=(1280, 720), force_guard=False)
                    self.assertFalse(est["guard"], f"Unexpected guard for 10 textures @ cap={cap}: {est}")
                    self.assertEqual(est["tex_res_cap"], cap)
                    ests[cap] = est

                # Verify tex_cap_est used for est_bytes matches returned tex_res_cap (not hardcoded 2048).
                delta_est = ests[4096]["est_bytes"] - ests[2048]["est_bytes"]
                expected_delta = int(10 * (4096 * 4096 - 2048 * 2048) * 1.34)
                self.assertAlmostEqual(delta_est, expected_delta, delta=256)

            # Tight VRAM pressure: 250 textures under 1.5 GB free must auto-downscale even if VIEWPORT_MAX_DIM is 4096.
            class _DenseRenderer(_DummyRenderer):
                batches = [_DummyBatch(i) for i in range(250)]

            TextureManager.VIEWPORT_MAX_DIM = 4096
            with mock.patch("usd_composer.renderer.rtx_optix_engine.get_cuda_mem_info", return_value=(1_500 * 1024**2, 8 * 1024**3)):
                est_tight = estimate_rtx_vram_requirement(_DenseRenderer(), viewport_size=(1920, 1080), force_guard=False)
                self.assertTrue(est_tight["guard"])
                self.assertLessEqual(est_tight["tex_res_cap"], 512)
        finally:
            TextureManager.VIEWPORT_MAX_DIM = old_cap

    def test_03_rtx_show_menu_toggles_and_overlays_live(self) -> None:
        if not is_optix_interop_available():
            self.skipTest("OptiX interop unavailable")

        proc = subprocess.run(
            [sys.executable, "-s", "-B", "-X", "faulthandler", "-c", _RTX_SHOW_PARITY_CHILD],
            cwd=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
            env=_clean_env(),
            capture_output=True,
            text=True,
            timeout=150,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"RTX Show parity child failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("RTX_SHOW_PARITY_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
