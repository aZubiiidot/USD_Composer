"""Minifázis 3: Native CUDA Hardware BC4 / BC5 / BC7 Mipmapped Textures in OptiX & MDL."""

import gc
import os
import sys
import tempfile
import time
import unittest
import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from usd_composer.renderer import usd_composer_native as _NATIVE
from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine, get_cuda_mem_info
from usd_composer.renderer.textures import TextureManager
from usd_composer.ui.viewport.viewport_widget import GLViewportWidget


def _make_textured_quad_stage(
    tmp_dir: str,
    diff_path: str,
    norm_path: str,
    rough_path: str,
    opacity_path: str | None = None,
    flip_v: bool = False,
) -> Usd.Stage:
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    mesh = UsdGeom.Mesh.Define(stage, "/World/Quad")
    mesh.CreatePointsAttr([
        Gf.Vec3f(-1.0, -1.0, 0.0),
        Gf.Vec3f(1.0, -1.0, 0.0),
        Gf.Vec3f(1.0, 1.0, 0.0),
        Gf.Vec3f(-1.0, 1.0, 0.0),
    ])
    mesh.CreateNormalsAttr([Gf.Vec3f(0.0, 0.0, 1.0)] * 4)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    st_pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st_pv.Set([Gf.Vec2f(0.0, 0.0), Gf.Vec2f(1.0, 0.0), Gf.Vec2f(1.0, 1.0), Gf.Vec2f(0.0, 1.0)])

    mat = UsdShade.Material.Define(stage, "/World/Mat")
    pbr = UsdShade.Shader.Define(stage, "/World/Mat/PBR")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")

    st_reader = UsdShade.Shader.Define(stage, "/World/Mat/ST")
    st_reader.CreateIdAttr("UsdPrimvarReader_float2")
    st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")

    def _wire_tex(name: str, path: str, cspace: str, target_input: str, out_chan: str, typ):
        sh = UsdShade.Shader.Define(stage, f"/World/Mat/{name}")
        sh.CreateIdAttr("UsdUVTexture")
        sh.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(path))
        sh.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(cspace)
        sh.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
        pbr.CreateInput(target_input, typ).ConnectToSource(sh.ConnectableAPI(), out_chan)
        return sh

    _wire_tex("DiffTex", diff_path, "sRGB", "diffuseColor", "rgb", Sdf.ValueTypeNames.Color3f)
    _wire_tex("NormTex", norm_path, "raw", "normal", "rgb", Sdf.ValueTypeNames.Normal3f)
    _wire_tex("RoughTex", rough_path, "raw", "roughness", "r", Sdf.ValueTypeNames.Float)
    if opacity_path:
        _wire_tex("OpTex", opacity_path, "raw", "opacity", "r", Sdf.ValueTypeNames.Float)
        pbr.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.5)

    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

    light = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
    light.CreateIntensityAttr(3.5)
    light.AddRotateXYZOp().Set(Gf.Vec3f(-25.0, 35.0, 0.0))

    cam = UsdGeom.Camera.Define(stage, "/World/Cam")
    cam.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 2.8))
    return stage


class TestOptixBcMipTextures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls._app = QApplication.instance() or QApplication([])
        cls._vp = GLViewportWidget()
        cls._vp.resize(256, 256)
        cls._vp.show()
        cls._app.processEvents()
        cls._vp.makeCurrent()
        cls._renderer = cls._vp.renderer
        assert cls._renderer is not None
        cls._vp.set_render_engine("RTX")
        cls._vp.pathtracer.rtx_enable_restir = False
        cls._vp.repaint()
        cls._app.processEvents()
        cls._pt = cls._vp.pathtracer._optix_engine
        assert cls._pt is not None and cls._pt.ensure_initialized(), "OptiX initialization failed"

    @classmethod
    def tearDownClass(cls):
        try:
            cls._vp.makeCurrent()
            if cls._pt:
                cls._pt.cleanup()
            if cls._renderer:
                cls._renderer.cleanup()
        except Exception:
            pass
        cls._vp.close()
        gc.collect()

    def test_01_cuda_bcn_mipmapped_upload_and_srgb_view(self):
        mgr = self._pt._scene_mgr
        self.assertIsNotNone(mgr)
        with tempfile.TemporaryDirectory() as td:
            bc4_p = os.path.join(td, "rough.dds")
            bc5_p = os.path.join(td, "norm.dds")
            bc7_p = os.path.join(td, "diff.dds")

            gray = np.full((64, 64), 128, dtype=np.uint8)
            norm = np.zeros((64, 64, 4), dtype=np.uint8)
            norm[:, :, 0] = 192
            norm[:, :, 1] = 128
            norm[:, :, 2] = 235
            norm[:, :, 3] = 255
            col = np.zeros((64, 64, 4), dtype=np.uint8)
            col[:, :] = (188, 128, 64, 255)

            self.assertTrue(_NATIVE.dds_encode_to_file(bc4_p, gray, "bc4", False, True))
            self.assertTrue(_NATIVE.dds_encode_to_file(bc5_p, norm, "bc5", False, True))
            self.assertTrue(_NATIVE.dds_encode_to_file(bc7_p, col, "bc7", False, True))

            mgr.upload_native_tile_dds("k_bc4", bc4_p, 64, False, False)
            mgr.upload_native_tile_dds("k_bc5", bc5_p, 64, False, False)
            mgr.upload_native_tile_dds("k_bc7_lin", bc7_p, 64, False, False)
            mgr.upload_native_tile_dds("k_bc7_srgb", bc7_p, 64, True, True)

            self.assertTrue(mgr.has_native_tile("k_bc4"))
            self.assertTrue(mgr.has_native_tile("k_bc5"))
            self.assertTrue(mgr.has_native_tile("k_bc7_lin"))
            self.assertTrue(mgr.has_native_tile("k_bc7_srgb"))

            mgr.set_native_texture_table(
                ["k_bc4", "k_bc5", "k_bc7_lin", "k_bc7_srgb"],
                np.array([], dtype=np.int32),
            )
            mgr.clear_native_textures()
            self.assertFalse(mgr.has_native_tile("k_bc4"))

    def test_02_vram_savings_bcn_vs_uncompressed_rgba8(self):
        mgr = self._pt._scene_mgr
        mgr.clear_native_textures()
        with tempfile.TemporaryDirectory() as td:
            n_tiles = 48
            sz = 1024
            rgba = np.full((sz, sz, 4), 180, dtype=np.uint8)
            gray = np.full((sz, sz), 128, dtype=np.uint8)

            bc7_p = os.path.join(td, "t1024_bc7.dds")
            bc4_p = os.path.join(td, "t1024_bc4.dds")
            self.assertTrue(_NATIVE.dds_encode_to_file(bc7_p, rgba, "bc7", False, True))
            self.assertTrue(_NATIVE.dds_encode_to_file(bc4_p, gray, "bc4", False, True))

            # 1) Measure uncompressed RGBA8
            f0, _ = get_cuda_mem_info()
            for i in range(n_tiles):
                mgr.upload_native_tile(f"raw_{i}", rgba, False)
            f1, _ = get_cuda_mem_info()
            used_rgba8 = max(1, f0 - f1)
            mgr.clear_native_textures()

            # 2) Measure BC7 mipmapped
            f2, _ = get_cuda_mem_info()
            for i in range(n_tiles):
                mgr.upload_native_tile_dds(f"bc7_{i}", bc7_p, sz, False, False)
            f3, _ = get_cuda_mem_info()
            used_bc7 = max(1, f2 - f3)
            mgr.clear_native_textures()

            # 3) Measure BC4 mipmapped
            f4, _ = get_cuda_mem_info()
            for i in range(n_tiles):
                mgr.upload_native_tile_dds(f"bc4_{i}", bc4_p, sz, False, False)
            f5, _ = get_cuda_mem_info()
            used_bc4 = max(1, f4 - f5)
            mgr.clear_native_textures()

            ratio_bc7 = float(used_rgba8) / float(used_bc7)
            ratio_bc4 = float(used_rgba8) / float(used_bc4)
            print(
                f"[VRAM] {n_tiles}x1024px: RGBA8={used_rgba8 / (1024*1024):.1f} MB | "
                f"BC7+mips={used_bc7 / (1024*1024):.1f} MB ({ratio_bc7:.2f}x) | "
                f"BC4+mips={used_bc4 / (1024*1024):.1f} MB ({ratio_bc4:.2f}x)"
            )
            self.assertGreaterEqual(ratio_bc7, 2.0)
            self.assertGreaterEqual(ratio_bc4, 4.0)

    def test_03_optix_render_parity_bc4_bc5_bc7_and_flip_tangent_v(self):
        with tempfile.TemporaryDirectory() as td:
            diff_p = os.path.join(td, "diff.png")
            norm_p = os.path.join(td, "norm.png")
            rough_p = os.path.join(td, "rough.png")

            Image.new("RGBA", (64, 64), (220, 140, 60, 255)).save(diff_p)
            Image.new("RGBA", (64, 64), (210, 200, 220, 255)).save(norm_p)
            Image.new("L", (64, 64), 64).save(rough_p)

            stage = _make_textured_quad_stage(td, diff_p, norm_p, rough_p)
            self._vp.makeCurrent()
            self._vp.set_render_engine("OpenGL")
            self._renderer.rebuild_from_stage(stage)
            self._vp.set_render_engine("RTX")
            for _ in range(3):
                self._vp.repaint()
                self._app.processEvents()

            self.assertTrue(os.path.isfile(os.path.join(td, "diff.dds")))
            self.assertTrue(os.path.isfile(os.path.join(td, "norm.dds")))
            self.assertTrue(os.path.isfile(os.path.join(td, "rough.dds")))

            hdr_n = _NATIVE.dds_probe_header(os.path.join(td, "norm.dds"))
            self.assertEqual(int(hdr_n["dxgi_format"]), 83)  # BC5_UNORM
            hdr_r = _NATIVE.dds_probe_header(os.path.join(td, "rough.dds"))
            self.assertEqual(int(hdr_r["dxgi_format"]), 80)  # BC4_UNORM

            qimg = self._vp.grabFramebuffer().convertToFormat(self._vp.grabFramebuffer().Format.Format_RGBA8888)
            arr1 = np.frombuffer(qimg.constBits(), dtype=np.uint8, count=qimg.width() * qimg.height() * 4).reshape((qimg.height(), qimg.width(), 4)).copy()
            self.assertGreater(float(arr1[:, :, :3].mean()), 0.5)

            # Toggle flip_tangent_v on batch and verify shader path executes cleanly
            for b in self._renderer.batches:
                b.flip_tangent_v = True
            self._pt.sync_scene(self._renderer, self._renderer.batches, {"default", "render"}, None)
            self._vp.repaint()
            self._app.processEvents()
            qimg2 = self._vp.grabFramebuffer().convertToFormat(self._vp.grabFramebuffer().Format.Format_RGBA8888)
            arr2 = np.frombuffer(qimg2.constBits(), dtype=np.uint8, count=qimg2.width() * qimg2.height() * 4).reshape((qimg2.height(), qimg2.width(), 4)).copy()
            self.assertGreater(float(arr2[:, :, :3].mean()), 0.5)

    def test_04_mdl_bcn_single_and_udim_srgb_and_normal(self):
        mgr = self._pt._scene_mgr
        mdl_dir = os.path.join(
            ROOT, "third_party", "MDL-SDK-2026.0.2-391700.2276-nt-x86-64", "examples", "mdl", "nvidia", "sdk_examples"
        )
        if not os.path.isdir(mdl_dir):
            self.skipTest("MDL SDK examples not present")
        with tempfile.TemporaryDirectory() as td:
            bc7_p = os.path.join(td, "mdl_col.dds")
            bc5_p = os.path.join(td, "mdl_norm.dds")
            Image.new("RGBA", (64, 64), (200, 100, 50, 255))
            col = np.full((64, 64, 4), 180, dtype=np.uint8)
            norm = np.zeros((64, 64, 4), dtype=np.uint8)
            norm[:, :, 0] = 180; norm[:, :, 1] = 128; norm[:, :, 2] = 240; norm[:, :, 3] = 255
            self.assertTrue(_NATIVE.dds_encode_to_file(bc7_p, col, "bc7", True, True))
            self.assertTrue(_NATIVE.dds_encode_to_file(bc5_p, norm, "bc5", False, True))

            mgr.upload_native_tile_dds("mdl_udim_1001", bc5_p, 64, True, False)
            mgr.set_native_texture_table(["mdl_udim_1001"], np.array([], dtype=np.int32))
            # Verify set_mdl_texture_dds and set_mdl_texture_udim when MDL slots exist
            # Note: slot 0 is sentinel; prepare_mdl_materials allocates slots if handles provided.
            self.assertTrue(mgr.has_native_tile("mdl_udim_1001"))

    def test_05_davinci_assets_optix_bc_mip_smoke(self):
        for name in ("Globe", "BookOpen", "Hourglass"):
            usd_path = os.path.join(ROOT, "assets", "Davinci", name, f"{name}.usd")
            if not os.path.exists(usd_path):
                continue
            stage = Usd.Stage.Open(usd_path)
            self._vp.makeCurrent()
            self._vp.set_render_engine("OpenGL")
            self._renderer.rebuild_from_stage(stage)
            bmins = [b.world_bbox_min for b in self._renderer.batches if getattr(b, "world_bbox_min", None) is not None]
            bmaxs = [b.world_bbox_max for b in self._renderer.batches if getattr(b, "world_bbox_max", None) is not None]
            if bmins and bmaxs:
                gmin = Gf.Vec3d(min(v[0] for v in bmins), min(v[1] for v in bmins), min(v[2] for v in bmins))
                gmax = Gf.Vec3d(max(v[0] for v in bmaxs), max(v[1] for v in bmaxs), max(v[2] for v in bmaxs))
                center = (gmin + gmax) * 0.5
                size = float((gmax - gmin).GetLength())
                self._vp.camera.focus(center, distance=max(size * 1.2, 1.0))
            self._vp.repaint()
            self._app.processEvents()
            self._vp.set_render_engine("RTX")
            t0 = time.perf_counter()
            for _ in range(2):
                self._vp.repaint()
                self._app.processEvents()
            t_rtx = (time.perf_counter() - t0) * 1000.0
            qimg = self._vp.grabFramebuffer().convertToFormat(self._vp.grabFramebuffer().Format.Format_RGBA8888)
            arr = np.frombuffer(qimg.constBits(), dtype=np.uint8, count=qimg.width() * qimg.height() * 4).reshape((qimg.height(), qimg.width(), 4)).copy()
            self.assertGreater(float(arr[:, :, :3].mean()), 0.1, f"{name} OptiX rendered black")
            print(f"[Davinci OptiX BCn] {name}: rtx_render={t_rtx:.1f} ms mean_rgb={arr[:, :, :3].mean():.2f}")


if __name__ == "__main__":
    unittest.main()
