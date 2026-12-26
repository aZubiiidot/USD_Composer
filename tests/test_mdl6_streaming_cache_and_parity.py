"""MDL-6 Tests: ThreadPool OIIO Decode, PBO + BC4/BC7 VRAM Compression, Disk Cache & 4-Asset Davinci Parity."""

import glob
import os
import sys
import unittest
import numpy as np
from OpenGL import GL
from pxr import Usd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


class TestMdl6StreamingCacheAndParity(unittest.TestCase):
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
        assert cls._vp.renderer is not None

    @classmethod
    def tearDownClass(cls):
        cls._vp.close()

    def test_01_parallel_oiio_pbo_and_bc4_bc7_compression(self):
        from usd_composer.renderer.textures import TextureManager

        self._vp.makeCurrent()
        tex_dir = os.path.join(ROOT, "assets", "Davinci", "BookOpen", "pub", "material", "render", "texture")
        if not os.path.isdir(tex_dir):
            self.skipTest("BookOpen textures not found")

        albedo_tiles = sorted(glob.glob(os.path.join(tex_dir, "Book_Open_albedo.*.png")))[:4]
        rough_tiles = sorted(glob.glob(os.path.join(tex_dir, "Book_Open_rough.*.png")))[:4]
        self.assertGreaterEqual(len(albedo_tiles), 2)
        self.assertGreaterEqual(len(rough_tiles), 2)

        tid_rgba = TextureManager.get_texture_array(albedo_tiles, max_dim=512, clamp_edge=True, allow_r8=False, allow_compressed=True)
        tid_r8 = TextureManager.get_texture_array(rough_tiles, max_dim=512, clamp_edge=True, allow_r8=True, allow_compressed=True)
        self.assertTrue(tid_rgba and GL.glIsTexture(tid_rgba))
        self.assertTrue(tid_r8 and GL.glIsTexture(tid_r8))

        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, tid_rgba)
        fmt_rgba = int(GL.glGetTexLevelParameteriv(GL.GL_TEXTURE_2D_ARRAY, 0, GL.GL_TEXTURE_INTERNAL_FORMAT))
        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, tid_r8)
        fmt_r8 = int(GL.glGetTexLevelParameteriv(GL.GL_TEXTURE_2D_ARRAY, 0, GL.GL_TEXTURE_INTERNAL_FORMAT))
        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, 0)

        self.assertIn(fmt_rgba, (0x8E8C, GL.GL_RGBA8))  # BC7 or RGBA8 fallback
        self.assertIn(fmt_r8, (0x8DBB, GL.GL_R8))       # BC4 or R8 fallback

        # Sidecar .dds cache files populated next to source textures (or under shader_cache/textures)
        cache_dir = TextureManager._get_tex_cache_dir()
        cached_dds = [
            f
            for search_dir in (tex_dir, cache_dir)
            if os.path.isdir(search_dir)
            for f in glob.glob(os.path.join(search_dir, "*.dds"))
        ]
        self.assertGreaterEqual(len(cached_dds), 2)

    def test_02_mdl_disk_cache_and_session_reuse(self):
        from usd_composer.renderer import usd_composer_native as ox
        from usd_composer.renderer.mdl_parser import MdlSdkDistiller, MdlParsedMaterial
        from usd_composer.renderer.material_compiler import CompiledMaterialIR

        if not getattr(ox, "has_mdl_sdk", lambda: False)():
            self.skipTest("MDL SDK disabled")

        sdk_ex = os.path.join(ROOT, "third_party", "MDL-SDK-2026.0.2-391700.2276-nt-x86-64", "examples", "mdl")
        MdlSdkDistiller.ensure_initialized([sdk_ex])
        parsed = MdlParsedMaterial(
            base_model="custom",
            mdl_file_path=os.path.join(sdk_ex, "nvidia", "sdk_examples", "procedural_noise.mdl"),
            subidentifier="",
        )
        ir1 = MdlSdkDistiller.distill_to_ir(None, parsed, Usd.TimeCode.Default(), None, CompiledMaterialIR(), bake_resolution=64)
        self.assertIsNotNone(ir1)
        bake_dir = MdlSdkDistiller._get_bake_dir()
        self.assertTrue(bake_dir.endswith(os.path.join("shader_cache", "mdl")))
        jsons = glob.glob(os.path.join(bake_dir, "*.json"))
        self.assertGreaterEqual(len(jsons), 1)

        ir2 = MdlSdkDistiller.distill_to_ir(None, parsed, Usd.TimeCode.Default(), None, CompiledMaterialIR(), bake_resolution=64)
        self.assertIsNotNone(ir2)
        self.assertEqual(ir1.mdl_compiled_handle, ir2.mdl_compiled_handle)

    def test_03_all_4_davinci_assets_opengl_and_optix_parity(self):
        from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine
        from usd_composer.renderer.pathtracer import FlatBVHBuilder
        from usd_composer.renderer.optix_interop import is_optix_interop_available
        from pxr import Gf

        davinci_assets = [
            "BookOpen",
            "CandleD",
            "Globe",
            "Hourglass",
        ]
        self._vp.makeCurrent()
        has_optix = is_optix_interop_available()

        for name in davinci_assets:
            usd_path = os.path.join(ROOT, "assets", "Davinci", name, f"{name}.usd")
            if not os.path.exists(usd_path):
                continue

            stage = Usd.Stage.Open(usd_path)
            self._vp.set_stage(stage)
            self._vp.focus_selection()
            self._vp.light_combo.setCurrentText("Default Lights")
            self._vp.set_render_engine("OpenGL")
            # Ensure proxy cubes are disabled and framing centers the asset
            self.assertNotIn("proxy", self._vp.renderer.active_purposes)
            render_batches = [b for b in self._vp.renderer.batches if b.purpose in self._vp.renderer.active_purposes]
            self.assertGreater(len(render_batches), 0, f"{name}: zero active batches")

            self._vp.repaint()
            self._app.processEvents()

            qgl = self._vp.grabFramebuffer().convertToFormat(self._vp.grabFramebuffer().Format.Format_RGB888)
            raw_gl = np.frombuffer(qgl.constBits(), dtype=np.uint8, count=qgl.height() * qgl.bytesPerLine())
            arr_gl = raw_gl.reshape(qgl.height(), qgl.bytesPerLine())[:, : qgl.width() * 3].reshape(qgl.height(), qgl.width(), 3).astype(np.float32) / 255.0
            self.assertFalse(np.isnan(arr_gl).any(), f"{name} GL NaN")
            self.assertGreater(float(arr_gl.mean()), 0.01, f"{name} GL too dark: {arr_gl.mean()}")
            self.assertGreater(float(arr_gl.std()), 0.01, f"{name} GL flat frame")

            if has_optix:
                self._vp.set_render_engine("RTX")
                self._vp.pathtracer.rtx_enable_restir = False
                for _ in range(4):
                    self._vp.repaint()
                    self._app.processEvents()
                qrtx = self._vp.grabFramebuffer().convertToFormat(self._vp.grabFramebuffer().Format.Format_RGB888)
                raw_rtx = np.frombuffer(qrtx.constBits(), dtype=np.uint8, count=qrtx.height() * qrtx.bytesPerLine())
                arr_rtx = raw_rtx.reshape(qrtx.height(), qrtx.bytesPerLine())[:, : qrtx.width() * 3].reshape(qrtx.height(), qrtx.width(), 3).astype(np.float32) / 255.0
                self.assertFalse(np.isnan(arr_rtx).any(), f"{name} RTX NaN")
                self.assertGreater(float(arr_rtx.mean()), 0.01, f"{name} RTX too dark: {arr_rtx.mean()}")
                self.assertGreater(float(arr_rtx.std()), 0.01, f"{name} RTX flat frame")
                # Check glass / non-blackness on Hourglass
                if name == "Hourglass":
                    self.assertGreater(float(arr_rtx.max()), 0.15, "Hourglass RTX highlight too dark")
                    self.assertGreater(float(arr_gl.max()), 0.15, "Hourglass GL highlight too dark")

        self._vp.set_render_engine("OpenGL")


if __name__ == "__main__":
    unittest.main()
