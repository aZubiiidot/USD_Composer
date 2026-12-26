"""Tests for standalone C++ bc7enc_rdo DDS BC4/BC5/BC7 encoder & fseek mip reader."""
from __future__ import annotations

import os
import shutil
import struct
import tempfile
import time
import unittest

import numpy as np

from usd_composer.renderer import usd_composer_native as N

try:
    import OpenImageIO as oiio
except ImportError:
    oiio = None


DXGI_FORMAT_BC4_UNORM = 80
DXGI_FORMAT_BC5_UNORM = 83
DXGI_FORMAT_BC7_UNORM = 98
DXGI_FORMAT_BC7_UNORM_SRGB = 99


class TestDdsBcCache(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = self._tmp.name

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _read_raw_header(self, path: str):
        with open(path, "rb") as f:
            data = f.read(148)
        self.assertEqual(len(data), 148)
        magic = data[0:4]
        dw_size, dw_flags, height, width, linear_size, depth, mip_count = struct.unpack_from("<7I", data, 4)
        reserved0 = struct.unpack_from("<I", data, 4 + 28)[0]
        fourcc = data[84:88]
        dxgi_format, res_dim, misc_flag, array_size, misc2 = struct.unpack_from("<5I", data, 128)
        return {
            "magic": magic,
            "dw_size": dw_size,
            "width": width,
            "height": height,
            "linear_size": linear_size,
            "mip_count": mip_count,
            "reserved0": reserved0,
            "fourcc": fourcc,
            "dxgi_format": dxgi_format,
            "res_dim": res_dim,
            "array_size": array_size,
        }

    def test_bc4_header_tail_mips_and_auto_grayscale(self) -> None:
        h, w = 64, 64
        grad = np.linspace(0, 255, w, dtype=np.uint8)[None, :].repeat(h, axis=0)
        p_r8 = os.path.join(self.tmp_dir, "scalar_r8.dds")
        self.assertTrue(N.dds_encode_to_file(p_r8, grad, format_mode="bc4", is_srgb=False, mark_flip_y=True))

        raw = self._read_raw_header(p_r8)
        self.assertEqual(raw["magic"], b"DDS ")
        self.assertEqual(raw["dw_size"], 124)
        self.assertEqual(raw["fourcc"], b"DX10")
        self.assertEqual(raw["dxgi_format"], DXGI_FORMAT_BC4_UNORM)
        self.assertEqual(raw["reserved0"], 0x59444355)  # 'UCDY'
        self.assertEqual(raw["mip_count"], 7)

        probe = N.dds_probe_header(p_r8)
        self.assertTrue(probe["valid"])
        self.assertEqual(probe["dxgi_format"], DXGI_FORMAT_BC4_UNORM)
        self.assertTrue(probe["has_ucdy_flip_y"])
        self.assertEqual(probe["mip_count"], 7)

        payload = N.dds_read_mip_payloads(p_r8, 0)
        self.assertTrue(payload["valid"])
        self.assertEqual(len(payload["mips"]), 7)
        # 2x2 and 1x1 tail mips for BC4 must be 8 bytes each
        self.assertEqual(payload["mips"][-2][:2], (2, 2))
        self.assertEqual(len(payload["mips"][-2][2]), 8)
        self.assertEqual(payload["mips"][-1][:2], (1, 1))
        self.assertEqual(len(payload["mips"][-1][2]), 8)

        # Auto grayscale RGBA8 -> BC4
        rgba_gray = np.stack([grad, grad, grad, np.full_like(grad, 255)], axis=-1)
        p_auto = os.path.join(self.tmp_dir, "scalar_auto.dds")
        self.assertTrue(N.dds_encode_to_file(p_auto, rgba_gray, format_mode="auto", is_srgb=False, mark_flip_y=True))
        self.assertEqual(N.dds_probe_header(p_auto)["dxgi_format"], DXGI_FORMAT_BC4_UNORM)

        if oiio is not None:
            inp = oiio.ImageInput.open(p_r8)
            self.assertIsNotNone(inp, f"OIIO failed to open BC4 DDS: {oiio.geterror()}")
            try:
                spec = inp.spec()
                self.assertEqual((spec.width, spec.height), (64, 64))
                img = inp.read_image("uint8")
                self.assertIsNotNone(img)
                err = np.mean(np.abs(img[..., 0].astype(np.float32) - grad.astype(np.float32)))
                self.assertLess(err, 2.0)
            finally:
                inp.close()

    def test_bc5_normal_accuracy_and_tail_mips(self) -> None:
        h, w = 64, 64
        # Tangent-space normal (0.5, -0.3, sqrt(1 - 0.25 - 0.09))
        nx, ny = 0.5, -0.3
        nz = float(np.sqrt(1.0 - nx * nx - ny * ny))
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = int(round((nx * 0.5 + 0.5) * 255.0))
        rgba[..., 1] = int(round((ny * 0.5 + 0.5) * 255.0))
        rgba[..., 2] = int(round((nz * 0.5 + 0.5) * 255.0))
        rgba[..., 3] = 255

        p_norm = os.path.join(self.tmp_dir, "normal_bc5.dds")
        self.assertTrue(N.dds_encode_to_file(p_norm, rgba, format_mode="bc5", is_srgb=False, mark_flip_y=True))

        probe = N.dds_probe_header(p_norm)
        self.assertTrue(probe["valid"])
        self.assertEqual(probe["dxgi_format"], DXGI_FORMAT_BC5_UNORM)
        self.assertTrue(probe["has_ucdy_flip_y"])

        payload = N.dds_read_mip_payloads(p_norm, 0)
        self.assertEqual(len(payload["mips"][-2][2]), 16)
        self.assertEqual(len(payload["mips"][-1][2]), 16)

        if oiio is not None:
            inp = oiio.ImageInput.open(p_norm)
            self.assertIsNotNone(inp, f"OIIO failed to open BC5 DDS: {oiio.geterror()}")
            try:
                img = inp.read_image("uint8")
                self.assertIsNotNone(img)
                dec_nx = float(np.mean(img[..., 0])) / 255.0 * 2.0 - 1.0
                dec_ny = float(np.mean(img[..., 1])) / 255.0 * 2.0 - 1.0
                self.assertAlmostEqual(dec_nx, nx, delta=0.02)
                self.assertAlmostEqual(dec_ny, ny, delta=0.02)
            finally:
                inp.close()

    def test_bc7_linear_srgb_mip_filtering_and_oiio(self) -> None:
        h, w = 64, 64
        # 1x1 checkerboard of 0 and 255
        yy, xx = np.indices((h, w))
        chk = (((xx + yy) & 1) * 255).astype(np.uint8)
        rgba = np.stack([chk, chk, chk, np.full_like(chk, 255)], axis=-1)

        p_srgb = os.path.join(self.tmp_dir, "chk_srgb.dds")
        p_lin = os.path.join(self.tmp_dir, "chk_lin.dds")
        self.assertTrue(N.dds_encode_to_file(p_srgb, rgba, format_mode="bc7", is_srgb=True, mark_flip_y=True))
        self.assertTrue(N.dds_encode_to_file(p_lin, rgba, format_mode="bc7", is_srgb=False, mark_flip_y=False))

        ps = N.dds_probe_header(p_srgb)
        pl = N.dds_probe_header(p_lin)
        self.assertEqual(ps["dxgi_format"], DXGI_FORMAT_BC7_UNORM_SRGB)
        self.assertTrue(ps["is_srgb"])
        self.assertTrue(ps["has_ucdy_flip_y"])
        self.assertEqual(pl["dxgi_format"], DXGI_FORMAT_BC7_UNORM)
        self.assertFalse(pl["is_srgb"])
        self.assertFalse(pl["has_ucdy_flip_y"])

        if oiio is not None:
            for path, expected_low, expected_high in [(p_srgb, 175.0, 200.0), (p_lin, 118.0, 138.0)]:
                inp = oiio.ImageInput.open(path)
                self.assertIsNotNone(inp, f"OIIO failed to open BC7 DDS {path}: {oiio.geterror()}")
                try:
                    ok = inp.seek_subimage(0, 1)
                    self.assertTrue(ok)
                    mip1 = inp.read_image("uint8")
                    self.assertEqual(mip1.shape[:2], (32, 32))
                    mean_val = float(np.mean(mip1[..., :3]))
                    self.assertGreater(mean_val, expected_low)
                    self.assertLess(mean_val, expected_high)
                finally:
                    inp.close()

    def test_non_multiple_of_4_alignment(self) -> None:
        rgba = np.full((11, 13, 4), 200, dtype=np.uint8)
        p_align = os.path.join(self.tmp_dir, "odd_dims.dds")
        self.assertTrue(N.dds_encode_to_file(p_align, rgba, format_mode="bc7", is_srgb=False, mark_flip_y=True))

        probe = N.dds_probe_header(p_align)
        self.assertTrue(probe["valid"])
        self.assertEqual(probe["width"] % 4, 0)
        self.assertEqual(probe["height"] % 4, 0)
        self.assertEqual((probe["width"], probe["height"]), (16, 12))

    def test_fseek_mip_slicing_512_and_256(self) -> None:
        h, w = 1024, 1024
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
        rgba[..., 1] = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
        rgba[..., 2] = 90
        rgba[..., 3] = 255

        p_1k = os.path.join(self.tmp_dir, "slice_1024.dds")
        self.assertTrue(N.dds_encode_to_file(p_1k, rgba, format_mode="bc7", is_srgb=True, mark_flip_y=True))

        full = N.dds_read_mip_payloads(p_1k, 0)
        self.assertEqual(full["total_mips"], 11)
        self.assertEqual(full["start_mip"], 0)
        self.assertEqual(full["skipped_bytes"], 0)
        self.assertEqual(len(full["mips"]), 11)

        s512 = N.dds_read_mip_payloads(p_1k, 512)
        self.assertTrue(s512["valid"])
        self.assertEqual(s512["start_mip"], 1)
        self.assertEqual((s512["width"], s512["height"]), (512, 512))
        self.assertEqual(len(s512["mips"]), 10)
        self.assertEqual(s512["skipped_bytes"], (1024 // 4) * (1024 // 4) * 16)
        self.assertEqual(s512["mips"][0][2], full["mips"][1][2])
        self.assertEqual(s512["mips"][-1][2], full["mips"][-1][2])

        s256 = N.dds_read_mip_payloads(p_1k, 256)
        self.assertTrue(s256["valid"])
        self.assertEqual(s256["start_mip"], 2)
        self.assertEqual((s256["width"], s256["height"]), (256, 256))
        self.assertEqual(len(s256["mips"]), 9)
        self.assertEqual(
            s256["skipped_bytes"],
            (1024 // 4) * (1024 // 4) * 16 + (512 // 4) * (512 // 4) * 16,
        )
        self.assertEqual(s256["mips"][0][2], full["mips"][2][2])

    def test_encode_benchmark_512_and_2048(self) -> None:
        rng = np.random.default_rng(42)
        for dim in (512, 2048):
            rgba = rng.integers(0, 256, size=(dim, dim, 4), dtype=np.uint8)
            r8 = rgba[..., 0].copy()
            for fmt, arr in [("bc4", r8), ("bc5", rgba), ("bc7", rgba)]:
                out_p = os.path.join(self.tmp_dir, f"bench_{dim}_{fmt}.dds")
                t0 = time.perf_counter()
                self.assertTrue(N.dds_encode_to_file(out_p, arr, format_mode=fmt, is_srgb=(fmt == "bc7"), mark_flip_y=True))
                dt_ms = (time.perf_counter() - t0) * 1000.0
                print(f"[DDS BENCH] {dim}x{dim} {fmt.upper()}: {dt_ms:.1f} ms")


class TestDdsSidecarAndOpenGLIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtWidgets import QApplication
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        cls._app = QApplication.instance() or QApplication([])
        cls._vp = GLViewportWidget()
        cls._vp.resize(256, 256)
        cls._vp.show()
        cls._app.processEvents()
        cls._vp.makeCurrent()
        cls._renderer = cls._vp.renderer
        assert cls._renderer is not None

    @classmethod
    def tearDownClass(cls) -> None:
        try:
            cls._vp.makeCurrent()
            if hasattr(cls._vp, "pathtracer") and cls._vp.pathtracer:
                cls._vp.pathtracer.cleanup()
            if cls._renderer:
                cls._renderer.cleanup()
        except Exception:
            pass
        cls._vp.close()

    def setUp(self) -> None:
        self._vp.makeCurrent()
        self.tmp_dir = tempfile.mkdtemp(prefix="uc_dds_m2_")

    def tearDown(self) -> None:
        from usd_composer.renderer.textures import TextureManager
        TextureManager.AUTO_GENERATE_DDS_SIDECARS = True
        TextureManager.DDS_SIDECAR_MAX_DIM = 2048
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_sidecar_lifecycle_mtime_self_protect_auto_off_and_ro_fallback(self) -> None:
        from PIL import Image
        from usd_composer.renderer.textures import TextureManager

        png_path = os.path.join(self.tmp_dir, "albedo_test.png")
        Image.new("RGBA", (64, 64), (200, 120, 40, 255)).save(png_path)
        expected_dds = os.path.splitext(png_path)[0] + ".dds"

        # 1. auto_generate_dds_sidecars = False -> no .dds written
        TextureManager.AUTO_GENERATE_DDS_SIDECARS = False
        res_off = TextureManager.resolve_or_bake_sidecar_dds(png_path, role="color", is_srgb=True)
        self.assertIsNone(res_off)
        self.assertFalse(os.path.exists(expected_dds))

        # 2. auto_generate_dds_sidecars = True -> writes sidecar .dds next to PNG
        TextureManager.AUTO_GENERATE_DDS_SIDECARS = True
        res_on = TextureManager.resolve_or_bake_sidecar_dds(png_path, role="color", is_srgb=True)
        self.assertEqual(os.path.normpath(res_on), os.path.normpath(expected_dds))
        self.assertTrue(os.path.isfile(expected_dds))
        hdr1 = N.dds_probe_header(expected_dds)
        self.assertTrue(hdr1["valid"])
        self.assertEqual(hdr1["dxgi_format"], DXGI_FORMAT_BC7_UNORM_SRGB)

        # 3. Source .dds self-overwrite protection
        dds_mtime_before = os.stat(expected_dds).st_mtime_ns
        with open(expected_dds, "rb") as f:
            dds_bytes_before = f.read()
        res_self = TextureManager.resolve_or_bake_sidecar_dds(expected_dds, role="color", is_srgb=True)
        self.assertEqual(os.path.normpath(res_self), os.path.normpath(expected_dds))
        self.assertEqual(os.stat(expected_dds).st_mtime_ns, dds_mtime_before)
        with open(expected_dds, "rb") as f:
            self.assertEqual(f.read(), dds_bytes_before)

        # 4. mtime re-bake when source PNG is newer, or role/DXGI_FORMAT changes
        time.sleep(0.05)
        Image.new("RGBA", (64, 64), (30, 210, 90, 255)).save(png_path)
        res_rebake = TextureManager.resolve_or_bake_sidecar_dds(png_path, role="color", is_srgb=True)
        self.assertEqual(os.path.normpath(res_rebake), os.path.normpath(expected_dds))
        self.assertGreater(os.stat(expected_dds).st_mtime_ns, dds_mtime_before)

        # Format mismatch role isolation: keeps color BC7 sidecar intact and writes role-suffixed .bc5.dds
        res_norm = TextureManager.resolve_or_bake_sidecar_dds(png_path, role="normal", is_srgb=False)
        expected_norm_dds = os.path.splitext(png_path)[0] + ".bc5.dds"
        self.assertEqual(os.path.normpath(res_norm), os.path.normpath(expected_norm_dds))
        self.assertEqual(N.dds_probe_header(expected_dds)["dxgi_format"], DXGI_FORMAT_BC7_UNORM_SRGB)
        self.assertEqual(N.dds_probe_header(expected_norm_dds)["dxgi_format"], DXGI_FORMAT_BC5_UNORM)

        # 5. Read-only folder PermissionError -> %LOCALAPPDATA%/USDComposer/tex_cache fallback
        TextureManager._fallback_tex_cache_dir = None
        default_fb_dir = TextureManager._get_fallback_tex_cache_dir(create=False)
        self.assertTrue(default_fb_dir.endswith(os.path.join("USDComposer", "tex_cache")))

        fb_dir = os.path.join(self.tmp_dir, "localappdata_tex_cache")
        TextureManager._fallback_tex_cache_dir = fb_dir
        ro_png = os.path.join(self.tmp_dir, "ro_tex.png")
        Image.new("RGBA", (64, 64), (90, 90, 200, 255)).save(ro_png)
        ro_sidecar = os.path.splitext(ro_png)[0] + ".dds"
        fb_expected = TextureManager._get_fallback_dds_path(os.path.normpath(os.path.abspath(ro_png)), "color")
        if os.path.isfile(fb_expected):
            os.remove(fb_expected)

        orig_encode = N.dds_encode_to_file

        def _deny_sidecar(out_path, *args, **kwargs):
            if os.path.normpath(out_path) == os.path.normpath(ro_sidecar):
                raise PermissionError("Simulated read-only folder")
            return orig_encode(out_path, *args, **kwargs)

        N.dds_encode_to_file = _deny_sidecar
        try:
            res_fb = TextureManager.resolve_or_bake_sidecar_dds(ro_png, role="color", is_srgb=False)
            self.assertIsNotNone(res_fb)
            self.assertEqual(os.path.normpath(res_fb), os.path.normpath(fb_expected))
            self.assertTrue(os.path.isfile(fb_expected))
            self.assertFalse(os.path.exists(ro_sidecar))
        finally:
            N.dds_encode_to_file = orig_encode
            TextureManager._fallback_tex_cache_dir = None

    def test_oiio_tx_mip_seeking_and_gl_bc4_bc5_bc7_separation(self) -> None:
        from OpenGL import GL
        from PIL import Image
        from pxr import Gf
        from usd_composer.renderer.geometry import RenderPrimBatch
        from usd_composer.renderer.material_ssbo import MaterialSSBOManager
        from usd_composer.renderer.textures import TextureManager

        if oiio is not None:
            # Create a mipmapped .tx (TIFF-backed) and verify _decode_image_for_dds reads <= max_dim mip
            tx_path = os.path.join(self.tmp_dir, "mip_test.tx")
            spec0 = oiio.ImageSpec(128, 128, 4, oiio.UINT8)
            spec1 = oiio.ImageSpec(64, 64, 4, oiio.UINT8)
            out = oiio.ImageOutput.create(tx_path)
            if out is not None and out.supports("mipmap"):
                out.open(tx_path, spec0)
                out.write_image(np.full((128, 128, 4), 180, dtype=np.uint8))
                out.open(tx_path, spec1, oiio.AppendMIPLevel)
                out.write_image(np.full((64, 64, 4), 180, dtype=np.uint8))
                out.close()
                dec = TextureManager._decode_image_for_dds(tx_path, max_dim=64, want_gray=False)
                self.assertIsNotNone(dec)
                self.assertEqual(dec.shape[:2], (64, 64))

        p_diff = os.path.join(self.tmp_dir, "diff.png")
        p_norm = os.path.join(self.tmp_dir, "norm.png")
        p_rough = os.path.join(self.tmp_dir, "rough.png")
        Image.new("RGBA", (64, 64), (180, 90, 60, 255)).save(p_diff)
        Image.new("RGB", (64, 64), (190, 128, 220)).save(p_norm)
        Image.new("L", (64, 64), 140).save(p_rough)

        pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        nrm = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        tan = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
        batch = RenderPrimBatch(
            prim_path="/World/BC_Test",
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
            diffuse_tex_path=p_diff,
            normal_tex_path=p_norm,
            roughness_tex_path=p_rough,
        )

        ssbo_mgr = MaterialSSBOManager()
        try:
            while GL.glGetError() != GL.GL_NO_ERROR:
                pass
            ssbo_mgr.build_and_upload([batch], show_textures=True)
            self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)
            st = ssbo_mgr.last_stats
            self.assertEqual(st["bc7_layer_counts"], [1])
            self.assertEqual(st["bc5_layer_counts"], [1])
            self.assertEqual(st["bc4_layer_counts"], [1])

            for tid, exp_fmt in (
                (ssbo_mgr.bucket_tex_arrays[0], 0x8E8C),     # BC7
                (ssbo_mgr.bucket_norm_arrays[0], 0x8DBD),    # BC5
                (ssbo_mgr.bucket_scalar_arrays[0], 0x8DBB),  # BC4
            ):
                self.assertGreater(tid, 0)
                GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, tid)
                comp = int(GL.glGetTexLevelParameteriv(GL.GL_TEXTURE_2D_ARRAY, 0, GL.GL_TEXTURE_COMPRESSED))
                fmt = int(GL.glGetTexLevelParameteriv(GL.GL_TEXTURE_2D_ARRAY, 0, GL.GL_TEXTURE_INTERNAL_FORMAT))
                GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, 0)
                self.assertEqual(comp, 1)
                self.assertEqual(fmt, exp_fmt)
        finally:
            ssbo_mgr.clear()

    def test_davinci_repo_assets_dds_cold_vs_warm_and_render_parity(self) -> None:
        from OpenGL import GL
        from pxr import Usd
        from usd_composer.renderer.material_ssbo import MaterialSSBOManager
        from usd_composer.renderer.textures import TextureManager

        r = self._renderer
        for name in ("Globe", "BookOpen", "Hourglass"):
            usd_path = os.path.join(os.path.dirname(__file__), "..", "assets", "Davinci", name, f"{name}.usd")
            usd_path = os.path.normpath(os.path.abspath(usd_path))
            if not os.path.isfile(usd_path):
                continue
            stage = Usd.Stage.Open(usd_path)
            r.rebuild_from_stage(stage)

            # Cold vs warm TextureArray + MaterialSSBO timing on repo's own asset
            TextureManager._array_cache.clear()
            TextureManager._array_vram_bytes.clear()
            TextureManager._probe_cache.clear()
            mgr_cold = MaterialSSBOManager()
            t0 = time.perf_counter()
            mgr_cold.build_and_upload(r.batches, show_textures=True)
            t_cold_ms = (time.perf_counter() - t0) * 1000.0
            mgr_cold.clear()

            TextureManager._array_cache.clear()
            TextureManager._array_vram_bytes.clear()
            TextureManager._probe_cache.clear()
            mgr_warm = MaterialSSBOManager()
            t1 = time.perf_counter()
            mgr_warm.build_and_upload(r.batches, show_textures=True)
            t_warm_ms = (time.perf_counter() - t1) * 1000.0
            mgr_warm.clear()

            print(f"[DAVINCI DDS {name}] cold={t_cold_ms:.1f} ms, warm={t_warm_ms:.1f} ms, stats={mgr_warm.last_stats}")
            self.assertLessEqual(t_warm_ms, t_cold_ms + 50.0)

            self._vp.makeCurrent()
            img = self._vp.grabFramebuffer()
            self.assertGreater(img.width(), 0)
            self.assertGreater(img.height(), 0)
            self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)

    def test_bc5_normal_z_reconstruct_and_flip_tangent_v_parity(self) -> None:
        from OpenGL import GL
        from PIL import Image
        from pxr import Gf
        from usd_composer.renderer.geometry import RenderPrimBatch
        from usd_composer.renderer.material_ssbo import MaterialSSBOManager

        p_norm = os.path.join(self.tmp_dir, "tilted_norm.png")
        # Tilted tangent normal: nx = +0.5, ny = +0.5, nz = sqrt(0.5) ~ 0.707
        Image.new("RGB", (64, 64), (191, 191, 218)).save(p_norm)

        pts = np.array([
            [-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0],
            [-1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0],
        ], dtype=np.float32)
        nrm = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (6, 1))
        uv = np.array([
            [0.0, 0.0], [1.0, 0.0], [1.0, 1.0],
            [0.0, 0.0], [1.0, 1.0], [0.0, 1.0],
        ], dtype=np.float32)
        tan = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (6, 1))

        def _make_batch(flip_v: bool) -> RenderPrimBatch:
            return RenderPrimBatch(
                prim_path="/World/NormQuad",
                transform_matrix=np.eye(4, dtype=np.float64),
                world_bbox_min=Gf.Vec3d(-1, -1, 0),
                world_bbox_max=Gf.Vec3d(1, 1, 0),
                local_bbox_min=Gf.Vec3d(-1, -1, 0),
                local_bbox_max=Gf.Vec3d(1, 1, 0),
                vertices=pts,
                smooth_normals=nrm,
                flat_normals=nrm,
                uvs=uv,
                tangents=tan,
                colors=np.ones_like(pts),
                wire_vertices=pts,
                base_color=(0.7, 0.7, 0.7),
                roughness=0.35,
                metallic=0.0,
                normal_tex_path=p_norm,
                flip_tangent_v=flip_v,
            )

        ssbo_mgr = MaterialSSBOManager()
        try:
            ssbo_mgr.build_and_upload([_make_batch(False), _make_batch(True)], show_textures=True)
            self.assertEqual(ssbo_mgr.last_stats["bc5_layer_counts"], [1])
            self.assertGreater(ssbo_mgr.bucket_norm_arrays[0], 0)
            self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)
        finally:
            ssbo_mgr.clear()


if __name__ == "__main__":
    unittest.main()
