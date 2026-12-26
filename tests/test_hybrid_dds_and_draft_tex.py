import os
import tempfile
import unittest

import numpy as np
from OpenGL import GL
from PIL import Image
from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
from PySide6.QtWidgets import QApplication

from usd_composer.renderer import usd_composer_native as _native
from usd_composer.renderer.textures import TextureManager


def _create_gl_context():
    app = QApplication.instance() or QApplication([])
    fmt = QSurfaceFormat()
    fmt.setVersion(4, 5)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    fmt.setRenderableType(QSurfaceFormat.OpenGL)
    ctx = QOpenGLContext()
    ctx.setFormat(fmt)
    assert ctx.create(), "Failed to create QOpenGLContext 4.5 Core"
    surf = QOffscreenSurface()
    surf.setFormat(fmt)
    surf.create()
    assert ctx.makeCurrent(surf), "Failed to make GL context current"
    return app, ctx, surf


class TestHybridDdsAndDraftTexture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app, cls._ctx, cls._surf = _create_gl_context()

    @classmethod
    def tearDownClass(cls):
        TextureManager.clear_context()
        cls._ctx.doneCurrent()

    def test_in_memory_bcn_encode_zero_disk_writes(self):
        rgba = np.zeros((128, 128, 4), dtype=np.uint8)
        rgba[:, :, 0] = 200
        rgba[:, :, 1] = 100
        rgba[:, :, 2] = 50
        rgba[:, :, 3] = 255
        mips_bc7 = _native.dds_encode_rgba_mips_to_bytes(rgba, format_mode="bc7", is_srgb=False)
        self.assertGreaterEqual(len(mips_bc7), 6)
        self.assertEqual((mips_bc7[0][0], mips_bc7[0][1]), (128, 128))
        self.assertEqual(len(mips_bc7[0][2]), (128 // 4) * (128 // 4) * 16)

        norm = np.zeros((64, 64, 4), dtype=np.uint8)
        norm[:, :, 0] = 128
        norm[:, :, 1] = 128
        norm[:, :, 2] = 255
        norm[:, :, 3] = 255
        mips_bc5 = _native.dds_encode_rgba_mips_to_bytes(norm, format_mode="bc5", is_srgb=False)
        self.assertEqual((mips_bc5[0][0], mips_bc5[0][1]), (64, 64))
        self.assertEqual(len(mips_bc5[0][2]), (64 // 4) * (64 // 4) * 16)

        gray = np.full((64, 64), 180, dtype=np.uint8)
        mips_bc4 = _native.dds_encode_rgba_mips_to_bytes(gray, format_mode="bc4", is_srgb=False)
        self.assertEqual((mips_bc4[0][0], mips_bc4[0][1]), (64, 64))
        self.assertEqual(len(mips_bc4[0][2]), (64 // 4) * (64 // 4) * 8)

    def test_hybrid_mixed_dim_dds_bucket_upload(self):
        old_auto = TextureManager.AUTO_GENERATE_DDS_SIDECARS
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                p_sq = os.path.join(tmpdir, "sq_512.png")
                p_npot1 = os.path.join(tmpdir, "npot_740x736.png")
                p_npot2 = os.path.join(tmpdir, "rect_1024x2048.png")

                Image.fromarray(np.full((512, 512, 4), 190, dtype=np.uint8), "RGBA").save(p_sq)
                Image.fromarray(np.full((736, 740, 4), 140, dtype=np.uint8), "RGBA").save(p_npot1)
                Image.fromarray(np.full((2048, 1024, 4), 90, dtype=np.uint8), "RGBA").save(p_npot2)

                # Pre-bake .dds sidecars for all 3 (simulating rt_010 where all .dds exist with mixed dims)
                TextureManager.AUTO_GENERATE_DDS_SIDECARS = True
                for p in (p_sq, p_npot1, p_npot2):
                    dds_p = TextureManager.resolve_or_bake_sidecar_dds(p, role="color", is_srgb=False)
                    self.assertIsNotNone(dds_p)
                    self.assertTrue(os.path.isfile(dds_p))

                files_before = set(os.listdir(tmpdir))
                TextureManager.AUTO_GENERATE_DDS_SIDECARS = False
                TextureManager.clear_context_arrays()

                while int(GL.glGetError()) != GL.GL_NO_ERROR:
                    pass
                tid = TextureManager.get_texture_array(
                    [p_sq, p_npot1, p_npot2],
                    max_dim=512,
                    role="color",
                    allow_compressed=True,
                    force_compressed=True,
                )
                self.assertIsNotNone(tid)
                self.assertGreater(int(tid), 0)
                self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)

                st = TextureManager.last_array_upload_stats
                self.assertTrue(st.get("dds_fast_path"))
                self.assertTrue(st.get("is_compressed"))
                self.assertEqual(st.get("dim"), 512)
                self.assertEqual(st.get("dds_hybrid_encoded_layers"), 2)

                GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, int(tid))
                comp = int(GL.glGetTexLevelParameteriv(GL.GL_TEXTURE_2D_ARRAY, 0, GL.GL_TEXTURE_COMPRESSED))
                GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, 0)
                self.assertEqual(comp, 1)

                # 0 new files written on disk
                self.assertEqual(set(os.listdir(tmpdir)), files_before)
        finally:
            TextureManager.AUTO_GENERATE_DDS_SIDECARS = old_auto

    def test_draft_get_texture_dds_and_rgba8_fallback(self):
        old_auto = TextureManager.AUTO_GENERATE_DDS_SIDECARS
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                p_dds_src = os.path.join(tmpdir, "albedo_2048.png")
                p_png_only = os.path.join(tmpdir, "no_dds_512.png")
                Image.fromarray(np.full((2048, 2048, 4), 210, dtype=np.uint8), "RGBA").save(p_dds_src)
                Image.fromarray(np.full((512, 512, 4), 120, dtype=np.uint8), "RGBA").save(p_png_only)

                # Bake .dds only for p_dds_src
                TextureManager.AUTO_GENERATE_DDS_SIDECARS = True
                dds_p = TextureManager.resolve_or_bake_sidecar_dds(p_dds_src, role="color", is_srgb=False)
                self.assertIsNotNone(dds_p)

                TextureManager.AUTO_GENERATE_DDS_SIDECARS = False
                TextureManager.clear_context_arrays()

                while int(GL.glGetError()) != GL.GL_NO_ERROR:
                    pass

                tid_dds = TextureManager.get_texture(p_dds_src)
                self.assertIsNotNone(tid_dds)
                self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)
                GL.glBindTexture(GL.GL_TEXTURE_2D, int(tid_dds))
                comp = int(GL.glGetTexLevelParameteriv(GL.GL_TEXTURE_2D, 0, GL.GL_TEXTURE_COMPRESSED))
                w0 = int(GL.glGetTexLevelParameteriv(GL.GL_TEXTURE_2D, 0, GL.GL_TEXTURE_WIDTH))
                GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
                self.assertEqual(comp, 1)
                self.assertLessEqual(w0, 1024)

                tid_png = TextureManager.get_texture(p_png_only)
                self.assertIsNotNone(tid_png)
                self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)
                GL.glBindTexture(GL.GL_TEXTURE_2D, int(tid_png))
                ifmt = int(GL.glGetTexLevelParameteriv(GL.GL_TEXTURE_2D, 0, GL.GL_TEXTURE_INTERNAL_FORMAT))
                GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
                self.assertEqual(ifmt, int(GL.GL_RGBA8))
                self.assertNotEqual(ifmt, int(GL.GL_RGBA16F))
        finally:
            TextureManager.AUTO_GENERATE_DDS_SIDECARS = old_auto


if __name__ == "__main__":
    unittest.main()
