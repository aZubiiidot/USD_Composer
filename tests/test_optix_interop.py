"""Tests for Minifázis 4.1: CUDA + OptiX 9.1 + OpenGL Zero-Copy Interop infrastructure."""

import ctypes
import os
import unittest
import numpy as np
from OpenGL import GL
from PySide6.QtWidgets import QApplication

from usd_composer.renderer import usd_composer_native
from usd_composer.renderer.optix_interop import (
    OptixGLBridge,
    get_optix_module_path,
    is_optix_interop_available,
)
from usd_composer.ui.viewport.hydra_viewport import HydraViewport


class TestOptixGLInterop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    @staticmethod
    def _alloc_rgba32f_tex(w: int, h: int) -> int:
        tid = int(GL.glGenTextures(1))
        GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA32F, w, h, 0, GL.GL_RGBA, GL.GL_FLOAT, None)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        return tid

    @staticmethod
    def _read_rgba32f_tex(tid: int, w: int, h: int) -> np.ndarray:
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 4)
        GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
        raw = GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        return np.frombuffer(raw, dtype=np.float32).reshape(h, w, 4).copy()

    def test_optix_cuda_gl_interop_smoke_optixir_and_ptx(self):
        self.assertTrue(is_optix_interop_available())
        ir_path = get_optix_module_path("optix_smoke", prefer_ptx=False)
        ptx_path = get_optix_module_path("optix_smoke", prefer_ptx=True)
        self.assertTrue(os.path.isfile(ir_path), f"Missing {ir_path}")
        self.assertTrue(os.path.isfile(ptx_path), f"Missing {ptx_path}")

        vp = HydraViewport()
        vp.resize(128, 96)
        vp.show()
        self.app.processEvents()
        bridge = OptixGLBridge()
        texs = []
        vbo = 0
        try:
            vp.makeCurrent()
            info = bridge.ensure_initialized(debug_validation=False)
            self.assertIn("RTX", info["device_name"].upper())
            self.assertGreaterEqual(info["optix_version"], 90100)
            self.assertFalse(info["validation_enabled"])

            w, h = 64, 48
            c_tex = self._alloc_rgba32f_tex(w, h)
            a_tex = self._alloc_rgba32f_tex(w, h)
            g_tex = self._alloc_rgba32f_tex(w, h)
            texs = [c_tex, a_tex, g_tex]

            eye = np.array([0.0, 2.0, 5.0], dtype=np.float32)
            inv_v = np.eye(4, dtype=np.float32)
            inv_p = np.eye(4, dtype=np.float32)

            # Test both default auto-selected module (PTX/OptiX-IR based on driver) and explicit fallback path
            for mpath in (None, ir_path, ptx_path):
                bridge.run_smoke_render(c_tex, a_tex, g_tex, w, h, eye, inv_v, inv_p, module_path=mpath)
                col = self._read_rgba32f_tex(c_tex, w, h)
                alb = self._read_rgba32f_tex(a_tex, w, h)
                gbuf = self._read_rgba32f_tex(g_tex, w, h)

                self.assertAlmostEqual(float(col[..., 3].min()), 1.0, places=5)
                self.assertGreater(float(col[..., :3].max()), 0.2)
                # Albedo encodes (u, v, 0.5, 1.0) directly from optixGetLaunchIndex()
                self.assertAlmostEqual(float(alb[0, 0, 0]), 0.5 / w, places=4)
                self.assertAlmostEqual(float(alb[-1, -1, 0]), (w - 0.5) / w, places=4)
                self.assertAlmostEqual(float(alb[-1, -1, 1]), (h - 0.5) / h, places=4)
                self.assertAlmostEqual(float(gbuf[0, 0, 3]), 100.0, places=4)

            # Verify zero-copy VBO -> CUDA device pointer mapping (cudaGraphicsGLRegisterBuffer)
            verts = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]], dtype=np.float32)
            vbo = int(GL.glGenBuffers(1))
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, verts.nbytes, verts, GL.GL_STATIC_DRAW)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)

            dev_ptr, nbytes = bridge.map_vbo(vbo)
            self.assertGreater(dev_ptr, 0)
            self.assertEqual(nbytes, verts.nbytes)
            bridge.unmap_vbo(vbo)
            bridge.unregister_vbo(vbo)

            # Verify linear CUDA AOV device pointer can be wrapped zero-copy by pyoidn CUDA Buffer
            import pyoidn
            if pyoidn.Device.is_cuda_available():
                c_ptr, _, _ = bridge.ensure_linear_aovs(w, h)
                dev = pyoidn.Device(pyoidn.OIDN_DEVICE_TYPE_CUDA)
                dev.commit()
                try:
                    shared_buf = pyoidn.Buffer.shared(dev, c_ptr, w * h * 16)
                    self.assertEqual(shared_buf.size, w * h * 16)
                    shared_buf.release()
                finally:
                    dev.release()

            bridge.cleanup()
            if texs:
                GL.glDeleteTextures(len(texs), texs)
                texs = []
            if vbo:
                GL.glDeleteBuffers(1, [vbo])
                vbo = 0
            vp.doneCurrent()
        finally:
            bridge.cleanup()
            vp.close()

    def test_optix_debug_validation_flag(self):
        vp = HydraViewport()
        vp.resize(64, 64)
        vp.show()
        self.app.processEvents()
        bridge = OptixGLBridge()
        try:
            vp.makeCurrent()
            info = bridge.ensure_initialized(debug_validation=True)
            self.assertTrue(info["validation_enabled"])
            bridge.cleanup()
            vp.doneCurrent()
        finally:
            bridge.cleanup()
            vp.close()


if __name__ == "__main__":
    unittest.main()
