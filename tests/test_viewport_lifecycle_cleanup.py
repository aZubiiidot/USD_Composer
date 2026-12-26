"""Tests for 1A: GLViewportWidget / OptiX / nanobind lifecycle cleanup."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path


_REPO_ROOT = str(Path(__file__).resolve().parent.parent)

_CHILD_SCRIPT = r"""
import gc
import os
from PySide6.QtWidgets import QApplication
from pxr import Usd, UsdGeom, UsdLux
from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

app = QApplication.instance() or QApplication([])

hg_path = os.path.join(os.getcwd(), "assets", "Davinci", "Hourglass", "Hourglass.usd")
if os.path.isfile(hg_path):
    stage = Usd.Stage.Open(hg_path)
else:
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Cube.Define(stage, "/World/Cube")

if not stage.GetPrimAtPath("/World/Dome").IsValid():
    UsdLux.DomeLight.Define(stage, "/World/Dome").GetIntensityAttr().Set(1.0)

for _ in range(2):
    vp = GLViewportWidget()
    vp.resize(160, 120)
    vp.show()
    app.processEvents()
    vp.set_stage(stage)
    vp.set_render_engine("RTX")
    pt = vp.pathtracer
    pt.rtx_enable_denoiser = False
    pt.rtx_samples_per_frame = 1
    vp.makeCurrent()
    vp.paintGL()
    vp.doneCurrent()
    vp.close()
    assert getattr(vp, "_gl_cleaned", False) is True
    app.processEvents()
    del vp
    gc.collect()
"""


class TestViewportLifecycleCleanup(unittest.TestCase):
    def test_no_native_nanobind_leaks_on_sequential_viewport_close(self):
        env = os.environ.copy()
        path_parts = [p for p in env.get("PATH", "").split(os.pathsep) if "houdini" not in p.lower() and "side effects" not in p.lower()]
        env["PATH"] = os.pathsep.join(path_parts)
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONPATH"] = ""
        env["OCIO"] = ""

        proc = subprocess.run(
            [sys.executable, "-c", _CHILD_SCRIPT],
            cwd=_REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Child process failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        stderr = proc.stderr or ""
        self.assertNotIn("OptixInteropSession", stderr, f"OptixInteropSession leaked:\n{stderr}")
        self.assertNotIn("OptixSceneManager", stderr, f"OptixSceneManager leaked:\n{stderr}")

    def test_sequential_viewports_no_gl_1282_and_context_isolation(self):
        import gc
        from OpenGL import GL
        from PySide6.QtWidgets import QApplication
        from pxr import Usd, UsdLux
        from usd_composer.renderer.textures import TextureManager
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        app = QApplication.instance() or QApplication([])
        tb_path = os.path.join(_REPO_ROOT, "assets", "Trash_Bag", "Trash_Bag.usda")
        if not os.path.isfile(tb_path):
            self.skipTest("Trash_Bag asset not present")

        stage = Usd.Stage.Open(tb_path)
        dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
        hdri = os.path.join(_REPO_ROOT, "assets", "Gdansk_shipyard_buildings.exr")
        if os.path.isfile(hdri):
            dome.GetTextureFileAttr().Set(hdri)
        dome.GetIntensityAttr().Set(1.5)

        seen_tokens = []
        for _ in range(3):
            vp = GLViewportWidget()
            vp.resize(160, 120)
            vp.show()
            app.processEvents()
            vp.makeCurrent()
            while GL.glGetError() != GL.GL_NO_ERROR:
                pass
            vp.set_stage(stage)
            vp.set_render_engine("OpenGL")
            vp.paintGL()
            err = GL.glGetError()
            self.assertEqual(err, GL.GL_NO_ERROR, f"Unexpected GL error after sequential paintGL: {err}")
            tok = getattr(vp, "_gl_ctx_token", None)
            self.assertIsNotNone(tok)
            seen_tokens.append(tok)
            vp.doneCurrent()
            vp.close()
            app.processEvents()
            del vp
            gc.collect()

        self.assertEqual(len(set(seen_tokens)), 3, f"Context epoch tokens were not unique: {seen_tokens}")
        for tok in seen_tokens:
            self.assertFalse(any(k[0] == tok for k in TextureManager._cache.keys()))


if __name__ == "__main__":
    unittest.main()
