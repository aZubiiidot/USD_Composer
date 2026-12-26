"""Automated verification suite for P-2 Native C++ MaterialX ShaderGen (MDL + Deferred GLSL 450)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
from PySide6.QtGui import QSurfaceFormat
from PySide6.QtOpenGL import QOpenGLWindow
from PySide6.QtWidgets import QApplication
from pxr import Usd, UsdGeom, UsdShade

from usd_composer.core.material_network import MaterialNetworkGraph
from usd_composer.core.material_usd_author import author_material_network
from usd_composer.renderer import usd_composer_native as _NATIVE
from usd_composer.renderer.mtlx_serializer import usdshade_to_mtlx_xml
from usd_composer.renderer.prim_extractors import MaterialResolver
from usd_composer.renderer.shaders.deferred_gbuffer import DeferredGBufferShader

_APP = QApplication.instance() or QApplication(sys.argv[:1])


def _build_complex_mtlx_stage():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Sphere.Define(stage, "/World/Sphere")
    net = MaterialNetworkGraph()
    b = net.create_builder("materialx", name="ComplexP2Mat")
    surf = next(n for n in b.nodes.values() if not n.is_output_node)

    # 1. UnifiedNoise3D -> ColorCorrect -> Mix.mix -> base_color?
    #    Let's wire Checkerboard -> Separate3.outr -> Mix.bg, ColorCorrect(UnifiedNoise3D) -> Mix.fg -> base_color
    chk = b.add_node("mtlx:checkerboard", name="ChkA")
    chk.set_param_value("color1", (1.0, 0.1, 0.1))
    chk.set_param_value("color2", (0.1, 0.1, 1.0))
    chk.set_param_value("uvtiling", (12.0, 12.0))

    sep = b.add_node("mtlx:separate3", name="SepB")
    sep.set_signature("color3")
    b.connect(chk.id, "out", sep.id, "in")

    # Separate3.outr (float) -> base_color (auto-converts float -> color3 via ND_convert_float_color3)
    b.connect(sep.id, "outr", surf.id, "base_color")
    # Separate3.outg (float) -> base_weight
    b.connect(sep.id, "outg", surf.id, "base_weight")

    # UnifiedNoise3D -> ColorCorrect (convert float->color3) -> emission_color
    noise = b.add_node("mtlx:unifiednoise3d", name="UNoiseC")
    noise.set_param_value("freq", (3.0, 3.0, 3.0))
    cc = b.add_node("mtlx:colorcorrect", name="CC_D")
    cc.set_signature("color3")
    cc.set_param_value("saturation", 1.2)
    b.connect(noise.id, "out", cc.id, "in")

    mx = b.add_node("mtlx:mix", name="MixE")
    mx.set_signature("color3")
    mx.set_param_value("fg", (1.0, 0.6, 0.1))
    mx.set_param_value("bg", (0.1, 0.4, 0.9))
    mx.set_param_value("mix", 0.5)
    b.connect(cc.id, "out", mx.id, "fg")
    b.connect(mx.id, "out", surf.id, "emission_color")
    surf.set_param_value("emission_luminance", 1.5)
    surf.set_param_value("coat_weight", 0.4)

    author_material_network(stage, "/World/materials", net)
    mat_prim = stage.GetPrimAtPath("/World/materials/ComplexP2Mat")
    ser = usdshade_to_mtlx_xml(mat_prim, resolver=MaterialResolver())
    return stage, ser


class TestMtlxP2ShaderGen(unittest.TestCase):
    def test_01_shadergen_available_and_validate(self):
        self.assertIsNotNone(_NATIVE)
        self.assertTrue(_NATIVE.mtlx_shadergen_available())
        libs_dir = _NATIVE.mtlx_shadergen_libraries_dir()
        self.assertTrue(os.path.isdir(libs_dir))
        self.assertTrue(os.path.isdir(os.path.join(libs_dir, "mdl", "materialx")))

        # Valid document from usdshade_to_mtlx_xml passes Document::validate()
        _, ser = _build_complex_mtlx_stage()
        self.assertIsNotNone(ser)
        ok, msg = _NATIVE.mtlx_validate(ser.xml)
        self.assertTrue(ok, f"MaterialX validation failed: {msg}\nXML:\n{ser.xml}")

        # Malformed XML / bad node type must fail cleanly without crashing
        ok_bad_xml, msg_bad_xml = _NATIVE.mtlx_validate("<not valid xml")
        self.assertFalse(ok_bad_xml)
        self.assertTrue(len(msg_bad_xml) > 0)

        bad_doc = '<?xml version="1.0"?><materialx version="1.39"><constant name="C" type="float"><input name="value" type="color3" value="1,0,0"/></constant></materialx>'
        ok_bad_doc, _ = _NATIVE.mtlx_validate(bad_doc)
        self.assertFalse(ok_bad_doc)

    def test_02_generate_mdl_for_complex_openpbr_graph(self):
        _, ser = _build_complex_mtlx_stage()
        res = _NATIVE.mtlx_generate_mdl(ser.xml, ser.material_name)
        self.assertTrue(res["ok"], f"mtlx_generate_mdl failed: {res.get('error')}")
        mdl_code = res["mdl_code"]
        self.assertTrue(mdl_code.lstrip().startswith("mdl "), f"Expected 'mdl X.Y;' header, got:\n{mdl_code[:200]}")
        self.assertIn("::materialx::", mdl_code)
        self.assertIn("open_pbr_surface", mdl_code)
        pnames = {p["name"] for p in res["params"]}
        self.assertTrue(any("UNoiseC" in n and "freq" in n for n in pnames), f"Missing UNoiseC freq in MDL params: {pnames}")
        self.assertTrue(any("ChkA" in n and "color1" in n for n in pnames), f"Missing ChkA color1 in MDL params: {pnames}")

    def test_03_generate_gbuffer_glsl_compiles_and_links_real_gl45(self):
        from OpenGL import GL

        _, ser = _build_complex_mtlx_stage()
        res = _NATIVE.mtlx_generate_gbuffer_glsl(ser.xml, ser.material_name)
        self.assertTrue(res["ok"], f"mtlx_generate_gbuffer_glsl failed: {res.get('error')}")
        fs_code = res["fragment_source"]
        self.assertIn("#version 450 core", fs_code)
        self.assertIn("out_rt0", fs_code)
        self.assertIn("out_rt5_spec_em", fs_code)
        self.assertNotIn("lightData", fs_code)

        unames = {u["name"] for u in res["uniforms"]}
        unoise_u = next((n for n in unames if "UNoiseC" in n and "freq" in n), None)
        chka_u = next((n for n in unames if "ChkA" in n and "color1" in n), None)
        self.assertIsNotNone(unoise_u, f"Missing UNoiseC freq in GLSL uniforms: {unames}")
        self.assertIsNotNone(chka_u, f"Missing ChkA color1 in GLSL uniforms: {unames}")

        fmt = QSurfaceFormat()
        fmt.setVersion(4, 5)
        fmt.setProfile(QSurfaceFormat.CoreProfile)
        win = QOpenGLWindow()
        win.setFormat(fmt)
        win.resize(64, 64)
        win.show()
        win.makeCurrent()
        self.assertTrue(win.context() is not None and win.context().isValid())
        try:
            vs = GL.glCreateShader(GL.GL_VERTEX_SHADER)
            GL.glShaderSource(vs, DeferredGBufferShader.VS_CODE)
            GL.glCompileShader(vs)
            self.assertEqual(
                GL.glGetShaderiv(vs, GL.GL_COMPILE_STATUS),
                GL.GL_TRUE,
                f"VS compile failed: {GL.glGetShaderInfoLog(vs)}",
            )

            fs = GL.glCreateShader(GL.GL_FRAGMENT_SHADER)
            GL.glShaderSource(fs, fs_code)
            GL.glCompileShader(fs)
            fs_ok = GL.glGetShaderiv(fs, GL.GL_COMPILE_STATUS)
            fs_log = GL.glGetShaderInfoLog(fs)
            if isinstance(fs_log, bytes):
                fs_log = fs_log.decode("utf-8", errors="replace")
            self.assertEqual(fs_ok, GL.GL_TRUE, f"FS compile failed:\n{fs_log}\n--- SOURCE ---\n{fs_code[:4000]}")

            prog = GL.glCreateProgram()
            GL.glAttachShader(prog, vs)
            GL.glAttachShader(prog, fs)
            GL.glLinkProgram(prog)
            link_ok = GL.glGetProgramiv(prog, GL.GL_LINK_STATUS)
            link_log = GL.glGetProgramInfoLog(prog)
            if isinstance(link_log, bytes):
                link_log = link_log.decode("utf-8", errors="replace")
            self.assertEqual(link_ok, GL.GL_TRUE, f"Program link failed:\n{link_log}")

            # Verify live uniforms are active & queryable via glGetUniformLocation
            self.assertGreaterEqual(GL.glGetUniformLocation(prog, unoise_u), 0)
            self.assertGreaterEqual(GL.glGetUniformLocation(prog, chka_u), 0)
            self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)

            GL.glDeleteProgram(prog)
            GL.glDeleteShader(vs)
            GL.glDeleteShader(fs)
        finally:
            win.doneCurrent()
            win.close()


if __name__ == "__main__":
    unittest.main()
