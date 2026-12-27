"""Automated verification suite for P-1 MaterialX Foundation, Spec Defaults, Fast-Sync & Serializer."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from PySide6.QtGui import QSurfaceFormat
from PySide6.QtOpenGL import QOpenGLWindow
from PySide6.QtWidgets import QApplication
from pxr import Usd, UsdGeom, UsdLux, UsdShade

from usd_composer.core.material_network import MaterialNetworkGraph
from usd_composer.core.material_usd_author import author_material_network
from usd_composer.nodes.base import NodeRegistry
from usd_composer.renderer.material_compiler import MaterialCompiler
from usd_composer.renderer.mtlx_serializer import usdshade_to_mtlx_xml
from usd_composer.renderer.pipeline import UsdStageGLRenderer
from usd_composer.renderer.prim_extractors import MaterialResolver

_APP = QApplication.instance() or QApplication(sys.argv[:1])


def _bind_new_stage_material(builder_setup_fn, mat_name="TestMat"):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Sphere.Define(stage, "/World/Sphere")
    net = MaterialNetworkGraph()
    b = net.create_builder("materialx", name=mat_name)
    surf = next(n for n in b.nodes.values() if not n.is_output_node)
    builder_setup_fn(b, surf)
    author_material_network(stage, "/World/materials", net)
    prim = stage.GetPrimAtPath("/World/Sphere")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        UsdShade.Material(stage.GetPrimAtPath(f"/World/materials/{mat_name}"))
    )
    return stage, prim, net, b


class TestMtlxP1Foundation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp_dir = tempfile.mkdtemp(prefix="uc_p1_test_")
        cls._tex_path = os.path.join(cls._tmp_dir, "test_swatch.png")
        arr = np.zeros((32, 32, 3), dtype=np.uint8)
        arr[..., 0] = 200
        arr[..., 1] = 80
        arr[..., 2] = 40
        Image.fromarray(arr, mode="RGB").save(cls._tex_path)

    def test_01_weight_color_spec_defaults_openpbr_and_stdsurf(self):
        # 1. OpenPBR: emission_luminance=2.0 + default #FFFFFF -> emits (2, 2, 2), NOT black!
        def setup_pbr_em_white(b, surf):
            surf.set_param_value("base_color", (0.1, 0.9, 0.2))
            surf.set_param_value("emission_luminance", 2.0)

        stage, prim, _, _ = _bind_new_stage_material(setup_pbr_em_white, "PBR_EmWhite")
        ir = MaterialCompiler.compile_prim(MaterialResolver(), prim, Usd.TimeCode.Default(), stage)
        self.assertEqual(ir.shader_model, "openpbr")
        self.assertAlmostEqual(ir.emission_weight, 2.0, places=5)
        self.assertEqual(ir.emission_color, (1.0, 1.0, 1.0))
        mat12 = ir.to_mat12()
        np.testing.assert_allclose(mat12[11, :3], [2.0, 2.0, 2.0], atol=1e-4)
        # Spec defaults: coat_ior=1.6, subsurface_color=(0.8,0.8,0.8) NOT base_color, subsurface_radius=(1.0,0.5,0.25)
        self.assertAlmostEqual(ir.coat_ior, 1.6, places=4)
        np.testing.assert_allclose(ir.subsurface_color, [0.8, 0.8, 0.8], atol=1e-4)
        np.testing.assert_allclose(ir.subsurface_radius, [1.0, 0.5, 0.25], atol=1e-4)

        # 2. OpenPBR: emission_luminance=0.0 + orange -> emits (0, 0, 0)
        def setup_pbr_em_zero(b, surf):
            surf.set_param_value("emission_luminance", 0.0)
            surf.set_param_value("emission_color", (1.0, 0.4, 0.05))

        stage0, prim0, _, _ = _bind_new_stage_material(setup_pbr_em_zero, "PBR_EmZero")
        ir0 = MaterialCompiler.compile_prim(MaterialResolver(), prim0, Usd.TimeCode.Default(), stage0)
        self.assertAlmostEqual(ir0.emission_weight, 0.0, places=5)
        np.testing.assert_allclose(ir0.to_mat12()[11, :3], [0.0, 0.0, 0.0], atol=1e-5)

        # 3. StandardSurface: emission=1.5 + default #FFFFFF -> emits (1.5, 1.5, 1.5) & SSS defaults (1,1,1)
        def setup_ss_em_white(b, surf):
            for nid in list(b.nodes.keys()):
                if not b.nodes[nid].is_output_node:
                    b.remove_node(nid)
            out_n = next(n for n in b.nodes.values() if n.is_output_node)
            ss = b.add_node("mtlx:standard_surface", name="SS")
            ss.set_param_value("base_color", (0.2, 0.3, 0.9))
            ss.set_param_value("emission", 1.5)
            b.connect(ss.id, "out", out_n.id, "surface")

        stage_ss, prim_ss, _, _ = _bind_new_stage_material(setup_ss_em_white, "SS_EmWhite")
        ir_ss = MaterialCompiler.compile_prim(MaterialResolver(), prim_ss, Usd.TimeCode.Default(), stage_ss)
        self.assertEqual(ir_ss.shader_model, "standard_surface")
        np.testing.assert_allclose(ir_ss.to_mat12()[11, :3], [1.5, 1.5, 1.5], atol=1e-4)
        np.testing.assert_allclose(ir_ss.subsurface_color, [1.0, 1.0, 1.0], atol=1e-4)
        np.testing.assert_allclose(ir_ss.subsurface_radius, [1.0, 1.0, 1.0], atol=1e-4)

    def test_02_checkerboard_separate3_base_color_renders_strictly_grayscale_in_gl(self):
        from OpenGL import GL
        from pxr import Gf

        def setup_chk_sep(b, surf):
            chk = b.add_node("mtlx:checkerboard", name="Chk")
            chk.set_param_value("color1", (1.0, 0.0, 0.0))  # Pure Red -> outr = 1.0
            chk.set_param_value("color2", (0.0, 0.0, 1.0))  # Pure Blue -> outr = 0.0
            chk.set_param_value("uvtiling", (8.0, 8.0))
            sep = b.add_node("mtlx:separate3", name="Sep")
            sep.set_signature("color3")
            b.connect(chk.id, "out", sep.id, "in")
            b.connect(sep.id, "outr", surf.id, "base_color")

        stage, _, _, _ = _bind_new_stage_material(setup_chk_sep, "ChkSepGray")
        light = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
        light.CreateIntensityAttr(2.5)

        fmt = QSurfaceFormat()
        fmt.setVersion(4, 5)
        fmt.setProfile(QSurfaceFormat.CoreProfile)
        win = QOpenGLWindow()
        win.setFormat(fmt)
        win.resize(128, 128)
        win.show()
        win.makeCurrent()
        self.assertTrue(win.context() is not None and win.context().isValid())
        renderer = UsdStageGLRenderer()
        try:
            renderer.lighting_mode = "Unlit"
            renderer.color_mode = "Raw"
            renderer.rebuild_from_stage(stage, 0.0)
            self.assertTrue(renderer.batches)
            ir = renderer.batches[0].material_ir
            self.assertEqual(ir.tex_channel_swizzle.get("diffuse"), 0)

            eye = Gf.Vec3d(0.0, 0.0, 4.0)
            view_mat = Gf.Matrix4d().SetLookAt(eye, Gf.Vec3d(0.0, 0.0, 0.0), Gf.Vec3d(0.0, 1.0, 0.0))
            frustum = Gf.Frustum()
            frustum.SetPerspective(45.0, 1.0, 0.1, 100.0)
            proj_mat = frustum.ComputeProjectionMatrix()

            fbo = int(GL.glGenFramebuffers(1))
            tex = int(GL.glGenTextures(1))
            GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, 128, 128, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, None)
            rbo = int(GL.glGenRenderbuffers(1))
            GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, rbo)
            GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_DEPTH24_STENCIL8, 128, 128)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
            GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, tex, 0)
            GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_STENCIL_ATTACHMENT, GL.GL_RENDERBUFFER, rbo)

            renderer.render(
                view_mat,
                proj_mat,
                eye,
                draw_mode="Smooth Shaded",
                viewport_width=128,
                viewport_height=128,
                default_fbo=fbo,
                render_overlays_now=False,
            )
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
            raw = GL.glReadPixels(0, 0, 128, 128, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE)
            img = np.frombuffer(raw, dtype=np.uint8).reshape(128, 128, 4).astype(np.float32) / 255.0
            # Filter foreground pixels on sphere (exclude dark background)
            fg = img[img[..., :3].max(axis=-1) > 0.05]
            self.assertGreater(len(fg), 200)
            max_chroma = float(np.max(np.abs(fg[:, 0] - fg[:, 1]) + np.abs(fg[:, 1] - fg[:, 2])))
            self.assertLess(max_chroma, 0.03, f"Expected grayscale output, got chroma={max_chroma}")
            self.assertGreater(float(fg[:, 0].max() - fg[:, 0].min()), 0.3)

            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            GL.glDeleteRenderbuffers(1, [rbo])
            GL.glDeleteTextures(1, [tex])
            GL.glDeleteFramebuffers(1, [fbo])
        finally:
            renderer.clear()
            win.doneCurrent()
            win.close()

    def test_03_material_only_fast_path_skips_rebuild_and_flips_translucent(self):
        from usd_composer.ui.main_window import ComposerMainWindow

        win = ComposerMainWindow()
        try:
            sph = NodeRegistry.create("sphere", name="sph1")
            mlib = NodeRegistry.create("material_library", name="matlib1")
            assign = NodeRegistry.create("assign_material", name="assign1")
            win.graph.add_node(sph)
            win.graph.add_node(mlib)
            win.graph.add_node(assign)
            win.graph.connect(sph.id, "output", mlib.id, "input")
            win.graph.connect(mlib.id, "output", assign.id, "input")
            sph_path = sph.get_param_value("prim_path") or "/World/geo/sph1"
            assign.set_param_value("prim_path", sph_path)

            b = mlib.material_network.create_builder("materialx", name="FastMat")
            surf = next(n for n in b.nodes.values() if not n.is_output_node)
            assign.set_param_value("material_path", "/World/materials/FastMat")
            win.graph.set_display_node(assign.id)
            win._cook_graph()

            vp = win.workspace.get_instances_by_type("viewport")[0].widget
            # Clear clean flag on assign before scrubbing to verify downstream dirty propagation
            assign.is_dirty = False
            rebuild_calls = []
            orig_rebuild = vp.renderer.rebuild_from_stage
            vp.renderer.rebuild_from_stage = lambda *a, **kw: (rebuild_calls.append(1), orig_rebuild(*a, **kw))[1]

            win._on_parameter_interactive_changed(surf.id, "base_color", (0.2, 0.7, 0.9))
            self.assertEqual(len(rebuild_calls), 0, "material_only slider drag should NOT call rebuild_from_stage()")
            batch = vp.renderer.batches[0]
            np.testing.assert_allclose(batch.base_color, [0.2, 0.7, 0.9], atol=1e-4)
            self.assertFalse(UsdStageGLRenderer._is_batch_translucent(batch))

            # Flip transmission_weight 0.0 -> 0.9: batch must switch to translucent and invalidate Mega-VBO
            vp.renderer._mega_built = True
            win._on_parameter_interactive_changed(surf.id, "transmission_weight", 0.9)
            self.assertEqual(len(rebuild_calls), 0)
            self.assertTrue(UsdStageGLRenderer._is_batch_translucent(batch))
            self.assertFalse(vp.renderer._mega_built)
        finally:
            win._skip_close_save_prompt = True
            win.close()

    def test_04_usdshade_to_mtlx_xml_serializer_and_invariant_topo_hash(self):
        def setup_graph(b, surf):
            n = b.add_node("mtlx:unifiednoise3d", name="NoiseA")
            n.set_param_value("freq", (2.5, 3.5, 4.5))
            c = b.add_node("mtlx:checkerboard", name="ChkB")
            c.set_param_value("color1", (1.0, 0.2, 0.1))
            sep = b.add_node("mtlx:separate3", name="SepC")
            sep.set_signature("color3")
            b.connect(n.id, "out", surf.id, "specular_roughness")
            b.connect(c.id, "out", sep.id, "in")
            b.connect(sep.id, "outg", surf.id, "base_weight")
            im = b.add_node("mtlx:image", name="EmImg")
            im.set_signature("color3")
            im.set_param_value("file", self._tex_path)
            b.connect(im.id, "out", surf.id, "emission_color")

        stage1, _, net1, b1 = _bind_new_stage_material(setup_graph, "SerMat")
        ser1 = usdshade_to_mtlx_xml(stage1.GetPrimAtPath("/World/materials/SerMat"), resolver=MaterialResolver())
        self.assertIsNotNone(ser1)
        root = ET.fromstring(ser1.xml)
        self.assertEqual(root.tag, "materialx")
        ng = root.find("nodegraph")
        self.assertIsNotNone(ng)
        iface_names = {el.attrib["name"] for el in ng.findall("input")}
        self.assertIn("NoiseA__freq", iface_names)
        self.assertIn("ChkB__color1", iface_names)

        sep_el = next(el for el in ng if el.attrib.get("name") == "SepC")
        self.assertEqual(sep_el.attrib.get("type"), "multioutput")
        ng_outs = {el.attrib["name"]: el for el in ng.findall("output")}
        self.assertIn("out_base_weight", ng_outs)
        self.assertEqual(ng_outs["out_base_weight"].attrib.get("output"), "outg")
        self.assertIn("NoiseA__freq", ser1.param_map)
        self.assertTrue(any("test_swatch.png" in v.get("path", "") for v in ser1.texture_paths.values()))

        # Scrub scalar/vector sliders -> topology_hash MUST remain identical!
        noise_n = next(n for n in b1.nodes.values() if n.name == "NoiseA")
        chk_n = next(n for n in b1.nodes.values() if n.name == "ChkB")
        noise_n.set_param_value("freq", (9.0, 9.0, 9.0))
        chk_n.set_param_value("color1", (0.1, 0.8, 0.9))
        stage2 = Usd.Stage.CreateInMemory()
        author_material_network(stage2, "/World/materials", net1)
        ser2 = usdshade_to_mtlx_xml(stage2.GetPrimAtPath("/World/materials/SerMat"), resolver=MaterialResolver())
        self.assertIsNotNone(ser2)
        self.assertEqual(ser1.topology_hash, ser2.topology_hash)

        # Rewire Separate3.outg -> Separate3.outb -> topology_hash MUST change!
        sep_n = next(n for n in b1.nodes.values() if n.name == "SepC")
        surf_n = next(n for n in b1.nodes.values() if n.name != "NoiseA" and n.name != "ChkB" and n.name != "SepC" and n.name != "EmImg" and not n.is_output_node)
        b1.disconnect_target_port(surf_n.id, "base_weight")
        b1.connect(sep_n.id, "outb", surf_n.id, "base_weight")
        stage3 = Usd.Stage.CreateInMemory()
        author_material_network(stage3, "/World/materials", net1)
        ser3 = usdshade_to_mtlx_xml(stage3.GetPrimAtPath("/World/materials/SerMat"), resolver=MaterialResolver())
        self.assertNotEqual(ser1.topology_hash, ser3.topology_hash)


if __name__ == "__main__":
    unittest.main()
