"""
Comprehensive Automated & Visual Validation Suite for the Material Network System.

Validates:
  1. Exhaustive catalog sweep across ALL specs in all 3 kits (preview, materialx, mdl):
     instantiation, min/max bounds sanity, USD authoring, ParameterPanel UI creation.
  2. Per-node mathematical & functional fidelity (Math, Color, Procedural 2D/3D,
     Triplanar, TiledImage/UV, Channel/Convert, Bump/Normal, Surface shaders, Opacity/Emission).
  3. Realtime interactive parameter scrubbing & viewport crash stress tests (bad paths,
     NaN/Inf/extreme values, rapid signature switches).
  4. Visual contact sheet generation for direct human/agent visual inspection.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
from pxr import Usd, UsdGeom, UsdShade

from PySide6.QtWidgets import QApplication

from usd_composer.core.material_network import MaterialKitRegistry, MaterialNetworkGraph
from usd_composer.core.material_usd_author import author_builder
from usd_composer.nodes.base import NodeRegistry
from usd_composer.renderer.material_compiler import MaterialCompiler
from usd_composer.renderer.prim_extractors import MaterialResolver
from usd_composer.renderer.procedural_mtlx import evaluate_procedural_to_array
from usd_composer.ui.parameters.parameter_panel import ParameterPanel


_APP = QApplication.instance() or QApplication([])


def _make_test_image(path: str, color: Tuple[int, int, int], pattern: str = "solid") -> str:
    size = 64
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    if pattern == "solid":
        arr[:, :] = color
    elif pattern == "quad":
        arr[:32, :32] = (255, 40, 40)
        arr[:32, 32:] = (40, 255, 40)
        arr[32:, :32] = (40, 40, 255)
        arr[32:, 32:] = (255, 255, 40)
    elif pattern == "gradient":
        g = np.linspace(0, 255, size, dtype=np.uint8)
        arr[:, :, 0] = g[None, :]
        arr[:, :, 1] = g[:, None]
        arr[:, :, 2] = 128
    Image.fromarray(arr, mode="RGB").save(path)
    return path


def _compile_mtlx_subgraph(
    setup_fn,
    target_input: str = "base_color",
    surface_spec: str = "mtlx:open_pbr_surface",
) -> Tuple[Usd.Stage, object, Optional[np.ndarray]]:
    """Builds a MaterialX builder via `setup_fn(builder, surf_node)`, authors to USD, compiles IR, and returns array."""
    net = MaterialNetworkGraph()
    builder = net.create_builder("materialx", name="TestMat")
    surf = next((n for n in builder.nodes.values() if not n.is_output_node), None)
    if surface_spec != "mtlx:open_pbr_surface" and surf is not None:
        builder.remove_node(surf.id)
        surf = builder.add_node(surface_spec, name="Surface")
        out_node = next(n for n in builder.nodes.values() if n.is_output_node)
        builder.connect(surf.id, "out", out_node.id, "surface")

    setup_fn(builder, surf)

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Cube.Define(stage, "/Cube")
    mat_path = author_builder(stage, "/Materials", builder)
    assert mat_path is not None

    cube_prim = stage.GetPrimAtPath("/Cube")
    mat_prim = stage.GetPrimAtPath(mat_path)
    UsdShade.MaterialBindingAPI.Apply(cube_prim).Bind(UsdShade.Material(mat_prim))

    resolver = MaterialResolver(material_cache={})
    ir = MaterialCompiler.compile_prim(resolver, cube_prim, Usd.TimeCode.Default(), stage)

    # Also directly evaluate the surface input array for exact numeric assertions
    mat_usd = UsdShade.Material(mat_prim)
    mtlx_out = mat_usd.GetSurfaceOutput("mtlx") or mat_usd.GetOutput("mtlx:surface")
    arr = None
    if mtlx_out and mtlx_out.GetConnectedSources() and mtlx_out.GetConnectedSources()[0]:
        sh = UsdShade.Shader(mtlx_out.GetConnectedSources()[0][0].source.GetPrim())
        inp = sh.GetInput(target_input)
        if inp and inp.HasConnectedSource():
            arr = evaluate_procedural_to_array(inp, Usd.TimeCode.Default(), stage, resolver, size=128)
    return stage, ir, arr


class TestMaterialNetworkValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.tex_red = _make_test_image(os.path.join(cls._tmpdir.name, "red.png"), (230, 30, 30))
        cls.tex_green = _make_test_image(os.path.join(cls._tmpdir.name, "green.png"), (30, 230, 30))
        cls.tex_blue = _make_test_image(os.path.join(cls._tmpdir.name, "blue.png"), (30, 30, 230))
        cls.tex_quad = _make_test_image(os.path.join(cls._tmpdir.name, "quad.png"), (0, 0, 0), pattern="quad")
        cls.tex_grad = _make_test_image(os.path.join(cls._tmpdir.name, "grad.png"), (0, 0, 0), pattern="gradient")

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    # ------------------------------------------------------------------
    # 1. Exhaustive Catalog & Parameter Bounds Sweep (ALL 237 Specs)
    # ------------------------------------------------------------------
    def test_01_exhaustive_all_kits_instantiation_bounds_and_authoring(self):
        reg = MaterialKitRegistry.get_instance()
        total_specs = 0
        for kit in ("preview", "materialx", "mdl"):
            specs = reg.get_specs_for_kit(kit)
            self.assertGreater(len(specs), 0, f"Kit {kit} has no specs")
            for spec in specs:
                if spec.is_output_node:
                    continue
                total_specs += 1
                net = MaterialNetworkGraph()
                builder = net.create_builder(kit, name="SweepMat")
                node = builder.add_node(spec.spec_id, name="TestNode")
                self.assertIsNotNone(node, f"Failed to instantiate {kit}:{spec.spec_id}")

                # Check every parameter's min/max bounds sanity
                for pname, param in node.parameters.items():
                    if param.min_value is not None and param.max_value is not None:
                        self.assertLess(
                            param.min_value,
                            param.max_value,
                            f"Invalid bounds on {spec.spec_id}.{pname}: [{param.min_value}, {param.max_value}]",
                        )

                # Author to USD without crashing
                stage = Usd.Stage.CreateInMemory()
                mat_path = author_builder(stage, "/Materials", builder)
                self.assertIsNotNone(mat_path, f"Authoring failed for {kit}:{spec.spec_id}")

        self.assertGreaterEqual(total_specs, 200)

    def test_02_parameter_panel_and_signature_switching_no_crash(self):
        reg = MaterialKitRegistry.get_instance()
        panel = ParameterPanel()
        sample_specs = [
            ("preview", "preview:UsdPreviewSurface"),
            ("preview", "preview:UsdUVTexture"),
            ("preview", "preview:UsdTransform2d"),
            ("materialx", "mtlx:open_pbr_surface"),
            ("materialx", "mtlx:standard_surface"),
            ("materialx", "mtlx:unifiednoise3d"),
            ("materialx", "mtlx:triplanarprojection"),
            ("materialx", "mtlx:checkerboard"),
            ("materialx", "mtlx:multiply"),
            ("materialx", "mtlx:mix"),
            ("materialx", "mtlx:colorcorrect"),
            ("materialx", "mtlx:bump"),
            ("mdl", "mdl:OmniPBR"),
            ("mdl", "mdl:OmniGlass"),
            ("mdl", "mdl:OmniSurface"),
        ]
        for kit, sid in sample_specs:
            net = MaterialNetworkGraph()
            builder = net.create_builder(kit, name="UIMat")
            node = builder.add_node(sid, name="UINode")
            self.assertIsNotNone(node, f"Missing spec {sid}")
            panel.set_node(node)
            spec = reg.get_spec(sid)
            if spec and len(spec.signatures) > 1:
                for sig_key in list(spec.signatures.keys())[:3]:
                    node.set_signature(sig_key)
                    panel.set_node(node)
        panel.close()

    # ------------------------------------------------------------------
    # 2. Per-Node Mathematical & Functional Fidelity Tests
    # ------------------------------------------------------------------
    def test_03_math_nodes_accuracy(self):
        # Multiply: (0.8, 0.5, 0.2) * (0.5, 0.5, 0.5) == (0.4, 0.25, 0.1)
        def setup_mul(b, surf):
            c1 = b.add_node("mtlx:constant", name="C1")
            c1.set_signature("color3")
            c1.set_param_value("value", (0.8, 0.5, 0.2))
            mul = b.add_node("mtlx:multiply", name="Mul")
            mul.set_signature("color3")
            mul.set_param_value("in2", (0.5, 0.5, 0.5))
            b.connect(c1.id, "out", mul.id, "in1")
            b.connect(mul.id, "out", surf.id, "base_color")

        _, ir, arr = _compile_mtlx_subgraph(setup_mul)
        self.assertIsNotNone(ir.diffuse_tex_path)
        self.assertIsNotNone(arr)
        np.testing.assert_allclose(arr[64, 64], [0.4, 0.25, 0.1], atol=0.02)

        # Add: (0.2, 0.3, 0.1) + (0.5, 0.2, 0.4) == (0.7, 0.5, 0.5)
        def setup_add(b, surf):
            c1 = b.add_node("mtlx:constant", name="C1")
            c1.set_signature("color3")
            c1.set_param_value("value", (0.2, 0.3, 0.1))
            n = b.add_node("mtlx:add", name="Add")
            n.set_signature("color3")
            n.set_param_value("in2", (0.5, 0.2, 0.4))
            b.connect(c1.id, "out", n.id, "in1")
            b.connect(n.id, "out", surf.id, "base_color")

        _, _, arr = _compile_mtlx_subgraph(setup_add)
        np.testing.assert_allclose(arr[64, 64], [0.7, 0.5, 0.5], atol=0.02)

        # Subtract: (0.9, 0.7, 0.5) - (0.3, 0.2, 0.4) == (0.6, 0.5, 0.1)
        def setup_sub(b, surf):
            c1 = b.add_node("mtlx:constant", name="C1")
            c1.set_signature("color3")
            c1.set_param_value("value", (0.9, 0.7, 0.5))
            n = b.add_node("mtlx:subtract", name="Sub")
            n.set_signature("color3")
            n.set_param_value("in2", (0.3, 0.2, 0.4))
            b.connect(c1.id, "out", n.id, "in1")
            b.connect(n.id, "out", surf.id, "base_color")

        _, _, arr = _compile_mtlx_subgraph(setup_sub)
        np.testing.assert_allclose(arr[64, 64], [0.6, 0.5, 0.1], atol=0.02)

        # Divide
        def setup_div(b, surf):
            c1 = b.add_node("mtlx:constant", name="C1")
            c1.set_signature("color3")
            c1.set_param_value("value", (0.8, 0.6, 0.4))
            n = b.add_node("mtlx:divide", name="Div")
            n.set_signature("color3")
            n.set_param_value("in2", (2.0, 2.0, 2.0))
            b.connect(c1.id, "out", n.id, "in1")
            b.connect(n.id, "out", surf.id, "base_color")

        _, _, arr = _compile_mtlx_subgraph(setup_div)
        np.testing.assert_allclose(arr[64, 64], [0.4, 0.3, 0.2], atol=0.02)

        # Invert: 1.0 - (0.2, 0.7, 0.9) == (0.8, 0.3, 0.1)
        def setup_inv(b, surf):
            c1 = b.add_node("mtlx:constant", name="C1")
            c1.set_signature("color3")
            c1.set_param_value("value", (0.2, 0.7, 0.9))
            n = b.add_node("mtlx:invert", name="Inv")
            n.set_signature("color3")
            b.connect(c1.id, "out", n.id, "in")
            b.connect(n.id, "out", surf.id, "base_color")

        _, _, arr = _compile_mtlx_subgraph(setup_inv)
        np.testing.assert_allclose(arr[64, 64], [0.8, 0.3, 0.1], atol=0.02)

        # Mix: bg=(0,0,1), fg=(1,0,0), mix=0.25 -> (0.25, 0, 0.75)
        def setup_mix(b, surf):
            n = b.add_node("mtlx:mix", name="Mix")
            n.set_signature("color3")
            n.set_param_value("fg", (1.0, 0.0, 0.0))
            n.set_param_value("bg", (0.0, 0.0, 1.0))
            n.set_param_value("mix", 0.25)
            b.connect(n.id, "out", surf.id, "base_color")

        _, _, arr = _compile_mtlx_subgraph(setup_mix)
        np.testing.assert_allclose(arr[64, 64], [0.25, 0.0, 0.75], atol=0.02)

        # Clamp: clamp((0.9, 0.5, 0.05), 0.2, 0.7) -> (0.7, 0.5, 0.2)
        def setup_clamp(b, surf):
            c1 = b.add_node("mtlx:constant", name="C1")
            c1.set_signature("color3")
            c1.set_param_value("value", (0.9, 0.5, 0.05))
            n = b.add_node("mtlx:clamp", name="Clamp")
            n.set_signature("color3")
            n.set_param_value("low", (0.2, 0.2, 0.2))
            n.set_param_value("high", (0.7, 0.7, 0.7))
            b.connect(c1.id, "out", n.id, "in")
            b.connect(n.id, "out", surf.id, "base_color")

        _, _, arr = _compile_mtlx_subgraph(setup_clamp)
        np.testing.assert_allclose(arr[64, 64], [0.7, 0.5, 0.2], atol=0.02)

    def test_04_color_and_compositing_nodes_accuracy(self):
        # ColorCorrect saturation=0 turns pure red (1, 0, 0) into grayscale (~0.2126)
        def setup_cc(b, surf):
            c1 = b.add_node("mtlx:constant", name="C1")
            c1.set_signature("color3")
            c1.set_param_value("value", (1.0, 0.0, 0.0))
            cc = b.add_node("mtlx:colorcorrect", name="CC")
            cc.set_param_value("saturation", 0.0)
            b.connect(c1.id, "out", cc.id, "in")
            b.connect(cc.id, "out", surf.id, "base_color")

        _, _, arr = _compile_mtlx_subgraph(setup_cc)
        px = arr[64, 64]
        self.assertAlmostEqual(px[0], px[1], places=2)
        self.assertAlmostEqual(px[1], px[2], places=2)
        self.assertAlmostEqual(px[0], 0.2126, delta=0.03)

        # Blackbody: 2500K (warm: R > B) vs 12000K (cool: B > R)
        def setup_bb_warm(b, surf):
            bb = b.add_node("mtlx:blackbody", name="BB")
            bb.set_param_value("temperature", 2500.0)
            b.connect(bb.id, "out", surf.id, "base_color")

        def setup_bb_cool(b, surf):
            bb = b.add_node("mtlx:blackbody", name="BB")
            bb.set_param_value("temperature", 12000.0)
            b.connect(bb.id, "out", surf.id, "base_color")

        _, _, warm = _compile_mtlx_subgraph(setup_bb_warm)
        _, _, cool = _compile_mtlx_subgraph(setup_bb_cool)
        self.assertGreater(warm[64, 64, 0], warm[64, 64, 2] + 0.3)
        self.assertGreater(cool[64, 64, 2], cool[64, 64, 0] + 0.1)

        # Image -> Invert actually modifies the image (regression check for compiler order!)
        def setup_img_inv(b, surf):
            img = b.add_node("mtlx:image", name="Img")
            img.set_signature("color3")
            img.set_param_value("file", self.tex_red)
            inv = b.add_node("mtlx:invert", name="Inv")
            inv.set_signature("color3")
            b.connect(img.id, "out", inv.id, "in")
            b.connect(inv.id, "out", surf.id, "base_color")

        _, ir, arr = _compile_mtlx_subgraph(setup_img_inv)
        self.assertIsNotNone(ir.diffuse_tex_path)
        self.assertNotEqual(os.path.normpath(ir.diffuse_tex_path), os.path.normpath(self.tex_red))
        self.assertLess(arr[64, 64, 0], 0.2)
        self.assertGreater(arr[64, 64, 1], 0.8)
        self.assertGreater(arr[64, 64, 2], 0.8)

    def test_05_procedural_3d_2d_triplanar_bump_and_channel_nodes(self):
        # UnifiedNoise3D produces spatial variance (not flat)
        def setup_unoise(b, surf):
            n = b.add_node("mtlx:unifiednoise3d", name="UNoise")
            n.set_param_value("freq", (4.0, 4.0, 4.0))
            b.connect(n.id, "out", surf.id, "base_color")

        _, ir, arr = _compile_mtlx_subgraph(setup_unoise)
        self.assertIsNotNone(ir.proc3d_spec)
        self.assertGreater(float(np.std(arr)), 0.05)

        # Checkerboard has both color1 and color2 and compiles to razor-sharp analytic GPU mode=7
        def setup_chk(b, surf):
            n = b.add_node("mtlx:checkerboard", name="Chk")
            n.set_param_value("color1", (1.0, 0.0, 0.0))
            n.set_param_value("color2", (0.0, 0.0, 1.0))
            n.set_param_value("uvtiling", (128.0, 128.0))
            b.connect(n.id, "out", surf.id, "base_color")

        _, ir_chk, arr = _compile_mtlx_subgraph(setup_chk)
        self.assertIsNotNone(ir_chk.proc3d_spec)
        self.assertEqual(ir_chk.proc3d_spec.get("mode"), 7)
        self.assertEqual(ir_chk.proc3d_spec.get("freq")[:2], (128.0, 128.0))
        self.assertIsNone(ir_chk.diffuse_tex_path)
        self.assertGreater(float(arr[..., 0].max()), 0.9)
        self.assertGreater(float(arr[..., 2].max()), 0.9)

        # TriplanarProjection with distinct R/G/B files on X/Y/Z blends all 3 channels!
        def setup_tri(b, surf):
            n = b.add_node("mtlx:triplanarprojection", name="Tri")
            n.set_signature("color3")
            n.set_param_value("filex", self.tex_red)
            n.set_param_value("filey", self.tex_green)
            n.set_param_value("filez", self.tex_blue)
            n.set_param_value("blend", 0.5)
            b.connect(n.id, "out", surf.id, "base_color")

        _, ir, arr = _compile_mtlx_subgraph(setup_tri)
        self.assertIsNotNone(ir.proc3d_spec)
        self.assertEqual(ir.proc3d_spec.get("mode"), 6)
        self.assertGreater(float(arr[..., 0].max()), 0.65)
        self.assertGreater(float(arr[..., 1].max()), 0.65)
        self.assertGreater(float(arr[..., 2].max()), 0.65)

        # Bump from WorleyNoise3D produces a valid tangent-space normal map (B > 0.5, XY vary)
        def setup_bump(b, surf):
            w = b.add_node("mtlx:worleynoise3d", name="Worley")
            bump = b.add_node("mtlx:bump", name="Bump")
            bump.set_param_value("scale", 1.5)
            b.connect(w.id, "out", bump.id, "height")
            b.connect(bump.id, "out", surf.id, "geometry_normal")

        _, ir, arr = _compile_mtlx_subgraph(setup_bump, target_input="geometry_normal")
        self.assertIsNotNone(ir.proc3d_spec)
        self.assertTrue((int(ir.proc3d_spec.get("channel_mask", 0)) & 8) != 0)
        self.assertGreater(float(arr[..., 2].mean()), 0.65)
        self.assertGreater(float(np.std(arr[..., 0])), 0.03)

        # Separate3 + Combine3 roundtrip with channel swap (RGB -> BGR)
        def setup_sep_comb(b, surf):
            c = b.add_node("mtlx:constant", name="C")
            c.set_signature("color3")
            c.set_param_value("value", (0.9, 0.5, 0.1))
            sep = b.add_node("mtlx:separate3", name="Sep")
            sep.set_signature("color3")
            comb = b.add_node("mtlx:combine3", name="Comb")
            comb.set_signature("color3")
            b.connect(c.id, "out", sep.id, "in")
            b.connect(sep.id, "outb", comb.id, "in1")
            b.connect(sep.id, "outg", comb.id, "in2")
            b.connect(sep.id, "outr", comb.id, "in3")
            b.connect(comb.id, "out", surf.id, "base_color")

        _, _, arr = _compile_mtlx_subgraph(setup_sep_comb)
        np.testing.assert_allclose(arr[64, 64], [0.1, 0.5, 0.9], atol=0.02)

        # Procedural Opacity & Emission channels compile to textures
        def setup_op_em(b, surf):
            chk = b.add_node("mtlx:checkerboard", name="OpChk")
            bb = b.add_node("mtlx:blackbody", name="EmBB")
            bb.set_param_value("temperature", 3200.0)
            b.connect(chk.id, "out", surf.id, "geometry_opacity")
            b.connect(bb.id, "out", surf.id, "emission_color")

        _, ir, _ = _compile_mtlx_subgraph(setup_op_em)
        self.assertIsNotNone(ir.proc3d_spec)
        self.assertEqual(ir.proc3d_spec.get("mode"), 7)
        self.assertTrue((int(ir.proc3d_spec.get("channel_mask", 0)) & 16) != 0)
        self.assertIsNotNone(ir.emission_tex_path)

    # ------------------------------------------------------------------
    # 3. Realtime Scrubbing & Viewport Crash Stress Test
    # ------------------------------------------------------------------
    def test_06_realtime_interactive_scrubbing_and_crash_safety(self):
        from usd_composer.ui.main_window import ComposerMainWindow

        win = ComposerMainWindow()
        try:
            cube = NodeRegistry.create("cube", name="cube1")
            mlib = NodeRegistry.create("material_library", name="matlib1")
            assign = NodeRegistry.create("assign_material", name="assign1")
            win.graph.add_node(cube)
            win.graph.add_node(mlib)
            win.graph.add_node(assign)
            win.graph.connect(cube.id, "output", mlib.id, "input")
            win.graph.connect(mlib.id, "output", assign.id, "input")
            cube_prim_path = cube.get_param_value("prim_path") or "/World/geo/cube1"
            assign.set_param_value("prim_path", cube_prim_path)

            b = mlib.material_network.create_builder("materialx", name="LiveMat")
            surf = next(n for n in b.nodes.values() if not n.is_output_node)
            assign.set_param_value("material_path", "/World/materials/LiveMat")
            win.graph.set_display_node(assign.id)
            win._cook_graph()

            # Scrub base_color interactively (WITHOUT calling parameter_changed commit!)
            win._on_parameter_interactive_changed(surf.id, "base_color", (0.15, 0.85, 0.25))
            win._on_parameter_interactive_changed(surf.id, "specular_roughness", 0.12)
            win._on_parameter_interactive_changed(surf.id, "base_metalness", 0.9)

            vp_stage = win.viewport_3d.stage
            self.assertIsNotNone(vp_stage)
            resolver = MaterialResolver(material_cache={})
            ir = MaterialCompiler.compile_prim(
                resolver, vp_stage.GetPrimAtPath(cube_prim_path), Usd.TimeCode.Default(), vp_stage
            )
            self.assertAlmostEqual(ir.base_color[0], 0.15, places=2)
            self.assertAlmostEqual(ir.base_color[1], 0.85, places=2)
            self.assertAlmostEqual(ir.base_color[2], 0.25, places=2)
            self.assertAlmostEqual(ir.roughness, 0.12, places=2)
            self.assertAlmostEqual(ir.metallic, 0.9, places=2)

            # Stress test: bad image path, NaN, Inf, huge values must NEVER crash
            img = b.add_node("mtlx:image", name="BadImg")
            img.set_signature("color3")
            b.connect(img.id, "out", surf.id, "base_color")
            win._on_parameter_interactive_changed(img.id, "file", "Z:/nonexistent/path/corrupt_$$$.png")
            win._on_parameter_interactive_changed(surf.id, "specular_roughness", float("nan"))
            win._on_parameter_interactive_changed(surf.id, "base_weight", float("inf"))
            win._on_parameter_interactive_changed(surf.id, "specular_ior", -99999.0)

            # Also test PreviewSurface & MDL builders
            mlib.material_network.create_builder("preview", name="PrevMat")
            mlib.material_network.create_builder("mdl", name="MdlMat")
            assign.set_param_value("material_path", "/World/materials/PrevMat")
            win._cook_graph()
            assign.set_param_value("material_path", "/World/materials/MdlMat")
            win._cook_graph()
        finally:
            win.close()

    # ------------------------------------------------------------------
    # 4. Visual Contact Sheet Generation (24 Shader Nodes)
    # ------------------------------------------------------------------
    def test_07_generate_visual_contact_sheet(self):
        cases: List[Tuple[str, callable, str]] = [
            ("UnifiedNoise3D", lambda b, s: _wire_simple(b, s, "mtlx:unifiednoise3d", {"freq": (3.0, 3.0, 3.0)}), "base_color"),
            ("Noise3D (RGB)", lambda b, s: _wire_simple(b, s, "mtlx:noise3d", {"freq": (3.0, 3.0, 3.0), "amplitude": (1.0, 1.0, 1.0)}, sig="ND_noise3d_color3"), "base_color"),
            ("Fractal3D", lambda b, s: _wire_simple(b, s, "mtlx:fractal3d", {"freq": (3.0, 3.0, 3.0), "octaves": 5}), "base_color"),
            ("WorleyNoise3D", lambda b, s: _wire_simple(b, s, "mtlx:worleynoise3d", {"freq": (3.0, 3.0, 3.0)}), "base_color"),
            ("CellNoise3D", lambda b, s: _wire_simple(b, s, "mtlx:cellnoise3d", {"freq": (3.0, 3.0, 3.0)}), "base_color"),
            ("Checkerboard", lambda b, s: _wire_simple(b, s, "mtlx:checkerboard", {"color1": (0.95, 0.35, 0.1), "color2": (0.1, 0.15, 0.25), "uvtiling": (6.0, 6.0)}), "base_color"),

            ("Ramp4", lambda b, s: _wire_simple(b, s, "mtlx:ramp4", {"valuetl": (1, 0, 0), "valuetr": (1, 1, 0), "valuebl": (0, 0, 1), "valuebr": (0, 1, 0)}, sig="ND_ramp4_color3"), "base_color"),
            ("RampLR", lambda b, s: _wire_simple(b, s, "mtlx:ramplr", {"valuel": (0.1, 0.2, 0.9), "valuer": (1.0, 0.6, 0.1)}, sig="ND_ramplr_color3"), "base_color"),
            ("RampTB", lambda b, s: _wire_simple(b, s, "mtlx:ramptb", {"valuet": (0.9, 0.1, 0.5), "valueb": (0.1, 0.8, 0.7)}, sig="ND_ramptb_color3"), "base_color"),
            ("SplitLR", lambda b, s: _wire_simple(b, s, "mtlx:splitlr", {"valuel": (0.9, 0.2, 0.2), "valuer": (0.2, 0.8, 0.3), "center": 0.5}, sig="ND_splitlr_color3"), "base_color"),
            ("SplitTB", lambda b, s: _wire_simple(b, s, "mtlx:splittb", {"valuet": (0.2, 0.4, 0.95), "valueb": (0.95, 0.8, 0.15), "center": 0.5}, sig="ND_splittb_color3"), "base_color"),
            ("Triplanar RGB", lambda b, s: _wire_simple(b, s, "mtlx:triplanarprojection", {"filex": self.tex_red, "filey": self.tex_green, "filez": self.tex_blue, "blend": 0.5}, sig="ND_triplanarprojection_color3"), "base_color"),

            ("TiledImage 2x2", lambda b, s: _wire_simple(b, s, "mtlx:tiledimage", {"file": self.tex_quad, "uvtiling": (2.0, 2.0)}, sig="ND_tiledimage_color3"), "base_color"),
            ("Bump (Worley)", _wire_bump_worley, "geometry_normal"),
            ("NormalMap", lambda b, s: _wire_simple(b, s, "mtlx:normalmap", {"in": (0.7, 0.3, 0.9), "scale": 1.5}), "geometry_normal"),
            ("Blackbody 2500K", lambda b, s: _wire_simple(b, s, "mtlx:blackbody", {"temperature": 2500.0}), "base_color"),
            ("Blackbody 6500K", lambda b, s: _wire_simple(b, s, "mtlx:blackbody", {"temperature": 6500.0}), "base_color"),
            ("Blackbody 12000K", lambda b, s: _wire_simple(b, s, "mtlx:blackbody", {"temperature": 12000.0}), "base_color"),

            ("Multiply (Ramp*Chk)", _wire_mul_ramp_chk, "base_color"),
            ("Mix (Noise+Ramp)", _wire_mix_noise_ramp, "base_color"),
            ("Invert (Quad)", lambda b, s: _wire_filter(b, s, self.tex_quad, "mtlx:invert", {}, sig="ND_invert_color3"), "base_color"),
            ("ColorCorrect (Desat)", lambda b, s: _wire_filter(b, s, self.tex_quad, "mtlx:colorcorrect", {"saturation": 0.0, "contrast": 1.3}), "base_color"),
            ("HSVAdjust (Hue+0.33)", lambda b, s: _wire_filter(b, s, self.tex_quad, "mtlx:hsvadjust", {"amount": (0.33, 1.0, 1.0)}), "base_color"),
            ("Overlay (Grad+Chk)", _wire_overlay_grad_chk, "base_color"),
        ]

        cols = 6
        rows = (len(cases) + cols - 1) // cols
        tile = 128
        label_h = 22
        pad = 8
        sheet_w = cols * (tile + pad) + pad
        sheet_h = rows * (tile + label_h + pad) + pad
        sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 24, 28))
        draw = ImageDraw.Draw(sheet)

        for idx, (label, fn, tgt) in enumerate(cases):
            _, _, arr = _compile_mtlx_subgraph(fn, target_input=tgt)
            self.assertIsNotNone(arr, f"Visual case failed: {label}")
            im = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="RGB")
            r, c = divmod(idx, cols)
            x = pad + c * (tile + pad)
            y = pad + r * (tile + label_h + pad)
            sheet.paste(im, (x, y))
            draw.text((x + 3, y + tile + 4), label[:20], fill=(225, 225, 232))

        with tempfile.TemporaryDirectory() as artifact_dir:
            out_png = os.path.join(artifact_dir, "material_nodes_contact_sheet.png")
            sheet.save(out_png)
            self.assertTrue(os.path.isfile(out_png))

    # ------------------------------------------------------------------
    # 5. True 3D GPU Noise Types, Amplitude/Pivot, Triplanar & UI Wires
    # ------------------------------------------------------------------
    def test_08_true_3d_noise_types_amplitude_pivot_and_triplanar_gpu_spec(self):
        # 1. UnifiedNoise3D `type` CHOICE ('Perlin'|'Cell'|'Worley'|'Fractal') must produce 4 distinct outputs & GPU modes
        arrays = {}
        expected_modes = {"Perlin": 1, "Cell": 2, "Worley": 3, "Fractal": 4}
        for tname, exp_mode in expected_modes.items():
            def _setup(b, s, tn=tname):
                n = b.add_node("mtlx:unifiednoise3d", name="UN")
                n.set_param_value("type", tn)
                n.set_param_value("freq", (3.0, 3.0, 3.0))
                b.connect(n.id, "out", s.id, "base_color")

            _, ir, arr = _compile_mtlx_subgraph(_setup)
            self.assertIsNotNone(ir.proc3d_spec, f"Missing proc3d_spec for {tname}")
            self.assertEqual(ir.proc3d_spec["mode"], exp_mode, f"Wrong GPU mode for {tname}")
            self.assertEqual(ir.proc3d_spec["channel_mask"] & 1, 1)
            arrays[tname] = arr

        # Every pair of noise types must be visibly different
        self.assertGreater(float(np.mean(np.abs(arrays["Perlin"] - arrays["Cell"]))), 0.05)
        self.assertGreater(float(np.mean(np.abs(arrays["Perlin"] - arrays["Worley"]))), 0.05)
        self.assertGreater(float(np.mean(np.abs(arrays["Cell"] - arrays["Worley"]))), 0.05)

        # 2. WorleyNoise3D `style`: Distance vs Solid
        def _w_dist(b, s):
            n = b.add_node("mtlx:worleynoise3d", name="W")
            n.set_param_value("style", "Distance")
            b.connect(n.id, "out", s.id, "base_color")

        def _w_solid(b, s):
            n = b.add_node("mtlx:worleynoise3d", name="W")
            n.set_param_value("style", "Solid")
            b.connect(n.id, "out", s.id, "base_color")

        _, ir_d, arr_d = _compile_mtlx_subgraph(_w_dist)
        _, ir_s, arr_s = _compile_mtlx_subgraph(_w_solid)
        self.assertFalse(ir_d.proc3d_spec["worley_solid"])
        self.assertTrue(ir_s.proc3d_spec["worley_solid"])
        self.assertGreater(float(np.mean(np.abs(arr_d - arr_s))), 0.05)

        # 3. Noise3D amplitude & pivot must visibly affect output AND GPU proc3d_spec
        def _n_low_piv(b, s):
            n = b.add_node("mtlx:noise3d", name="N")
            n.set_param_value("amplitude", (0.2, 0.2, 0.2))
            n.set_param_value("pivot", -0.25)
            b.connect(n.id, "out", s.id, "base_color")

        def _n_hi_piv(b, s):
            n = b.add_node("mtlx:noise3d", name="N")
            n.set_param_value("amplitude", (1.5, 1.5, 1.5))
            n.set_param_value("pivot", 0.35)
            b.connect(n.id, "out", s.id, "base_color")

        _, ir_lo, arr_lo = _compile_mtlx_subgraph(_n_low_piv)
        _, ir_hi, arr_hi = _compile_mtlx_subgraph(_n_hi_piv)
        self.assertAlmostEqual(ir_lo.proc3d_spec["pivot"], -0.25, places=2)
        self.assertAlmostEqual(ir_hi.proc3d_spec["pivot"], 0.35, places=2)
        self.assertGreater(float(arr_hi.mean()), float(arr_lo.mean()) + 0.2)

        # 4. TriplanarProjection produces GPU proc3d_spec mode==6 with all 3 files + blend + upaxis
        def _tri(b, s):
            n = b.add_node("mtlx:triplanarprojection", name="Tri")
            n.set_signature("color3")
            n.set_param_value("filex", self.tex_red)
            n.set_param_value("filey", self.tex_green)
            n.set_param_value("filez", self.tex_blue)
            n.set_param_value("blend", 0.35)
            n.set_param_value("upaxis", "Z")
            b.connect(n.id, "out", s.id, "base_color")

        _, ir_tri, _ = _compile_mtlx_subgraph(_tri)
        self.assertIsNotNone(ir_tri.proc3d_spec)
        self.assertEqual(ir_tri.proc3d_spec["mode"], 6)
        self.assertEqual(ir_tri.proc3d_spec["upaxis"], 2)
        self.assertAlmostEqual(ir_tri.proc3d_spec["blend"], 0.35, places=2)
        self.assertEqual(ir_tri.proc3d_spec["filex"], self.tex_red)
        self.assertEqual(ir_tri.proc3d_spec["filey"], self.tex_green)
        self.assertEqual(ir_tri.proc3d_spec["filez"], self.tex_blue)

    def test_09_material_network_ui_both_ends_rewire_y_cut_and_swapped_port_colors(self):
        from PySide6.QtCore import QPointF
        from PySide6.QtGui import QPainterPath
        from usd_composer.ui.material_network.panel import MaterialNetworkPanel
        from usd_composer.ui.material_network.port_item import PORT_TYPE_COLORS

        # 1. Float and Color port colors swapped
        self.assertEqual(PORT_TYPE_COLORS["float"], "#56d4e8")
        self.assertEqual(PORT_TYPE_COLORS["color3"], "#88d47a")

        # 2. Y-cut path slices intersecting wire cleanly
        mlib = NodeRegistry.create("material_library", name="cut_lib")
        b = mlib.material_network.create_builder("materialx", name="CutMat")
        surf = next(n for n in b.nodes.values() if not n.is_output_node)
        noise = b.add_node("mtlx:unifiednoise3d", name="N", position=(-280.0, 0.0))
        b.connect(noise.id, "out", surf.id, "base_color")
        self.assertEqual(len(b.connections), 2)  # noise->surf + surf->output

        panel = MaterialNetworkPanel()
        try:
            panel.set_material_library(mlib)
            panel.dive_into(b.id)
            sc = panel.scene
            self.assertEqual(len(sc.wire_items), 2)

            # Slice vertically across the midpoint of the noise->surf wire
            w_noise = next(w for w in sc.wire_items if w.source_port.node_id == noise.id)
            mid = w_noise.path().pointAtPercent(0.5)
            cut = QPainterPath(QPointF(mid.x(), mid.y() - 40.0))
            cut.lineTo(QPointF(mid.x(), mid.y() + 40.0))
            cut_count = sc.cut_wires_along_path(cut)
            self.assertEqual(cut_count, 1)
            self.assertEqual(len(b.connections), 1)
        finally:
            panel.close()

    def test_10_fractal_octaves_lacunarity_diminish_and_rtx_mat20_and_copy_paste_undo(self):
        from PySide6.QtCore import QPointF
        from PySide6.QtGui import QUndoStack
        from usd_composer.ui.material_network.panel import MaterialNetworkPanel

        # 1. Fractal3D octaves/lacunarity/diminish visibly change output & pack into RTX to_mat20()
        def _f_low(b, s):
            f = b.add_node("mtlx:fractal3d", name="F")
            f.set_param_value("octaves", 1)
            f.set_param_value("lacunarity", 1.5)
            f.set_param_value("diminish", 0.2)
            b.connect(f.id, "out", s.id, "base_color")

        def _f_hi(b, s):
            f = b.add_node("mtlx:fractal3d", name="F")
            f.set_param_value("octaves", 7)
            f.set_param_value("lacunarity", 3.5)
            f.set_param_value("diminish", 0.85)
            b.connect(f.id, "out", s.id, "base_color")

        _, ir_lo, arr_lo = _compile_mtlx_subgraph(_f_low)
        _, ir_hi, arr_hi = _compile_mtlx_subgraph(_f_hi)
        self.assertGreater(float(np.mean(np.abs(arr_hi - arr_lo))), 0.04)

        m20 = ir_hi.to_mat20(tri_slots=(3, 4, 5))
        self.assertEqual(m20.shape, (20, 4))
        self.assertEqual(int(round(m20[14, 0])), 4)   # Fractal mode
        self.assertEqual(int(round(m20[14, 3])), 7)   # octaves
        self.assertAlmostEqual(float(m20[16, 3]), 3.5, places=2)  # lacunarity
        self.assertAlmostEqual(float(m20[17, 3]), 0.85, places=2)  # diminish
        self.assertEqual(tuple(int(round(x)) for x in m20[19, :3]), (3, 4, 5))

        # 2. Multi-select Copy/Paste (preserving internal wires), Alt+Drag clone, and QUndoStack Undo/Redo
        mlib = NodeRegistry.create("material_library", name="undo_lib")
        b = mlib.material_network.create_builder("materialx", name="UndoMat")
        surf = next(n for n in b.nodes.values() if not n.is_output_node)
        n1 = b.add_node("mtlx:unifiednoise3d", name="N1", position=(-400.0, 0.0))
        n2 = b.add_node("mtlx:invert", name="Inv1", position=(-200.0, 0.0))
        b.connect(n1.id, "out", n2.id, "in")
        b.connect(n2.id, "out", surf.id, "base_color")

        undo_stack = QUndoStack()
        panel = MaterialNetworkPanel()
        panel.scene.undo_stack = undo_stack
        try:
            panel.set_material_library(mlib)
            panel.dive_into(b.id)
            sc = panel.scene

            # Multi-select N1 + Inv1 and Copy/Paste -> should clone BOTH nodes + internal wire N1->Inv1
            sc.clearSelection()
            sc.shader_items[n1.id].setSelected(True)
            sc.shader_items[n2.id].setSelected(True)
            self.assertTrue(sc.copy_selected())
            pasted_ids = sc.paste_clipboard(target_pos=QPointF(-300.0, 200.0), record_undo=True)
            self.assertEqual(len(pasted_ids), 2)
            cur_b = mlib.material_network.builders[b.id]
            self.assertEqual(len(cur_b.nodes), 6)
            # Internal connection between the 2 pasted nodes was preserved!
            pasted_set = set(pasted_ids)
            internal = [c for c in cur_b.connections if c.source_node_id in pasted_set and c.target_node_id in pasted_set]
            self.assertEqual(len(internal), 1)

            # Undo Paste -> back to 4 nodes
            undo_stack.undo()
            self.assertEqual(len(mlib.material_network.builders[b.id].nodes), 4)

            # Redo Paste -> back to 6 nodes
            undo_stack.redo()
            self.assertEqual(len(mlib.material_network.builders[b.id].nodes), 6)

            # Alt+Drag clone in place -> commits atomic undo step
            sc.clearSelection()
            sc.shader_items[n1.id].setSelected(True)
            sc.shader_items[n2.id].setSelected(True)
            cloned_ids = sc.clone_selected_in_place_for_alt_drag()
            self.assertEqual(len(cloned_ids), 2)
            sc.commit_alt_drag_undo()
            self.assertEqual(len(mlib.material_network.builders[b.id].nodes), 8)
            undo_stack.undo()
            self.assertEqual(len(mlib.material_network.builders[b.id].nodes), 6)
        finally:
            panel.close()

    # ------------------------------------------------------------------
    # 5. M-1: Emission 0.0, Spec Defaults, Sdr Conversions & Separate3/4
    # ------------------------------------------------------------------
    def test_09_m1_emission_zero_and_spec_defaults(self):
        from pxr import Usd, UsdGeom
        from usd_composer.core.material_network import MaterialNetworkGraph
        from usd_composer.core.material_usd_author import author_material_network
        from usd_composer.renderer.material_compiler import MaterialCompiler
        from usd_composer.renderer.prim_extractors import MaterialResolver

        # 1. OpenPBR: emission_luminance=0.0 with non-white emission_color stays dark
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Sphere.Define(stage, "/World/Sphere")
        net = MaterialNetworkGraph()
        b_pbr = net.create_builder("materialx", name="OpenPBR_Em0")
        surf_pbr = next(n for n in b_pbr.nodes.values() if not n.is_output_node)
        surf_pbr.set_param_value("emission_luminance", 0.0)
        surf_pbr.set_param_value("emission_color", (1.0, 0.25, 0.05))
        author_material_network(stage, "/World/materials", net)

        prim = stage.GetPrimAtPath("/World/Sphere")
        from pxr import UsdShade
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            UsdShade.Material(stage.GetPrimAtPath("/World/materials/OpenPBR_Em0"))
        )
        resolver = MaterialResolver()
        ir = MaterialCompiler.compile_prim(resolver, prim, Usd.TimeCode.Default(), stage)
        self.assertEqual(ir.shader_model, "openpbr")
        self.assertAlmostEqual(ir.emission_weight, 0.0, places=5)
        mat12 = ir.to_mat12()
        self.assertAlmostEqual(float(mat12[11, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(mat12[11, 1]), 0.0, places=5)
        self.assertAlmostEqual(float(mat12[11, 2]), 0.0, places=5)
        # OpenPBR spec defaults
        self.assertAlmostEqual(ir.base_color[0], 0.8, places=4)
        self.assertAlmostEqual(ir.roughness, 0.3, places=4)

        # 2. StandardSurface: emission=0.0 with non-black emission_color stays dark + spec defaults
        stage2 = Usd.Stage.CreateInMemory()
        UsdGeom.Sphere.Define(stage2, "/World/Sphere")
        net2 = MaterialNetworkGraph()
        b_ss = net2.create_builder("materialx", name="StdSurf_Em0")
        for nid in list(b_ss.nodes.keys()):
            if not b_ss.nodes[nid].is_output_node:
                b_ss.remove_node(nid)
        out_ss = next(n for n in b_ss.nodes.values() if n.is_output_node)
        ss = b_ss.add_node("mtlx:standard_surface", name="StdSurf")
        ss.set_param_value("emission", 0.0)
        ss.set_param_value("emission_color", (0.2, 0.9, 0.4))
        b_ss.connect(ss.id, "out", out_ss.id, "surface")
        author_material_network(stage2, "/World/materials", net2)

        prim2 = stage2.GetPrimAtPath("/World/Sphere")
        UsdShade.MaterialBindingAPI.Apply(prim2).Bind(
            UsdShade.Material(stage2.GetPrimAtPath("/World/materials/StdSurf_Em0"))
        )
        ir2 = MaterialCompiler.compile_prim(MaterialResolver(), prim2, Usd.TimeCode.Default(), stage2)
        self.assertEqual(ir2.shader_model, "standard_surface")
        self.assertAlmostEqual(ir2.emission_weight, 0.0, places=5)
        self.assertAlmostEqual(ir2.base_weight, 1.0, places=4)
        self.assertAlmostEqual(ir2.roughness, 0.2, places=4)

        # 3. UsdPreviewSurface: emissiveColor without weight still emits at weight=1.0
        stage3 = Usd.Stage.CreateInMemory()
        UsdGeom.Sphere.Define(stage3, "/World/Sphere")
        net3 = MaterialNetworkGraph()
        b_prev = net3.create_builder("preview", name="PrevEm")
        prev_sh = next(n for n in b_prev.nodes.values() if not n.is_output_node)
        prev_sh.set_param_value("emissiveColor", (0.9, 0.3, 0.1))
        author_material_network(stage3, "/World/materials", net3)
        prim3 = stage3.GetPrimAtPath("/World/Sphere")
        UsdShade.MaterialBindingAPI.Apply(prim3).Bind(
            UsdShade.Material(stage3.GetPrimAtPath("/World/materials/PrevEm"))
        )
        ir3 = MaterialCompiler.compile_prim(MaterialResolver(), prim3, Usd.TimeCode.Default(), stage3)
        self.assertEqual(ir3.shader_model, "usd_preview_surface")
        self.assertAlmostEqual(ir3.emission_weight, 1.0, places=5)
        self.assertAlmostEqual(ir3.emission_color[0], 0.9, places=4)

    def test_10_m1_sdr_validated_type_conversion_nodes(self):
        from pxr import Sdr, Usd
        from usd_composer.core.material_network import MaterialNetworkGraph
        from usd_composer.core.material_usd_author import author_material_network

        stage = Usd.Stage.CreateInMemory()
        net = MaterialNetworkGraph()
        b = net.create_builder("materialx", name="ConvMat")
        surf = next(n for n in b.nodes.values() if not n.is_output_node)

        # float -> color3 => ND_convert_float_color3
        noise = b.add_node("mtlx:unifiednoise3d", name="UNoise")
        b.connect(noise.id, "out", surf.id, "base_color")

        # color3 -> float => ND_luminance_color3 (NOT invalid ND_convert_color3_float!)
        col_c = b.add_node("mtlx:constant", name="ColConst")
        col_c.set_signature("color3")
        col_c.set_param_value("value", (0.5, 0.5, 0.5))
        b.connect(col_c.id, "out", surf.id, "specular_roughness")

        # vector3 -> float => ND_extract_vector3 (NOT invalid ND_convert_vector3_float!)
        vec_c = b.add_node("mtlx:constant", name="VecConst")
        vec_c.set_signature("vector3")
        vec_c.set_param_value("value", (0.75, 0.25, 0.0))
        b.connect(vec_c.id, "out", surf.id, "base_metalness")

        author_material_network(stage, "/World/materials", net)
        usda = stage.GetRootLayer().ExportToString()
        self.assertIn("ND_convert_float_color3", usda)
        self.assertIn("ND_luminance_color3", usda)
        self.assertIn("ND_extract_vector3", usda)
        self.assertNotIn("ND_convert_color3_float", usda)
        self.assertNotIn("ND_convert_vector3_float", usda)

        # Every authored shader info:id must exist in Sdr.Registry
        reg = Sdr.Registry()
        for prim in stage.Traverse():
            if prim.GetTypeName() == "Shader":
                sid = prim.GetAttribute("info:id").Get()
                self.assertIsNotNone(reg.GetShaderNodeByIdentifier(sid), f"Invalid Sdr id: {sid}")

    def test_11_m1_separate3_separate4_proc3d_and_gpu_textures(self):
        from PIL import Image
        from usd_composer.renderer.procedural_mtlx import evaluate_procedural_to_array
        from pxr import Usd, UsdGeom, UsdShade
        from usd_composer.core.material_network import MaterialNetworkGraph
        from usd_composer.core.material_usd_author import author_material_network
        from usd_composer.renderer.material_compiler import MaterialCompiler
        from usd_composer.renderer.prim_extractors import MaterialResolver

        # 1. Noise3D(color3) -> Separate3.outg -> specular_roughness (GPU proc3d, swizzle=1, no CPU bake)
        def setup_noise_sep(b, surf):
            n = b.add_node("mtlx:noise3d", name="N3D")
            n.set_signature("color3")
            sep = b.add_node("mtlx:separate3", name="Sep")
            sep.set_signature("color3")
            b.connect(n.id, "out", sep.id, "in")
            b.connect(sep.id, "outg", surf.id, "specular_roughness")

        _, ir_noise, _ = _compile_mtlx_subgraph(setup_noise_sep, target_input="specular_roughness")
        self.assertIsNone(ir_noise.roughness_tex_path)
        self.assertIsNotNone(ir_noise.proc3d_spec)
        self.assertTrue((int(ir_noise.proc3d_spec.get("channel_mask", 0)) & 2) != 0)
        self.assertEqual(ir_noise.proc3d_spec.get("channel_swizzle"), 1)
        m20 = ir_noise.to_mat20()
        p3d_flags = int(round(float(m20[14, 2])))
        self.assertEqual((p3d_flags >> 3) & 7, 2)  # 1-based channel 1 (G) + 1 = 2

        # 2. Image -> Separate3.outr -> base_metalness (preserves full-res GPU texture, no CPU bake)
        def setup_img_sep(b, surf):
            im = b.add_node("mtlx:image", name="Img")
            im.set_signature("color3")
            im.set_param_value("file", self.tex_red)
            sep = b.add_node("mtlx:separate3", name="Sep")
            sep.set_signature("color3")
            b.connect(im.id, "out", sep.id, "in")
            b.connect(sep.id, "outr", surf.id, "base_metalness")

        _, ir_img, _ = _compile_mtlx_subgraph(setup_img_sep, target_input="base_metalness")
        self.assertEqual(os.path.normpath(ir_img.metallic_tex_path or ""), os.path.normpath(self.tex_red))
        self.assertEqual(ir_img.tex_channel_swizzle.get("metallic"), 0)
        m14 = ir_img.to_mat14()
        orm_mask = int(round(float(m14[13, 2])))
        self.assertEqual((orm_mask >> 5) & 7, 1)  # metallic swizzle R (0+1=1)

        # 3. Image(RGBA) -> Separate4.outa -> geometry_opacity (preserves GPU texture + Alpha=0.25)
        rgba_path = os.path.join(os.path.dirname(self.tex_red), "rgba_alpha.png")
        rgba_arr = np.zeros((64, 64, 4), dtype=np.uint8)
        rgba_arr[..., 0] = 250  # R ~ 0.98
        rgba_arr[..., 3] = 64   # A ~ 0.25
        Image.fromarray(rgba_arr, mode="RGBA").save(rgba_path)

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Sphere.Define(stage, "/World/Sphere")
        net = MaterialNetworkGraph()
        b = net.create_builder("materialx", name="AlphaSepMat")
        surf = next(n for n in b.nodes.values() if not n.is_output_node)
        im4 = b.add_node("mtlx:image", name="Img4")
        im4.set_signature("color4")
        im4.set_param_value("file", rgba_path)
        sep4 = b.add_node("mtlx:separate4", name="Sep4")
        sep4.set_signature("color4")
        b.connect(im4.id, "out", sep4.id, "in")
        b.connect(sep4.id, "outa", surf.id, "geometry_opacity")
        author_material_network(stage, "/World/materials", net)

        prim = stage.GetPrimAtPath("/World/Sphere")
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            UsdShade.Material(stage.GetPrimAtPath("/World/materials/AlphaSepMat"))
        )
        resolver = MaterialResolver()
        ir_op = MaterialCompiler.compile_prim(resolver, prim, Usd.TimeCode.Default(), stage)
        self.assertEqual(os.path.normpath(ir_op.opacity_tex_path or ""), os.path.normpath(rgba_path))
        self.assertEqual(ir_op.tex_channel_swizzle.get("opacity"), 3)
        m14_op = ir_op.to_mat14()
        self.assertEqual((int(round(float(m14_op[13, 2]))) >> 8) & 7, 4)  # opacity swizzle A (3+1=4)

        # Also verify CPU fallback evaluator reads Alpha (~0.25), not Red (~0.98)
        sh_prim = next(p for p in stage.Traverse() if p.GetTypeName() == "Shader" and "open_pbr" in str(p.GetAttribute("info:id").Get()).lower())
        op_in = UsdShade.Shader(sh_prim).GetInput("geometry_opacity")
        op_arr = evaluate_procedural_to_array(op_in, Usd.TimeCode.Default(), stage, resolver, size=64)
        self.assertIsNotNone(op_arr)
        self.assertLess(float(op_arr[32, 32, 0]), 0.35)


def _set_sig_or_sdr(node, sig_or_sdr: str):
    if not node.set_signature(sig_or_sdr):
        reg = MaterialKitRegistry.get_instance()
        spec = reg.get_spec(node.spec_id)
        if spec:
            for k, v in spec.signatures.items():
                if v == sig_or_sdr or k == sig_or_sdr:
                    node.set_signature(k)
                    return


def _wire_simple(b, surf, spec_id: str, params: Dict[str, object], sig: Optional[str] = None, target: str = "base_color"):
    n = b.add_node(spec_id, name="Node")
    if sig:
        _set_sig_or_sdr(n, sig)
    for k, v in params.items():
        if k in n.parameters:
            n.set_param_value(k, v)
    b.connect(n.id, "out", surf.id, "geometry_normal" if "normal" in spec_id else target)


def _wire_bump_worley(b, surf):
    w = b.add_node("mtlx:worleynoise3d", name="Worley")
    w.set_param_value("freq", (4.0, 4.0, 4.0))
    bump = b.add_node("mtlx:bump", name="Bump")
    bump.set_param_value("scale", 2.0)
    b.connect(w.id, "out", bump.id, "height")
    b.connect(bump.id, "out", surf.id, "geometry_normal")


def _wire_mul_ramp_chk(b, surf):
    r = b.add_node("mtlx:ramplr", name="Ramp")
    r.set_signature("color3")
    r.set_param_value("valuel", (0.2, 0.2, 1.0))
    r.set_param_value("valuer", (1.0, 0.9, 0.2))
    c = b.add_node("mtlx:checkerboard", name="Chk")
    c.set_param_value("color1", (1.0, 1.0, 1.0))
    c.set_param_value("color2", (0.25, 0.25, 0.25))
    c.set_param_value("uvtiling", (6.0, 6.0))
    m = b.add_node("mtlx:multiply", name="Mul")
    m.set_signature("color3")
    b.connect(r.id, "out", m.id, "in1")
    b.connect(c.id, "out", m.id, "in2")
    b.connect(m.id, "out", surf.id, "base_color")


def _wire_mix_noise_ramp(b, surf):
    n = b.add_node("mtlx:unifiednoise3d", name="Mask")
    n.set_param_value("freq", (3.0, 3.0, 3.0))
    mx = b.add_node("mtlx:mix", name="Mix")
    mx.set_signature("color3")
    mx.set_param_value("fg", (1.0, 0.3, 0.1))
    mx.set_param_value("bg", (0.1, 0.3, 0.9))
    b.connect(n.id, "out", mx.id, "mix")
    b.connect(mx.id, "out", surf.id, "base_color")


def _wire_filter(b, surf, img_path: str, op_spec: str, params: Dict[str, object], sig: Optional[str] = None):
    im = b.add_node("mtlx:image", name="Img")
    im.set_signature("color3")
    im.set_param_value("file", img_path)
    op = b.add_node(op_spec, name="Op")
    if sig:
        _set_sig_or_sdr(op, sig)
    for k, v in params.items():
        if k in op.parameters:
            op.set_param_value(k, v)
    b.connect(im.id, "out", op.id, "in")
    b.connect(op.id, "out", surf.id, "base_color")


def _wire_overlay_grad_chk(b, surf):
    r = b.add_node("mtlx:ramp4", name="R4")
    r.set_signature("color3")
    r.set_param_value("valuetl", (1.0, 0.2, 0.2))
    r.set_param_value("valuetr", (0.2, 0.9, 0.2))
    r.set_param_value("valuebl", (0.2, 0.2, 1.0))
    r.set_param_value("valuebr", (1.0, 1.0, 0.2))
    c = b.add_node("mtlx:checkerboard", name="Chk")
    c.set_param_value("color1", (0.85, 0.85, 0.85))
    c.set_param_value("color2", (0.15, 0.15, 0.15))
    c.set_param_value("uvtiling", (6.0, 6.0))
    ov = b.add_node("mtlx:overlay", name="Ov")
    ov.set_signature("color3")
    b.connect(c.id, "out", ov.id, "fg")
    b.connect(r.id, "out", ov.id, "bg")
    b.connect(ov.id, "out", surf.id, "base_color")


if __name__ == "__main__":
    unittest.main()
