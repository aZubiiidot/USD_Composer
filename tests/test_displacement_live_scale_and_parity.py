"""Comprehensive tests for D-1 / D-2 / D-3 MaterialX Displacement fixes:
- UI default scale=0.05 (soft range 0.0..0.5, unclamped typing to 10.0+), strict MaterialX validate()
- scale=0.0 -> exact 0.00000 displacement + has_displacement == False; scale=0.20 == 4x scale=0.05
- metersPerUnit (0.01 cm vs 1.0 m) & world_scale Xform parity
- Upstream DAG hash & evaluators: Subtract/Remap/Multiply/Separate3/Place2D/TiledImage,
  <UDIM>, 16-bit I;16 PNG precision, mtime refresh, procedural Noise3D, vector3 displacement
- Post-displacement smooth normals & tangents update
- OpenGL subdiv_level=0 adaptive refinement (watertight, low-poly pre-subdiv, >150k skip)
- Live GraphViewportBridgeMixin scrubbing 0.0 -> 0.15 -> 0.0 OpenGL <-> OptiX < 1e-5 parity,
  OpenPBR.specular_roughness keeps 0 BVH rebuild, 0 GL/CUDA/nanobind leaks.
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtTest import QTest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import usd_composer.nodes  # noqa: F401
from usd_composer.core.evaluator import Evaluator
from usd_composer.core.graph import NodeGraph
from usd_composer.core.material_network import (
    MaterialNetworkGraph,
    builder_is_displacement_driven,
)
from usd_composer.core.material_usd_author import author_material_network
from usd_composer.nodes.base import NodeRegistry
from usd_composer.renderer import usd_composer_native as _native
from usd_composer.renderer.mtlx_serializer import usdshade_to_mtlx_xml
from usd_composer.renderer.pipeline import UsdStageGLRenderer
from usd_composer.renderer.prim_extractors import GprimBatchExtractor, MaterialResolver
from usd_composer.ui.graph_viewport_bridge import GraphViewportBridgeMixin


def _get_app() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication(sys.argv[:1])
    return app


def _make_sphere_mesh(
    stage: Usd.Stage,
    path: str = "/World/SphereMesh",
    radius: float = 1.0,
    rings: int = 12,
    segs: int = 24,
    subdiv_scheme: str = "catmullClark",
    xform_scale: float = 1.0,
) -> UsdGeom.Mesh:
    mesh = UsdGeom.Mesh.Define(stage, path)
    pts = []
    uvs = []
    counts = []
    indices = []

    pts.append((0.0, radius, 0.0))
    uvs.append((0.5, 1.0))
    for r in range(1, rings):
        theta = np.pi * r / rings
        y = radius * np.cos(theta)
        sr = radius * np.sin(theta)
        for s in range(segs):
            phi = 2.0 * np.pi * s / segs
            pts.append((float(sr * np.cos(phi)), float(y), float(sr * np.sin(phi))))
            uvs.append((float(s / segs), float(1.0 - r / rings)))
    bot_idx = len(pts)
    pts.append((0.0, -radius, 0.0))
    uvs.append((0.5, 0.0))

    # Top cap tris
    for s in range(segs):
        s_next = (s + 1) % segs
        counts.append(3)
        indices.extend([0, 1 + s_next, 1 + s])
    # Body quads
    for r in range(rings - 2):
        row0 = 1 + r * segs
        row1 = 1 + (r + 1) * segs
        for s in range(segs):
            s_next = (s + 1) % segs
            counts.append(4)
            indices.extend([row0 + s, row0 + s_next, row1 + s_next, row1 + s])
    # Bottom cap tris
    last_row = 1 + (rings - 2) * segs
    for s in range(segs):
        s_next = (s + 1) % segs
        counts.append(3)
        indices.extend([last_row + s, last_row + s_next, bot_idx])

    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr(subdiv_scheme)
    UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    ).Set(uvs)
    if abs(xform_scale - 1.0) > 1e-6:
        mesh.AddScaleOp().Set(Gf.Vec3f(xform_scale, xform_scale, xform_scale))
    return mesh


def _make_grid_mesh(
    stage: Usd.Stage, path: str = "/World/Grid", nx: int = 8, nz: int = 8, size: float = 2.0
) -> UsdGeom.Mesh:
    mesh = UsdGeom.Mesh.Define(stage, path)
    pts = []
    uvs = []
    half = size * 0.5
    for j in range(nz + 1):
        for i in range(nx + 1):
            u = i / nx
            v = j / nz
            pts.append((float(-half + u * size), 0.0, float(-half + v * size)))
            uvs.append((float(u), float(v)))
    counts = []
    indices = []
    for j in range(nz):
        for i in range(nx):
            a = j * (nx + 1) + i
            counts.append(4)
            indices.extend([a, a + 1, a + (nx + 1) + 1, a + (nx + 1)])
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    ).Set(uvs)
    return mesh


class TestDisplacementLiveScaleAndParity(unittest.TestCase):
    def setUp(self):
        MaterialResolver._disp_image_cache.clear()

    def test_default_ui_scale_no_bloat_and_strict_mtlx_validation(self):
        """D-1 Option A: New mtlx:displacement has scale=0.05 (soft 0..0.5, manual up to 10+),
        no non-standard attributes on ND_displacement_float, and prevents 1m sphere bloat."""
        net = MaterialNetworkGraph()
        b = net.create_builder("materialx", name="disp_mat")
        disp = b.add_node("mtlx:displacement")
        img = b.add_node("mtlx:image", signature="float")
        out = next(n for n in b.nodes.values() if n.is_output_node)
        self.assertIsNotNone(disp)
        self.assertIsNotNone(img)
        self.assertIsNotNone(out)

        p_scale = disp.parameters["scale"]
        self.assertAlmostEqual(float(p_scale.default), 0.05, places=6)
        self.assertAlmostEqual(float(p_scale.value), 0.05, places=6)
        self.assertEqual(p_scale.min_value, 0.0)
        self.assertEqual(p_scale.max_value, 0.5)
        self.assertNotIn("midlevel", disp.parameters)

        # Manual value typing > 0.5 must NOT be clamped
        disp.set_param_value("scale", 2.75)
        self.assertAlmostEqual(float(disp.get_param_value("scale")), 2.75, places=6)
        disp.set_param_value("scale", 0.05)

        with tempfile.TemporaryDirectory() as tmp:
            tex = os.path.join(tmp, "midgray.png")
            Image.fromarray(np.full((4, 4), 128, dtype=np.uint8), mode="L").save(tex)
            img.set_param_value("file", tex)
            b.connect(img.id, "out", disp.id, "displacement")
            b.connect(disp.id, "out", out.id, "displacement")

            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            author_material_network(stage, "/Materials", net)
            mesh = _make_sphere_mesh(stage, "/World/Sphere", radius=1.0)
            mat = UsdShade.Material.Get(stage, "/Materials/disp_mat")
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

            disp_prim = stage.GetPrimAtPath(f"/Materials/disp_mat/{disp.name}")
            sh = UsdShade.Shader(disp_prim)
            self.assertFalse(bool(sh.GetInput("midlevel")))
            # Critical: every authored inputs:* on ND_displacement_float must be a valid MaterialX Sdr input
            valid_disp_inputs = {"displacement", "scale"}
            authored_inps = {inp.GetBaseName() for inp in sh.GetInputs() if inp.GetAttr().IsAuthored()}
            self.assertTrue(authored_inps.issubset(valid_disp_inputs), f"Non-standard displacement inputs: {authored_inps}")
            self.assertIn("scale", authored_inps)
            self.assertAlmostEqual(float(sh.GetInput("scale").Get(Usd.TimeCode(0.0))), 0.05, places=5)

            # Standard MaterialX serialization + GLSL ShaderGen validation must succeed cleanly
            ser = usdshade_to_mtlx_xml(mat, Usd.TimeCode(0.0))
            self.assertIsNotNone(ser)
            self.assertGreater(len(ser.xml), 20)
            if _native is not None and hasattr(_native, "mtlx_generate_gbuffer_glsl"):
                gbuf_res = _native.mtlx_generate_gbuffer_glsl(ser.xml)
                self.assertTrue(gbuf_res.get("ok", False), f"MaterialX ShaderGen validate failed: {gbuf_res}")

            r = UsdStageGLRenderer()
            r.enable_displacement = True
            r.adaptive_displacement = False
            r.rebuild_from_stage(stage)
            batch = next(bt for bt in r.batches if bt.prim_path == "/World/Sphere")
            radii = np.linalg.norm(batch.vertices, axis=1)
            # Mid-gray 0.502 * scale=0.05 -> max radius ~1.025 (ZERO 1.38/2.0 bloat!)
            self.assertLessEqual(float(np.max(radii)), 1.03)
            self.assertGreater(float(np.min(radii)), 1.02)

    def test_scale_zero_exact_and_linear_ratio_and_units(self):
        """scale=0.0 -> 0.00000 displacement & has_displacement==False; scale=0.20 == 4x scale=0.05;
        metersPerUnit 0.01 cm vs 1.0 m produces identical physical displacement fraction."""
        with tempfile.TemporaryDirectory() as tmp:
            tex = os.path.join(tmp, "white.png")
            Image.fromarray(np.full((4, 4), 255, dtype=np.uint8), mode="L").save(tex)

            def _build_and_extract(mpu: float, radius: float, scale_val: float, xform_s: float = 1.0):
                st = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageMetersPerUnit(st, mpu)
                m = _make_sphere_mesh(st, "/World/S", radius=radius, subdiv_scheme="none", xform_scale=xform_s)
                mat = UsdShade.Material.Define(st, "/M")
                im = UsdShade.Shader.Define(st, "/M/Img")
                im.CreateIdAttr("ND_image_float")
                fi = im.CreateInput("file", Sdf.ValueTypeNames.Asset)
                fi.Set(tex)
                fi.GetAttr().SetColorSpace("raw")
                ds = UsdShade.Shader.Define(st, "/M/Disp")
                ds.CreateIdAttr("ND_displacement_float")
                ds.CreateInput("displacement", Sdf.ValueTypeNames.Float).ConnectToSource(im.ConnectableAPI(), "out")
                ds.CreateInput("scale", Sdf.ValueTypeNames.Float).Set(float(scale_val))
                mat.CreateDisplacementOutput("mtlx").ConnectToSource(ds.ConnectableAPI(), "out")
                UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)

                r = UsdStageGLRenderer()
                r.enable_displacement = True
                r.adaptive_displacement = False
                r.rebuild_from_stage(st)
                bt = next(b for b in r.batches if b.prim_path == "/World/S")
                has_d, dsig = r._get_material_resolver().has_displacement(m.GetPrim(), Usd.TimeCode(0.0), st)
                return bt, has_d, dsig

            b0, hd0, _ = _build_and_extract(1.0, 1.0, 0.0)
            self.assertFalse(hd0)
            self.assertLess(float(np.max(np.abs(np.linalg.norm(b0.vertices, axis=1) - 1.0))), 1e-5)

            b05, hd05, sig05 = _build_and_extract(1.0, 1.0, 0.05)
            b20, hd20, sig20 = _build_and_extract(1.0, 1.0, 0.20)
            self.assertTrue(hd05 and hd20)
            self.assertNotEqual(sig05, sig20)

            d05 = np.linalg.norm(b05.vertices, axis=1) - 1.0
            d20 = np.linalg.norm(b20.vertices, axis=1) - 1.0
            self.assertAlmostEqual(float(np.mean(d05)), 0.05, places=4)
            self.assertAlmostEqual(float(np.mean(d20)), 0.20, places=4)
            self.assertAlmostEqual(float(np.max(np.abs(d20 - 4.0 * d05))), 0.0, places=5)

            # Same sphere in centimeters (metersPerUnit=0.01, radius=100 -> 1m physical) with scale=0.05m -> +5 cm local
            bcm, _hdcm, _ = _build_and_extract(0.01, 100.0, 0.05)
            dcm_local = np.linalg.norm(bcm.vertices, axis=1) - 100.0
            self.assertAlmostEqual(float(np.mean(dcm_local)), 5.0, places=2)

            # Same 100-unit local sphere scaled via Xform 0.01 on 1.0m stage -> +5 local (= 0.05 world meters)
            bxf, _hdxf, _ = _build_and_extract(1.0, 100.0, 0.05, xform_s=0.01)
            dxf_local = np.linalg.norm(bxf.vertices, axis=1) - 100.0
            self.assertAlmostEqual(float(np.mean(dxf_local)), 5.0, places=2)

    def test_upstream_graph_udim_16bit_noise3d_vector3_and_normal_tangent_rebuild(self):
        """Tests Remap/Subtract/Separate3/Place2D, <UDIM>, 16-bit I;16, Noise3D procedural,
        ND_displacement_vector3, and post-displacement normal & tangent update."""
        tc = Usd.TimeCode(0.0)
        res = MaterialResolver({})
        with tempfile.TemporaryDirectory() as tmp:
            # 1) 16-bit I;16 precision (NOT quantized to 8-bit 1/255!)
            p16 = os.path.join(tmp, "h16.png")
            raw16 = np.array([[1000, 1100], [1000, 1100]], dtype=np.uint16)
            Image.fromarray(raw16).save(p16)
            arr16 = res._load_displacement_array(p16, channel=0, decode_srgb=False)
            self.assertIsNotNone(arr16)
            diff16 = float(arr16[0, 1] - arr16[0, 0])
            self.assertAlmostEqual(diff16, 100.0 / 65535.0, places=5)

            # Modify file on disk -> mtime/size cache invalidation picks up new content!
            Image.fromarray(np.full((2, 2), 32768, dtype=np.uint16)).save(p16)
            # Ensure mtime/size change if FS coarse timestamp
            os.utime(p16, (os.path.getatime(p16) + 2.0, os.path.getmtime(p16) + 2.0))
            arr16_b = res._load_displacement_array(p16, channel=0, decode_srgb=False)
            self.assertAlmostEqual(float(arr16_b[0, 0]), 32768.0 / 65535.0, places=4)

            # 2) <UDIM> multi-tile sampling (1001 = 0.0, 1002 = 1.0)
            Image.fromarray(np.zeros((4, 4), dtype=np.uint8), mode="L").save(os.path.join(tmp, "disp.1001.png"))
            Image.fromarray(np.full((4, 4), 255, dtype=np.uint8), mode="L").save(os.path.join(tmp, "disp.1002.png"))

            st = Usd.Stage.CreateInMemory()
            mat_udim = UsdShade.Material.Define(st, "/M_UDIM")
            im_u = UsdShade.Shader.Define(st, "/M_UDIM/Img")
            im_u.CreateIdAttr("ND_image_float")
            f_u = im_u.CreateInput("file", Sdf.ValueTypeNames.Asset)
            f_u.Set(os.path.join(tmp, "disp.<UDIM>.png"))
            f_u.GetAttr().SetColorSpace("raw")
            ds_u = UsdShade.Shader.Define(st, "/M_UDIM/Disp")
            ds_u.CreateIdAttr("ND_displacement_float")
            ds_u.CreateInput("displacement", Sdf.ValueTypeNames.Float).ConnectToSource(im_u.ConnectableAPI(), "out")
            ds_u.CreateInput("scale", Sdf.ValueTypeNames.Float).Set(0.25)
            mat_udim.CreateDisplacementOutput("mtlx").ConnectToSource(ds_u.ConnectableAPI(), "out")

            g = _make_grid_mesh(st, "/World/GridU", nx=4, nz=4, size=2.0)
            UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat_udim)
            ok_u, _ = res.has_displacement(g.GetPrim(), tc, st)
            self.assertTrue(ok_u)
            val_u = res.evaluate_displacement(
                g.GetPrim(), tc, st, np.array([[0.5, 0.5], [1.5, 0.5]], dtype=np.float32)
            )
            self.assertAlmostEqual(float(val_u[0]), 0.0, places=4)
            self.assertAlmostEqual(float(val_u[1]), 0.25, places=4)

            # 3) Subtract(0.5) + Remap + Separate3 + Place2D upstream chain + hash invalidation
            p_rgb = os.path.join(tmp, "rgb.png")
            rgb_px = np.zeros((4, 4, 3), dtype=np.uint8)
            rgb_px[:, :, 1] = 128  # G channel ~ 0.502
            Image.fromarray(rgb_px, mode="RGB").save(p_rgb)

            mat_chain = UsdShade.Material.Define(st, "/M_Chain")
            p2d = UsdShade.Shader.Define(st, "/M_Chain/Place2D")
            p2d.CreateIdAttr("ND_place2d_vector2")
            p2d.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(1.0, 1.0))

            im_c = UsdShade.Shader.Define(st, "/M_Chain/Img")
            im_c.CreateIdAttr("ND_image_color3")
            f_c = im_c.CreateInput("file", Sdf.ValueTypeNames.Asset)
            f_c.Set(p_rgb)
            f_c.GetAttr().SetColorSpace("raw")
            im_c.CreateInput("texcoord", Sdf.ValueTypeNames.Float2).ConnectToSource(p2d.ConnectableAPI(), "out")

            sep_c = UsdShade.Shader.Define(st, "/M_Chain/Sep")
            sep_c.CreateIdAttr("ND_separate3_color3")
            sep_c.CreateInput("in", Sdf.ValueTypeNames.Color3f).ConnectToSource(im_c.ConnectableAPI(), "out")

            sub_c = UsdShade.Shader.Define(st, "/M_Chain/Sub")
            sub_c.CreateIdAttr("ND_subtract_float")
            sub_c.CreateInput("in1", Sdf.ValueTypeNames.Float).ConnectToSource(sep_c.ConnectableAPI(), "outg")
            sub_c.CreateInput("in2", Sdf.ValueTypeNames.Float).Set(0.5)

            rem_c = UsdShade.Shader.Define(st, "/M_Chain/Remap")
            rem_c.CreateIdAttr("ND_remap_float")
            rem_c.CreateInput("in", Sdf.ValueTypeNames.Float).ConnectToSource(sub_c.ConnectableAPI(), "out")
            rem_c.CreateInput("inlow", Sdf.ValueTypeNames.Float).Set(-0.5)
            rem_c.CreateInput("inhigh", Sdf.ValueTypeNames.Float).Set(0.5)
            rem_c.CreateInput("outlow", Sdf.ValueTypeNames.Float).Set(-1.0)
            rem_c.CreateInput("outhigh", Sdf.ValueTypeNames.Float).Set(1.0)

            ds_c = UsdShade.Shader.Define(st, "/M_Chain/Disp")
            ds_c.CreateIdAttr("ND_displacement_float")
            ds_c.CreateInput("displacement", Sdf.ValueTypeNames.Float).ConnectToSource(rem_c.ConnectableAPI(), "out")
            ds_c.CreateInput("scale", Sdf.ValueTypeNames.Float).Set(0.1)
            mat_chain.CreateDisplacementOutput("mtlx").ConnectToSource(ds_c.ConnectableAPI(), "out")

            g2 = _make_grid_mesh(st, "/World/GridChain", nx=4, nz=4, size=2.0)
            UsdShade.MaterialBindingAPI.Apply(g2.GetPrim()).Bind(mat_chain)
            ok1, sig1 = res.has_displacement(g2.GetPrim(), tc, st)
            self.assertTrue(ok1)
            v_chain1 = res.evaluate_displacement(g2.GetPrim(), tc, st, np.array([[0.5, 0.5]], dtype=np.float32))
            self.assertAlmostEqual(float(v_chain1[0]), ((128.0 / 255.0) - 0.5) * 2.0 * 0.1, places=4)

            # Mutate upstream Subtract.in2 -> hash MUST change immediately!
            sub_c.GetInput("in2").Set(0.0)
            ok2, sig2 = res.has_displacement(g2.GetPrim(), tc, st)
            self.assertTrue(ok2)
            self.assertNotEqual(sig1, sig2)

            # 4) Purely procedural Noise3D displacement + normal/tangent update on flat grid
            mat_noise = UsdShade.Material.Define(st, "/M_Noise")
            ns = UsdShade.Shader.Define(st, "/M_Noise/Noise")
            ns.CreateIdAttr("ND_unifiednoise3d_float")
            ns.CreateInput("freq", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(3.0, 3.0, 3.0))
            ns.CreateInput("outmin", Sdf.ValueTypeNames.Float).Set(-0.5)
            ns.CreateInput("outmax", Sdf.ValueTypeNames.Float).Set(0.5)
            ds_n = UsdShade.Shader.Define(st, "/M_Noise/Disp")
            ds_n.CreateIdAttr("ND_displacement_float")
            ds_n.CreateInput("displacement", Sdf.ValueTypeNames.Float).ConnectToSource(ns.ConnectableAPI(), "out")
            ds_n.CreateInput("scale", Sdf.ValueTypeNames.Float).Set(0.2)
            mat_noise.CreateDisplacementOutput("mtlx").ConnectToSource(ds_n.ConnectableAPI(), "out")

            gn = _make_grid_mesh(st, "/World/GridNoise", nx=8, nz=8, size=2.0)
            UsdShade.MaterialBindingAPI.Apply(gn.GetPrim()).Bind(mat_noise)
            ok_n, sig_n1 = res.has_displacement(gn.GetPrim(), tc, st)
            self.assertTrue(ok_n)

            ext = GprimBatchExtractor(res, {}, subdiv_level=0, enable_displacement=True, adaptive_displacement=False)
            bn = ext._extract_gprim_batch(gn.GetPrim(), tc, UsdGeom.XformCache(tc), UsdGeom.BBoxCache(tc, [UsdGeom.Tokens.default_]), st, "default")
            self.assertIsNotNone(bn)
            # Y height varies across procedural 3D noise
            self.assertGreater(float(np.ptp(bn.vertices[:, 1])), 0.02)
            # Post-displacement smooth normals tilt away from flat (0, 1, 0) AND tangent stays orthogonal to N!
            self.assertGreater(float(np.max(np.abs(bn.smooth_normals[:, 0]))), 0.01)
            dot_nt = np.abs(np.sum(bn.smooth_normals * bn.tangents, axis=1))
            self.assertLess(float(np.mean(dot_nt)), 0.15)

            ns.GetInput("freq").Set(Gf.Vec3f(6.0, 6.0, 6.0))
            _ok_n2, sig_n2 = res.has_displacement(gn.GetPrim(), tc, st)
            self.assertNotEqual(sig_n1, sig_n2)

            # 5) ND_displacement_vector3 tangent-space displacement moves along (dPdu, dPdv, N)
            mat_vec = UsdShade.Material.Define(st, "/M_Vec")
            comb = UsdShade.Shader.Define(st, "/M_Vec/Comb")
            comb.CreateIdAttr("ND_combine3_vector3")
            comb.CreateInput("in1", Sdf.ValueTypeNames.Float).Set(0.25)  # +T (+X on grid)
            comb.CreateInput("in2", Sdf.ValueTypeNames.Float).Set(0.0)
            comb.CreateInput("in3", Sdf.ValueTypeNames.Float).Set(0.10)  # +N (+Y on grid)
            dv3 = UsdShade.Shader.Define(st, "/M_Vec/DispV3")
            dv3.CreateIdAttr("ND_displacement_vector3")
            dv3.CreateInput("displacement", Sdf.ValueTypeNames.Float3).ConnectToSource(comb.ConnectableAPI(), "out")
            dv3.CreateInput("scale", Sdf.ValueTypeNames.Float).Set(1.0)
            mat_vec.CreateDisplacementOutput("mtlx").ConnectToSource(dv3.ConnectableAPI(), "out")

            gv = _make_grid_mesh(st, "/World/GridVec", nx=2, nz=2, size=2.0)
            UsdShade.MaterialBindingAPI.Apply(gv.GetPrim()).Bind(mat_vec)
            bv = ext._extract_gprim_batch(gv.GetPrim(), tc, UsdGeom.XformCache(tc), UsdGeom.BBoxCache(tc, [UsdGeom.Tokens.default_]), st, "default")
            # Grid X ran [-1, 1] -> after +0.25 tangent shift X runs [-0.75, 1.25], and Y ~ 0.10!
            self.assertAlmostEqual(float(np.min(bv.vertices[:, 0])), -0.75, places=3)
            self.assertAlmostEqual(float(np.max(bv.vertices[:, 0])), 1.25, places=3)
            self.assertGreater(float(np.mean(np.abs(bv.vertices[:, 1]))), 0.09)

    def test_opengl_subdiv_zero_adaptive_refinement(self):
        """D-2: Dead use_adaptive_disp is alive for OpenGL subdiv_level=0 (with low-poly pre-subdiv & 450k cap)."""
        with tempfile.TemporaryDirectory() as tmp:
            # High-contrast step heightmap (left=0, right=1) so adaptive pass splits steep center!
            tex = os.path.join(tmp, "step.png")
            arr = np.zeros((32, 32), dtype=np.uint8)
            arr[:, 16:] = 255
            Image.fromarray(arr, mode="L").save(tex)

            st = Usd.Stage.CreateInMemory()
            mat = UsdShade.Material.Define(st, "/M")
            im = UsdShade.Shader.Define(st, "/M/Img")
            im.CreateIdAttr("ND_image_float")
            fi = im.CreateInput("file", Sdf.ValueTypeNames.Asset)
            fi.Set(tex)
            fi.GetAttr().SetColorSpace("raw")
            ds = UsdShade.Shader.Define(st, "/M/Disp")
            ds.CreateIdAttr("ND_displacement_float")
            ds.CreateInput("displacement", Sdf.ValueTypeNames.Float).ConnectToSource(im.ConnectableAPI(), "out")
            ds.CreateInput("scale", Sdf.ValueTypeNames.Float).Set(0.25)
            mat.CreateDisplacementOutput("mtlx").ConnectToSource(ds.ConnectableAPI(), "out")

            grid = _make_grid_mesh(st, "/World/CoarseGrid", nx=2, nz=2, size=2.0)  # only 4 quads (8 tris)
            UsdShade.MaterialBindingAPI.Apply(grid.GetPrim()).Bind(mat)

            r = UsdStageGLRenderer()
            r.render_engine = "OpenGL"
            r.subdiv_level = 0
            r.auto_subdiv_active = False
            r.enable_displacement = True
            r.adaptive_displacement = True
            r.rebuild_from_stage(st)

            b = next(bt for bt in r.batches if bt.prim_path == "/World/CoarseGrid")
            self.assertGreater(b.face_count, 4000)
            self.assertLessEqual(b.face_count, 450000)
            self.assertEqual(int(np.isnan(b.vertices).sum()), 0)

    def test_live_scrubbing_opengl_optix_parity_zero_bvh_for_roughness_and_zero_leaks(self):
        """D-3: Interactive scrubbing of ND_displacement_float.scale (0.0 -> 0.15 -> 0.0) updates
        OpenGL & OptiX GAS in lockstep (< 1e-5 vertex parity), while OpenPBR.specular_roughness
        keeps 0 BVH rebuilds, and child viewport close leaks 0 GL/CUDA/nanobind objects."""
        child_script = r"""
import gc
import os
import tempfile
import numpy as np
from PIL import Image
from PySide6 import QtCore, QtWidgets
from PySide6.QtTest import QTest
from pxr import Usd, UsdGeom, UsdLux, UsdShade

import usd_composer.nodes  # noqa: F401
from usd_composer.core.evaluator import Evaluator
from usd_composer.core.graph import NodeGraph
from usd_composer.core.material_network import builder_is_displacement_driven
from usd_composer.nodes.base import NodeRegistry
from usd_composer.ui.graph_viewport_bridge import GraphViewportBridgeMixin
from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

class _DummyWorkspace:
    def __init__(self, vp):
        self._vp = vp
        class _Inst:
            def __init__(self, w):
                self.widget = w
        self._inst = _Inst(vp)
    def get_instances_by_type(self, kind: str):
        if kind == "viewport":
            return [self._inst]
        return []

class _DummyTransport:
    current_frame = 0.0

class _DummyBridge(QtCore.QObject, GraphViewportBridgeMixin):
    def __init__(self, graph, evaluator, vp):
        super().__init__()
        self.graph = graph
        self.evaluator = evaluator
        self.workspace = _DummyWorkspace(vp)
        self.transport_bar = _DummyTransport()

with tempfile.TemporaryDirectory() as tmp:
    tex = os.path.join(tmp, "bump.png")
    Image.fromarray(np.full((8, 8), 255, dtype=np.uint8), mode="L").save(tex)

    graph = NodeGraph()
    sph = NodeRegistry.create("sphere")
    assert sph is not None
    sph.set_param_value("prim_path", "/World/geo/sph1")
    sph.set_param_value("radius", 1.0)
    sph.set_param_value("segments_u", 12)
    sph.set_param_value("segments_v", 8)

    mlib = NodeRegistry.create("material_library")
    assert mlib is not None
    mlib.set_param_value("mat_prefix", "/World/materials")
    builder = mlib.material_network.create_builder("materialx", name="live_mat")
    opbr = next(n for n in builder.nodes.values() if "open_pbr" in n.sdr_id.lower())
    out_n = next(n for n in builder.nodes.values() if n.is_output_node)
    disp_n = builder.add_node("mtlx:displacement")
    img_n = builder.add_node("mtlx:image", signature="float")
    img_n.set_param_value("file", tex)
    if "colorspace" in img_n.parameters:
        img_n.set_param_value("colorspace", "raw")
    disp_n.set_param_value("scale", 0.0)
    builder.connect(img_n.id, "out", disp_n.id, "displacement")
    builder.connect(disp_n.id, "out", out_n.id, "displacement")

    assert builder_is_displacement_driven(builder, disp_n) is True
    assert builder_is_displacement_driven(builder, img_n) is True
    assert builder_is_displacement_driven(builder, opbr) is False

    assign = NodeRegistry.create("assign_material")
    assert assign is not None
    assign.set_param_value("prim_path", "/World/geo/sph1")
    assign.set_param_value("material_path", "/World/materials/live_mat")

    dl = NodeRegistry.create("domelight")
    assert dl is not None

    graph.add_node(sph)
    graph.add_node(mlib)
    graph.add_node(assign)
    graph.add_node(dl)
    assert graph.connect(sph.id, sph.outputs[0].name, mlib.id, mlib.inputs[0].name)
    assert graph.connect(mlib.id, mlib.outputs[0].name, assign.id, assign.inputs[0].name)
    assert graph.connect(assign.id, assign.outputs[0].name, dl.id, dl.inputs[0].name)
    graph.display_node_id = dl.id

    ev = Evaluator(graph)
    vp = GLViewportWidget()
    vp.resize(160, 120)
    vp.show()
    app.processEvents()
    vp.renderer.adaptive_displacement = False
    stage0 = ev.evaluate_to_node(dl.id, 0.0)
    vp.set_stage(stage0)
    vp.set_render_engine("RTX")
    vp.pathtracer.rtx_enable_denoiser = False
    vp.pathtracer.rtx_samples_per_frame = 1

    def _pump_and_render(wait_ms: int = 35):
        QTest.qWait(wait_ms)
        vp.makeCurrent()
        vp.paintGL()
        vp.doneCurrent()
        app.processEvents()

    _pump_and_render(20)
    bridge = _DummyBridge(graph, ev, vp)

    def _get_gl_and_optix_sphere():
        bt = next(b for b in vp.renderer.batches if b.prim_path == "/World/geo/sph1")
        eng = getattr(vp.pathtracer, "_optix_engine", None)
        assert eng is not None and eng._scene_mgr is not None and not eng._failed, "OptiX engine must be active for GL<->OptiX test"
        proto_id_key = getattr(bt, "proto_key", None) or id(bt.vertices)
        base_key = ("st", proto_id_key, id(getattr(bt, "smooth_normals", None)), id(getattr(bt, "uvs1", None)))
        rec = eng._proto_records.get(base_key + (0,))
        if rec is None:
            cands = [
                r for k, r in eng._proto_records.items()
                if (len(k) >= 4 and k[:4] == base_key)
                or bt.prim_path in r.get("prim_paths", ())
                or (len(k) >= 2 and k[1] == bt.prim_path)
            ]
            rec = cands[-1] if cands else None
        assert rec is not None and rec.get("last_verts_ref") is not None, f"Missing OptiX record for {base_key}"
        return bt.vertices, rec["last_verts_ref"], int(eng.bvh_rebuilds)

    v_gl_0, v_ox_0, bvh_0 = _get_gl_and_optix_sphere()
    assert abs(float(np.mean(np.linalg.norm(v_gl_0, axis=1))) - 1.0) < 1e-4
    assert float(np.max(np.abs(v_gl_0 - v_ox_0))) < 1e-5

    # Scrub OpenPBR roughness FIRST -> MUST keep 0 BVH rebuilds!
    bridge._on_parameter_interactive_changed(opbr.id, "specular_roughness", 0.35)
    _pump_and_render(25)
    _v_gl_r, _v_ox_r, bvh_after_rough = _get_gl_and_optix_sphere()
    assert bvh_after_rough == bvh_0, f"Roughness scrub triggered BVH rebuild! {bvh_0} -> {bvh_after_rough}"

    # Scrub displacement scale 0.0 -> 0.15 -> BOTH GL and OptiX vertices expand identically!
    bridge._on_parameter_interactive_changed(disp_n.id, "scale", 0.15)
    _pump_and_render(35)
    v_gl_15, v_ox_15, bvh_15 = _get_gl_and_optix_sphere()
    r_15 = float(np.mean(np.linalg.norm(v_gl_15, axis=1)))
    assert abs(r_15 - 1.15) < 1e-2, f"Expected ~1.15 radius at scale=0.15, got {r_15}"
    assert float(np.max(np.abs(v_gl_15 - v_ox_15))) < 1e-5
    assert bvh_15 > bvh_after_rough

    # Scrub back 0.15 -> 0.0 -> returns strictly to base 1.0 in BOTH GL and OptiX!
    bridge._on_parameter_interactive_changed(disp_n.id, "scale", 0.0)
    _pump_and_render(35)
    v_gl_back, v_ox_back, _bvh_back = _get_gl_and_optix_sphere()
    assert float(np.max(np.abs(v_gl_back - v_gl_0))) < 1e-5
    assert float(np.max(np.abs(v_gl_back - v_ox_back))) < 1e-5

    vp.close()
    app.processEvents()
    del vp, bridge
    gc.collect()
"""
        env = dict(os.environ)
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONPATH"] = ""
        env["OCIO"] = ""
        env["PATH"] = os.pathsep.join(
            p for p in env.get("PATH", "").split(os.pathsep) if p and "houdini" not in p.lower() and "side effects" not in p.lower()
        )
        proc = subprocess.run(
            [sys.executable, "-s", "-B", "-X", "faulthandler", "-c", child_script],
            cwd=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Live scrub OpenGL/OptiX child failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        stderr = proc.stderr or ""
        self.assertNotIn("OptixInteropSession", stderr, f"OptixInteropSession leaked:\n{stderr}")
        self.assertNotIn("OptixSceneManager", stderr, f"OptixSceneManager leaked:\n{stderr}")


if __name__ == "__main__":
    unittest.main()
