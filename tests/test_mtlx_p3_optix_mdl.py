"""P-3 Tests: OptiX RTX MaterialXGenMdl -> MdlSdkContext PTX Direct Callables & 0-BVH Live ArgBlock Scrubbing."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image
from OpenGL import GL
from PySide6.QtCore import QCoreApplication, QEvent

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

_PREFS_TMPDIR = None
_ORIG_PREFS_ENV = None


def setUpModule():
    global _PREFS_TMPDIR, _ORIG_PREFS_ENV
    from usd_composer.core.preferences import PreferencesManager, _default_project_prefs_path

    _ORIG_PREFS_ENV = os.environ.get("USD_COMPOSER_PREFS_PATH")
    _PREFS_TMPDIR = tempfile.TemporaryDirectory()
    tmp_prefs = os.path.join(_PREFS_TMPDIR.name, "preferences.json")
    live_prefs = _default_project_prefs_path()
    if os.path.isfile(live_prefs):
        shutil.copy2(live_prefs, tmp_prefs)
    os.environ["USD_COMPOSER_PREFS_PATH"] = tmp_prefs
    PreferencesManager._instance = None


def tearDownModule():
    from usd_composer.core.preferences import PreferencesManager

    if _ORIG_PREFS_ENV is None:
        os.environ.pop("USD_COMPOSER_PREFS_PATH", None)
    else:
        os.environ["USD_COMPOSER_PREFS_PATH"] = _ORIG_PREFS_ENV
    PreferencesManager._instance = None
    if _PREFS_TMPDIR is not None:
        _PREFS_TMPDIR.cleanup()


def _clean_env():
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    env.pop("PYTHONPATH", None)
    env.pop("OCIO", None)
    path_parts = [p for p in env.get("PATH", "").split(os.pathsep) if p and "houdini" not in p.lower() and "side effects" not in p.lower()]
    env["PATH"] = os.pathsep.join(path_parts)
    return env


def _camera_mats(w: int, h: int, eye_z: float = 2.0, fov_deg: float = 55.0):
    view = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, -eye_z, 1],
    ], dtype=np.float32)
    f = 1.0 / np.tan(np.radians(fov_deg) * 0.5)
    asp = float(w) / float(h)
    n, far = 0.05, 50.0
    proj = np.array([
        [f / asp, 0, 0, 0],
        [0, f, 0, 0],
        [0, 0, (far + n) / (n - far), -1],
        [0, 0, (2 * far * n) / (n - far), 0],
    ], dtype=np.float32)
    return np.linalg.inv(view).astype(np.float32), np.linalg.inv(proj).astype(np.float32)


def _read_rgba_tex(tex_id: int, w: int, h: int) -> np.ndarray:
    GL.glBindTexture(GL.GL_TEXTURE_2D, int(tex_id))
    raw = GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT)
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    return np.frombuffer(raw, dtype=np.float32).reshape(h, w, 4)


def _quad_stage_with_mat(mat_setup_fn, mat_name: str = "MtlxTestMat", add_distant_light: bool = True, add_white_dome: bool = False):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
    from usd_composer.core.material_network import MaterialNetworkGraph
    from usd_composer.core.material_usd_author import author_material_network

    st = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)

    mesh = UsdGeom.Mesh.Define(st, "/World/Quad")
    mesh.CreatePointsAttr([(-1.2, -1.2, 0.0), (1.2, -1.2, 0.0), (1.2, 1.2, 0.0), (-1.2, 1.2, 0.0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateNormalsAttr([(0.0, 0.0, 1.0)] * 4)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
        [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    )
    mesh.GetDoubleSidedAttr().Set(True)

    if add_white_dome:
        dl = UsdLux.DomeLight.Define(st, "/World/WhiteDome")
        dl.CreateIntensityAttr(1.0)
        dl.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
    elif add_distant_light:
        lt = UsdLux.DistantLight.Define(st, "/World/KeyLight")
        lt.CreateIntensityAttr(3.0)
        lt.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))

    mnet = MaterialNetworkGraph()
    b = mnet.create_builder("materialx", name=mat_name)
    surf = next(n for n in b.nodes.values() if not n.is_output_node)
    mat_setup_fn(b, surf)
    author_material_network(st, "/World/materials", mnet)

    mat_prim = st.GetPrimAtPath(f"/World/materials/{mat_name}")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(UsdShade.Material(mat_prim))
    return st, mesh, mnet, b, surf


class TestMtlxP3OptixMdl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget
        from usd_composer.renderer import usd_composer_native as ox
        from usd_composer.renderer.mdl_parser import MdlSdkDistiller
        from usd_composer.renderer.optix_interop import is_optix_interop_available

        if not getattr(ox, "has_mdl_sdk", lambda: False)():
            raise unittest.SkipTest("MDL SDK disabled")
        if not getattr(ox, "mtlx_shadergen_available", lambda: False)():
            raise unittest.SkipTest("MaterialX ShaderGen disabled")
        if not is_optix_interop_available():
            raise unittest.SkipTest("OptiX interop not available")

        MdlSdkDistiller.ensure_initialized([])
        cls._app = QApplication.instance() or QApplication([])
        cls._vp = GLViewportWidget()
        cls._vp.resize(192, 192)
        cls._vp.show()
        cls._app.processEvents()
        cls._vp.makeCurrent()
        cls._vp.paintGL()
        cls._renderer = cls._vp.renderer
        from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine
        cls._optix_eng = OptixPathTracerEngine()
        assert cls._optix_eng.ensure_initialized(), "OptixPathTracerEngine initialization failed"

    @classmethod
    def tearDownClass(cls):
        try:
            cls._vp.makeCurrent()
            if getattr(cls, "_optix_eng", None) is not None:
                cls._optix_eng.cleanup()
                cls._optix_eng = None
            cls._renderer.cleanup()
        except Exception:
            pass
        cls._vp.close()
        cls._vp.deleteLater()
        cls._vp = None
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        cls._app.processEvents()

    def _render_stage_optix(self, st, w: int = 128, h: int = 128, lighting_mode: str = "Scene Lights", frames: int = 4):
        from usd_composer.renderer.pathtracer import FlatBVHBuilder

        self._vp.makeCurrent()
        self._vp.paintGL()
        r = self._renderer
        pt = self._vp.pathtracer
        self._vp.set_stage(st)
        r.lighting_mode = lighting_mode
        eng = self._optix_eng
        eng._prev_view_proj = None
        eng._prev_eye_pos = None
        eng._prev_wh = (0, 0)
        eng._svgf_wh = (0, 0)
        self.assertTrue(eng.ensure_initialized())
        ok, changed = eng.sync_scene(r, r.batches, {"default", "render"}, FlatBVHBuilder)
        self.assertTrue(ok)
        for b in r.batches:
            mir = getattr(b, "material_ir", None)
            self.assertIsNotNone(mir)
            self.assertTrue(bool(mir.mdl_compiled_handle), "Expected MaterialXGenMdl compiled handle")
            self.assertGreaterEqual(eng._mdl_handle_to_slot.get(mir.mdl_compiled_handle, -1), 0)

        pt._ensure_fbos(w, h)
        inv_v, inv_p = _camera_mats(w, h, eye_z=2.0)
        pt.sample_count = 0
        for _ in range(frames):
            eng.render_frame(
                r, pt, inv_v, inv_p, (0.0, 0.0, 2.0),
                w, h, 2, False, 0, [], False, 0, 0, 0, 0, 0,
            )
            pt.sample_count += 2
        col = _read_rgba_tex(pt._tex_accum[0], w, h).copy()
        alb = _read_rgba_tex(pt._tex_albedo[0], w, h).copy()
        self.assertFalse(np.isnan(col).any())
        self.assertFalse(np.isnan(alb).any())
        return col, alb

    def test_01_openpbr_emission_luminance_and_default_white(self):
        """(a) OpenPBR emission_luminance=2.0 + default #FFFFFF -> bright white; 0.0 + orange -> dark."""
        def setup_emit_on(b, surf):
            surf.set_param_value("base_color", (0.0, 0.0, 0.0))
            surf.set_param_value("base_weight", 0.0)
            surf.set_param_value("specular_weight", 0.0)
            surf.set_param_value("emission_luminance", 2.0)
            # Leave emission_color at OpenPBR default #FFFFFF!

        st_on, *_ = _quad_stage_with_mat(setup_emit_on, "EmitWhiteMat", add_distant_light=False)
        col_on, _ = self._render_stage_optix(st_on, lighting_mode="Scene Lights", frames=3)
        center_on = col_on[40:88, 40:88, :3].mean(axis=(0, 1))
        self.assertGreater(float(center_on.min()), 1.0, f"Expected bright white emission, got {center_on}")
        self.assertLess(float(np.max(np.abs(center_on - center_on.mean()))), 0.05)

        def setup_emit_off(b, surf):
            surf.set_param_value("base_color", (0.0, 0.0, 0.0))
            surf.set_param_value("base_weight", 0.0)
            surf.set_param_value("specular_weight", 0.0)
            surf.set_param_value("emission_luminance", 0.0)
            surf.set_param_value("emission_color", (1.0, 0.45, 0.05))

        st_off, *_ = _quad_stage_with_mat(setup_emit_off, "EmitOffMat", add_distant_light=False)
        col_off, _ = self._render_stage_optix(st_off, lighting_mode="Scene Lights", frames=3)
        center_off = col_off[40:88, 40:88, :3].mean(axis=(0, 1))
        self.assertLess(float(center_off.max()), 0.02, f"Expected dark surface when emission_luminance=0, got {center_off}")

    def test_02_checkerboard_separate3_outr_to_base_color_grayscale(self):
        """(b) Checkerboard(red/blue) -> Separate3.outr -> OpenPBR.base_color renders strictly grayscale & varying."""
        def setup(b, surf):
            chk = b.add_node("mtlx:checkerboard", name="ChkRB")
            chk.set_param_value("color1", (1.0, 0.0, 0.0))
            chk.set_param_value("color2", (0.0, 0.0, 1.0))
            chk.set_param_value("uvtiling", (6.0, 6.0))
            sep = b.add_node("mtlx:separate3", name="SepR")
            sep.set_signature("color3")
            conv = b.add_node("mtlx:convert", name="FloatToCol")
            conv.set_signature("float_color3")
            b.connect(chk.id, "out", sep.id, "in")
            b.connect(sep.id, "outr", conv.id, "in")
            b.connect(conv.id, "out", surf.id, "base_color")
            surf.set_param_value("specular_weight", 0.0)
            surf.set_param_value("specular_roughness", 1.0)

        st, *_ = _quad_stage_with_mat(setup, "SepBaseColorMat", add_distant_light=True)
        col, alb = self._render_stage_optix(st, lighting_mode="Default Lights", frames=4)
        patch = col[36:92, 36:92, :3]
        alb_patch = alb[36:92, 36:92, :3]
        alb_chroma = np.max(np.abs(alb_patch[:, :, 0] - alb_patch[:, :, 1]) + np.abs(alb_patch[:, :, 1] - alb_patch[:, :, 2]))
        alb_luma = alb_patch.mean(axis=2)
        col_luma = patch.mean(axis=2)
        self.assertLess(float(alb_chroma), 0.01, f"Expected strictly grayscale albedo from Separate3.outr, got alb_chroma={alb_chroma}")
        self.assertGreater(float(alb_luma.max() - alb_luma.min()), 0.5, f"Expected grayscale albedo range, got {alb_luma.min()}..{alb_luma.max()}")
        self.assertGreater(float(col_luma.max() - col_luma.min()), 0.25, f"Expected shaded checkerboard modulation, got range {col_luma.min()}..{col_luma.max()}")

    def test_03_checkerboard_separate3_outg_to_base_weight(self):
        """(c) Checkerboard(white/green vs dark) -> Separate3.outg -> OpenPBR.base_weight modulates brightness."""
        def setup(b, surf):
            chk = b.add_node("mtlx:checkerboard", name="ChkBW")
            chk.set_param_value("color1", (0.0, 1.0, 0.0))
            chk.set_param_value("color2", (0.0, 0.0, 0.0))
            chk.set_param_value("uvtiling", (6.0, 6.0))
            sep = b.add_node("mtlx:separate3", name="SepG")
            sep.set_signature("color3")
            b.connect(chk.id, "out", sep.id, "in")
            b.connect(sep.id, "outg", surf.id, "base_weight")
            surf.set_param_value("base_color", (0.9, 0.85, 0.8))
            surf.set_param_value("specular_weight", 0.0)
            surf.set_param_value("specular_roughness", 1.0)

        st, *_ = _quad_stage_with_mat(setup, "SepBaseWeightMat", add_distant_light=True)
        col, _ = self._render_stage_optix(st, lighting_mode="Default Lights", frames=4)
        patch = col[36:92, 36:92, :3]
        luma = patch.mean(axis=2)
        self.assertGreater(float(luma.max() - luma.min()), 0.20, f"Expected base_weight modulation, got {luma.min()}..{luma.max()}")

    def test_04_complex_multinode_graph_renders_optix(self):
        """(d) UnifiedNoise3D + ColorCorrect + Mix + Separate3 -> OpenPBR compiles & renders in OptiX."""
        def setup(b, surf):
            un = b.add_node("mtlx:unifiednoise3d", name="UNoiseA")
            un.set_param_value("freq", (4.0, 4.0, 4.0))
            chk = b.add_node("mtlx:checkerboard", name="ChkMix")
            chk.set_param_value("color1", (0.9, 0.2, 0.1))
            chk.set_param_value("color2", (0.1, 0.3, 0.9))
            cc = b.add_node("mtlx:colorcorrect", name="CC")
            cc.set_param_value("saturation", 1.2)
            cc.set_param_value("gain", 1.0)
            mix = b.add_node("mtlx:mix", name="MixBC")
            mix.set_signature("color3")
            mix.set_param_value("fg", (0.95, 0.9, 0.2))
            sep = b.add_node("mtlx:separate3", name="SepRgh")
            sep.set_signature("color3")
            b.connect(chk.id, "out", cc.id, "in")
            b.connect(cc.id, "out", mix.id, "bg")
            b.connect(un.id, "out", mix.id, "mix")
            b.connect(mix.id, "out", surf.id, "base_color")
            b.connect(cc.id, "out", sep.id, "in")
            b.connect(sep.id, "outr", surf.id, "specular_roughness")

        st, *_ = _quad_stage_with_mat(setup, "ComplexGraphMat", add_distant_light=True)
        col, _ = self._render_stage_optix(st, lighting_mode="Default Lights", frames=4)
        patch = col[36:92, 36:92, :3]
        self.assertGreater(float(patch.std()), 0.02, "Expected spatially varying complex procedural render")

    def test_05_live_interactive_scrub_zero_bvh_and_zero_relink(self):
        """(e) Live slider scrub of UnifiedNoise3D.freq & emission_luminance via _on_parameter_interactive_changed."""
        from usd_composer.nodes.base import NodeRegistry
        from usd_composer.ui.main_window import ComposerMainWindow

        win = ComposerMainWindow()
        try:
            win.resize(192, 192)
            win.show()
            self._app.processEvents()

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

            b = mlib.material_network.create_builder("materialx", name="LiveMtlx")
            surf = next(n for n in b.nodes.values() if not n.is_output_node)
            un = b.add_node("mtlx:unifiednoise3d", name="UNoiseLive")
            un.set_param_value("freq", (2.0, 2.0, 2.0))
            b.connect(un.id, "out", surf.id, "base_weight")
            surf.set_param_value("base_color", (0.2, 0.7, 0.9))
            surf.set_param_value("emission_luminance", 0.0)
            surf.set_param_value("emission_color", (1.0, 1.0, 1.0))
            assign.set_param_value("material_path", "/World/materials/LiveMtlx")

            win.graph.set_display_node(assign.id)
            win._cook_graph()

            vp = win.workspace.get_instances_by_type("viewport")[0].widget
            vp.set_render_engine("RTX")
            vp.makeCurrent()
            vp.paintGL()
            vp.paintGL()
            self._app.processEvents()

            pt = vp.pathtracer
            eng = pt._optix_engine
            self.assertIsNotNone(eng)
            self.assertTrue(pt._optix_active)
            pt.bvh_rebuilds = 0
            eng_bvh_0 = eng.bvh_rebuilds
            build_count_0 = eng.mdl_pipeline_build_count
            self.assertGreaterEqual(build_count_0, 1)

            w, h = pt._fbo_w, pt._fbo_h
            self.assertGreater(w, 0)
            self.assertGreater(pt._tex_accum[0], 0)
            vp.makeCurrent()
            img_before = _read_rgba_tex(pt._tex_accum[0], w, h).copy()

            # Scrub UnifiedNoise3D.freq -> 0 BVH rebuilds, 0 PTX relink, <2 ms arg_block, sample_count reset
            win._on_parameter_interactive_changed(un.id, "freq", (9.0, 9.0, 9.0))
            self.assertEqual(pt.sample_count, 0)
            vp.makeCurrent()
            vp.paintGL()
            self.assertEqual(pt.bvh_rebuilds, 0)
            self.assertEqual(eng.bvh_rebuilds, eng_bvh_0)
            self.assertEqual(eng.mdl_pipeline_build_count, build_count_0)
            self.assertLess(eng.last_arg_block_update_ms, 2.0)

            # Scrub OpenPBR.emission_luminance 0.0 -> 3.0 -> pixels must dramatically brighten
            win._on_parameter_interactive_changed(surf.id, "emission_luminance", 3.0)
            self.assertEqual(pt.sample_count, 0)
            vp.makeCurrent()
            vp.paintGL()
            self.assertEqual(pt.bvh_rebuilds, 0)
            self.assertEqual(eng.bvh_rebuilds, eng_bvh_0)
            self.assertEqual(eng.mdl_pipeline_build_count, build_count_0)
            self.assertLess(eng.last_arg_block_update_ms, 2.0)

            vp.makeCurrent()
            img_after = _read_rgba_tex(pt._tex_accum[0], w, h).copy()
            diff = float(np.mean(np.abs(img_after[..., :3] - img_before[..., :3])))
            self.assertGreater(diff, 0.25, f"Expected visible pixel delta after live emission scrub, got {diff}")
        finally:
            try:
                vp._pt_progressive_timer.stop()
            except Exception:
                pass
            try:
                win.close()
                win.deleteLater()
                QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
                self._app.processEvents()
            except Exception:
                pass

    def test_06_mtlx_image_srgb187_single_decode_in_optix(self):
        """(f) ND_image_color3 (sRGB=187) via MaterialXGenMdl decodes 1x (~0.50 linear, NOT 0.21 double gamma)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tex_p = os.path.join(tmpdir, "grey187.png").replace("\\", "/")
            arr = np.full((32, 32, 3), 187, dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(tex_p)

            def setup(b, surf):
                im = b.add_node("mtlx:image", name="Img187")
                im.set_signature("color3")
                im.set_param_value("file", tex_p)
                b.connect(im.id, "out", surf.id, "emission_color")
                surf.set_param_value("base_weight", 0.0)
                surf.set_param_value("specular_weight", 0.0)
                surf.set_param_value("emission_luminance", 1.0)

            st, *_ = _quad_stage_with_mat(setup, "Srgb187Mat", add_distant_light=False)
            col, _ = self._render_stage_optix(st, lighting_mode="Scene Lights", frames=3)
            center = col[40:88, 40:88, :3].mean(axis=(0, 1))
            mean_lin = float(center.mean())
            self.assertAlmostEqual(
                mean_lin, 0.497, delta=0.05,
                msg=f"Expected ~0.50 linear (1x sRGB decode of 187), got {center} (mean={mean_lin})",
            )

    def test_07_subproc_mtlx_mdl_order_b_and_zero_leak_exit(self):
        """(g) Order B (Sdr.Registry first -> native MdlSdkContext) + compile_mdl_source + PTX exits 0 with zero nanobind leaks."""
        code = f'''
import os, sys, tempfile
sys.path.insert(0, {ROOT!r})
from pxr import Sdr
import usd_composer.schemas
usd_composer.schemas.ensure_plugins_registered()
# Order B: Initialize usdMdl first via Sdr.Registry() before MdlSdkContext
reg = Sdr.Registry()
assert reg.GetShaderNodeByIdentifier("ND_open_pbr_surface_surfaceshader") is not None

from usd_composer.renderer import usd_composer_native as ox
from usd_composer.renderer.mdl_parser import MdlSdkDistiller
assert MdlSdkDistiller.ensure_initialized([])

xml = """<?xml version="1.0"?>
<materialx version="1.39" colorspace="lin_rec709">
  <nodegraph name="NG_o">
    <unifiednoise3d name="N1" type="float">
      <input name="freq" type="vector3" interfacename="N1__freq" />
    </unifiednoise3d>
    <input name="N1__freq" type="vector3" value="2, 2, 2" />
    <output name="out_bw" type="float" nodename="N1" />
  </nodegraph>
  <open_pbr_surface name="SR" type="surfaceshader">
    <input name="base_weight" type="float" nodegraph="NG_o" output="out_bw" />
    <input name="emission_luminance" type="float" value="0.0" />
  </open_pbr_surface>
  <surfacematerial name="OrderBMat" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="SR" />
  </surfacematerial>
</materialx>"""

mg = ox.mtlx_generate_mdl(xml, "OrderBMat")
assert mg["ok"], mg["error"]
cm = ox.mdl_compile_mdl_source("uc_mtlx_orderb", mg["mdl_code"], mg["material_name"], 1.0, {{}})
assert cm["ok"], cm["error"]
ptx = ox.mdl_generate_ptx([cm["compiled_handle"]])
assert ptx["ok"] and len(ptx["ptx_code"]) > 1000
b = ox.mdl_update_material_arguments(cm["compiled_handle"], {{"N1_freq": (5.0, 5.0, 5.0), "SR_emission_luminance": 2.0}})
assert isinstance(b, bytes) and len(b) == ptx["slots"][0]["arg_block_size"]
ox.mdl_remove_compiled_handle(cm["compiled_handle"])
print("P3_ORDER_B_SUBPROC_OK")
'''
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            env=_clean_env(),
            capture_output=True,
            text=True,
            timeout=90,
        )
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        self.assertEqual(proc.returncode, 0, f"Subproc exited {proc.returncode}:\n{combined}")
        self.assertNotIn("nanobind: leaked", combined)
        self.assertIn("P3_ORDER_B_SUBPROC_OK", proc.stdout)

    def test_08_update_prototype_materials_inplace_usdpreviewsurface(self):
        """Non-MDL UsdPreviewSurface material edit updates d_mats9 in-place via update_prototype_materials with 0 BVH rebuilds."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
        from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine
        from usd_composer.renderer.pathtracer import FlatBVHBuilder

        st = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(st, 1.0)
        mesh = UsdGeom.Mesh.Define(st, "/World/QuadPrev")
        mesh.CreatePointsAttr([(-1.2, -1.2, 0.0), (1.2, -1.2, 0.0), (1.2, 1.2, 0.0), (-1.2, 1.2, 0.0)])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateNormalsAttr([(0.0, 0.0, 1.0)] * 4)
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
            [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        )
        mesh.GetDoubleSidedAttr().Set(True)

        mat = UsdShade.Material.Define(st, "/World/MatPrev")
        sh = UsdShade.Shader.Define(st, "/World/MatPrev/Prev")
        sh.CreateIdAttr("UsdPreviewSurface")
        dc_in = sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        dc_in.Set(Gf.Vec3f(0.9, 0.1, 0.1))
        em_in = sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f)
        em_in.Set(Gf.Vec3f(2.0, 0.0, 0.0))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

        self._vp.makeCurrent()
        self._vp.paintGL()
        r = self._renderer
        pt = self._vp.pathtracer
        self._vp.set_stage(st)
        r.lighting_mode = "Default Lights"
        eng = self._optix_eng
        eng._prev_view_proj = None
        eng._prev_eye_pos = None
        eng._prev_wh = (0, 0)
        eng._svgf_wh = (0, 0)
        self.assertTrue(eng.ensure_initialized())
        ok, changed = eng.sync_scene(r, r.batches, {"default", "render"}, FlatBVHBuilder)
        self.assertTrue(ok)
        bvh0 = eng.bvh_rebuilds
        w, h = 128, 128
        pt._ensure_fbos(w, h)
        inv_v, inv_p = _camera_mats(w, h, eye_z=2.0)
        pt.sample_count = 0
        eng.render_frame(r, pt, inv_v, inv_p, (0.0, 0.0, 2.0), w, h, 2, False, 0, [], False, 0, 0, 0, 0, 0)
        col_red = _read_rgba_tex(pt._tex_accum[0], w, h)[44:84, 44:84, :3].mean(axis=(0, 1)).copy()
        self.assertGreater(col_red[0], col_red[2] * 3.0)

        # Mutate UsdPreviewSurface material only -> refresh_materials_from_stage + sync_scene -> 0 BVH rebuilds
        dc_in.Set(Gf.Vec3f(0.1, 0.1, 0.9))
        em_in.Set(Gf.Vec3f(0.0, 0.0, 2.0))
        r.refresh_materials_from_stage(st, 0.0)
        ok2, changed2 = eng.sync_scene(r, r.batches, {"default", "render"}, FlatBVHBuilder)
        self.assertTrue(ok2 and changed2)
        self.assertEqual(eng.bvh_rebuilds, bvh0, "Expected 0 BVH rebuilds on UsdPreviewSurface update")

        pt.sample_count = 0
        eng.render_frame(r, pt, inv_v, inv_p, (0.0, 0.0, 2.0), w, h, 2, False, 0, [], False, 0, 0, 0, 0, 0)
        col_blue = _read_rgba_tex(pt._tex_accum[0], w, h)[44:84, 44:84, :3].mean(axis=(0, 1)).copy()
        self.assertGreater(col_blue[2], col_blue[0] * 3.0)

        # Also verify P0-7 shape guard rejects bad shapes
        with self.assertRaises(ValueError):
            eng._scene_mgr.update_prototype_materials(1, np.zeros((3, 4), dtype=np.float32), 2, -1)


if __name__ == "__main__":
    unittest.main()
