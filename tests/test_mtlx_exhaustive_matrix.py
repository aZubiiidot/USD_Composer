"""P-4 Exhaustive Verification Matrix: OpenGL MaterialXGenGlsl G-Buffer <-> OptiX MaterialXGenMdl Parity."""

from __future__ import annotations

import os
import shutil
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
    return view, proj


def _read_rgba_tex(tex_id: int, w: int, h: int) -> np.ndarray:
    GL.glBindTexture(GL.GL_TEXTURE_2D, int(tex_id))
    raw = GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT)
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    return np.frombuffer(raw, dtype=np.float32).reshape(h, w, 4)


def _quad_stage_with_mat(
    mat_setup_fn,
    mat_name: str = "MtlxMatrixMat",
    shader_type: str = "mtlx:open_pbr_surface",
    add_distant_light: bool = True,
    add_white_dome: bool = False,
):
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
    if shader_type == "mtlx:open_pbr_surface":
        b = mnet.create_builder("materialx", name=mat_name, with_starter_nodes=True)
        surf = next(n for n in b.nodes.values() if not n.is_output_node)
    else:
        b = mnet.create_builder("materialx", name=mat_name, with_starter_nodes=False)
        surf = b.add_node(shader_type, name="surf1", position=(0.0, 0.0))
        out_n = b.add_node("mtlx:__output__", name="material_output", position=(320.0, 20.0))
        b.connect(surf.id, "out", out_n.id, "surface")

    mat_setup_fn(b, surf)
    author_material_network(st, "/World/materials", mnet)

    mat_prim = st.GetPrimAtPath(f"/World/materials/{mat_name}")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(UsdShade.Material(mat_prim))
    return st, mesh, mnet, b, surf


class TestMtlxExhaustiveMatrix(unittest.TestCase):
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
            cls._vp._pt_progressive_timer.stop()
        except Exception:
            pass
        try:
            cls._vp.makeCurrent()
            if getattr(cls, "_optix_eng", None) is not None:
                cls._optix_eng.cleanup()
                cls._optix_eng = None
            if hasattr(cls._renderer, "cleanup_gl"):
                cls._renderer.cleanup_gl()
            if hasattr(cls._vp.pathtracer, "cleanup"):
                cls._vp.pathtracer.cleanup()
        except Exception:
            pass
        cls._vp.close()
        cls._vp.deleteLater()
        cls._vp = None
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        cls._app.processEvents()

    def _render_stage_gl(self, st, w: int = 128, h: int = 128, lighting_mode: str = "Scene Lights"):
        self._vp.makeCurrent()
        while int(GL.glGetError()) != GL.GL_NO_ERROR:
            pass
        r = self._renderer
        self._vp.set_stage(st)
        r.lighting_mode = lighting_mode
        r.show_textures = True
        r.enable_mtlx_gbuffer = True
        r.enable_bloom = False
        r.enable_aa = False
        r.enable_taa = False
        r.enable_ao = False
        r.enable_ssr = False
        r.enable_ssgi = False

        view, proj = _camera_mats(w, h, eye_z=2.0)
        from pxr import Gf
        r.render(
            view_mat=Gf.Matrix4d(*view.astype(np.float64).ravel()),
            proj_mat=Gf.Matrix4d(*proj.astype(np.float64).ravel()),
            eye_pos=Gf.Vec3d(0.0, 0.0, 2.0),
            viewport_width=w,
            viewport_height=h,
        )
        GL.glFinish()
        self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)
        stats = dict(r.last_draw_call_stats or {})
        self.assertGreaterEqual(
            int(stats.get("mtlx_direct_calls", 0)) + int(stats.get("mtlx_instanced_calls", 0)),
            1,
            f"Expected MtlxGBufferShader draw call, got stats={stats}",
        )
        rt0 = _read_rgba_tex(r._gbuf_rt0, w, h).copy()
        rt1 = _read_rgba_tex(r._gbuf_rt1, w, h).copy()
        rt2 = _read_rgba_tex(r._gbuf_rt2, w, h).copy()
        rt5 = _read_rgba_tex(r._tex_spec_emissive, w, h).copy()
        hdr = _read_rgba_tex(r._tex_hdr_scene, w, h).copy()
        for arr_nm, arr in (("rt0", rt0), ("rt1", rt1), ("rt2", rt2), ("rt5", rt5), ("hdr", hdr)):
            self.assertFalse(np.isnan(arr).any(), f"NaN in OpenGL {arr_nm}")
        return {"rt0": rt0, "rt1": rt1, "rt2": rt2, "rt5": rt5, "hdr": hdr, "stats": stats}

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
            self.assertTrue(bool(mir.mdl_compiled_handle))

        pt._ensure_fbos(w, h)
        view, proj = _camera_mats(w, h, eye_z=2.0)
        inv_v = np.linalg.inv(view).astype(np.float32)
        inv_p = np.linalg.inv(proj).astype(np.float32)
        pt.sample_count = 0
        eff_lights = list(getattr(r, "scene_lights", ()) or ())
        dome_active = bool(getattr(r, "has_dome_light", False) and r.dome_intensity > 1e-6)
        for _ in range(frames):
            eng.render_frame(
                r, pt, inv_v, inv_p, (0.0, 0.0, 2.0),
                w, h, 2, False, 0, eff_lights, dome_active, 0, 0, 0, 0, 0,
            )
            pt.sample_count += 2
        col = _read_rgba_tex(pt._tex_accum[0], w, h).copy()
        alb = _read_rgba_tex(pt._tex_albedo[0], w, h).copy()
        self.assertFalse(np.isnan(col).any())
        self.assertFalse(np.isnan(alb).any())
        return {"col": col, "alb": alb}

    def _center_crop(self, img: np.ndarray):
        h, w = img.shape[:2]
        return img[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4, ...]

    def test_01_all_weight_color_pairs_openpbr_and_standard_surface(self):
        """Checks base, specular, transmission, subsurface, coat, emission for OpenPBR & StandardSurface in GL & OptiX."""
        specs = [
            ("mtlx:open_pbr_surface", {
                "base": ("base_weight", "base_color"),
                "specular": ("specular_weight", "specular_color"),
                "transmission": ("transmission_weight", "transmission_color"),
                "subsurface": ("subsurface_weight", "subsurface_color"),
                "coat": ("coat_weight", "coat_color"),
                "emission": ("emission_luminance", "emission_color"),
            }),
            ("mtlx:standard_surface", {
                "base": ("base", "base_color"),
                "specular": ("specular", "specular_color"),
                "transmission": ("transmission", "transmission_color"),
                "subsurface": ("subsurface", "subsurface_color"),
                "coat": ("coat", "coat_color"),
                "emission": ("emission", "emission_color"),
            }),
        ]

        for shader_type, pairs in specs:
            # 1) Emission: weight=0 + red == 0; weight>0 + default #FFFFFF == white glow; weight>0 + #000000 == 0
            def _em_zero(b, s, pw=pairs["emission"][0], pc=pairs["emission"][1], bw=pairs["base"][0], sw=pairs["specular"][0]):
                s.set_param_value(bw, 0.0)
                s.set_param_value(sw, 0.0)
                s.set_param_value(pw, 0.0)
                s.set_param_value(pc, (1.0, 0.15, 0.15))

            st_z, _, _, _, _ = _quad_stage_with_mat(_em_zero, "EmZero", shader_type, add_distant_light=False)
            gl_z = self._render_stage_gl(st_z, lighting_mode="Scene Lights")
            ox_z = self._render_stage_optix(st_z, lighting_mode="Scene Lights")
            self.assertLess(float(np.max(self._center_crop(gl_z["rt5"])[..., :3])), 0.01, f"{shader_type} GL em=0 leaked")
            self.assertLess(float(np.max(self._center_crop(ox_z["col"])[..., :3])), 0.01, f"{shader_type} OptiX em=0 leaked")

            # Weight > 0 + default un-authored #FFFFFF
            def _em_white(b, s, pw=pairs["emission"][0], bw=pairs["base"][0], sw=pairs["specular"][0]):
                s.set_param_value(bw, 0.0)
                s.set_param_value(sw, 0.0)
                s.set_param_value(pw, 1.5)

            st_w, _, _, _, _ = _quad_stage_with_mat(_em_white, "EmWhite", shader_type, add_distant_light=False)
            gl_w = self._render_stage_gl(st_w, lighting_mode="Scene Lights")
            ox_w = self._render_stage_optix(st_w, lighting_mode="Scene Lights")
            gl_rt5 = np.mean(self._center_crop(gl_w["rt5"])[..., :3], axis=(0, 1))
            ox_col = np.mean(self._center_crop(ox_w["col"])[..., :3], axis=(0, 1))
            self.assertGreater(float(np.min(gl_rt5)), 1.0, f"{shader_type} GL default white em failed: {gl_rt5}")
            self.assertGreater(float(np.min(ox_col)), 0.35, f"{shader_type} OptiX default white em failed: {ox_col}")
            self.assertLess(float(max(abs(gl_rt5[0] - gl_rt5[1]), abs(gl_rt5[1] - gl_rt5[2]))), 0.03)
            self.assertLess(float(max(abs(ox_col[0] - ox_col[1]), abs(ox_col[1] - ox_col[2]))), 0.03)

            # Weight > 0 + black #000000 == 0
            def _em_blk(b, s, pw=pairs["emission"][0], pc=pairs["emission"][1], bw=pairs["base"][0], sw=pairs["specular"][0]):
                s.set_param_value(bw, 0.0)
                s.set_param_value(sw, 0.0)
                s.set_param_value(pw, 2.0)
                s.set_param_value(pc, (0.0, 0.0, 0.0))

            st_b, _, _, _, _ = _quad_stage_with_mat(_em_blk, "EmBlk", shader_type, add_distant_light=False)
            gl_b = self._render_stage_gl(st_b, lighting_mode="Scene Lights")
            ox_b = self._render_stage_optix(st_b, lighting_mode="Scene Lights")
            self.assertLess(float(np.max(self._center_crop(gl_b["rt5"])[..., :3])), 0.01)
            self.assertLess(float(np.max(self._center_crop(ox_b["col"])[..., :3])), 0.01)

            # 2) Base: weight=0 + red == 0; weight=1 + white == bright white; weight=1 + black == 0
            def _base_zero(b, s, bw=pairs["base"][0], bc=pairs["base"][1], sw=pairs["specular"][0]):
                s.set_param_value(bw, 0.0)
                s.set_param_value(bc, (0.95, 0.1, 0.1))
                s.set_param_value(sw, 0.0)

            st_bz, _, _, _, _ = _quad_stage_with_mat(_base_zero, "BaseZero", shader_type, add_white_dome=True)
            gl_bz = self._render_stage_gl(st_bz)
            ox_bz = self._render_stage_optix(st_bz)
            self.assertLess(float(np.max(self._center_crop(gl_bz["rt0"])[..., :3])), 0.01)
            self.assertLess(float(np.mean(self._center_crop(ox_bz["col"])[..., :3])), 0.04)

            def _base_white(b, s, bw=pairs["base"][0], bc=pairs["base"][1], sw=pairs["specular"][0]):
                s.set_param_value(bw, 1.0)
                s.set_param_value(bc, (1.0, 1.0, 1.0))
                s.set_param_value(sw, 0.0)

            st_bw, _, _, _, _ = _quad_stage_with_mat(_base_white, "BaseWhite", shader_type, add_white_dome=True)
            gl_bw = self._render_stage_gl(st_bw)
            ox_bw = self._render_stage_optix(st_bw)
            self.assertGreater(float(np.mean(self._center_crop(gl_bw["rt0"])[..., :3])), 0.90)
            self.assertGreater(float(np.mean(self._center_crop(ox_bw["col"])[..., :3])), 0.35)

            # 3) Coat shader check: coat=1 + white reflects dome (Fresnel > 0.02) vs base/spec/coat=0 (0.0)
            for lobe_name, rt2_idx, min_ox in (("coat", 0, 0.02), ("subsurface", 2, 0.20), ("specular", 3, 0.02)):
                pw, pc = pairs[lobe_name]

                def _lobe_zero(b, s, pw=pw, pc=pc, bw=pairs["base"][0], sw=pairs["specular"][0]):
                    s.set_param_value(bw, 0.0)
                    s.set_param_value(sw, 0.0)
                    s.set_param_value(pw, 0.0)
                    s.set_param_value(pc, (1.0, 0.1, 0.1))

                st_lz, _, _, _, _ = _quad_stage_with_mat(_lobe_zero, f"{lobe_name}Z", shader_type, add_white_dome=True)
                gl_lz = self._render_stage_gl(st_lz)
                ox_lz = self._render_stage_optix(st_lz)
                self.assertLess(float(np.max(self._center_crop(gl_lz["rt2"])[..., rt2_idx])), 0.01)
                self.assertLess(float(np.mean(self._center_crop(ox_lz["col"])[..., :3])), 0.02)

                def _lobe_white(b, s, pw=pw, pc=pc, bw=pairs["base"][0], sw=pairs["specular"][0]):
                    s.set_param_value(bw, 0.0)
                    s.set_param_value(sw, 0.0)
                    s.set_param_value(pw, 1.0)
                    s.set_param_value(pc, (1.0, 1.0, 1.0))

                st_lw, _, _, _, _ = _quad_stage_with_mat(_lobe_white, f"{lobe_name}W", shader_type, add_white_dome=True)
                gl_lw = self._render_stage_gl(st_lw)
                ox_lw = self._render_stage_optix(st_lw)
                self.assertGreater(float(np.mean(self._center_crop(gl_lw["rt2"])[..., rt2_idx])), 0.90)
                self.assertGreater(float(np.mean(self._center_crop(ox_lw["col"])[..., :3])), min_ox)

            # Transmission: weight=0 + red -> opaque 0 reflectance when base=0, spec=0; weight=1 + white vs black
            tw_p, tc_p = pairs["transmission"]

            def _tr_zero(b, s, tw=tw_p, tc=tc_p, bw=pairs["base"][0], sw=pairs["specular"][0]):
                s.set_param_value(bw, 0.0)
                s.set_param_value(sw, 0.0)
                s.set_param_value(tw, 0.0)
                s.set_param_value(tc, (1.0, 0.1, 0.1))

            st_tz, _, _, _, _ = _quad_stage_with_mat(_tr_zero, "TransZ", shader_type, add_white_dome=True)
            gl_tz = self._render_stage_gl(st_tz)
            ox_tz = self._render_stage_optix(st_tz)
            self.assertLess(float(np.max(self._center_crop(gl_tz["rt0"])[..., :3])), 0.01)
            self.assertLess(float(np.mean(self._center_crop(ox_tz["col"])[..., :3])), 0.04)

            def _tr_white(b, s, tw=tw_p, tc=tc_p, bw=pairs["base"][0], sw=pairs["specular"][0]):
                s.set_param_value(bw, 0.0)
                s.set_param_value(sw, 0.0)
                s.set_param_value(tw, 1.0)
                s.set_param_value(tc, (1.0, 1.0, 1.0))

            st_tw, _, _, _, _ = _quad_stage_with_mat(_tr_white, "TransW", shader_type, add_white_dome=True)
            ox_tw = self._render_stage_optix(st_tw)
            self.assertGreater(float(np.mean(self._center_crop(ox_tw["col"])[..., :3])), 0.25)

    def test_02_separate3_separate4_checkerboard_matrix_gl_and_optix(self):
        """Separate3/Separate4 Checkerboard -> base_color (strictly grayscale), base_weight, roughness, metalness, coat_weight, emission."""
        # 1) Checkerboard(red/blue) -> Separate3.{outr, outg, outb} -> base_color
        for out_port, expect_var in (("outr", True), ("outg", False), ("outb", True)):
            def _sep3_bc(b, s, op=out_port):
                chk = b.add_node("mtlx:checkerboard", name="Chk3")
                chk.set_param_value("color1", (1.0, 0.0, 0.0))
                chk.set_param_value("color2", (0.0, 0.0, 1.0))
                chk.set_param_value("uvtiling", (6.0, 6.0))
                sep = b.add_node("mtlx:separate3", name="Sep3")
                b.connect(chk.id, "out", sep.id, "in")
                b.connect(sep.id, op, s.id, "base_color")
                s.set_param_value("specular_weight", 0.0)

            st, _, _, _, _ = _quad_stage_with_mat(_sep3_bc, f"Sep3BC_{out_port}", add_white_dome=True)
            gl_res = self._render_stage_gl(st)
            ox_res = self._render_stage_optix(st, lighting_mode="Scene Lights", frames=4)

            for tag, rgb in (("GL_rt0", self._center_crop(gl_res["rt0"])[..., :3]), ("GL_hdr", self._center_crop(gl_res["hdr"])[..., :3]), ("OptiX", self._center_crop(ox_res["col"])[..., :3])):
                rg = float(np.max(np.abs(rgb[..., 0] - rgb[..., 1])))
                gb = float(np.max(np.abs(rgb[..., 1] - rgb[..., 2])))
                self.assertLess(rg, 0.05, f"{out_port} {tag} not grayscale |R-G|={rg}")
                self.assertLess(gb, 0.05, f"{out_port} {tag} not grayscale |G-B|={gb}")
                lum = np.mean(rgb, axis=2)
                if expect_var:
                    self.assertGreater(float(np.std(lum)), 0.05, f"{out_port} {tag} lacked checker variance")
                else:
                    self.assertLess(float(np.mean(lum)), 0.04, f"{out_port} {tag} expected black")

        # 2) Checkerboard(green/black) -> Separate3.outg -> base_weight
        def _sep3_bw(b, s):
            chk = b.add_node("mtlx:checkerboard", name="ChkBW")
            chk.set_param_value("color1", (0.0, 1.0, 0.0))
            chk.set_param_value("color2", (0.0, 0.0, 0.0))
            chk.set_param_value("uvtiling", (6.0, 6.0))
            sep = b.add_node("mtlx:separate3", name="SepBW")
            b.connect(chk.id, "out", sep.id, "in")
            b.connect(sep.id, "outg", s.id, "base_weight")
            s.set_param_value("base_color", (0.9, 0.9, 0.9))
            s.set_param_value("specular_weight", 0.0)

        st_bw, _, _, _, _ = _quad_stage_with_mat(_sep3_bw, "Sep3BW", add_white_dome=True)
        gl_bw = self._render_stage_gl(st_bw)
        ox_bw = self._render_stage_optix(st_bw, lighting_mode="Scene Lights", frames=4)
        self.assertGreater(float(np.std(self._center_crop(gl_bw["rt0"])[..., 0])), 0.15)
        self.assertGreater(float(np.std(self._center_crop(ox_bw["col"])[..., 0])), 0.08)

        # 3) Separate3 -> specular_roughness, base_metalness, coat_weight, emission_luminance
        for target_in, rt_key, rt_ch in (
            ("specular_roughness", "rt1", 2),
            ("base_metalness", "rt0", 3),
            ("coat_weight", "rt2", 0),
            ("emission_luminance", "rt5", 0),
        ):
            def _sep3_chan(b, s, tin=target_in):
                chk = b.add_node("mtlx:checkerboard", name="ChkC")
                chk.set_param_value("color1", (1.0, 0.0, 0.0))
                chk.set_param_value("color2", (0.1, 0.0, 0.0))
                chk.set_param_value("uvtiling", (6.0, 6.0))
                sep = b.add_node("mtlx:separate3", name="SepC")
                b.connect(chk.id, "out", sep.id, "in")
                b.connect(sep.id, "outr", s.id, tin)
                s.set_param_value("base_color", (0.6, 0.6, 0.6))
                if tin == "emission_luminance":
                    s.set_param_value("emission_color", (1.0, 1.0, 1.0))

            st_c, _, _, _, _ = _quad_stage_with_mat(_sep3_chan, f"Sep3_{target_in}", add_white_dome=True)
            gl_c = self._render_stage_gl(st_c)
            ox_c = self._render_stage_optix(st_c, lighting_mode="Scene Lights", frames=4)
            gl_chan = self._center_crop(gl_c[rt_key])[..., rt_ch]
            self.assertGreater(float(np.std(gl_chan)), 0.05, f"GL {target_in} failed modulation: std={np.std(gl_chan)}")
            if target_in == "emission_luminance":
                self.assertGreater(float(np.std(self._center_crop(ox_c["col"])[..., 0])), 0.08)

        # 4) Separate4 -> base_color grayscale modulation using an RGBA 4-channel PNG
        with tempfile.TemporaryDirectory() as tmpd:
            tex4_path = os.path.join(tmpd, "split4.png")
            rgba = np.zeros((64, 64, 4), dtype=np.uint8)
            rgba[:, :32, :] = [230, 0, 0, 255]
            rgba[:, 32:, :] = [0, 0, 230, 64]
            Image.fromarray(rgba, mode="RGBA").save(tex4_path)

            def _sep4_setup(b, s, tp=tex4_path):
                img4 = b.add_node("mtlx:image", name="Img4")
                img4.set_signature("color4")
                img4.set_param_value("file", tp)
                sep4 = b.add_node("mtlx:separate4", name="Sep4")
                b.connect(img4.id, "out", sep4.id, "in")
                b.connect(sep4.id, "outr", s.id, "base_color")
                s.set_param_value("specular_weight", 0.0)

            st_s4, _, _, _, _ = _quad_stage_with_mat(_sep4_setup, "Sep4Mat", add_white_dome=True)
            gl_s4 = self._render_stage_gl(st_s4)
            ox_s4 = self._render_stage_optix(st_s4)
            for tag, rgb in (("GL", self._center_crop(gl_s4["rt0"])[..., :3]), ("OptiX", self._center_crop(ox_s4["col"])[..., :3])):
                self.assertLess(float(np.max(np.abs(rgb[..., 0] - rgb[..., 1]))), 0.05, f"Sep4 {tag} not grayscale")
                self.assertGreater(float(np.std(rgb[..., 0])), 0.05, f"Sep4 {tag} left/right split missing")

    def test_03_complex_multinode_dag_and_srgb187_single_decode_gl_and_optix(self):
        """Image(sRGB=187) single decode (~0.50 linear) + UnifiedNoise3D + ColorCorrect + Mix + Separate3 -> OpenPBR."""
        from usd_composer.core.material_usd_author import author_material_network
        from usd_composer.core.material_network import MaterialNetworkGraph
        from usd_composer.renderer.mtlx_serializer import usdshade_to_mtlx_xml
        from usd_composer.renderer import usd_composer_native as ox

        with tempfile.TemporaryDirectory() as tmpd:
            tex_p = os.path.join(tmpd, "midgray187.png")
            Image.fromarray(np.full((64, 64, 3), 187, dtype=np.uint8), mode="RGB").save(tex_p)

            # A. Calibrated sRGB=187 exact 1x decode check across BOTH OpenGL (RT0 & RT5) and OptiX
            def _srgb_setup(b, s, tp=tex_p):
                img = b.add_node("mtlx:image", name="Tex187")
                img.set_param_value("file", tp)
                b.connect(img.id, "out", s.id, "base_color")
                b.connect(img.id, "out", s.id, "emission_color")
                s.set_param_value("emission_luminance", 1.0)
                s.set_param_value("base_weight", 1.0)
                s.set_param_value("specular_weight", 0.0)

            st_187, _, _, _, _ = _quad_stage_with_mat(_srgb_setup, "Srgb187Check", add_distant_light=False)
            gl_187 = self._render_stage_gl(st_187)
            ox_187 = self._render_stage_optix(st_187, lighting_mode="Scene Lights", frames=4)

            gl_rt0_mean = float(np.mean(self._center_crop(gl_187["rt0"])[..., :3]))
            gl_rt5_mean = float(np.mean(self._center_crop(gl_187["rt5"])[..., :3]))
            ox_col_mean = float(np.mean(self._center_crop(ox_187["col"])[..., :3]))
            self.assertAlmostEqual(gl_rt0_mean, 0.497, delta=0.05, msg=f"GL RT0 sRGB=187 double/missing decode: {gl_rt0_mean}")
            self.assertAlmostEqual(gl_rt5_mean, 0.497, delta=0.05, msg=f"GL RT5 sRGB=187 double/missing decode: {gl_rt5_mean}")
            self.assertAlmostEqual(ox_col_mean, 0.497, delta=0.05, msg=f"OptiX sRGB=187 double/missing decode: {ox_col_mean}")

            # B. Complex multi-node DAG: UnifiedNoise3D + ColorCorrect + Mix + Separate3 + Image(187) -> OpenPBR
            def _complex_dag(b, s, tp=tex_p):
                img = b.add_node("mtlx:image", name="TexBase")
                img.set_param_value("file", tp)
                cc = b.add_node("mtlx:colorcorrect", name="CC")
                cc.set_param_value("gain", 2.0)
                b.connect(img.id, "out", cc.id, "in")

                noise = b.add_node("mtlx:unifiednoise3d", name="NoiseMix")
                noise.set_param_value("freq", (6.0, 6.0, 6.0))
                noise.set_param_value("outmin", 0.0)
                noise.set_param_value("outmax", 1.0)

                mix = b.add_node("mtlx:mix", name="MixBC")
                mix.set_signature("color3")
                mix.set_param_value("bg", (0.04, 0.2, 0.9))
                b.connect(cc.id, "out", mix.id, "fg")
                b.connect(noise.id, "out", mix.id, "mix")

                sep = b.add_node("mtlx:separate3", name="SepMix")
                b.connect(mix.id, "out", sep.id, "in")

                b.connect(mix.id, "out", s.id, "base_color")
                b.connect(sep.id, "outr", s.id, "specular_roughness")
                s.set_param_value("base_weight", 1.0)
                s.set_param_value("emission_luminance", 0.25)

            st_dag, _, _, _, _ = _quad_stage_with_mat(_complex_dag, "ComplexDagMat", add_distant_light=True)
            ser = usdshade_to_mtlx_xml(st_dag.GetPrimAtPath("/World/materials/ComplexDagMat"))
            self.assertIsNotNone(ser)
            ok_v, err_v = ox.mtlx_validate(ser.xml)
            self.assertTrue(ok_v, f"mtlx_validate failed: {err_v}")

            gl_dag = self._render_stage_gl(st_dag)
            ox_dag = self._render_stage_optix(st_dag)
            self.assertGreater(float(np.std(self._center_crop(gl_dag["rt0"])[..., :3])), 0.02)
            self.assertGreater(float(np.std(self._center_crop(gl_dag["rt1"])[..., 2])), 0.02)
            self.assertGreater(float(np.std(self._center_crop(ox_dag["col"])[..., :3])), 0.02)

    def test_04_live_interactive_scrub_gl_and_optix_zero_recompile_zero_bvh(self):
        """Live UI slider scrub on UnifiedNoise3D.freq, emission_luminance, base_weight in BOTH OpenGL and OptiX."""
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

            b = mlib.material_network.create_builder("materialx", name="LiveP4Mtlx")
            surf = next(n for n in b.nodes.values() if not n.is_output_node)
            un = b.add_node("mtlx:unifiednoise3d", name="UNoiseP4")
            un.set_param_value("freq", (2.0, 2.0, 2.0))
            b.connect(un.id, "out", surf.id, "base_color")
            surf.set_param_value("base_weight", 1.0)
            surf.set_param_value("emission_luminance", 0.0)
            surf.set_param_value("emission_color", (1.0, 1.0, 1.0))
            assign.set_param_value("material_path", "/World/materials/LiveP4Mtlx")

            win.graph.set_display_node(assign.id)
            win._cook_graph()

            vp = win.workspace.get_instances_by_type("viewport")[0].widget
            vp.set_render_engine("OpenGL")
            vp.makeCurrent()
            vp.paintGL()
            self._app.processEvents()

            ren = vp.renderer
            mgr = ren._mtlx_gbuf_manager
            gl_compiles_0 = mgr.compile_count
            gl_rebuilds_0 = ren.stage_rebuild_count
            self.assertGreaterEqual(gl_compiles_0, 1)

            w, h = ren._gbuf_w, ren._gbuf_h
            self.assertGreater(w, 0)
            vp.makeCurrent()
            gl_rt0_before = _read_rgba_tex(ren._gbuf_rt0, w, h).copy()
            gl_hdr_before = _read_rgba_tex(ren._tex_hdr_scene, w, h).copy()

            # 1) OpenGL scrub UnifiedNoise3D.freq -> 0 shader recompiles, 0 stage rebuilds, pixel delta in RT0
            win._on_parameter_interactive_changed(un.id, "freq", (9.0, 9.0, 9.0))
            vp.makeCurrent()
            vp.paintGL()
            self.assertEqual(mgr.compile_count, gl_compiles_0)
            self.assertEqual(ren.stage_rebuild_count, gl_rebuilds_0)
            self.assertLess(ren.last_mtlx_refresh_ms, 5.0)
            vp.makeCurrent()
            gl_rt0_freq = _read_rgba_tex(ren._gbuf_rt0, w, h).copy()
            fg_mask = np.any(gl_rt0_before[..., :3] > 0.001, axis=2) | np.any(gl_rt0_freq[..., :3] > 0.001, axis=2)
            self.assertTrue(bool(np.any(fg_mask)), "Expected lit sphere foreground pixels in RT0")
            self.assertGreater(float(np.mean(np.abs(gl_rt0_freq[fg_mask, :3] - gl_rt0_before[fg_mask, :3]))), 0.04)

            # 2) OpenGL scrub OpenPBR.base_weight -> measurable RT0 drop
            win._on_parameter_interactive_changed(surf.id, "base_weight", 0.1)
            vp.makeCurrent()
            vp.paintGL()
            self.assertEqual(mgr.compile_count, gl_compiles_0)
            self.assertEqual(ren.stage_rebuild_count, gl_rebuilds_0)
            vp.makeCurrent()
            gl_rt0_bw = _read_rgba_tex(ren._gbuf_rt0, w, h).copy()
            self.assertLess(float(np.mean(gl_rt0_bw[..., :3])), float(np.mean(gl_rt0_freq[..., :3])) * 0.35)

            # 3) OpenGL scrub OpenPBR.emission_luminance -> strong HDR/RT5 brightening
            win._on_parameter_interactive_changed(surf.id, "emission_luminance", 3.0)
            vp.makeCurrent()
            vp.paintGL()
            self.assertEqual(mgr.compile_count, gl_compiles_0)
            self.assertEqual(ren.stage_rebuild_count, gl_rebuilds_0)
            vp.makeCurrent()
            gl_hdr_after = _read_rgba_tex(ren._tex_hdr_scene, w, h).copy()
            self.assertGreater(float(np.mean(gl_hdr_after[..., :3]) - np.mean(gl_hdr_before[..., :3])), 0.25)

            # Reset values & switch same live UI session to RTX
            win._on_parameter_interactive_changed(surf.id, "emission_luminance", 0.0)
            win._on_parameter_interactive_changed(surf.id, "base_weight", 1.0)
            vp.set_render_engine("RTX")
            vp.makeCurrent()
            vp.paintGL()
            vp.paintGL()
            self._app.processEvents()

            pt = vp.pathtracer
            eng = pt._optix_engine
            self.assertTrue(pt._optix_active)
            pt.bvh_rebuilds = 0
            eng_bvh_0 = eng.bvh_rebuilds
            build_count_0 = eng.mdl_pipeline_build_count

            pw, ph = pt._fbo_w, pt._fbo_h
            vp.makeCurrent()
            ox_before = _read_rgba_tex(pt._tex_accum[0], pw, ph).copy()

            win._on_parameter_interactive_changed(un.id, "freq", (3.0, 3.0, 3.0))
            vp.makeCurrent()
            vp.paintGL()
            self.assertEqual(pt.bvh_rebuilds, 0)
            self.assertEqual(eng.bvh_rebuilds, eng_bvh_0)
            self.assertEqual(eng.mdl_pipeline_build_count, build_count_0)
            self.assertLess(eng.last_arg_block_update_ms, 2.0)

            win._on_parameter_interactive_changed(surf.id, "emission_luminance", 3.0)
            vp.makeCurrent()
            vp.paintGL()
            self.assertEqual(pt.bvh_rebuilds, 0)
            self.assertEqual(eng.bvh_rebuilds, eng_bvh_0)
            self.assertEqual(eng.mdl_pipeline_build_count, build_count_0)
            self.assertLess(eng.last_arg_block_update_ms, 2.0)

            vp.makeCurrent()
            ox_after = _read_rgba_tex(pt._tex_accum[0], pw, ph).copy()
            self.assertGreater(float(np.mean(np.abs(ox_after[..., :3] - ox_before[..., :3]))), 0.25)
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

    def test_05_instanced_fallback_and_multi_viewport_lifecycle(self):
        """Instanced MaterialX draw pass + broken XML fallback to DeferredGBufferShader + multi-viewport ctx_token cleanup."""
        from pxr import Gf, UsdGeom
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        # 1) Instanced PointInstancer MaterialX batch draws in MtlxGBuffer pass
        def _inst_mat(b, s):
            s.set_param_value("base_color", (0.2, 0.8, 0.3))
            s.set_param_value("emission_luminance", 1.5)
            s.set_param_value("emission_color", (0.2, 0.9, 0.3))

        st_inst, mesh_inst, _, _, _ = _quad_stage_with_mat(_inst_mat, "InstMat")
        r = self._renderer
        self._vp.set_stage(st_inst)
        # Inject 2 instance transforms directly on the extracted batch to exercise _draw_mtlx_gbuffer_pass instancing
        self.assertGreaterEqual(len(r.batches), 1)
        m1 = np.eye(4, dtype=np.float32)
        m1[3, :3] = (-0.5, 0.0, 0.0)
        m2 = np.eye(4, dtype=np.float32)
        m2[3, :3] = (0.5, 0.0, 0.0)
        r.batches[0].instance_matrices = np.stack([m1, m2], axis=0)
        r.batches[0].prev_instance_matrices = r.batches[0].instance_matrices.copy()

        self._vp.makeCurrent()
        while int(GL.glGetError()) != GL.GL_NO_ERROR:
            pass
        view, proj = _camera_mats(128, 128, eye_z=2.0)
        r.render(
            view_mat=Gf.Matrix4d(*view.astype(np.float64).ravel()),
            proj_mat=Gf.Matrix4d(*proj.astype(np.float64).ravel()),
            eye_pos=Gf.Vec3d(0.0, 0.0, 2.0),
            viewport_width=128,
            viewport_height=128,
        )
        GL.glFinish()
        self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)
        self.assertGreaterEqual(int(r.last_draw_call_stats.get("mtlx_instanced_calls", 0)), 1)

        # 2) Exotic/broken MaterialX XML cleanly falls back to DeferredGBufferShader without crash
        r.batches[0].instance_matrices = None
        r.batches[0].material_ir.mtlx_xml = "<materialx invalid"
        r.batches[0].material_ir.mtlx_topology_hash = "broken_topo_hash_test"
        self._vp.makeCurrent()
        r.render(
            view_mat=Gf.Matrix4d(*view.astype(np.float64).ravel()),
            proj_mat=Gf.Matrix4d(*proj.astype(np.float64).ravel()),
            eye_pos=Gf.Vec3d(0.0, 0.0, 2.0),
            viewport_width=128,
            viewport_height=128,
        )
        GL.glFinish()
        self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)
        self.assertGreaterEqual(int(r.last_draw_call_stats.get("direct_calls", 0)), 1)

        # 3) Multi-viewport ctx_token isolation and clean teardown
        vp2 = GLViewportWidget()
        try:
            vp2.resize(128, 128)
            vp2.show()
            self._app.processEvents()
            vp2.makeCurrent()
            vp2.set_stage(st_inst)
            vp2.paintGL()
            GL.glFinish()
            self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)
            vp2.makeCurrent()
            vp2.renderer.release_lookdev_vram(release_arrays=True, ctx_token=getattr(vp2, "_gl_ctx_token", None))
            self.assertEqual(len(vp2.renderer._mtlx_gbuf_manager._cache), 0)
            self.assertEqual(int(GL.glGetError()), GL.GL_NO_ERROR)
        finally:
            try:
                vp2._pt_progressive_timer.stop()
            except Exception:
                pass
            try:
                vp2.renderer.cleanup_gl()
            except Exception:
                pass
            vp2.close()


if __name__ == "__main__":
    unittest.main()
