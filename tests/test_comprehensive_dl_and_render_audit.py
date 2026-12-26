"""Comprehensive Diagnostic & Regression Audit Suite for AO (SSAO/XeGTAO), RTX ReSTIR DI/GI,
Auto Subdiv, Resolution Scale, OIDN Backend Status, 'D' Panel Geometry/Typing/Tooltips, and 'L' Menu Tooltips.

Created strictly for bug discovery and empirical measurement (no production fixes applied yet).
When each bugfix minifazis is implemented, the corresponding failing assertions here turn GREEN.
"""

from __future__ import annotations

import math
import os
import shutil
import tempfile
import unittest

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
import numpy as np
import OpenImageIO as oiio
from OpenGL import GL
from PySide6.QtCore import Qt, QEvent, QPoint
from PySide6.QtGui import QImage, QKeyEvent, QCursor
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QGroupBox, QLabel, QPushButton, QSlider, QSpinBox,
)
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade


def _app():
    return QApplication.instance() or QApplication([])


def _write_sun_exr(path: str):
    h, w = 64, 128
    hdr = np.full((h, w, 3), 0.35, dtype=np.float32)
    hdr[44:52, 60:68, :] = np.array([90.0, 82.0, 70.0], dtype=np.float32)
    out = oiio.ImageOutput.create(path)
    out.open(path, oiio.ImageSpec(w, h, 3, oiio.FLOAT))
    out.write_image(hdr)
    out.close()


def _create_table_stage_usda(tmp_dir: str, with_exr_dome: bool = False, multi_lights: bool = False) -> str:
    usda = os.path.join(tmp_dir, "audit_table_scene.usda")
    st = Usd.Stage.CreateNew(usda)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)

    def _bind(prim_path: str, col: tuple[float, float, float], rough: float, met: float = 0.0):
        mat = UsdShade.Material.Define(st, f"{prim_path}_Mat")
        sh = UsdShade.Shader.Define(st, f"{prim_path}_Mat/Preview")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*col))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rough))
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(met))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(st.GetPrimAtPath(prim_path)).Bind(mat)

    floor = UsdGeom.Mesh.Define(st, "/World/Floor")
    floor.CreatePointsAttr([Gf.Vec3f(-4, 0, -4), Gf.Vec3f(-4, 0, 4), Gf.Vec3f(4, 0, 4), Gf.Vec3f(4, 0, -4)])
    floor.CreateFaceVertexCountsAttr([4])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    floor.CreateNormalsAttr([Gf.Vec3f(0, 1, 0)] * 4)
    _bind("/World/Floor", (0.65, 0.65, 0.65), 0.55)

    def _add_box(path: str, bmin: tuple[float, float, float], bmax: tuple[float, float, float], col=(0.06, 0.035, 0.022), rough=0.42, subdiv=False):
        m = UsdGeom.Mesh.Define(st, path)
        x0, y0, z0 = bmin
        x1, y1, z1 = bmax
        pts = [
            Gf.Vec3f(x0, y0, z0), Gf.Vec3f(x1, y0, z0), Gf.Vec3f(x1, y1, z0), Gf.Vec3f(x0, y1, z0),
            Gf.Vec3f(x0, y0, z1), Gf.Vec3f(x1, y0, z1), Gf.Vec3f(x1, y1, z1), Gf.Vec3f(x0, y1, z1),
        ]
        idx = [0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 2, 3, 7, 6, 1, 2, 6, 5, 0, 4, 7, 3]
        m.CreatePointsAttr(pts)
        m.CreateFaceVertexCountsAttr([4] * 6)
        m.CreateFaceVertexIndicesAttr(idx)
        m.CreateSubdivisionSchemeAttr("catmullClark" if subdiv else "none")
        _bind(path, col, rough)
        return m

    _add_box("/World/TableTop", (-1.1, 0.46, -0.55), (1.1, 0.54, 0.55))
    _add_box("/World/LegL", (-0.85, 0.0, -0.45), (-0.75, 0.46, 0.45))
    _add_box("/World/LegR", (0.75, 0.0, -0.45), (0.85, 0.46, 0.45))
    _add_box("/World/SubdBox", (-0.15, 0.54, -0.15), (0.15, 0.84, 0.15), col=(0.35, 0.25, 0.2), rough=0.35, subdiv=True)

    sun = UsdLux.DistantLight.Define(st, "/World/Lights/Sun")
    sun.CreateIntensityAttr(2.5)
    UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(-42.0, 35.0, 0.0))

    if multi_lights:
        for i in range(4):
            pl = UsdLux.SphereLight.Define(st, f"/World/Lights/FillPt_{i}")
            pl.CreateIntensityAttr(6.0)
            pl.CreateRadiusAttr(0.25)
            UsdGeom.XformCommonAPI(pl).SetTranslate(Gf.Vec3d(-1.5 + i * 1.0, 1.8, -0.8))

    if with_exr_dome:
        exr = os.path.join(tmp_dir, "sun_env.exr")
        _write_sun_exr(exr)
        dl = UsdLux.DomeLight.Define(st, "/World/Lights/Dome")
        dl.CreateIntensityAttr(0.5)
        dl.CreateTextureFileAttr(exr)

    st.GetRootLayer().Save()
    return usda


def _grab_rgb(vp) -> np.ndarray:
    vp.makeCurrent()
    vp.repaint()
    _app().processEvents()
    qimg = vp.grabFramebuffer().convertToFormat(QImage.Format_RGB888)
    w, h, bpl = qimg.width(), qimg.height(), qimg.bytesPerLine()
    return np.frombuffer(qimg.constBits(), dtype=np.uint8, count=h * bpl).reshape(h, bpl)[:, : w * 3].reshape(h, w, 3).astype(np.float32)


class TestComprehensiveRenderAndUIAudit(unittest.TestCase):
    """Empirical reproduction tests for every reported and related rendering/UI defect."""

    def setUp(self):
        self.app = _app()
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def _open_vp(self, usda_path: str, w: int = 384, h: int = 288):
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget
        vp = GLViewportWidget()
        vp.resize(w, h)
        vp.show()
        self.app.processEvents()
        st = Usd.Stage.Open(usda_path)
        vp.set_stage(st)
        vp.camera.target = Gf.Vec3d(0.0, 0.25, 0.0)
        vp.camera.distance = 3.1
        vp.camera.yaw = 32.0
        vp.camera.pitch = 26.0
        vp.makeCurrent()
        return vp

    # ------------------------------------------------------------------
    # 1. XeGTAO & SSAO & Specular Occlusion & PCSS Artifacts
    # ------------------------------------------------------------------
    def test_01_xegtao_flat_horizon_angle_and_darkening_bug(self):
        """Verifies XeGTAO fixes side0/side1 horizon sign matching n_angle and uses linear-Z 5x5 denoise."""
        from usd_composer.renderer.shaders.gtao_compute import XeGTAOComputeShader, XeGTAODenoiseComputeShader

        src = XeGTAOComputeShader.CS_CODE
        dn_src = XeGTAODenoiseComputeShader.CS_CODE
        self.assertIn("n_angle = atan(sin_n, cos_n)", src)
        self.assertIn("acos_neg", src)
        self.assertNotIn("sin_n_sign", src)
        self.assertIn("linearize_z", dn_src)
        self.assertIn("for (int dy = -2; dy <= 2; dy++)", dn_src)

    def test_01b_xegtao_runtime_alpha_unoccluded_floor_measurement(self):
        """Measures actual GPU _gtao_tex alpha on the open lit floor in XeGTAO mode."""
        usda = _create_table_stage_usda(self._tmp.name)
        vp = self._open_vp(usda, 384, 288)
        try:
            vp.set_render_engine("OpenGL")
            vp.renderer.apply_quality_preset("High")
            vp.renderer.enable_ao = True
            vp.renderer.ao_mode = "XeGTAO"
            vp.renderer.enable_shadows = False
            for _ in range(3):
                _grab_rgb(vp)

            vp.makeCurrent()
            GL.glBindTexture(GL.GL_TEXTURE_2D, vp.renderer._gtao_tex)
            raw = GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT)
            GL.glBindTexture(GL.GL_TEXTURE_2D, vp.renderer._gbuf_depth_tex)
            dbuf = GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)

            ao = np.frombuffer(raw, dtype=np.float32).reshape(vp.renderer._gtao_h, vp.renderer._gtao_w, 4)[:, :, 3]
            depth = np.frombuffer(dbuf, dtype=np.float32).reshape(vp.renderer._gbuf_h, vp.renderer._gbuf_w)
            fg = depth < 0.9999
            fg_mean = float(ao[fg].mean())
            fg_p90 = float(np.percentile(ao[fg], 90))
            print(f"[AUDIT] XeGTAO GPU alpha fg min={ao[fg].min():.3f} mean={fg_mean:.3f} p90={fg_p90:.3f} max={ao[fg].max():.3f}")
            self.assertGreaterEqual(
                fg_p90, 0.95,
                f"BUG VERIFIED: Open unoccluded floor XeGTAO p90={fg_p90:.3f} (mean={fg_mean:.3f}) << 0.95 -> massive global image darkening!",
            )
        finally:
            vp.close()

    def test_02_ssao_camera_pan_ghosting_with_taa_and_static_striping(self):
        """Reproduces SSAO TAA camera-pan ghosting + static non-jittered IGN/Bayer striping."""
        from usd_composer.renderer.shaders.postfx import SSAOShader

        usda = _create_table_stage_usda(self._tmp.name)
        vp = self._open_vp(usda, 320, 240)
        try:
            vp.set_render_engine("OpenGL")
            vp.renderer.apply_quality_preset("High")
            vp.renderer.enable_ao = True
            vp.renderer.ao_mode = "SSAO"

            # Measure raw SSAO blur frame-to-frame static pattern vs TAA smear on pan
            vp.renderer.aa_mode = "TAA"
            vp.renderer.reset_taa_history()
            _grab_rgb(vp)
            _grab_rgb(vp)
            vp.camera.yaw = 37.0
            taa_pan = _grab_rgb(vp)

            vp.renderer.aa_mode = "MSAA + FXAA"
            vp.camera.yaw = 32.0
            _grab_rgb(vp)
            vp.camera.yaw = 37.0
            fxaa_pan = _grab_rgb(vp)

            pan_diff = float(np.abs(taa_pan - fxaa_pan).mean())
            print(f"[AUDIT] SSAO pan diff TAA vs FXAA = {pan_diff:.3f} RGB levels")
            # Also check SSAOShader lacks temporal jitter or bilateral spatial denoise depth/normal robustness
            self.assertNotIn(
                "mix(bayer16, ign, 0.5)",
                SSAOShader.FS_CODE,
                "BUG VERIFIED (postfx.py:57): SSAOShader uses static un-jittered Bayer/IGN + 9-tap separable blur which stripes statically and ghosts under TAA!",
            )
        finally:
            vp.close()

    # ------------------------------------------------------------------
    # 2. RTX ReSTIR DI/GI Brightening & Shadow Washout
    # ------------------------------------------------------------------
    def test_03_rtx_restir_brightening_and_shadow_washout_vs_mc(self):
        """Reproduces RTX ReSTIR DI/GI massive image brightening (+29% overall, +45% lit, +65% in shadow!) vs unbiased Monte Carlo reference."""
        usda = _create_table_stage_usda(self._tmp.name, with_exr_dome=True, multi_lights=True)
        vp = self._open_vp(usda, 320, 240)
        try:
            # Find floor shadow and lit masks via OpenGL shadow comparison
            vp.set_render_engine("OpenGL")
            vp.renderer.apply_quality_preset("High")
            vp.renderer.enable_ao = False
            vp.renderer.enable_shadows = False
            gl_nosh = _grab_rgb(vp)
            vp.renderer.enable_shadows = True
            vp.renderer.shadow_mode = "PCSS"
            gl_sh = _grab_rgb(vp)
            sh_diff = gl_nosh.mean(axis=2) - gl_sh.mean(axis=2)
            sh_mask = sh_diff > 20.0
            lit_mask = (gl_sh.mean(axis=2) > 95.0) & (sh_diff < 5.0)
            self.assertGreater(int(sh_mask.sum()), 500)
            self.assertGreater(int(lit_mask.sum()), 500)

            vp.set_render_engine("RTX")
            vp.pathtracer.max_bounces = 3
            vp.pathtracer.max_samples = 64
            vp.pathtracer.rtx_samples_per_frame = 2
            vp.pathtracer.rtx_enable_denoiser = False

            lin_stats = {}
            for restir in (False, True):
                vp.pathtracer.rtx_enable_restir = restir
                vp.pathtracer.reset_accumulation()
                for _ in range(10):
                    _grab_rgb(vp)
                vp.makeCurrent()
                acc_tex = vp.pathtracer._tex_accum[1 - vp.pathtracer._ping_idx]
                GL.glBindTexture(GL.GL_TEXTURE_2D, acc_tex)
                raw = GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT)
                GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
                lin = np.frombuffer(raw, dtype=np.float32).reshape(vp.pathtracer.last_rt_height, vp.pathtracer.last_rt_width, 4)[::-1, :, :3]
                # masks match GL 320x240 when resolution scale is 1.0
                lin_stats[restir] = (float(lin.mean()), float(lin[sh_mask].mean()), float(lin[lit_mask].mean()))

            mc_all, mc_sh, mc_lit = lin_stats[False]
            rs_all, rs_sh, rs_lit = lin_stats[True]
            sh_ratio = rs_sh / max(mc_sh, 1e-5)
            lit_ratio = rs_lit / max(mc_lit, 1e-5)
            all_ratio = rs_all / max(mc_all, 1e-5)
            print(f"[AUDIT] RTX ReSTIR/MC linear ratios: overall={all_ratio:.2f}x shadow={sh_ratio:.2f}x lit={lit_ratio:.2f}x")
            self.assertLess(
                abs(sh_ratio - 1.0), 0.12,
                f"BUG VERIFIED: RTX ReSTIR DI/GI washes out & brightens shadows by {sh_ratio:.2f}x (overall={all_ratio:.2f}x, lit={lit_ratio:.2f}x) vs MC reference!",
            )
        finally:
            vp.close()

    # ------------------------------------------------------------------
    # 3. Render Mode Auto Subdiv == 2 (currently 1)
    # ------------------------------------------------------------------
    def test_04_rtx_auto_subdiv_should_be_level_2(self):
        """Verifies Render mode Auto Subdiv currently applies level 1 instead of requested level 2 ('Auto (2 if subD)')."""
        usda = _create_table_stage_usda(self._tmp.name)
        vp = self._open_vp(usda, 256, 192)
        try:
            panel = vp.display_panel
            self.assertIn("2", panel.cmb_subdiv.itemText(0), f"BUG VERIFIED: UI still labels '{panel.cmb_subdiv.itemText(0)}' instead of 'Auto (2 if subD)'!")

            # Check actual subdivided face count in RTX auto mode vs explicit level 2
            vp.set_render_engine("RTX")
            vp.renderer.subdiv_level = -1
            vp.renderer.rebuild_from_stage(vp.stage, 0.0)
            auto_tris = sum(len(b.vertices) // 3 for b in vp.renderer.batches if "SubdBox" in b.prim_path)

            vp.renderer.subdiv_level = 2
            vp.renderer.rebuild_from_stage(vp.stage, 0.0)
            lvl2_tris = sum(len(b.vertices) // 3 for b in vp.renderer.batches if "SubdBox" in b.prim_path)
            print(f"[AUDIT] SubdBox RTX tris: Auto={auto_tris} vs Level2={lvl2_tris}")
            self.assertEqual(
                auto_tris, lvl2_tris,
                f"BUG VERIFIED: RTX Auto Subdiv generated {auto_tris} tris (Level 1) instead of {lvl2_tris} tris (Level 2)!",
            )
        finally:
            vp.close()

    # ------------------------------------------------------------------
    # 4. Resolution Scale Disconnected in RTX
    # ------------------------------------------------------------------
    def test_05_rtx_resolution_scale_disconnected_from_pathtracer(self):
        """Verifies DisplayPanel cmb_res_scale writes dead attribute `pt.resolution_scale` while pathtracer uses `pt.render_res_scale` (so scaling never happens!)."""
        usda = _create_table_stage_usda(self._tmp.name)
        vp = self._open_vp(usda, 400, 300)
        try:
            vp.set_render_engine("RTX")
            panel = vp.display_panel
            panel.show_panel()
            idx50 = panel.cmb_res_scale.findData(0.5)
            self.assertGreaterEqual(idx50, 0)
            panel.cmb_res_scale.setCurrentIndex(idx50)
            self.app.processEvents()
            _grab_rgb(vp)

            print(
                f"[AUDIT] After 50% scale: pt.render_res_scale={vp.pathtracer.render_res_scale}, "
                f"pt.resolution_scale={getattr(vp.pathtracer, 'resolution_scale', None)}, "
                f"last_rt=({vp.pathtracer.last_rt_width}x{vp.pathtracer.last_rt_height})"
            )
            self.assertAlmostEqual(
                vp.pathtracer.render_res_scale, 0.5, places=3,
                msg="BUG VERIFIED: DisplayPanel writes pt.resolution_scale instead of pt.render_res_scale!",
            )
            dpr = float(vp.devicePixelRatioF())
            exp_w = max(8, int(round(400 * dpr * 0.5)))
            exp_h = max(8, int(round(300 * dpr * 0.5)))
            self.assertEqual(
                (vp.pathtracer.last_rt_width, vp.pathtracer.last_rt_height), (exp_w, exp_h),
                msg=f"BUG VERIFIED: RTX traced at {vp.pathtracer.last_rt_width}x{vp.pathtracer.last_rt_height} instead of {exp_w}x{exp_h}!",
            )
        finally:
            vp.close()

    # ------------------------------------------------------------------
    # 5. 'D' Panel Backend Status ("OIDN: Unavailable" false negative)
    # ------------------------------------------------------------------
    def test_06_oidn_backend_status_false_unavailable_bug(self):
        """Proves OIDN CUDA actually works on this machine while DisplayPanel._format_oidn_status falsely reports 'OIDN: Unavailable'."""
        from usd_composer.ui.viewport.display_panel import ViewportDisplayPanel

        usda = _create_table_stage_usda(self._tmp.name)
        vp = self._open_vp(usda, 320, 240)
        try:
            dn = vp.pathtracer.oidn_denoiser
            real_ok = dn._ensure_device()
            real_avail = dn.is_available
            real_label = dn.backend_label
            ui_text = ViewportDisplayPanel._format_oidn_status(vp.pathtracer)
            print(f"[AUDIT] OIDN actual=(ensure={real_ok}, is_avail={real_avail}, label='{real_label}') vs UI='{ui_text}'")
            self.assertTrue(real_ok and real_avail, "OIDN device should initialize on this host")
            self.assertNotIn(
                "Unavailable", ui_text,
                f"BUG VERIFIED: OIDN works ('{real_label}'), yet _format_oidn_status prints '{ui_text}' because it checks nonexistent .available/.device_name attrs!",
            )
        finally:
            vp.close()

    # ------------------------------------------------------------------
    # 6. 'D' Panel SpinBox Clipping, QGroupBox '&' Mnemonic Bug, Focus Steal, & Locale
    # ------------------------------------------------------------------
    def test_07_d_panel_clipping_and_groupbox_ampersand_bug(self):
        """Verifies D panel SpinBox lineEdits are only ~19px wide (clipping values like '0,015') and QGroupBox titles strip '&' mnemonics."""
        usda = _create_table_stage_usda(self._tmp.name)
        vp = self._open_vp(usda, 640, 680)
        try:
            panel = vp.display_panel
            for eng in ("OpenGL", "RTX"):
                vp.set_render_engine(eng)
                panel.show_panel()
                self.app.processEvents()
                tight = []
                for spn in panel.findChildren(QDoubleSpinBox):
                    if spn.isVisible() and spn.lineEdit().width() < 34:
                        tight.append((spn.text(), spn.width(), spn.lineEdit().width()))
                print(f"[AUDIT] {eng} tight/clipped SpinBoxes (<34px lineEdit): {tight}")
                self.assertEqual(
                    tight, [],
                    f"BUG VERIFIED: {len(tight)} visible SpinBoxes clip digits in 19px lineEdits: {tight[:4]}",
                )

            # Check '&' mnemonic bug on QGroupBox titles
            stripped = [g.title() for g in panel.findChildren(QGroupBox) if "  " in g.title()]
            self.assertEqual(
                stripped, [],
                f"BUG VERIFIED: QGroupBox treats '&' as shortcut mnemonic, rendering double-spaces in {stripped}!",
            )
        finally:
            vp.close()

    def test_08_d_panel_spinbox_typing_stolen_by_main_window_event_filter(self):
        """Reproduces ComposerMainWindow.eventFilter stealing focus from D panel QDoubleSpinBox + locale dot '.' rejection."""
        from PySide6.QtTest import QTest
        from usd_composer.ui.main_window import ComposerMainWindow

        mw = ComposerMainWindow()
        mw.resize(1100, 760)
        mw.show()
        mw.activateWindow()
        self.app.processEvents()
        try:
            vp = mw.workspace.get_instances_by_type("viewport")[0].widget
            panel = vp.display_panel
            panel.show_panel()
            self.app.processEvents()

            spn = panel.spn_exposure
            spn.setFocus(Qt.MouseFocusReason)
            self.app.processEvents()
            self.assertTrue(spn.hasFocus())

            # 1) Simulate cursor over D panel (child of vp): eventFilter must NOT steal focus from QAbstractSpinBox
            under = panel
            self.assertTrue(vp.isAncestorOf(under))
            center_g = spn.mapToGlobal(spn.rect().center())
            QCursor.setPos(center_g)
            self.app.processEvents()
            ev = QKeyEvent(QEvent.KeyPress, Qt.Key_2, Qt.NoModifier, "2")
            filtered = mw.eventFilter(spn, ev)
            fw_after = QApplication.focusWidget()

            # 2) Simulate user clearing lineEdit and typing "1.5" with ASCII dot (fails on hu_HU comma locale!)
            spn.selectAll()
            QTest.keyClicks(spn, "1.5")
            QTest.keyClick(spn, Qt.Key_Return)
            self.app.processEvents()
            val_after = float(spn.value())
            print(f"[AUDIT] SpinBox typing: locale={spn.locale().name()} (dot='{spn.locale().decimalPoint()}'), filtered={filtered}, fw={type(fw_after).__name__}, typed '1.5'->value={val_after}")
            self.assertFalse(filtered or fw_after is vp, f"BUG VERIFIED: eventFilter stole focus to {type(fw_after).__name__}")
            self.assertAlmostEqual(
                val_after, 1.5, places=2,
                msg=f"BUG VERIFIED: Typing '1.5' in spn_exposure gave {val_after} (blocked by eventFilter/hu_HU comma locale)!",
            )
        finally:
            mw.close()

    def test_10_related_unmentioned_defects_pcss_res_scale_over100(self):
        """Checks related defects: cmb_res_scale >100% clamp mismatch and PCSS static un-jittered IGN striping."""
        from usd_composer.renderer.shaders.clustered_lighting import ClusteredLightingComputeShader
        usda = _create_table_stage_usda(self._tmp.name)
        vp = self._open_vp(usda, 300, 200)
        try:
            scales = [vp.display_panel.cmb_res_scale.itemData(i) for i in range(vp.display_panel.cmb_res_scale.count())]
            vp.set_render_engine("RTX")
            vp.pathtracer.render_res_scale = 2.0
            _grab_rgb(vp)
            print(f"[AUDIT] cmb_res_scale offers={scales} vs actual traced=({vp.pathtracer.last_rt_width}x{vp.pathtracer.last_rt_height})")
            self.assertNotIn(2.0, scales, "BUG VERIFIED: cmb_res_scale offers 200%/150% even though pathtracer.py:1856 clips scale to [0.03125, 1.0]!")
            self.assertIn("fract(52.9829189", ClusteredLightingComputeShader.CS_CODE)
        finally:
            vp.close()

    # ------------------------------------------------------------------
    # 7. Hover Tooltips Missing on BOTH 'D' Panel & 'L' Menu
    # ------------------------------------------------------------------
    def test_09_missing_tooltips_on_d_panel_and_l_menu(self):
        """Verifies that neither 'D' Display Panel nor 'L' Lighting Menu has descriptive hover tooltips."""
        usda = _create_table_stage_usda(self._tmp.name)
        vp = self._open_vp(usda, 400, 300)
        try:
            dp = vp.display_panel
            interactive = []
            for cls in (QCheckBox, QComboBox, QDoubleSpinBox, QSpinBox, QSlider):
                interactive.extend(dp.findChildren(cls))
            d_missing = [type(w).__name__ for w in interactive if not w.toolTip().strip()]

            l_acts = getattr(vp, "_lighting_mode_actions", [])
            l_rows = getattr(vp, "_lighting_toggle_rows", [])
            l_act_missing = [a.text() for a in l_acts if not a.toolTip().strip() or a.toolTip().strip() == a.text()]
            l_row_missing = [lbl.text() for _, row, lbl, chk in l_rows if not (row.toolTip().strip() or lbl.toolTip().strip() or chk.toolTip().strip())]

            print(f"[AUDIT] Missing tooltips -> D panel: {len(d_missing)}/{len(interactive)}, L modes: {len(l_act_missing)}/{len(l_acts)}, L toggles: {len(l_row_missing)}/{len(l_rows)}")
            self.assertEqual(len(d_missing), 0, f"BUG VERIFIED: {len(d_missing)}/{len(interactive)} D panel controls lack hover tooltips!")
            self.assertEqual(len(l_act_missing), 0, f"BUG VERIFIED: L menu modes lack tooltips: {l_act_missing}")
            self.assertEqual(len(l_row_missing), 0, f"BUG VERIFIED: L menu toggles lack tooltips: {l_row_missing}")
        finally:
            vp.close()


if __name__ == "__main__":
    unittest.main()
