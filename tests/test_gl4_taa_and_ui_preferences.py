"""GL-4.1 & GL-4.2 tests: Karis TAA, Halton jitter, Wireframe On Surface sync, Display Panel, 'L' menu & Preferences."""

from __future__ import annotations
import os
import shutil
import tempfile
import unittest
from OpenGL import GL
from PySide6.QtWidgets import QApplication
from pxr import Usd, UsdGeom, UsdLux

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


def _ensure_app():
    return QApplication.instance() or QApplication([])


class TestGL4TAAAndUIPreferences(unittest.TestCase):
    def test_gl41_taa_shader_jitter_velocity_and_rcas(self):
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        app = _ensure_app()
        st = Usd.Stage.CreateInMemory()
        UsdGeom.Cube.Define(st, "/World/Cube")
        UsdLux.DistantLight.Define(st, "/World/Sun")

        vp = GLViewportWidget()
        vp.resize(256, 192)
        vp.show()
        app.processEvents()
        try:
            vp.set_stage(st)
            vp.set_render_engine("OpenGL")
            vp.renderer.apply_quality_preset("High")
            self.assertEqual(vp.renderer.aa_mode, "TAA")
            self.assertTrue(vp.renderer.enable_aa)

            vp.makeCurrent()
            for _ in range(3):
                vp.repaint()
                app.processEvents()

            self.assertTrue(vp.renderer._taa_ran_this_frame)
            self.assertTrue(vp.renderer._taa_hist_valid)
            self.assertEqual(int(GL.glGetError()), 0)

            vp.renderer.reset_taa_history()
            self.assertFalse(vp.renderer._taa_hist_valid)
        finally:
            vp.close()

    def test_gl41_unjittered_picking_and_wireframe_on_surface_sync(self):
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        app = _ensure_app()
        st = Usd.Stage.CreateInMemory()
        UsdGeom.Cube.Define(st, "/World/Box")
        UsdLux.DistantLight.Define(st, "/World/Sun")

        vp = GLViewportWidget()
        vp.resize(256, 192)
        vp.show()
        app.processEvents()
        try:
            vp.set_stage(st)
            vp.set_render_engine("OpenGL")
            vp.renderer.apply_quality_preset("High")
            vp.draw_mode_combo.setCurrentText("Wireframe On Surface")
            vp.makeCurrent()
            vp.repaint()
            app.processEvents()
            self.assertTrue(vp.renderer._taa_ran_this_frame)
            self.assertEqual(int(GL.glGetError()), 0)

            view_mat = vp.camera.get_view_matrix()
            proj_mat = vp.camera.get_projection_matrix(256.0 / 192.0)
            vp.makeCurrent()
            hit = vp.renderer.pick_prim_at_pixel(128, 96, view_mat, proj_mat, 256, 192)
            self.assertEqual(hit, "/World/Box")
        finally:
            vp.close()

    def test_gl42_display_panel_presets_layout_and_rtx_controls(self):
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget
        from usd_composer.ui.viewport.display_panel import ViewportDisplayPanel

        app = _ensure_app()
        st = Usd.Stage.CreateInMemory()
        UsdGeom.Cube.Define(st, "/World/Cube")
        vp = GLViewportWidget()
        vp.resize(800, 600)
        vp.show()
        app.processEvents()
        panel = ViewportDisplayPanel(vp)
        try:
            vp.set_stage(st)
            vp.set_render_engine("OpenGL")
            panel.show_panel()
            self.assertLessEqual(panel.height(), vp.height() - 50)
            self.assertFalse(panel.preset_bar.isHidden())
            self.assertFalse(panel.grp_display.isHidden())

            panel.btn_preset_draft.click()
            self.assertEqual(vp.renderer.quality_preset, "Draft")
            self.assertEqual(vp.renderer.aa_mode, "MSAA + FXAA")
            self.assertFalse(vp.renderer.enable_shadows)

            panel.btn_preset_standard.click()
            self.assertEqual(vp.renderer.quality_preset, "Standard")
            self.assertEqual(vp.renderer.shadow_mode, "PCF")
            self.assertTrue(vp.renderer.ao_half_res)
            self.assertFalse(vp.renderer.enable_ssr)

            panel.btn_preset_ultra.click()
            self.assertEqual(vp.renderer.quality_preset, "Ultra")
            self.assertEqual(vp.renderer.shadow_map_size, 4096)
            self.assertFalse(vp.renderer.ssgi_half_res)

            panel.chk_ssr.setChecked(False)
            self.assertEqual(vp.renderer.quality_preset, "Custom")
            self.assertEqual(panel.lbl_preset_custom.text(), "(Custom)")

            panel.spn_exposure.setValue(1.25)
            self.assertAlmostEqual(vp.renderer.exposure, 1.25, places=3)

            vp.set_render_engine("RTX")
            panel.sync_from_renderer()
            self.assertTrue(panel.preset_bar.isHidden())
            self.assertFalse(panel.grp_display.isHidden())
            self.assertFalse(panel.grp_rtx.isHidden())
            panel.chk_rtx_restir.setChecked(False)
            self.assertFalse(vp.pathtracer.rtx_enable_restir)
            panel.spn_adaptive_min.setValue(32)
            self.assertEqual(vp.pathtracer.adaptive_min_samples, 32)
        finally:
            panel.close()
            vp.close()

    def test_gl42_lighting_menu_sync_and_no_preset(self):
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget
        from usd_composer.ui.viewport.display_panel import ViewportDisplayPanel

        app = _ensure_app()
        vp = GLViewportWidget()
        vp.resize(640, 480)
        panel = ViewportDisplayPanel(vp)
        vp.display_panel = panel
        try:
            for key in ("Shadows", "Ambient Occlusion", "SSR Reflections", "SSGI Indirect", "HDR Bloom", "Anti-Aliasing"):
                self.assertIn(key, vp._lighting_toggle_checks)
            self.assertNotIn("Quality Preset", vp._lighting_toggle_checks)

            vp._lighting_toggle_checks["SSR Reflections"].setChecked(False)
            self.assertFalse(vp.renderer.enable_ssr)
            self.assertFalse(panel.chk_ssr.isChecked())

            panel.chk_bloom.setChecked(False)
            self.assertFalse(vp.renderer.enable_bloom)
            self.assertFalse(vp._lighting_toggle_checks["HDR Bloom"].isChecked())
        finally:
            panel.close()
            vp.close()

    def test_gl42_preferences_roundtrip(self):
        import tempfile
        import os
        from usd_composer.core.preferences import PreferencesManager, DEFAULT_PREFERENCES
        from usd_composer.ui.preferences_dialog import PreferencesDialog

        app = _ensure_app()
        vp_defs = DEFAULT_PREFERENCES["viewport"]
        for k in (
            "shadow_mode", "ao_mode", "enable_ltc_lights", "enable_ssr",
            "enable_ssgi", "enable_refraction", "enable_ssss", "enable_bloom",
            "aa_mode", "taa_sharpness", "exposure", "rtx_enable_restir", "rtx_denoiser_mode",
        ):
            self.assertIn(k, vp_defs)

        with tempfile.TemporaryDirectory() as td:
            prefs = PreferencesManager(config_path=os.path.join(td, "prefs.json"))
            dlg = PreferencesDialog(prefs=prefs)
            try:
                dlg.cmb_aa_mode.setCurrentText("MSAA + FXAA")
                dlg.cmb_shadow_mode.setCurrentText("PCF")
                dlg.cmb_shadow_res.setCurrentText("4096")
                dlg.cmb_ao_mode.setCurrentText("SSAO")
                dlg.chk_ssr.setChecked(False)
                dlg.spn_taa_sharp.setValue(0.45)
                dlg.spn_exposure.setValue(-0.75)
                dlg.chk_rtx_restir.setChecked(False)
                dlg.cmb_rtx_denoiser.setCurrentText("svgf")
                dlg._save_to_prefs()

                dlg2 = PreferencesDialog(prefs=prefs)
                try:
                    self.assertEqual(dlg2.cmb_aa_mode.currentText(), "MSAA + FXAA")
                    self.assertEqual(dlg2.cmb_shadow_mode.currentText(), "PCF")
                    self.assertEqual(dlg2.cmb_shadow_res.currentText(), "4096")
                    self.assertEqual(dlg2.cmb_ao_mode.currentText(), "SSAO")
                    self.assertFalse(dlg2.chk_ssr.isChecked())
                    self.assertAlmostEqual(dlg2.spn_taa_sharp.value(), 0.45, places=2)
                    self.assertAlmostEqual(dlg2.spn_exposure.value(), -0.75, places=2)
                    self.assertFalse(dlg2.chk_rtx_restir.isChecked())
                    self.assertEqual(dlg2.cmb_rtx_denoiser.currentText(), "svgf")
                finally:
                    dlg2.close()
            finally:
                dlg.close()

    def test_gl42_domelight_virtual_sun_with_shadows_and_empty_d_panel(self):
        import tempfile
        import os
        import time
        import numpy as np
        import OpenImageIO as oiio
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        app = _ensure_app()
        # Create a synthetic HDR EXR with a bright sun spot (cone_frac >= 0.12) to exercise subtract_sun=True
        h, w = 64, 128
        hdr = np.full((h, w, 3), 0.15, dtype=np.float32)
        hdr[40:48, 60:68, :] = 120.0
        with tempfile.NamedTemporaryFile(suffix=".exr", delete=False) as tf:
            exr_path = tf.name
        try:
            out = oiio.ImageOutput.create(exr_path)
            self.assertIsNotNone(out)
            spec = oiio.ImageSpec(w, h, 3, oiio.FLOAT)
            out.open(exr_path, spec)
            out.write_image(hdr)
            out.close()

            st = Usd.Stage.CreateInMemory()
            dl = UsdLux.DomeLight.Define(st, "/World/DomeLight")
            dl.CreateIntensityAttr(1.0)
            dl.CreateTextureFileAttr(exr_path)

            vp = GLViewportWidget()
            vp.resize(640, 480)
            vp.show()
            app.processEvents()
            try:
                # 1. Empty scene (before toggling shadows): 'D' panel opens cleanly via Key_D & btn_display_settings
                self.assertIsNotNone(getattr(vp, "display_panel", None))
                vp.setFocus()
                QTest.keyClick(vp, Qt.Key_D)
                app.processEvents()
                self.assertTrue(vp.display_panel.isVisible())
                self.assertGreaterEqual(vp.display_panel.width(), 392)
                self.assertLessEqual(vp.display_panel.width(), 440)
                self.assertGreaterEqual(vp.display_panel.height(), 300)
                self.assertLessEqual(vp.display_panel.x() + vp.display_panel.width(), vp.width())
                vp.display_panel.hide()

                # 2. Empty stage with DomeLight + Shadows ON must render sky and stay fast on subsequent frames
                vp.set_stage(st)
                vp.renderer.show_dome_background = True
                vp.renderer.enable_shadows = True
                vp.renderer.shadow_mode = "PCSS"
                vp.makeCurrent()
                vp.repaint()
                app.processEvents()
                t0 = time.perf_counter()
                vp.repaint()
                app.processEvents()
                f2_ms = (time.perf_counter() - t0) * 1000.0
                self.assertEqual(int(GL.glGetError()), 0)
                self.assertLess(f2_ms, 250.0)

                # 3. With a Cube + Sun-HDRI DomeLight + Shadows ON, virtual sun shadow map runs cleanly
                UsdGeom.Cube.Define(st, "/World/Cube")
                vp.set_stage(st)
                vp.makeCurrent()
                vp.repaint()
                app.processEvents()
                self.assertEqual(int(GL.glGetError()), 0)
            finally:
                vp.close()
        finally:
            if os.path.exists(exr_path):
                os.remove(exr_path)


if __name__ == "__main__":
    unittest.main()
