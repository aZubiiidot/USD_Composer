"""Package 1 verification tests: Viewport startup/UI sync, low_spec MSAA, RTX denoiser off, AO defaults."""

from __future__ import annotations

import copy
import gc
import json
import os
import shutil
import sys
import tempfile
import unittest

from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from usd_composer.core.preferences import DEFAULT_PREFERENCES, PreferencesManager, _default_project_prefs_path
from usd_composer.renderer.pipeline import UsdStageGLRenderer
from usd_composer.ui.icon_manager import IconManager
from usd_composer.ui.main_window import ComposerMainWindow
from usd_composer.ui.viewport.display_panel import ViewportDisplayPanel


_PREFS_TMPDIR = None
_ORIG_PREFS_ENV = None


def setUpModule():
    global _PREFS_TMPDIR, _ORIG_PREFS_ENV
    _ORIG_PREFS_ENV = os.environ.get("USD_COMPOSER_PREFS_PATH")
    _PREFS_TMPDIR = tempfile.TemporaryDirectory()
    tmp_prefs = os.path.join(_PREFS_TMPDIR.name, "preferences.json")
    live_prefs = _default_project_prefs_path()
    if os.path.isfile(live_prefs):
        shutil.copy2(live_prefs, tmp_prefs)
    os.environ["USD_COMPOSER_PREFS_PATH"] = tmp_prefs
    PreferencesManager._instance = None


def tearDownModule():
    if _ORIG_PREFS_ENV is None:
        os.environ.pop("USD_COMPOSER_PREFS_PATH", None)
    else:
        os.environ["USD_COMPOSER_PREFS_PATH"] = _ORIG_PREFS_ENV
    PreferencesManager._instance = None
    if _PREFS_TMPDIR is not None:
        _PREFS_TMPDIR.cleanup()


class TestPackage1ViewportSyncAndPreferences(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication([])

    def _flush_qt(self):
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self._app.processEvents()
        gc.collect()

    @staticmethod
    def _write_temp_prefs(path: str, viewport_overrides: dict) -> None:
        data = copy.deepcopy(DEFAULT_PREFERENCES)
        data["general"]["reopen_last_project"] = False
        data["viewport"].update(viewport_overrides)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def test_startup_apply_preferences_and_ui_state_sync_menus_and_icons(self):
        with tempfile.TemporaryDirectory() as td:
            prefs_path = os.path.join(td, "custom_prefs.json")
            self._write_temp_prefs(
                prefs_path,
                {
                    "opengl_quality_preset": "High",
                    "shadow_mode": "PCSS",
                    "enable_shadows_by_default": True,
                    "ao_mode": "XeGTAO",
                    "enable_ssao_by_default": True,
                    "enable_bloom": True,
                    "enable_ssr": False,
                    "enable_ssgi": False,
                    "aa_mode": "Off",
                    "taa_sharpness": 0.0,
                    "exposure": 0.0,
                    "default_shading_mode": "Wireframe",
                    "vram_residency_mode": "keep_both",
                },
            )
            orig_env = os.environ.get("USD_COMPOSER_PREFS_PATH")
            os.environ["USD_COMPOSER_PREFS_PATH"] = prefs_path
            PreferencesManager._instance = None
            win = None
            try:
                win = ComposerMainWindow()
                vp = win.viewport_3d
                self.assertIsNotNone(vp)

                # Renderer values from startup preferences
                self.assertTrue(vp.renderer.enable_shadows)
                self.assertTrue(vp.renderer.enable_ao)
                self.assertTrue(vp.renderer.enable_bloom)
                self.assertFalse(vp.renderer.enable_ssr)
                self.assertFalse(vp.renderer.enable_ssgi)
                self.assertFalse(vp.renderer.enable_aa)
                self.assertEqual(vp.renderer.taa_sharpness, 0.0)
                self.assertEqual(vp.vram_residency_mode, "keep_both")
                self.assertEqual(vp.renderer.vram_residency_mode, "keep_both")

                # Lighting menu toggles & DisplayPanel match renderer immediately at startup
                self.assertTrue(vp._lighting_toggle_checks["Shadows"].isChecked())
                self.assertTrue(vp._lighting_toggle_checks["Ambient Occlusion"].isChecked())
                self.assertTrue(vp._lighting_toggle_checks["HDR Bloom"].isChecked())
                self.assertFalse(vp._lighting_toggle_checks["SSR Reflections"].isChecked())
                self.assertFalse(vp._lighting_toggle_checks["SSGI Indirect"].isChecked())
                self.assertFalse(vp._lighting_toggle_checks["Anti-Aliasing"].isChecked())
                self.assertTrue(vp.display_panel.chk_bloom.isChecked())
                self.assertFalse(vp.display_panel.chk_ssr.isChecked())

                # Shading mode & btn_view_mode icon match Wireframe at startup
                self.assertEqual(vp.draw_mode_combo.currentText(), "Wireframe")
                self.assertEqual(vp.renderer.shading_mode, "Wireframe")
                wire_img = IconManager.get_icon("viewport/shading_wire.svg", 14).pixmap(14, 14).toImage()
                btn_img = vp.btn_view_mode.icon().pixmap(14, 14).toImage()
                self.assertEqual(btn_img, wire_img)

                # apply_preferences(initial_startup=False) preserves synced shading icon & updates residency mode
                PreferencesManager.get_instance().set("viewport.vram_residency_mode", "exclusive", save_now=False)
                PreferencesManager.get_instance().set("viewport.enable_bloom", False, save_now=False)
                win.apply_preferences(initial_startup=False)
                self.assertEqual(vp.vram_residency_mode, "exclusive")
                self.assertFalse(vp._lighting_toggle_checks["HDR Bloom"].isChecked())
                self.assertEqual(vp.btn_view_mode.icon().pixmap(14, 14).toImage(), wire_img)

                # Show menu check references exist & sync cleanly with apply_ui_state()
                for key in (
                    "Grid", "Camera Mask", "Safe Frames", "Meshes", "Lights",
                    "Skeletons", "Textures", "Bounding Boxes", "Selection Highlight",
                    "Dome Light As Background",
                ):
                    self.assertIn(key, vp._show_menu_checks)

                win.apply_ui_state(
                    {
                        "viewport": {
                            "lighting_mode": "Headlight",
                            "shading_mode": "Smooth Shaded",
                            "show_grid": False,
                            "show_bboxes": True,
                            "show_meshes": False,
                            "show_dome_background": True,
                            "enable_shadows": False,
                            "enable_ao": False,
                            "enable_aa": True,
                        }
                    }
                )
                self.assertEqual(vp.light_combo.currentText(), "Headlight")
                self.assertTrue(any(a.isChecked() and a.text() == "Headlight" for a in vp._lighting_mode_actions))
                self.assertFalse(vp._lighting_toggle_checks["Shadows"].isChecked())
                self.assertFalse(vp._lighting_toggle_checks["Ambient Occlusion"].isChecked())
                self.assertTrue(vp._lighting_toggle_checks["Anti-Aliasing"].isChecked())
                self.assertFalse(vp._show_menu_checks["Grid"].isChecked())
                self.assertTrue(vp._show_menu_checks["Bounding Boxes"].isChecked())
                self.assertFalse(vp._show_menu_checks["Meshes"].isChecked())
                self.assertTrue(vp._show_menu_checks["Dome Light As Background"].isChecked())
                self.assertTrue(vp.btn_dome_bg.isChecked())
                smooth_img = IconManager.get_icon("viewport/shading_smooth.svg", 14).pixmap(14, 14).toImage()
                self.assertEqual(vp.btn_view_mode.icon().pixmap(14, 14).toImage(), smooth_img)
            finally:
                if win is not None:
                    win._skip_close_save_prompt = True
                    win.close()
                    del win
                self._flush_qt()
                if orig_env is None:
                    os.environ.pop("USD_COMPOSER_PREFS_PATH", None)
                else:
                    os.environ["USD_COMPOSER_PREFS_PATH"] = orig_env
                PreferencesManager._instance = None

    def test_low_spec_msaa_zero_rtx_denoiser_off_and_ao_reset_defaults(self):
        with tempfile.TemporaryDirectory() as td:
            prefs_path = os.path.join(td, "low_spec_prefs.json")
            self._write_temp_prefs(
                prefs_path,
                {
                    "low_spec_mode": True,
                    "msaa_samples": 4,
                    "enable_fxaa": True,
                    "rtx_denoiser_mode": "off",
                },
            )
            orig_env = os.environ.get("USD_COMPOSER_PREFS_PATH")
            os.environ["USD_COMPOSER_PREFS_PATH"] = prefs_path
            PreferencesManager._instance = None
            win = None
            try:
                win = ComposerMainWindow()
                vp = win.viewport_3d
                self.assertEqual(vp.renderer.quality_preset, "Draft")
                self.assertEqual(vp.renderer.aa_msaa_samples, 0)
                self.assertFalse(vp.renderer.enable_ao)
                self.assertFalse(vp.renderer.enable_shadows)
                self.assertEqual(vp.pathtracer.rtx_denoiser_mode, "off")
                self.assertFalse(vp.pathtracer.rtx_enable_denoiser)

                # DisplayPanel Reset to Defaults must match UsdStageGLRenderer.__init__ AO defaults
                panel: ViewportDisplayPanel = vp.display_panel
                vp.renderer.ao_radius = 0.99
                vp.renderer.ao_intensity = 2.5
                vp.renderer.ao_bias = 0.15
                panel._reset_defaults()
                self.assertAlmostEqual(vp.renderer.ao_radius, UsdStageGLRenderer.DEFAULT_AO_RADIUS, places=6)
                self.assertAlmostEqual(vp.renderer.ao_intensity, UsdStageGLRenderer.DEFAULT_AO_INTENSITY, places=6)
                self.assertAlmostEqual(vp.renderer.ao_bias, UsdStageGLRenderer.DEFAULT_AO_BIAS, places=6)
            finally:
                if win is not None:
                    win._skip_close_save_prompt = True
                    win.close()
                    del win
                self._flush_qt()
                if orig_env is None:
                    os.environ.pop("USD_COMPOSER_PREFS_PATH", None)
                else:
                    os.environ["USD_COMPOSER_PREFS_PATH"] = orig_env
                PreferencesManager._instance = None


if __name__ == "__main__":
    unittest.main(verbosity=2)
