import json
import os
import tempfile
import unittest
from unittest import mock

from PySide6.QtWidgets import QApplication
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from usd_composer.core.color_manager import ColorManager
from usd_composer.core.preferences import PreferencesManager, _default_project_prefs_path
from usd_composer.ui.icon_manager import IconManager
from usd_composer.renderer.shaders.sky import SkyShader


class TestPhase1Foundation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_project_local_preferences_migration_and_creation(self):
        orig_env = os.environ.pop("USD_COMPOSER_PREFS_PATH", None)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                fake_proj_prefs = os.path.join(tmp, "proj", "preferences", "preferences.json")
                fake_legacy = os.path.join(tmp, "home", ".usd_composer", "preferences.json")
                os.makedirs(os.path.dirname(fake_legacy), exist_ok=True)
                with open(fake_legacy, "w", encoding="utf-8") as f:
                    json.dump({"general": {"undo_limit": 77}}, f)

                with mock.patch("usd_composer.core.preferences._default_project_prefs_path", return_value=fake_proj_prefs), \
                     mock.patch("usd_composer.core.preferences._legacy_home_prefs_path", return_value=fake_legacy):
                    pm = PreferencesManager()
                    self.assertEqual(pm.config_path, os.path.abspath(fake_proj_prefs))
                    self.assertTrue(os.path.isfile(fake_proj_prefs))
                    self.assertEqual(pm.get("general.undo_limit"), 77)

                # Fresh start without legacy creates default file
                fresh_prefs = os.path.join(tmp, "fresh", "preferences", "preferences.json")
                missing_legacy = os.path.join(tmp, "missing", ".usd_composer", "preferences.json")
                with mock.patch("usd_composer.core.preferences._default_project_prefs_path", return_value=fresh_prefs), \
                     mock.patch("usd_composer.core.preferences._legacy_home_prefs_path", return_value=missing_legacy):
                    pm2 = PreferencesManager()
                    self.assertTrue(os.path.isfile(fresh_prefs))
                    self.assertEqual(pm2.get("general.undo_limit"), 100)
        finally:
            if orig_env is not None:
                os.environ["USD_COMPOSER_PREFS_PATH"] = orig_env

        def_p = _default_project_prefs_path()
        self.assertTrue(def_p.endswith(os.path.join("preferences", "preferences.json")))

    def test_icon_manager_kind_priority_and_layers(self):
        IconManager.clear_cache()
        # Kind takes priority over Type
        ic_comp = IconManager.get_prim_icon(kind="component", type_name="Xform")
        self.assertFalse(ic_comp.isNull())
        self.assertIs(ic_comp, IconManager.get_prim_icon(kind="component", type_name="Mesh"))

        # Non-kind falls back to Type (Mesh vs Subdiv vs Lights)
        self.assertFalse(IconManager.get_prim_icon(kind="", type_name="Mesh").isNull())
        self.assertFalse(IconManager.get_prim_icon(kind="", type_name="Mesh", is_subdiv=True).isNull())
        self.assertFalse(IconManager.get_prim_icon(kind="", type_name="DomeLight").isNull())
        self.assertFalse(IconManager.get_prim_icon(kind="", type_name="Camera").isNull())
        self.assertFalse(IconManager.get_prim_icon(kind="", type_name="").isNull())

        # Layer roles
        for role in ("root", "session", "lop", "sublayer", "reference", "payload", "muted"):
            self.assertFalse(IconManager.get_layer_icon(role).isNull(), f"Missing icon for layer role {role}")
        self.assertFalse(IconManager.get_layer_icon("lop", is_anonymous=True).isNull())

    def test_color_manager_shader_helpers_and_sky_compile(self):
        cm = ColorManager()
        disp_i, view_i, ocio_i = cm.get_shader_params()
        self.assertEqual((disp_i, view_i, ocio_i), (0, 0, 1))
        cm.set_ocio_enabled(False)
        self.assertEqual(cm.get_shader_params()[1:], (2, 0))
        self.assertEqual(cm.resolve_colorspace_idx("tex.exr"), 1)
        self.assertEqual(cm.resolve_colorspace_idx("tex.srgb_tx.jpg"), 0)

        glw = QOpenGLWidget()
        glw.resize(64, 64)
        glw.show()
        glw.makeCurrent()
        try:
            sh = SkyShader()
            sh.init_gl()
            self.assertTrue(sh.is_valid)
        finally:
            glw.doneCurrent()
            glw.close()


if __name__ == "__main__":
    unittest.main()
