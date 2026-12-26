import os
import shutil
import tempfile
import time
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
from OpenGL import GL
from pxr import Usd, UsdGeom, UsdLux, Gf, Sdf
from PySide6.QtWidgets import QApplication, QScrollArea
from PySide6.QtCore import Qt, QEvent, QCoreApplication
from PySide6.QtGui import QKeyEvent

from usd_composer.ui.viewport.hydra_viewport import HydraViewport
from usd_composer.ui.viewport.gizmo import GizmoMode
from usd_composer.ui.viewport.selection import resolve_selection_by_kind


class TestPhase4ViewportMenusAndHUD(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_hotkeys_T_W_S_and_subcomponent_selection(self):
        vp = HydraViewport()
        vp.resize(400, 300)
        vp.show()
        self.app.processEvents()
        try:
            self.assertFalse(vp.btn_gizmo_translate.icon().isNull())
            self.assertIn("(T)", vp.btn_gizmo_translate.toolTip())
            vp._set_gizmo_mode(GizmoMode.SELECT)
            vp.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_T, Qt.NoModifier))
            self.assertEqual(vp.gizmo.mode, GizmoMode.TRANSLATE)

            # W keeps Wireframe toggle
            vp.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_W, Qt.NoModifier))
            self.assertEqual(vp.draw_mode_combo.currentText(), "Wireframe")
            vp.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_W, Qt.NoModifier))
            self.assertNotEqual(vp.draw_mode_combo.currentText(), "Wireframe")

            # S toggles snapping
            self.assertFalse(vp.gizmo.snap_enabled)
            vp.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_S, Qt.NoModifier))
            self.assertTrue(vp.gizmo.snap_enabled)
            self.assertTrue(vp.btn_gizmo_snap.isChecked())
            vp.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_S, Qt.NoModifier))
            self.assertFalse(vp.gizmo.snap_enabled)

            # Subcomponent Kind resolution
            st = Usd.Stage.CreateInMemory()
            comp = UsdGeom.Xform.Define(st, "/Asset")
            Usd.ModelAPI(comp.GetPrim()).SetKind("component")
            sub = UsdGeom.Xform.Define(st, "/Asset/Part")
            Usd.ModelAPI(sub.GetPrim()).SetKind("subcomponent")
            mesh = UsdGeom.Cube.Define(st, "/Asset/Part/Geo")
            self.assertEqual(
                resolve_selection_by_kind(st, mesh.GetPath(), "Subcomponent"),
                sub.GetPath(),
            )
        finally:
            vp.close()

    def test_scrollable_display_panel_clamps_to_short_viewport(self):
        vp = HydraViewport()
        vp.resize(500, 360)
        vp.show()
        self.app.processEvents()
        try:
            vp._toggle_display_settings_panel()
            self.app.processEvents()
            panel = vp._display_settings_panel
            self.assertIsNotNone(panel)
            self.assertIsInstance(panel.scroll_area, QScrollArea)
            self.assertLessEqual(panel.height(), vp.height())
            self.assertGreaterEqual(panel.y(), 32)
            self.assertLessEqual(panel.y() + panel.height(), vp.height())

            for short_h in (240, 200):
                vp.resize(500, short_h)
                self.app.processEvents()
                # DisplayPanel intentionally enforces a 260px minimum clamp on ultra-short viewports
                expected_cap = max(260, vp.height() - 60)
                self.assertLessEqual(panel.height(), expected_cap)
        finally:
            vp.close()
            vp.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            self.app.processEvents()

    def test_render_mode_resolution_scale_camera_override_L_disable_and_hud2(self):
        vp = HydraViewport()
        vp.resize(400, 300)
        vp.show()
        stage = Usd.Stage.CreateInMemory()
        cube = UsdGeom.Cube.Define(stage, "/World/Cube")
        cube.GetSizeAttr().Set(2.0)
        cam = UsdGeom.Camera.Define(stage, "/World/ShotCam")
        UsdGeom.XformCommonAPI(cam).SetTranslate(Gf.Vec3d(0, 0, 10))
        cam.GetPrim().CreateAttribute("resolution", Sdf.ValueTypeNames.Int2).Set(Gf.Vec2i(800, 400))
        vp.set_stage(stage)
        vp.set_render_engine("RTX")
        self.app.processEvents()
        try:
            # L menu must be disabled in RTX mode and OpenGL shadow=False must be ignored by PT
            vp.renderer.enable_shadows = False
            vp.renderer.lighting_mode = "Default Lights"
            for act in vp._lighting_mode_actions:
                self.assertFalse(act.isEnabled())

            # Fix Resolution 640x480 + Scale 1/4 -> 160x120
            vp._toggle_display_settings_panel()
            panel = vp._display_settings_panel
            idx_fix = panel.cmb_res_mode.findData("fixed")
            panel.cmb_res_mode.setCurrentIndex(idx_fix)
            panel.spn_fix_w.setValue(640)
            panel.spn_fix_h.setValue(480)
            idx_qtr = panel.cmb_res_scale.findData(0.25)
            panel.cmb_res_scale.setCurrentIndex(idx_qtr)

            vp.makeCurrent()
            vp.paintGL()
            GL.glFinish()
            vp.doneCurrent()
            self.assertEqual((vp.pathtracer.last_rt_width, vp.pathtracer.last_rt_height), (160, 120))
            vp._update_hud()
            self.assertFalse(vp.hud_render_label.isHidden())
            self.assertIn("Samples:", vp.hud_render_label.text())
            self.assertIn("Time:", vp.hud_render_label.text())
            self.assertIn("160x120 (1/4)", vp.hud_render_label.text())
            self.assertNotIn("Samples:", vp.hud_label.text())

            # Look through Stage Camera (800x400) -> overrides Fix Resolution, Scale 1/4 still -> 200x100!
            vp.look_through_camera("/World/ShotCam")
            vp.makeCurrent()
            vp.paintGL()
            GL.glFinish()
            vp.doneCurrent()
            self.assertEqual((vp.pathtracer.last_rt_width, vp.pathtracer.last_rt_height), (200, 100))

            # Switch back to OpenGL -> L menu re-enabled, Row 2 hidden
            vp.set_render_engine("OpenGL")
            for act in vp._lighting_mode_actions:
                self.assertTrue(act.isEnabled())
            self.assertTrue(vp.hud_render_label.isHidden())
        finally:
            vp.close()


if __name__ == "__main__":
    unittest.main()
