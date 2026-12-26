"""MDL-5 Tests: Purpose Toggles (Proxy vs Render), Inspector MDL/Sdr Metadata & Preferences."""

import os
import sys
import tempfile
import unittest

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


class TestMdl5UiPurposeAndPrefs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        cls._app = QApplication.instance() or QApplication([])
        cls._vp = GLViewportWidget()
        cls._vp.resize(160, 160)
        cls._vp.show()
        cls._app.processEvents()

    @classmethod
    def tearDownClass(cls):
        cls._vp.close()

    def test_01_purpose_proxy_toggle_visible_and_default_off(self):
        vp = self._vp
        self.assertTrue(hasattr(vp, "btn_proxy"))
        self.assertFalse(vp.btn_proxy.isHidden())
        self.assertFalse(vp.btn_proxy.isChecked())
        self.assertTrue(vp.btn_render.isChecked())
        self.assertIn("render", vp.renderer.active_purposes)
        self.assertNotIn("proxy", vp.renderer.active_purposes)

        # BookOpen.usd contains proxy Cube meshes that must stay hidden when Proxy=OFF
        book_usd = os.path.join(ROOT, "assets", "Davinci", "BookOpen", "BookOpen.usd")
        if os.path.exists(book_usd):
            vp.set_stage(Usd.Stage.Open(book_usd))
            self._app.processEvents()
            proxy_batches = [b for b in vp.renderer.batches if b.purpose == "proxy"]
            render_batches = [b for b in vp.renderer.batches if b.purpose in ("default", "render")]
            self.assertGreater(len(render_batches), 0)
            if proxy_batches:
                # Default purposes exclude proxy
                self.assertNotIn("proxy", vp.renderer.active_purposes)
                vp.btn_proxy.setChecked(True)
                self._app.processEvents()
                self.assertIn("proxy", vp.renderer.active_purposes)
                self.assertTrue(vp.purpose_checks["Proxy"].isChecked())
                vp.btn_proxy.setChecked(False)
                self._app.processEvents()
                self.assertNotIn("proxy", vp.renderer.active_purposes)

    def test_02_inspector_mdl_metadata_and_no_interactive_variant_switcher(self):
        from usd_composer.ui.scene_graph.details_panel import SceneGraphDetails
        from PySide6.QtWidgets import QComboBox

        book_usd = os.path.join(ROOT, "assets", "Davinci", "BookOpen", "BookOpen.usd")
        if not os.path.exists(book_usd):
            self.skipTest("BookOpen.usd not found")

        stage = Usd.Stage.Open(book_usd)
        target_prim = None
        for p in stage.Traverse():
            if p.IsA(UsdGeom.Mesh):
                mat, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
                if mat:
                    target_prim = p
                    break
        self.assertIsNotNone(target_prim)

        panel = SceneGraphDetails()
        try:
            panel.set_stage(stage)
            panel.inspect_prim(target_prim.GetPath().pathString)
            panel._populate_material_tab()
            txt = panel.material_text.toPlainText()
            self.assertIn("MDL & Sdr Metadata:", txt)
            self.assertIn("OmniPBR", txt)
            self.assertIn("UDIM Tile Maps:", txt)
            self.assertIn("1001..1011 (10 tiles)", txt)

            # Explicit user requirement: NO interactive QComboBox VariantSet switcher in Inspector
            combos_in_meta = panel.meta_tree.findChildren(QComboBox)
            self.assertEqual(len(combos_in_meta), 0)
        finally:
            panel.close()

    def test_03_preferences_mdl_paths_tex_cap_crate_and_usdc_upgrade(self):
        from usd_composer.core.preferences import PreferencesManager, apply_runtime_preferences
        from usd_composer.ui.preferences_dialog import PreferencesDialog
        from usd_composer.renderer.textures import TextureManager
        from usd_composer.renderer.mdl_parser import get_default_mdl_search_paths, upgrade_usdc_file

        with tempfile.TemporaryDirectory() as tmp:
            prefs_file = os.path.join(tmp, "prefs.json")
            mdl_dir = os.path.join(tmp, "custom_mdl_lib")
            os.makedirs(mdl_dir, exist_ok=True)
            pm = PreferencesManager(prefs_file)
            dlg = PreferencesDialog(prefs=pm)
            try:
                dlg.cmb_tex_cap.setCurrentText("1024")
                dlg.chk_suppress_crate.setChecked(True)
                dlg.mdl_list.addItem(mdl_dir)
                dlg._save_to_prefs()

                self.assertEqual(int(pm.get("viewport.viewport_texture_res_cap")), 1024)
                self.assertTrue(bool(pm.get("usd.suppress_crate_warnings")))
                self.assertEqual(TextureManager.VIEWPORT_MAX_DIM, 1024)
                self.assertEqual(os.environ.get("PXR_USDC_EMIT_DEPRECATION_WARNINGS"), "0")
                self.assertIn(os.path.normpath(os.path.abspath(mdl_dir)), os.environ.get("MDL_SYSTEM_PATH", ""))

                # Reset back to 2048 so subsequent tests keep 2K default
                pm.set("viewport.viewport_texture_res_cap", 2048)
                apply_runtime_preferences(pm)
                self.assertEqual(TextureManager.VIEWPORT_MAX_DIM, 2048)
            finally:
                dlg.close()

            # Verify upgrade_usdc_file exports cleanly without corruption
            usdc_in = os.path.join(tmp, "legacy_test.usdc")
            usdc_out = os.path.join(tmp, "upgraded_test.usdc")
            st = Usd.Stage.CreateNew(usdc_in)
            UsdGeom.Cube.Define(st, "/Box")
            st.GetRootLayer().Save()
            ok, msg = upgrade_usdc_file(usdc_in, usdc_out)
            self.assertTrue(ok, msg)
            self.assertTrue(os.path.isfile(usdc_out))
            st2 = Usd.Stage.Open(usdc_out)
            self.assertTrue(st2.GetPrimAtPath("/Box").IsValid())


if __name__ == "__main__":
    unittest.main()
