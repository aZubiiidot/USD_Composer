"""Regression tests for Audit Phase 1A surgical Python fixes (P0-1..P0-5, P1-1, P1-2)."""

import os
import shutil
import tempfile
import unittest
import warnings
import numpy as np
from PIL import Image
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication, QCheckBox, QLineEdit, QWidgetAction
from pxr import Sdf, Usd, UsdGeom, UsdShade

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


class TestAuditPhase1AP0Fixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication([])

    def test_p0_1_viewport_show_menu_toggles_without_name_error(self):
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        vp = GLViewportWidget()
        try:
            vp._build_show_menu()
            self.assertIsNotNone(vp.show_menu)
            toggled_count = 0
            for act in vp.show_menu.actions():
                if isinstance(act, QWidgetAction):
                    w = act.defaultWidget()
                    if w is not None:
                        for chk in w.findChildren(QCheckBox):
                            orig = chk.isChecked()
                            chk.setChecked(not orig)
                            chk.setChecked(orig)
                            toggled_count += 1
            self.assertGreaterEqual(toggled_count, 5)
        finally:
            vp.close()
            vp.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            self._app.processEvents()

    def test_p0_2_menu_builder_edit_copy_paste_no_name_error(self):
        from usd_composer.ui.main_window import ComposerMainWindow

        win = ComposerMainWindow()
        try:
            le = QLineEdit("hello_usd", win)
            le.selectAll()
            le.setFocus()
            win._dispatch_edit_copy()
            win._dispatch_edit_paste()
        finally:
            win.close()
            win.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            self._app.processEvents()

    def test_p0_3_reference_node_tokens_enable_and_execute_action(self):
        from usd_composer.core.evaluator import Evaluator
        from usd_composer.core.graph import NodeGraph
        from usd_composer.nodes.base import NodeRegistry

        with tempfile.TemporaryDirectory() as tmpdir:
            usd_path = os.path.join(tmpdir, "asset.usda")
            st = Usd.Stage.CreateNew(usd_path)
            root = UsdGeom.Xform.Define(st, "/AssetRoot")
            UsdGeom.Cube.Define(st, "/AssetRoot/Box")
            st.SetDefaultPrim(root.GetPrim())
            st.GetRootLayer().Save()

            graph = NodeGraph()
            cube = NodeRegistry.create("cube", name="base_cube")
            cube.set_param_value("prim_path", "/base_cube")
            ref = NodeRegistry.create("reference", name="ref_node")
            graph.add_node(cube)
            graph.add_node(ref)
            graph.connect(cube.id, "output", ref.id, "input")

            # Use $LASTPRIM + $OS in primpath so _expand_path_tokens exercises ExpressionEngine.resolve
            ref.set_param_value(
                "references",
                [
                    {
                        "enable": True,
                        "filepath": usd_path,
                        "primpath": "$LASTPRIM/$OS_prop",
                        "refop": "Add Reference",
                        "refprimpath": "",
                    },
                    {
                        "enable": False,
                        "filepath": usd_path,
                        "primpath": "/DisabledPrim",
                        "refop": "Add Reference",
                        "refprimpath": "",
                    },
                ],
            )
            targets = ref.get_target_prim_paths(evaluate=True)
            self.assertNotIn("/DisabledPrim", targets)

            ev = Evaluator(graph)
            stage = ev.evaluate_to_node(ref.id)
            self.assertIsNotNone(stage)
            self.assertTrue(stage.GetPrimAtPath("/base_cube/ref_node_prop/Box").IsValid())

            # execute_action("reload_files") must succeed without AttributeError / Unknown action
            ref.execute_action("reload_files")

    def test_p0_4_python_script_preserves_dollar_and_blocks_untrusted_load(self):
        from usd_composer.nodes.base import NodeRegistry

        node = NodeRegistry.create("python_script", name="py_test")
        code = (
            "marker = '$OS $F $HIP'\n"
            "xf = UsdGeom.Xform.Define(stage, '/World/ScriptedXform')\n"
            "xf.GetPrim().SetCustomDataByKey('raw_marker', marker)\n"
        )
        node.set_param_value("script", code)

        # In-session authored script preserves literal '$' and runs
        self.assertEqual(node.get_param_value("script", "", evaluate=False), code)
        st1, _ = node.cook(None, None)
        prim1 = st1.GetPrimAtPath("/World/ScriptedXform")
        self.assertTrue(prim1.IsValid())
        self.assertEqual(prim1.GetCustomDataByKey("raw_marker"), "$OS $F $HIP")

        # Deserialized from .aZusd (from_dict) is untrusted by default
        saved = node.to_dict()
        loaded_node = NodeRegistry.create("python_script", name="py_loaded")
        loaded_node.from_dict(saved)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            st2, _ = loaded_node.cook(None, None)
        self.assertFalse(st2.GetPrimAtPath("/World/ScriptedXform").IsValid())
        self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in rec))

        # Explicit trust action enables execution
        loaded_node.execute_action("trust_script")
        st3, _ = loaded_node.cook(None, None)
        self.assertTrue(st3.GetPrimAtPath("/World/ScriptedXform").IsValid())

    def test_p0_5_optix_prepare_native_tile_payload_raw_no_name_error(self):
        from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine

        with tempfile.TemporaryDirectory() as tmpdir:
            png_path = os.path.join(tmpdir, "tile.png")
            Image.fromarray(np.full((16, 16, 4), 128, dtype=np.uint8), mode="RGBA").save(png_path)
            payload = OptixPathTracerEngine._prepare_native_tile_payload(
                png_path, is_scalar=False, role="color", max_dim=16, use_dds=False
            )
            self.assertIsNotNone(payload)
            self.assertEqual(payload[0], "raw")
            self.assertEqual(payload[1].shape, (16, 16, 4))

    def test_p1_1_material_compiler_cache_hit_and_udim_metadata(self):
        from usd_composer.renderer.material_compiler import MaterialCompiler
        from usd_composer.renderer.prim_extractors import MaterialResolver

        with tempfile.TemporaryDirectory() as tmpdir:
            tex_path = os.path.join(tmpdir, "diff_1001.png")
            Image.fromarray(np.full((8, 8, 4), 200, dtype=np.uint8), mode="RGBA").save(tex_path)
            norm_tex = os.path.normpath(os.path.abspath(tex_path))

            stage = Usd.Stage.CreateInMemory()
            mesh = UsdGeom.Mesh.Define(stage, "/World/Mesh")
            mat = UsdShade.Material.Define(stage, "/World/Mat")
            sh = UsdShade.Shader.Define(stage, "/World/Mat/PBR")
            sh.CreateIdAttr("UsdPreviewSurface")
            tex_sh = UsdShade.Shader.Define(stage, "/World/Mat/DiffTex")
            tex_sh.CreateIdAttr("UsdUVTexture")
            tex_sh.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(tex_path))
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                tex_sh.ConnectableAPI(), "rgb"
            )
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(mat)

            cache = {}
            resolver = MaterialResolver(material_cache=cache)
            resolver._tex_udim_tiles[norm_tex] = {1001: norm_tex}
            resolver._tex_authored_cs[norm_tex] = "sRGB"

            ir1 = MaterialCompiler.compile_prim(resolver, mesh.GetPrim(), Usd.TimeCode.Default(), stage)
            self.assertEqual(len(cache), 1)
            self.assertIn(norm_tex, ir1.udim_tiles)
            self.assertEqual(ir1.tex_authored_cs.get(norm_tex), "sRGB")

            ir2 = MaterialCompiler.compile_prim(resolver, mesh.GetPrim(), Usd.TimeCode.Default(), stage)
            self.assertIs(ir2, ir1)

    def test_p1_2_pathtracer_imports_color_manager(self):
        from usd_composer.core.color_manager import ColorManager
        import usd_composer.renderer.pathtracer as pt_mod

        self.assertIs(getattr(pt_mod, "ColorManager", None), ColorManager)


if __name__ == "__main__":
    unittest.main()
