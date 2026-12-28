"""
Package 4 tests:
- ReferenceNode multi-input & MergeNode defaultPrim (#5)
- AsciiInspector Active Layer | Composed Stage & sticky layer fix (#5)
- Solaris-parity usd_exporter.py & RopUsdNode (#10)
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from usd_composer.core.evaluator import Evaluator
from usd_composer.core.graph import NodeGraph
from usd_composer.core.preferences import PreferencesManager
from usd_composer.core.stage_cache import StageCache
from usd_composer.nodes.base import NodeRegistry
from usd_composer.ui.inspector.ascii_inspector import AsciiInspector
from usd_composer.ui.parameters.parameter_panel import ParameterPanel
from usd_composer.ui.scene_graph.layers_panel import SceneGraphLayers
from usd_composer.ui.scene_graph.outliner_tree import SceneGraphTree


_TMP_PREFS_DIR = None
_PREV_PREFS_ENV = None


def setUpModule():
    global _TMP_PREFS_DIR, _PREV_PREFS_ENV
    from usd_composer.core.preferences import _default_project_prefs_path

    _PREV_PREFS_ENV = os.environ.get("USD_COMPOSER_PREFS_PATH")
    _TMP_PREFS_DIR = tempfile.TemporaryDirectory()
    tmp_prefs = os.path.join(_TMP_PREFS_DIR.name, "preferences.json")
    live_prefs = _default_project_prefs_path()
    if os.path.isfile(live_prefs):
        shutil.copy2(live_prefs, tmp_prefs)
    os.environ["USD_COMPOSER_PREFS_PATH"] = tmp_prefs
    PreferencesManager._instance = None


def tearDownModule():
    global _TMP_PREFS_DIR, _PREV_PREFS_ENV
    if _PREV_PREFS_ENV is None:
        os.environ.pop("USD_COMPOSER_PREFS_PATH", None)
    else:
        os.environ["USD_COMPOSER_PREFS_PATH"] = _PREV_PREFS_ENV
    PreferencesManager._instance = None
    if _TMP_PREFS_DIR is not None:
        _TMP_PREFS_DIR.cleanup()
        _TMP_PREFS_DIR = None


class TestPackage4ReferenceAsciiAndRopUsd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def tearDown(self):
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self.app.processEvents()

    def test_reference_multi_input_no_phantom_and_grouped_tree(self):
        graph = NodeGraph()
        cube1 = NodeRegistry.create("cube", name="cube1")
        cube1.set_param_value("prim_path", "/BoxGeo")
        sphere1 = NodeRegistry.create("sphere", name="sphere1")
        sphere1.set_param_value("prim_path", "/OrbGeo")

        ref = NodeRegistry.create("reference", name="ref_grp")
        ref.set_param_value("multiinput_primpath", "/Assets")

        for n in (cube1, sphere1, ref):
            graph.add_node(n)
        graph.connect(cube1.id, "output", ref.id, "multi_inputs")
        graph.connect(sphere1.id, "output", ref.id, "multi_inputs")

        ev = Evaluator(graph, StageCache())
        stage = ev.evaluate_to_node(ref.id)
        self.assertIsNotNone(stage)

        # No phantom empty /$OS prim from default empty references[0]
        self.assertFalse(stage.GetPrimAtPath("/ref_grp").IsValid())

        # /Assets container + both children with valid geometry types
        assets_prim = stage.GetPrimAtPath("/Assets")
        self.assertTrue(assets_prim.IsValid())
        self.assertEqual(assets_prim.GetTypeName(), "Xform")
        c_prim = stage.GetPrimAtPath("/Assets/cube1")
        s_prim = stage.GetPrimAtPath("/Assets/sphere1")
        self.assertTrue(c_prim.IsValid())
        self.assertTrue(s_prim.IsValid())
        self.assertEqual(c_prim.GetTypeName(), "Cube")
        self.assertEqual(s_prim.GetTypeName(), "Sphere")

        # get_target_prim_paths reflects resolved multi-input targets for $LASTPRIM
        targets = ref.get_target_prim_paths(evaluate=True)
        self.assertEqual(targets, ["/Assets/cube1", "/Assets/sphere1"])

        # Scene Graph Tree shows complete hierarchy under /Assets
        tree = SceneGraphTree()
        try:
            tree.set_stage(stage)
            assets_item = tree._prim_items_map.get("/Assets")
            self.assertIsNotNone(assets_item)
            tree._on_item_expanded(assets_item)
            self.assertIn("/Assets/cube1", tree._prim_items_map)
            self.assertIn("/Assets/sphere1", tree._prim_items_map)
            self.assertEqual(tree._prim_items_map["/Assets/cube1"].text(1), "Cube")
            self.assertEqual(tree._prim_items_map["/Assets/sphere1"].text(1), "Sphere")
        finally:
            tree.close()
            tree.deleteLater()

    def test_reference_missing_default_prim_multi_root_and_merge_chain(self):
        # 1. MergeNode guarantees valid defaultPrim on merged output
        graph = NodeGraph()
        p_a = NodeRegistry.create("cube", name="prim_a")
        p_a.set_param_value("prim_path", "/PrimA")
        p_b = NodeRegistry.create("sphere", name="prim_b")
        p_b.set_param_value("prim_path", "/PrimB")
        merge = NodeRegistry.create("merge", name="merge_roots")
        ref_auto = NodeRegistry.create("reference", name="ref_auto")
        ref_auto.set_param_value("multiinput_primpath", "/MergedOut")

        for n in (p_a, p_b, merge, ref_auto):
            graph.add_node(n)
        graph.connect(p_a.id, "output", merge.id, "inputs")
        graph.connect(p_b.id, "output", merge.id, "inputs")
        graph.connect(merge.id, "output", ref_auto.id, "multi_inputs")

        ev = Evaluator(graph, StageCache())
        merged_stage = ev.evaluate_to_node(merge.id)
        self.assertTrue(merged_stage.HasDefaultPrim())

        # Both root siblings /PrimA and /PrimB preserved under /MergedOut
        out_stage = ev.evaluate_to_node(ref_auto.id)
        self.assertIsNotNone(out_stage)
        self.assertTrue(out_stage.HasDefaultPrim())
        self.assertTrue(out_stage.GetPrimAtPath("/MergedOut/PrimA").IsValid())
        self.assertTrue(out_stage.GetPrimAtPath("/MergedOut/PrimB").IsValid())
        self.assertEqual(out_stage.GetPrimAtPath("/MergedOut/PrimA").GetTypeName(), "Cube")
        self.assertEqual(out_stage.GetPrimAtPath("/MergedOut/PrimB").GetTypeName(), "Sphere")

        # 2. Upstream stage with NO defaultPrim in "Reference Default Primitive" mode:
        # Must fallback deterministically to root prims and preserve all siblings cleanly
        raw_stage = Usd.Stage.CreateInMemory()
        UsdGeom.Cube.Define(raw_stage, "/Alpha")
        UsdGeom.Sphere.Define(raw_stage, "/Beta")
        raw_stage.GetRootLayer().ClearDefaultPrim()
        self.assertFalse(raw_stage.HasDefaultPrim())

        ref_dp = NodeRegistry.create("reference", name="ref_dp_fallback")
        ref_dp.set_param_value("multiinput_primpath", "/Bundle")
        ref_dp.set_param_value("multiinput_refprim", "Reference Default Primitive")
        st_dp, _ = ref_dp.execute({"multi_inputs": [(raw_stage, raw_stage.GetRootLayer())]})
        self.assertTrue(st_dp.GetPrimAtPath("/Bundle/Alpha").IsValid())
        self.assertTrue(st_dp.GetPrimAtPath("/Bundle/Beta").IsValid())
        self.assertEqual(st_dp.GetCompositionErrors(), [])

    def test_ascii_inspector_anon_stage_prefix_sticky_reset_and_composed_view(self):
        graph = NodeGraph()
        n1 = NodeRegistry.create("cube", name="cubeA")
        n1.set_param_value("prim_path", "/World/CubeA")
        n2 = NodeRegistry.create("sphere", name="sphereB")
        n2.set_param_value("prim_path", "/World/SphereB")
        ref = NodeRegistry.create("reference", name="ref_view")
        ref.set_param_value("multiinput_primpath", "/Scene")

        for n in (n1, n2, ref):
            graph.add_node(n)
        graph.connect(n1.id, "output", ref.id, "multi_inputs")

        cache = StageCache()
        ev = Evaluator(graph, cache)
        st1 = ev.evaluate_to_node(n1.id)
        layer1 = cache.get_layer(n1.id)
        self.assertIn(":/stage/", layer1.identifier)

        layers_panel = SceneGraphLayers(stage_cache=cache)
        insp = layers_panel.ascii_inspector
        layers_panel.show()
        layers_panel.btn_show_ascii.setChecked(True)
        self.app.processEvents()

        try:
            # 1. Explicit click on layer1 keeps synced across recooks of SAME node despite anon:...:/stage/...
            layers_panel.set_selected_node(n1)
            layers_panel.set_stage(st1)
            root_item = layers_panel.tree.topLevelItem(0)
            self.assertIsNotNone(root_item)
            lop_item = root_item.child(0)
            self.assertIsNotNone(lop_item)
            layers_panel._on_item_clicked(lop_item, 0)
            self.assertEqual(insp.selected_external_layer, layer1)

            n1.set_param_value("prim_path", "/World/CubeA_Updated")
            st1_re = ev.evaluate_to_node(n1.id)
            layers_panel.set_stage(st1_re)
            self.assertEqual(insp.selected_external_layer, cache.get_layer(n1.id))

            # Clicking Root_layer explicitly on n1, then switching to n2 clears sticky Root_layer
            root_item = layers_panel.tree.topLevelItem(0)
            self.assertIsNotNone(root_item)
            layers_panel._on_item_clicked(root_item, 0)
            self.assertEqual(insp.selected_external_layer, st1_re.GetRootLayer())

            st2 = ev.evaluate_to_node(n2.id)
            layers_panel.set_selected_node(n2)
            layers_panel.set_stage(st2)
            self.assertIsNone(insp.selected_external_layer)
            self.assertIn("SphereB", insp.text_edit.toPlainText())

            # 2. Composed Stage mode shows flattened geometry referenced on ref node
            st_ref = ev.evaluate_to_node(ref.id)
            insp.set_selected_node(ref)
            insp.set_stage(st_ref)
            self.assertEqual(insp.view_mode, "layer")
            insp.set_view_mode("composed")
            self.app.processEvents()
            composed_txt = insp.text_edit.toPlainText()
            self.assertIn("def Cube", composed_txt)
            self.assertIn("Scene", composed_txt)

            # 3. Large composed dump triggers safe truncation banner at top
            orig_cap = AsciiInspector.MAX_COMPOSED_CHAR_COUNT
            try:
                AsciiInspector.MAX_COMPOSED_CHAR_COUNT = 80
                insp._last_rendered_key = None
                insp._refresh()
                self.app.processEvents()
                trunc_txt = insp.text_edit.toPlainText()
                self.assertTrue(trunc_txt.startswith("# ... [TRUNCATED:"))
            finally:
                AsciiInspector.MAX_COMPOSED_CHAR_COUNT = orig_cap
        finally:
            layers_panel.close()
            layers_panel.deleteLater()

    def test_rop_usd_flatten_styles_separate_layers_frame_range_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            hip_proj = os.path.join(tmp, "shot_project.aZusd")

            # External referenced disk asset for Flatten Input Layer Stack test
            ext_asset = os.path.join(tmp, "ext_prop.usda").replace("\\", "/")
            ext_st = Usd.Stage.CreateNew(ext_asset)
            ext_root = UsdGeom.Xform.Define(ext_st, "/PropAsset").GetPrim()
            UsdGeom.Cone.Define(ext_st, "/PropAsset/NoseCone")
            ext_st.SetDefaultPrim(ext_root)
            ext_st.GetRootLayer().Save()

            # Build Separate Layers graph:
            # Cube(/World/Box) -> ConfigureLayer(layers/geo.usda) -> ConfigureLayer(start_new, layers/look.usda)
            # -> MaterialLibrary + AssignMaterial -> Reference(ext_prop.usda) -> Transform -> RopUsd
            g = NodeGraph()
            cube = NodeRegistry.create("cube", name="cube1")
            cube.set_param_value("prim_path", "/World/Geo/Box")

            cfg_geo = NodeRegistry.create("configure_layer", name="cfg_geo")
            cfg_geo.set_param_value("enable_save_path", True)
            cfg_geo.set_param_value("save_path", "layers/geo.usda")

            cfg_look = NodeRegistry.create("configure_layer", name="cfg_look")
            cfg_look.set_param_value("start_new_layer", True)
            cfg_look.set_param_value("enable_save_path", True)
            cfg_look.set_param_value("save_path", "layers/look.usda")

            mlib = NodeRegistry.create("material_library", name="mlib")
            mlib.set_param_value("mat_prefix", "/World/Materials")
            mlib.material_network.create_builder("preview", name="SimpleMat")

            assign = NodeRegistry.create("assign_material", name="assign1")
            assign.set_param_value("prim_path", "/World/Geo/Box")
            assign.set_param_value("material_path", "/World/Materials/SimpleMat")

            rop = NodeRegistry.create("rop_usd", name="rop1")

            for n in (cube, cfg_geo, cfg_look, mlib, assign, rop):
                g.add_node(n)
            prev = cube
            for nxt in (cfg_geo, cfg_look, mlib, assign, rop):
                g.connect(prev.id, prev.outputs[0].name, nxt.id, nxt.inputs[0].name)
                prev = nxt

            ev = Evaluator(g, StageCache())
            in_stage = ev.evaluate_to_node(rop.id)
            self.assertIsNotNone(in_stage)
            orig_dp = in_stage.GetRootLayer().defaultPrim

            # A) Flatten Stage with default_prim override must NOT mutate cached in_stage
            flat_out = os.path.join(tmp, "out_flat.usda")
            rop.set_param_value("output_file", flat_out)
            rop.set_param_value("save_style", "Flatten Stage")
            rop.set_param_value("default_prim", "/World")
            rop.set_param_value("run_validation", True)
            ok_flat, msg_flat = rop.export_to_disk(in_stage, project_file_path=hip_proj)
            self.assertTrue(ok_flat, msg_flat)
            self.assertTrue(rop.last_export_result.validation_passed)
            self.assertEqual(in_stage.GetRootLayer().defaultPrim, orig_dp)
            with open(flat_out, "r", encoding="utf-8") as fh:
                self.assertNotIn("anon:", fh.read())

            # B) Separate Layers honoring $HIP and ConfigureLayer savePath + zero @anon:
            rop.set_param_value("output_file", "$HIP/shot_main.usda")
            rop.set_param_value("save_style", "Separate Layers")
            rop.set_param_value("relativize_paths", True)
            rop.set_param_value("run_validation", True)
            ok_sep, msg_sep = rop.export_to_disk(in_stage, project_file_path=hip_proj)
            self.assertTrue(ok_sep, msg_sep)
            self.assertIsNone(rop.last_error)

            shot_main = os.path.join(tmp, "shot_main.usda")
            geo_file = os.path.join(tmp, "layers", "geo.usda")
            look_file = os.path.join(tmp, "layers", "look.usda")
            for fp in (shot_main, geo_file, look_file):
                self.assertTrue(os.path.isfile(fp), f"Expected separate layer file missing: {fp}")
                with open(fp, "r", encoding="utf-8") as fh:
                    txt = fh.read()
                    self.assertNotIn("anon:", txt, f"Found forbidden anon: in {fp}")

            root_reopen_layer = Sdf.Layer.FindOrOpen(shot_main)
            self.assertIsNotNone(root_reopen_layer)
            self.assertIn("layers/look.usda", list(root_reopen_layer.subLayerPaths))
            self.assertIn("layers/geo.usda", list(root_reopen_layer.subLayerPaths))

            reopened_stage = Usd.Stage.Open(shot_main)
            self.assertIsNotNone(reopened_stage)
            box_p = reopened_stage.GetPrimAtPath("/World/Geo/Box")
            self.assertTrue(box_p.IsValid())
            bound = UsdShade.MaterialBindingAPI(box_p).ComputeBoundMaterial()[0]
            self.assertEqual(bound.GetPath().pathString, "/World/Materials/SimpleMat")
            self.assertTrue(rop.last_export_result.validation_passed)

            # C) Flatten Input Layer Stack preserves external Sdf.Reference (no geometry baking)
            g2 = NodeGraph()
            ref_ext = NodeRegistry.create("reference", name="ref_ext")
            ref_ext.set_param_value(
                "references",
                [
                    {
                        "enable": True,
                        "action": "Create New Primitives",
                        "primpath": "/World/MyProp",
                        "primcount": 1,
                        "reftype": "Reference File",
                        "filepath": ext_asset,
                    }
                ],
            )
            cfg_sub = NodeRegistry.create("configure_layer", name="cfg_sub")
            cfg_sub.set_param_value("start_new_layer", True)
            cfg_sub.set_param_value("enable_comment", True)
            cfg_sub.set_param_value("comment", "Layered edit")
            rop2 = NodeRegistry.create("rop_usd", name="rop2")
            for n in (ref_ext, cfg_sub, rop2):
                g2.add_node(n)
            g2.connect(ref_ext.id, "output", cfg_sub.id, "input")
            g2.connect(cfg_sub.id, "output", rop2.id, "input")

            ev2 = Evaluator(g2, StageCache())
            st2 = ev2.evaluate_to_node(rop2.id)
            stack_out = os.path.join(tmp, "out_stack.usda")
            rop2.set_param_value("output_file", stack_out)
            rop2.set_param_value("save_style", "Flatten Input Layer Stack")
            rop2.set_param_value("relativize_paths", True)
            ok_st, msg_st = rop2.export_to_disk(st2, project_file_path=hip_proj)
            self.assertTrue(ok_st, msg_st)
            with open(stack_out, "r", encoding="utf-8") as fh:
                stack_txt = fh.read()
                self.assertIn("ext_prop.usda", stack_txt)
                self.assertNotIn("NoseCone", stack_txt)  # external reference NOT flattened!
                self.assertNotIn("subLayers", stack_txt)
            st2_re = Usd.Stage.Open(stack_out)
            self.assertTrue(st2_re.GetPrimAtPath("/World/MyProp/NoseCone").IsValid())

            # D) Multi-frame export: single-file timeSamples AND $F4 per-frame files + ParameterPanel dispatch
            g3 = NodeGraph()
            cube3 = NodeRegistry.create("cube", name="c3")
            cube3.set_param_value("prim_path", "/World/AnimBox")
            py = NodeRegistry.create("python_script", name="anim_script")
            py.set_param_value(
                "script",
                (
                    "p = stage.GetPrimAtPath('/World/AnimBox')\n"
                    "xf = UsdGeom.Xformable(p)\n"
                    "op = None\n"
                    "for cand in xf.GetOrderedXformOps():\n"
                    "    if cand.GetOpName() == 'xformOp:translate:anim':\n"
                    "        op = cand\n"
                    "        break\n"
                    "if op is None:\n"
                    "    existing = list(xf.GetOrderedXformOps())\n"
                    "    op = xf.AddTranslateOp(opSuffix='anim')\n"
                    "    xf.SetXformOpOrder([op] + existing)\n"
                    "op.Set(Gf.Vec3d(float(time_code) * 10.0, 0.0, 0.0))\n"
                ),
            )
            rop3 = NodeRegistry.create("rop_usd", name="rop3")
            for n in (cube3, py, rop3):
                g3.add_node(n)
            g3.connect(cube3.id, "output", py.id, "input")
            g3.connect(py.id, "output", rop3.id, "input")

            ev3 = Evaluator(g3, StageCache())
            anim_single = os.path.join(tmp, "anim_single.usda")
            rop3.set_param_value("output_file", anim_single)
            rop3.set_param_value("save_style", "Flatten Stage")
            rop3.set_param_value("valid_frame_range", "Frame Range")
            rop3.set_param_value("start_frame", 1.0)
            rop3.set_param_value("end_frame", 4.0)
            rop3.set_param_value("frame_inc", 1.0)
            ok_anim, msg_anim = rop3.export_to_disk(None, evaluator=ev3, project_file_path=hip_proj)
            self.assertTrue(ok_anim, msg_anim)

            anim_st = Usd.Stage.Open(anim_single)
            self.assertEqual(anim_st.GetStartTimeCode(), 1.0)
            self.assertEqual(anim_st.GetEndTimeCode(), 4.0)
            anim_attr = anim_st.GetPrimAtPath("/World/AnimBox").GetAttribute("xformOp:translate:anim")
            self.assertEqual(anim_attr.GetTimeSamples(), [1.0, 2.0, 3.0, 4.0])
            self.assertEqual(anim_attr.Get(Usd.TimeCode(3.0)), Gf.Vec3d(30.0, 0.0, 0.0))

            # Per-frame $F4 export
            rop3.set_param_value("output_file", "$HIP/seq/frame_$F4.usda")
            rop3.set_param_value("end_frame", 3.0)
            ok_seq, msg_seq = rop3.export_to_disk(None, evaluator=ev3, project_file_path=hip_proj)
            self.assertTrue(ok_seq, msg_seq)
            for fnum in (1, 2, 3):
                fp = os.path.join(tmp, "seq", f"frame_{fnum:04d}.usda")
                self.assertTrue(os.path.isfile(fp))
                f_st = Usd.Stage.Open(fp)
                val = f_st.GetPrimAtPath("/World/AnimBox").GetAttribute("xformOp:translate:anim").Get()
                self.assertEqual(val, Gf.Vec3d(float(fnum) * 10.0, 0.0, 0.0))

            # Cancel support via evaluator.request_cancel() stops multi-frame export cleanly
            ev3.request_cancel()
            rop3.set_param_value("output_file", "$HIP/seq_cancel/frame_$F4.usda")
            ok_can, msg_can = rop3.export_to_disk(None, evaluator=ev3, project_file_path=hip_proj)
            self.assertFalse(ok_can)
            self.assertTrue(rop3.last_export_result.cancelled)
            self.assertIn("cancelled", msg_can.lower())
            ev3.reset_cancel()

            # ParameterPanel._on_node_action_clicked passes project_file_path & evaluator cleanly
            class _FakeMainWin:
                def __init__(self):
                    self.evaluator = ev3
                    self.transport_bar = type("TB", (), {"current_frame": 2.0})()
                    self.project = type("Proj", (), {"file_path": hip_proj})()

            panel = ParameterPanel()
            panel.window = lambda: _FakeMainWin()
            rop3.set_param_value("valid_frame_range", "Current Frame")
            rop3.set_param_value("output_file", "$HIP/panel_frame.usda")
            panel.set_node(rop3)
            with patch.object(QMessageBox, "information") as mock_info:
                panel._on_node_action_clicked("export_to_disk")
                self.assertTrue(mock_info.called)
            self.assertTrue(os.path.isfile(os.path.join(tmp, "panel_frame.usda")))
            panel.close()
            panel.deleteLater()

            # strip_layer_breaks drops weaker sublayers below layerBreak=True
            lb_root = Sdf.Layer.CreateAnonymous("lb_root")
            top_lyr = Sdf.Layer.CreateAnonymous("top")
            top_lyr.customLayerData = {"layerBreak": True}
            UsdGeom.Cube.Define(Usd.Stage.Open(top_lyr), "/Top")
            weak_lyr = Sdf.Layer.CreateAnonymous("weak")
            weak_lyr.customLayerData = {"savePath": os.path.join(tmp, "should_not_exist.usda")}
            UsdGeom.Sphere.Define(Usd.Stage.Open(weak_lyr), "/Weak")
            lb_root.subLayerPaths = [top_lyr.identifier, weak_lyr.identifier]
            lb_stage = Usd.Stage.Open(lb_root)
            rop_lb = NodeRegistry.create("rop_usd", name="rop_lb")
            rop_lb.set_param_value("output_file", os.path.join(tmp, "lb_out.usda"))
            rop_lb.set_param_value("save_style", "Separate Layers")
            rop_lb.set_param_value("strip_layer_breaks", True)
            ok_lb, msg_lb = rop_lb.export_to_disk(lb_stage)
            self.assertTrue(ok_lb, msg_lb)
            self.assertFalse(os.path.exists(os.path.join(tmp, "should_not_exist.usda")))
            lb_re = Usd.Stage.Open(os.path.join(tmp, "lb_out.usda"))
            self.assertTrue(lb_re.GetPrimAtPath("/Top").IsValid())
            self.assertFalse(lb_re.GetPrimAtPath("/Weak").IsValid())


if __name__ == "__main__":
    unittest.main()
