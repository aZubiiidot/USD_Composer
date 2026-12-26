"""Q1.2 Automated Regression Suite for P1 Core, LOP Nodes, MaterialLibrary, CoW, Keymaps, and usdchecker --strict."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

from pxr import Gf, Sdf, Usd, UsdGeom
from PySide6.QtCore import QCoreApplication, QEvent, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QUndoStack
from PySide6.QtWidgets import QApplication, QTreeWidgetItem

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from usd_composer.core.evaluator import Evaluator
from usd_composer.core.graph import NodeGraph
from usd_composer.core.prim_pattern import resolve_prim_patterns
from usd_composer.nodes.base import NodeRegistry
from usd_composer.renderer.material_compiler import CompiledMaterialIR
from usd_composer.ui.node_editor.view import NodeView
from usd_composer.ui.scene_graph.outliner_tree import HierarchyLinesTreeWidget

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


class TestAuditQ12P1Fixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def tearDown(self):
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self.app.processEvents()

    def test_p1_02_instance_proxy_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            asset_usd = os.path.join(tmp, "proto_asset.usda")
            ast = Usd.Stage.CreateNew(asset_usd)
            UsdGeom.Xform.Define(ast, "/Asset")
            cube = UsdGeom.Cube.Define(ast, "/Asset/Box")
            cube.GetSizeAttr().Set(1.5)
            ast.SetDefaultPrim(ast.GetPrimAtPath("/Asset"))
            ast.Save()

            stage = Usd.Stage.CreateInMemory()
            UsdGeom.Xform.Define(stage, "/World")
            inst = UsdGeom.Xform.Define(stage, "/World/Inst1")
            inst.GetPrim().GetReferences().AddReference(asset_usd)
            inst.GetPrim().SetInstanceable(True)

            proxy = stage.GetPrimAtPath("/World/Inst1/Box")
            self.assertTrue(proxy.IsValid() and proxy.IsInstanceProxy())

            no_proxies = resolve_prim_patterns(stage, "/World/*", include_instance_proxies=False)
            self.assertFalse(any(p.IsInstanceProxy() for p in no_proxies))

            for ntype, extra in (
                ("transform", {"prim_path": "/World/Inst1/Box", "translate": [1.0, 2.0, 3.0]}),
                ("configure_primitive", {"prim_pattern": "/World/Inst1/Box", "purpose": "render"}),
                ("prune", {"prim_pattern": "/World/Inst1/Box", "mode": "Deactivate"}),
                ("assign_material", {"prim_path": "/World/Inst1/Box", "material_path": "/World/Materials/Mat1"}),
            ):
                node = NodeRegistry.create(ntype)
                self.assertIsNotNone(node)
                for k, v in extra.items():
                    node.set_param_value(k, v)
                out_s, _ = node.cook(stage, stage.GetRootLayer(), 0.0)
                self.assertIsNotNone(out_s)
                out_proxy = out_s.GetPrimAtPath("/World/Inst1/Box")
                self.assertTrue(out_proxy.IsValid() and out_proxy.IsActive(), f"{ntype} mutated instance proxy")

    def test_p1_04_payload_load_rules_and_sublayer_mute_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            sub_usd = os.path.join(tmp, "sub_box.usda")
            sst = Usd.Stage.CreateNew(sub_usd)
            UsdGeom.Xform.Define(sst, "/World")
            UsdGeom.Cube.Define(sst, "/World/SubCube")
            sst.Save()

            pay_usd = os.path.join(tmp, "payload_prop.usda")
            pst = Usd.Stage.CreateNew(pay_usd)
            UsdGeom.Xform.Define(pst, "/Prop")
            UsdGeom.Sphere.Define(pst, "/Prop/Orb")
            pst.SetDefaultPrim(pst.GetPrimAtPath("/Prop"))
            pst.Save()

            graph = NodeGraph()
            sub_n = NodeRegistry.create("sublayer")
            sub_n.set_param_value("sublayers", [{"enable": True, "file_path": sub_usd, "position": "Top (Strongest)", "mute": True}])
            ref_n = NodeRegistry.create("reference")
            ref_n.set_param_value("file_path", pay_usd)
            ref_n.set_param_value("prim_path", "/World/PayProp")
            ref_n.set_param_value("reference_type", "Payload")
            pay_n = NodeRegistry.create("payload_manager")
            pay_n.set_param_value("action", "Unload All")
            xf_n = NodeRegistry.create("transform")
            xf_n.set_param_value("prim_path", "/World")
            xf_n.set_param_value("translate", [0.0, 2.0, 0.0])

            for n in (sub_n, ref_n, pay_n, xf_n):
                graph.add_node(n)
            self.assertTrue(graph.connect(sub_n.id, sub_n.outputs[0].name, ref_n.id, ref_n.inputs[0].name))
            self.assertTrue(graph.connect(ref_n.id, ref_n.outputs[0].name, pay_n.id, pay_n.inputs[0].name))
            self.assertTrue(graph.connect(pay_n.id, pay_n.outputs[0].name, xf_n.id, xf_n.inputs[0].name))

            stage = Evaluator(graph).evaluate_to_node(xf_n.id, 0.0)
            self.assertIsNotNone(stage)
            muted = stage.GetMutedLayers()
            self.assertTrue(any("sub_box.usda" in m.replace("\\", "/") for m in muted), f"Expected sublayer mute preserved, got {muted}")
            self.assertFalse(stage.GetPrimAtPath("/World/SubCube").IsValid())
            # LoadRules preserved downstream through TransformNode
            self.assertEqual(stage.GetLoadRules(), Usd.StageLoadRules.LoadNone())

    def test_p1_05_merge_timeshift_configure_layer_metadata(self):
        graph = NodeGraph()
        cfg = NodeRegistry.create("configure_layer")
        cfg.set_param_value("up_axis", "Z")
        cfg.set_param_value("meters_per_unit", 0.01)
        cfg.set_param_value("default_prim", "/World")
        cfg.set_param_value("time_codes_per_second", 48.0)
        cfg.set_param_value("frames_per_second", 48.0)
        cfg.set_param_value("start_time", 10.0)
        cfg.set_param_value("end_time", 120.0)

        cube = NodeRegistry.create("cube")
        cube.set_param_value("prim_path", "/World/Box")
        ts = NodeRegistry.create("time_shift")
        ts.set_param_value("mode", "Offset")
        ts.set_param_value("offset", 5.0)
        sphere = NodeRegistry.create("sphere")
        sphere.set_param_value("prim_path", "/World/Orb")
        mrg = NodeRegistry.create("merge")

        for n in (cfg, cube, ts, sphere, mrg):
            graph.add_node(n)
        self.assertTrue(graph.connect(cfg.id, cfg.outputs[0].name, cube.id, cube.inputs[0].name))
        self.assertTrue(graph.connect(cube.id, cube.outputs[0].name, ts.id, ts.inputs[0].name))
        self.assertTrue(graph.connect(ts.id, ts.outputs[0].name, mrg.id, mrg.inputs[0].name))
        self.assertTrue(graph.connect(sphere.id, sphere.outputs[0].name, mrg.id, mrg.inputs[0].name))

        stage = Evaluator(graph).evaluate_to_node(mrg.id, 0.0)
        self.assertIsNotNone(stage)
        self.assertEqual(UsdGeom.GetStageUpAxis(stage), UsdGeom.Tokens.z)
        self.assertAlmostEqual(UsdGeom.GetStageMetersPerUnit(stage), 0.01, places=5)
        self.assertEqual(stage.GetDefaultPrim().GetPath().pathString, "/World")
        self.assertAlmostEqual(stage.GetTimeCodesPerSecond(), 48.0, places=3)
        self.assertAlmostEqual(stage.GetFramesPerSecond(), 48.0, places=3)
        self.assertAlmostEqual(stage.GetStartTimeCode(), 10.0, places=3)
        self.assertAlmostEqual(stage.GetEndTimeCode(), 120.0, places=3)

    def test_p1_13_material_library_copy_paste_independent_network(self):
        graph = NodeGraph()
        ustack = QUndoStack()
        nv = NodeView(graph, undo_stack=ustack)
        mlib = NodeRegistry.create("material_library", name="mlib1")
        b = mlib.material_network.create_builder("materialx", name="TestMat")
        opbr = next(n for n in b.nodes.values() if "open_pbr" in n.sdr_id.lower())
        opbr.set_param_value("base_color", (0.2, 0.4, 0.8))
        graph.add_node(mlib)
        nv.node_scene.rebuild()

        item = nv.node_scene.node_items.get(mlib.id)
        self.assertIsNotNone(item)
        item.setSelected(True)
        nv.copy_selected()
        nv.paste_at(QPointF(240.0, 120.0))

        copies = [n for n in graph.nodes.values() if n.id != mlib.id and n.node_type == "material_library"]
        self.assertEqual(len(copies), 1)
        dup = copies[0]
        self.assertEqual(len(dup.material_network.builders), 1)
        dup_b = next(iter(dup.material_network.builders.values()))
        self.assertNotEqual(dup_b.id, b.id)
        dup_opbr = next(n for n in dup_b.nodes.values() if "open_pbr" in n.sdr_id.lower())
        self.assertEqual(tuple(dup_opbr.get_param_value("base_color")), (0.2, 0.4, 0.8))

        # Mutate clone and verify source stays untouched
        dup_opbr.set_param_value("base_color", (0.9, 0.1, 0.1))
        self.assertEqual(tuple(opbr.get_param_value("base_color")), (0.2, 0.4, 0.8))

    def test_p1_19_compiled_material_ir_cow(self):
        shared_ir = CompiledMaterialIR(
            base_color=(0.3, 0.5, 0.7),
            double_sided=False,
            opacity=0.8,
        )
        shared_ir.mtlx_param_map["p"] = {"value": 1.0}
        b1 = SimpleNamespace(material_ir=shared_ir, double_sided=True, opacity=0.25)
        b2 = SimpleNamespace(material_ir=shared_ir)

        ir1 = CompiledMaterialIR.from_batch(b1)
        ir2 = CompiledMaterialIR.from_batch(b2)
        self.assertIsNot(ir1, shared_ir)
        self.assertIsNot(ir2, shared_ir)
        ir1.mtlx_param_map["p"]["value"] = 9.0
        self.assertTrue(ir1.double_sided)
        self.assertAlmostEqual(ir1.opacity, 0.25, places=5)
        self.assertFalse(shared_ir.double_sided)
        self.assertAlmostEqual(shared_ir.opacity, 0.8, places=5)
        self.assertFalse(ir2.double_sided)
        self.assertAlmostEqual(ir2.opacity, 0.8, places=5)

    def test_keymap_ctrl_c_details_layers_and_material_network(self):
        from usd_composer.ui.material_network.panel import MaterialNetworkPanel
        from usd_composer.core.material_network import MaterialNetworkGraph

        # 1. HierarchyLinesTreeWidget handling int UserRole (Details) and Sdf.Layer UserRole (Layers)
        tw = HierarchyLinesTreeWidget()
        st = Usd.Stage.CreateInMemory()
        it_int = QTreeWidgetItem(["AttributeName", "42"])
        it_int.setData(0, Qt.UserRole, 123)
        tw.addTopLevelItem(it_int)
        it_int.setSelected(True)
        txt_int = tw.copy_selection_to_clipboard()
        self.assertTrue(isinstance(txt_int, str) and "AttributeName" in txt_int)

        tw.clearSelection()
        it_layer = QTreeWidgetItem(["root.usda"])
        it_layer.setData(0, Qt.UserRole, st.GetRootLayer())
        tw.addTopLevelItem(it_layer)
        it_layer.setSelected(True)
        txt_layer = tw.copy_selection_to_clipboard()
        self.assertTrue(isinstance(txt_layer, str) and len(txt_layer) > 0)

        # 2. MaterialNetworkView ShortcutOverride + Ctrl+C copies node cleanly
        net = MaterialNetworkGraph()
        b = net.create_builder("materialx", name="MatC")
        mlib = NodeRegistry.create("material_library")
        mlib.material_network = net
        panel = MaterialNetworkPanel()
        panel.scene.undo_stack = QUndoStack()
        panel.set_material_library(mlib)
        panel.dive_into(b.id)
        sh_view = panel.view
        items = [
            it for it in sh_view.scene().shader_items.values()
            if not it.shader_node.is_output_node
        ]
        self.assertTrue(len(items) > 0)
        sh_view.scene().clearSelection()
        items[0].setSelected(True)
        ov_evt = QKeyEvent(QEvent.ShortcutOverride, Qt.Key_C, Qt.ControlModifier)
        self.assertTrue(sh_view.event(ov_evt))
        sh_view.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_C, Qt.ControlModifier))
        cb = sh_view.scene()._CLIPBOARD
        self.assertTrue(bool(cb and cb.get("nodes")))
        panel.close()
        panel.deleteLater()

    def test_keymap_esc_local_cancel(self):
        from usd_composer.ui.parameters.expression_completer import ExpressionLineEdit

        # 1. NodeView ghost placement Esc local cancel
        graph = NodeGraph()
        nv = NodeView(graph, undo_stack=QUndoStack())
        nv._start_ghost_placement("cube", QPointF(0.0, 0.0))
        self.assertIsNotNone(nv._ghost_item)
        self.assertEqual(nv._ghost_node_type, "cube")
        esc_evt = QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
        nv.keyPressEvent(esc_evt)
        self.assertIsNone(nv._ghost_item)
        self.assertIsNone(nv._ghost_node_type)
        self.assertTrue(esc_evt.isAccepted())
        nv.close()
        nv.deleteLater()

        # 2. ExpressionLineEdit + ExpressionPopup Esc local close
        le = ExpressionLineEdit()
        le.show()
        popup = le.popup
        popup.addItem("$LASTPRIM")
        popup.show()
        self.app.processEvents()
        self.assertTrue(popup.isVisible())
        esc_pop = QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
        le.keyPressEvent(esc_pop)
        self.app.processEvents()
        self.assertTrue(esc_pop.isAccepted())
        self.assertFalse(popup.isVisible())
        le.close()
        le.deleteLater()

    def test_usdchecker_strict_representative_lop_export_pass(self):
        usdchecker = os.path.join(ROOT, "third_party", "OpenUSD-SDK", "bin", "usdchecker.exe")
        if not os.path.isfile(usdchecker):
            self.skipTest("usdchecker.exe not found")

        with tempfile.TemporaryDirectory() as tmp:
            tex_diff = os.path.join(tmp, "albedo.png")
            tex_norm = os.path.join(tmp, "normal.png")
            from PIL import Image
            import numpy as np

            Image.fromarray(np.full((8, 8, 3), 180, dtype=np.uint8), mode="RGB").save(tex_diff)
            Image.fromarray(np.full((8, 8, 3), [128, 128, 255], dtype=np.uint8), mode="RGB").save(tex_norm)

            g = NodeGraph()
            cube = NodeRegistry.create("cube")
            cube.set_param_value("prim_path", "/World/Geo/Box")
            sph = NodeRegistry.create("sphere")
            sph.set_param_value("prim_path", "/World/Geo/Orb")
            xf = NodeRegistry.create("transform")
            xf.set_param_value("prim_path", "/World/Geo/Box")
            xf.set_param_value("translate", [2.0, 0.0, 0.0])
            cam = NodeRegistry.create("camera")
            cam.set_param_value("prim_path", "/World/Cameras/MainCam")

            # All 7 UsdLux lights
            dl = NodeRegistry.create("distantlight")
            ptl = NodeRegistry.create("portallight")
            rl = NodeRegistry.create("rectlight")
            dkl = NodeRegistry.create("disklight")
            sl = NodeRegistry.create("spherelight")
            cl = NodeRegistry.create("cylinderlight")
            dom = NodeRegistry.create("domelight")

            mlib = NodeRegistry.create("material_library")
            mlib.set_param_value("mat_prefix", "/World/Materials")
            b_mtlx = mlib.material_network.create_builder("materialx", name="MtlxStrict")
            opbr = next(n for n in b_mtlx.nodes.values() if "open_pbr" in n.sdr_id.lower())
            opbr.set_param_value("base_color", (0.7, 0.3, 0.2))
            b_prev = mlib.material_network.create_builder("preview", name="PrevStrict")
            ps = next(n for n in b_prev.nodes.values() if "previewsurface" in n.sdr_id.lower())
            uvt = b_prev.add_node("preview:UsdUVTexture")
            self.assertIsNotNone(uvt)
            uvt.set_param_value("file", tex_norm)
            pvr = b_prev.add_node("preview:UsdPrimvarReader")
            self.assertIsNotNone(pvr)
            pvr.set_param_value("varname", "st")
            b_prev.connect(pvr.id, "result", uvt.id, "st")
            b_prev.connect(uvt.id, "rgb", ps.id, "normal")

            assign1 = NodeRegistry.create("assign_material")
            assign1.set_param_value("prim_path", "/World/Geo/Box")
            assign1.set_param_value("material_path", "/World/Materials/MtlxStrict")
            assign2 = NodeRegistry.create("assign_material")
            assign2.set_param_value("prim_path", "/World/Geo/Orb")
            assign2.set_param_value("material_path", "/World/Materials/PrevStrict")

            col = NodeRegistry.create("collection")
            col.set_param_value("prim_path", "/World/Collections")
            col.set_param_value(
                "collections",
                [
                    {
                        "enabled": True,
                        "collection_name": "hero_geo",
                        "primitives": "/World/Geo/*",
                        "expansion_rule": "expandPrims",
                        "use_path_expression": False,
                        "add_exclusions": False,
                        "exclude_primitives": "",
                    }
                ],
            )
            cfg_p = NodeRegistry.create("configure_primitive")
            cfg_p.set_param_value("prim_path", "/World/Geo/Box")
            cfg_p.set_param_value("purpose", "Render")

            inst = NodeRegistry.create("instancer")
            inst.set_param_value("prim_path", "/World/Scatter")
            inst.set_param_value("prototype_paths", "/World/Geo/Box")
            inst.set_param_value("count_x", 2)
            inst.set_param_value("count_z", 2)

            chain = [cube, sph, xf, cam, dl, ptl, rl, dkl, sl, cl, dom, mlib, assign1, assign2, col, cfg_p, inst]
            for n in chain:
                self.assertIsNotNone(n)
                g.add_node(n)
            # Wire cube+sph through merge, then sequential chain
            mrg = NodeRegistry.create("merge")
            g.add_node(mrg)
            self.assertTrue(g.connect(cube.id, cube.outputs[0].name, mrg.id, mrg.inputs[0].name))
            self.assertTrue(g.connect(sph.id, sph.outputs[0].name, mrg.id, mrg.inputs[0].name))
            prev = mrg
            for nxt in chain[2:]:
                self.assertTrue(g.connect(prev.id, prev.outputs[0].name, nxt.id, nxt.inputs[0].name))
                prev = nxt

            out_usda = os.path.join(tmp, "representative_strict.usda")
            rop = NodeRegistry.create("rop_usd")
            rop.set_param_value("output_file", out_usda)
            rop.set_param_value("mode", "Flattened Stage")
            g.add_node(rop)
            self.assertTrue(g.connect(prev.id, prev.outputs[0].name, rop.id, rop.inputs[0].name))

            stage = Evaluator(g).evaluate_to_node(rop.id, 0.0)
            self.assertIsNotNone(stage)
            ok, msg = rop.export_to_disk(stage)
            self.assertTrue(ok, f"RopUsdNode export failed: {msg}")

            env = dict(os.environ)
            sdk_bin = os.path.join(ROOT, "third_party", "OpenUSD-SDK", "bin")
            sdk_lib = os.path.join(ROOT, "third_party", "OpenUSD-SDK", "lib")
            py_dir = os.path.join(ROOT, "runtime", "python")
            filtered_path = os.pathsep.join(
                p for p in env.get("PATH", "").split(os.pathsep)
                if p and "houdini" not in p.lower() and "side effects" not in p.lower()
            )
            env["PATH"] = os.pathsep.join([sdk_bin, sdk_lib, py_dir, filtered_path])
            env["PYTHONNOUSERSITE"] = "1"
            env["PYTHONPATH"] = ""
            env["OCIO"] = ""
            proc = subprocess.run(
                [usdchecker, "--strict", "-v", out_usda],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"usdchecker --strict failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )


if __name__ == "__main__":
    unittest.main()
