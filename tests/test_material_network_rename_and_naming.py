"""Tests for Material Network rename crash fix (0xC0000005 UAF), LOP naming parity,
clone parameter preservation, ParameterPanel Undo/Redo, and defensive deserialization.
"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from pxr import Usd

from usd_composer.core.material_network import (
    MaterialBuilder,
    MaterialNetworkGraph,
    _unique_name_in,
    sanitize_usd_identifier,
)
from usd_composer.core.material_usd_author import author_material_network
import usd_composer.nodes  # noqa: F401
from usd_composer.nodes.base import NodeRegistry
from usd_composer.renderer.mtlx_serializer import usdshade_to_mtlx_xml
from usd_composer.ui.material_network.scene import MaterialNetworkScene


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    return app


def _clean_subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONPATH"] = ""
    env["OCIO"] = ""
    parts = [p for p in env.get("PATH", "").split(os.pathsep) if p and "Houdini" not in p and "Side Effects" not in p]
    env["PATH"] = os.pathsep.join(parts)
    return env


class TestMaterialNetworkRenameAndNaming(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = _get_app()

    def test_unified_lop_parity_auto_increment_and_digit_endings(self) -> None:
        net = MaterialNetworkGraph()
        b1 = net.create_builder("materialx")
        b2 = net.create_builder("materialx")
        self.assertEqual(b1.name, "mtlx_material1")
        self.assertEqual(b2.name, "mtlx_material2")
        self.assertEqual(net._unique_builder_name("mtlx_material1"), "mtlx_material3")
        self.assertEqual(net._unique_builder_name("custom mat!"), "custom_mat")

        # Empty starter builder for isolated node-naming checks
        empty_b = net.create_builder("materialx", name="empty_test", with_starter_nodes=False)

        opbr1 = empty_b.add_node("mtlx:open_pbr_surface")
        opbr2 = empty_b.add_node("mtlx:open_pbr_surface")
        self.assertIsNotNone(opbr1)
        self.assertIsNotNone(opbr2)
        self.assertEqual(opbr1.name, "open_pbr_surface1")
        self.assertEqual(opbr2.name, "open_pbr_surface2")

        # Digit-ending families must append _1, _2 and NEVER become separate4 / combine4
        sep1 = empty_b.add_node("mtlx:separate3")
        sep2 = empty_b.add_node("mtlx:separate3")
        self.assertEqual(sep1.name, "separate3_1")
        self.assertEqual(sep2.name, "separate3_2")

        comb1 = empty_b.add_node("mtlx:combine3")
        comb2 = empty_b.add_node("mtlx:combine3")
        self.assertEqual(comb1.name, "combine3_1")
        self.assertEqual(comb2.name, "combine3_2")

        # Explicit "separate3" collision still keeps "separate3" stem intact (separate3_1, separate3_2 already exist)
        exp_a = empty_b.add_node("mtlx:separate3", name="separate3")
        exp_b = empty_b.add_node("mtlx:separate3", name="separate3")
        self.assertEqual(exp_a.name, "separate3")
        self.assertEqual(exp_b.name, "separate3_3")
        self.assertEqual(_unique_name_in({"separate3", "separate3_1"}, "separate3"), "separate3_2")

    def test_from_dict_and_usd_author_defensive_sanitization(self) -> None:
        raw_dict = {
            "builders": [
                {
                    "id": "b1",
                    "name": "123 bad name!",
                    "builder_type": "materialx",
                    "position": [0.0, 0.0],
                    "nodes": [
                        {"id": "n1", "name": "1 bad!", "spec_id": "mtlx:open_pbr_surface", "kit": "materialx"},
                        {"id": "n2", "name": "1 bad!", "spec_id": "mtlx:unifiednoise3d", "kit": "materialx"},
                        {"id": "n3", "name": "separate3", "spec_id": "mtlx:separate3", "kit": "materialx"},
                        {"id": "n4", "name": "separate3", "spec_id": "mtlx:separate3", "kit": "materialx"},
                    ],
                    "connections": [],
                },
                {
                    "id": "b2",
                    "name": "123 bad name!",
                    "builder_type": "materialx",
                    "position": [100.0, 0.0],
                    "nodes": [],
                    "connections": [],
                },
            ]
        }
        net = MaterialNetworkGraph.from_dict(raw_dict)
        b_list = list(net.builders.values())
        self.assertEqual(len(b_list), 2)
        self.assertNotEqual(b_list[0].name, b_list[1].name)
        self.assertEqual(b_list[0].name, "_123_bad_name")
        self.assertEqual(b_list[1].name, "_123_bad_name_1")

        b1_names = [n.name for n in b_list[0].nodes.values()]
        self.assertEqual(len(set(b1_names)), len(b1_names))
        self.assertIn("separate3_1", b1_names)
        self.assertNotIn("separate4", b1_names)

        # Force duplicate raw names directly and confirm USD authoring deduplicates children safely
        stage = Usd.Stage.CreateInMemory()
        b_dup = net.create_builder("materialx", name="safe_mat", with_starter_nodes=True)
        c1 = b_dup.add_node("mtlx:constant", name="const_a", signature="float")
        c2 = b_dup.add_node("mtlx:constant", name="const_b", signature="float")
        c2.name = "const_a"  # Simulate corrupted duplicate
        author_material_network(stage, "/World/materials", net)
        mat_prim = stage.GetPrimAtPath("/World/materials/safe_mat")
        self.assertTrue(mat_prim.IsValid())
        children = {p.GetName() for p in mat_prim.GetChildren()}
        self.assertIn("const_a", children)
        self.assertIn("const_a_1", children)

    def test_clone_paste_preserves_builder_names_and_shader_params(self) -> None:
        lib = NodeRegistry.create("material_library", name="matlib_clone")
        b = lib.material_network.create_builder("materialx", name="hero_mat", with_starter_nodes=True)
        noise = b.add_node("mtlx:unifiednoise3d", name="noise_a", signature="float", position=(-200.0, 0.0))
        self.assertIsNotNone(noise)
        noise.set_param_value("freq", [7.0, 8.0, 9.0])
        noise.set_param_value("octaves", 5)

        sc = MaterialNetworkScene()
        # Level 1 clone / paste / duplicate (previously crashed with AttributeError: _unique_builder_name)
        sc.set_context(lib, None)
        sc.builder_items[b.id].setSelected(True)
        sc.duplicate_selected()
        self.assertEqual(len(lib.material_network.builders), 2)
        b_names = sorted(x.name for x in lib.material_network.builders.values())
        self.assertEqual(b_names, ["hero_mat", "hero_mat_1"])

        # Alt+Drag Level 1 builder
        sc.clearSelection()
        sc.builder_items[b.id].setSelected(True)
        alt_ids = sc.clone_selected_in_place_for_alt_drag()
        self.assertEqual(len(alt_ids), 1)
        self.assertEqual(len(lib.material_network.builders), 3)

        # Level 2 clone / paste / Alt+Drag (previously wiped params because of "parameters" vs "params")
        sc.set_context(lib, b.id)
        sc.shader_items[noise.id].setSelected(True)
        sc.duplicate_selected()
        cloned_noises = [n for n in b.nodes.values() if n.id != noise.id and n.spec_id == "mtlx:unifiednoise3d"]
        self.assertEqual(len(cloned_noises), 1)
        cloned = cloned_noises[0]
        self.assertEqual(cloned.name, "noise_a_1")
        self.assertEqual(list(cloned.get_param_value("freq")), [7.0, 8.0, 9.0])
        self.assertEqual(int(cloned.get_param_value("octaves")), 5)

        sc.clearSelection()
        sc.shader_items[noise.id].setSelected(True)
        alt_nids = sc.clone_selected_in_place_for_alt_drag()
        self.assertEqual(len(alt_nids), 1)
        alt_noise = b.nodes[alt_nids[0]]
        self.assertEqual(list(alt_noise.get_param_value("freq")), [7.0, 8.0, 9.0])

    def test_inline_and_parameter_panel_rename_in_isolated_faulthandler_subprocess(self) -> None:
        script = r"""
import os, sys, gc
sys.path.insert(0, os.getcwd())
import shiboken6
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest
from pxr import Usd

import usd_composer.nodes  # noqa: F401
from usd_composer.nodes.base import NodeRegistry
from usd_composer.renderer.mtlx_serializer import usdshade_to_mtlx_xml
from usd_composer.ui.main_window import ComposerMainWindow

app = QApplication.instance() or QApplication([])
win = ComposerMainWindow()
win.show()
lib = NodeRegistry.create("material_library", name="matlib1")
b = lib.material_network.create_builder("materialx", name="brick_mat", with_starter_nodes=True)
noise = b.add_node("mtlx:unifiednoise3d", name="noiseA", signature="float", position=(-200.0, 0.0))
sep = b.add_node("mtlx:separate3", position=(-50.0, 0.0))
assert sep.name == "separate3_1", sep.name
surf = next(n for n in b.nodes.values() if n.spec_id == "mtlx:open_pbr_surface")
b.connect(noise.id, "out", surf.id, "base_weight")

win.graph.add_node(lib)
ne = win.workspace.get_instances_by_type("node_editor")[0].widget
pp = win.workspace.get_instances_by_type("parameters")[0].widget
ne.dive_into_stage_node(lib)
app.processEvents()
mnet = ne.material_panel
sc = mnet.scene

# 1. Level 1 Builder Inline Rename via Return (must NOT segfault 0xC0000005!)
b_item = sc.builder_items[b.id]
b_item.setSelected(True)
app.processEvents()
assert pp.current_node is b
mnet.view.setFocus()
b_item.begin_rename()
b_item.title_item.setPlainText("renamed brick")
QTest.keyClick(mnet.view.viewport(), Qt.Key_Return)
app.processEvents()
app.processEvents()

assert b.name == "renamed_brick", f"expected renamed_brick, got {b.name}"
assert sc.active_builder_id is None
assert b.id in sc.builder_items and sc.builder_items[b.id].isSelected(), "selection lost after Level 1 inline rename"
assert pp.name_edit.text() == "renamed_brick", f"ParameterPanel out of sync: {pp.name_edit.text()}"

# Escape cancel on Level 1 must NOT commit or push undo
undo_cnt_before_esc = win.undo_stack.count()
sc.builder_items[b.id].begin_rename()
sc.builder_items[b.id].title_item.setPlainText("should_cancel_l1")
QTest.keyClick(mnet.view.viewport(), Qt.Key_Escape)
app.processEvents()
assert b.name == "renamed_brick", f"Escape committed rename: {b.name}"
assert win.undo_stack.count() == undo_cnt_before_esc

# Level 1 Undo / Redo
win.undo_stack.undo()
app.processEvents()
assert b.name == "brick_mat", f"Level 1 undo failed: {b.name}"
assert pp.name_edit.text() == "brick_mat"
win.undo_stack.redo()
app.processEvents()
assert b.name == "renamed_brick", f"Level 1 redo failed: {b.name}"
assert pp.name_edit.text() == "renamed_brick"

# 2. Level 1 ParameterPanel Rename + Undo/Redo + Breadcrumb sync
pp.name_edit.setText("panel hero 01")
pp._on_name_edited()
app.processEvents()
assert b.name == "panel_hero_01", b.name
assert sc.builder_items[b.id].isSelected()
assert sc.builder_items[b.id].title_item.toPlainText() == "panel_hero_01"
win.undo_stack.undo()
app.processEvents()
assert b.name == "renamed_brick", f"Panel L1 undo failed: {b.name}"
assert pp.name_edit.text() == "renamed_brick"
win.undo_stack.redo()
app.processEvents()
assert b.name == "panel_hero_01", f"Panel L1 redo failed: {b.name}"

# 3. Dive into Level 2 ShaderNodeInstance (same signal path as double-clicking a builder)
sc.request_dive(b.id)
app.processEvents()
assert ne.btn_builder_crumb.isVisible() and ne.btn_builder_crumb.text() == "panel_hero_01"
assert "panel_hero_01" in mnet.lbl_builder_crumb.text()

s_item = sc.shader_items[noise.id]
s_item.setSelected(True)
app.processEvents()
assert pp.current_node is noise

# Level 2 Inline Rename via Return
mnet.view.setFocus()
s_item.begin_rename()
s_item.title_item.setPlainText("hero noise 1")
QTest.keyClick(mnet.view.viewport(), Qt.Key_Return)
app.processEvents()
app.processEvents()

assert noise.name == "hero_noise_1", f"expected hero_noise_1, got {noise.name}"
assert noise.id in sc.shader_items and sc.shader_items[noise.id].isSelected()
assert pp.name_edit.text() == "hero_noise_1", f"Panel L2 name_edit mismatch: {pp.name_edit.text()}"

# Check driven input tooltip still works and Mtlx serializer tracks N__p cleanly
surf_item = sc.shader_items[surf.id]
sc.clearSelection()
surf_item.setSelected(True)
app.processEvents()
assert pp.param_widgets["base_weight"].isEnabled() is False
assert "hero_noise_1" in pp.param_widgets["base_weight"].toolTip()

# Stage cook + Mtlx XML interfacename check
stage = win.evaluator.evaluate_to_node(lib.id)
assert stage is not None
mat_prim = stage.GetPrimAtPath("/World/materials/panel_hero_01")
ser = usdshade_to_mtlx_xml(mat_prim)
assert ser is not None
assert "hero_noise_1__freq" in ser.param_map, list(ser.param_map.keys())

# Escape cancel on Level 2
sc.clearSelection()
sc.shader_items[noise.id].setSelected(True)
app.processEvents()
undo_cnt_l2_esc = win.undo_stack.count()
sc.shader_items[noise.id].begin_rename()
sc.shader_items[noise.id].title_item.setPlainText("cancel_noise")
QTest.keyClick(mnet.view.viewport(), Qt.Key_Escape)
app.processEvents()
assert noise.name == "hero_noise_1"
assert win.undo_stack.count() == undo_cnt_l2_esc

# Level 2 ParameterPanel Rename + duplicate collision + Undo/Redo
pp.name_edit.setText("separate3_1")  # collides with sep -> must auto-increment to separate3_2!
pp._on_name_edited()
app.processEvents()
assert noise.name == "separate3_2", f"expected separate3_2, got {noise.name}"
assert pp.name_edit.text() == "separate3_2"
assert sc.shader_items[noise.id].title_item.toPlainText() == "separate3_2"
win.undo_stack.undo()
app.processEvents()
assert noise.name == "hero_noise_1", f"Panel L2 undo failed: {noise.name}"
win.undo_stack.redo()
app.processEvents()
assert noise.name == "separate3_2", f"Panel L2 redo failed: {noise.name}"

win._skip_close_save_prompt = True
win.undo_stack.setClean()
win.hide()
win.close()
print("ISOLATED_RENAME_OK")
"""
        proc = subprocess.run(
            [sys.executable, "-s", "-B", "-X", "faulthandler", "-c", script],
            cwd=os.getcwd(),
            env=_clean_subprocess_env(),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Subprocess failed rc={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("ISOLATED_RENAME_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
