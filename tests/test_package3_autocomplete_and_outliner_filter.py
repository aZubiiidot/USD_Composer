"""
Package 3 tests: Expression/PrimPattern Autocomplete (#4) and Scene Graph Tree Filter Indicator & Reset (#9).
"""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from unittest.mock import patch

from pxr import Usd, UsdGeom
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLineEdit, QWidget

from usd_composer.core.evaluator import Evaluator
from usd_composer.core.graph import NodeGraph
from usd_composer.core.preferences import PreferencesManager
from usd_composer.nodes.primitive.primitive import PrimitiveNode
from usd_composer.ui.parameters.expression_completer import (
    DEFAULT_COMPLETION_LIMIT,
    ExpressionLineEdit,
    ExpressionPopup,
    compute_pattern_completions,
    get_child_prim_completions,
    populate_autocomplete_popup,
)
from usd_composer.ui.parameters.widget_factory import CodeEditorWidget, FilePickerWidget, HoudiniNumericEdit
from usd_composer.ui.scene_graph.outliner_tree import SceneGraphTree


_TMP_PREFS_DIR = None
_PREV_PREFS_ENV = None


def setUpModule():
    global _TMP_PREFS_DIR, _PREV_PREFS_ENV
    _PREV_PREFS_ENV = os.environ.get("USD_COMPOSER_PREFS_PATH")
    _TMP_PREFS_DIR = tempfile.TemporaryDirectory()
    os.environ["USD_COMPOSER_PREFS_PATH"] = os.path.join(_TMP_PREFS_DIR.name, "prefs.json")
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


def _build_5000_prim_stage() -> Usd.Stage:
    """Create a 5,000+ prim stage: 50 groups x 100 children + 120 siblings under /Wide."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    for g in range(50):
        g_path = f"/World/Group_{g:02d}"
        UsdGeom.Xform.Define(stage, g_path)
        for c in range(100):
            UsdGeom.Cube.Define(stage, f"{g_path}/Child_{c:02d}")
    UsdGeom.Xform.Define(stage, "/Wide")
    for w in range(120):
        UsdGeom.Mesh.Define(stage, f"/Wide/Item_{w:03d}")
    return stage


class _MockStageNode:
    def __init__(self, stage: Usd.Stage, name: str = "NODE", prim_path: str = ""):
        self._stage = stage
        self.name = name
        self.graph = None
        self._prim_path = prim_path

    def get_incoming_stage(self) -> Usd.Stage:
        return self._stage

    def get_param_value(self, key: str):
        if key == "prim_path":
            return self._prim_path
        return None


class TestPackage3AutocompleteAndOutlinerFilter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def tearDown(self):
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self.app.processEvents()

    def test_popup_flags_stay_visible_on_focused_typing_and_chained_percent_type(self):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(stage, "/World")
        UsdGeom.Mesh.Define(stage, "/World/Hero")
        node = _MockStageNode(stage, name="MYNODE", prim_path="/World/Hero")

        host = QWidget()
        layout = QHBoxLayout(host)
        edit = ExpressionLineEdit("", node=node, parent=host)
        sibling = QLineEdit(host)
        layout.addWidget(edit)
        layout.addWidget(sibling)
        host.show()
        edit.setFocus()
        self.app.processEvents()

        try:
            # Verify non-focus-stealing window flags (ToolTip, not Qt.Popup modal popup)
            flags = edit.popup.windowFlags()
            self.assertEqual(flags & Qt.WindowType_Mask, Qt.ToolTip)
            self.assertNotEqual(flags & Qt.WindowType_Mask, Qt.Popup)
            self.assertTrue(bool(flags & Qt.WindowDoesNotAcceptFocus))

            focus_out_reasons = []
            orig_focus_out = edit.focusOutEvent

            def _spy_focus_out(ev):
                focus_out_reasons.append(ev.reason())
                return orig_focus_out(ev)

            edit.focusOutEvent = _spy_focus_out

            # Typing '$' keeps focused editor active (zero FocusOut events) and popup visible
            QTest.keyClicks(edit, "$")
            self.app.processEvents()
            self.assertTrue(edit.popup.isVisible())
            self.assertTrue(edit.hasFocus())
            self.assertEqual(focus_out_reasons, [])

            # Tab key accepts completion cleanly instead of changing widget focus
            QTest.keyClick(edit, Qt.Key_Tab)
            self.app.processEvents()
            self.assertEqual(edit.text(), "$OS")
            self.assertTrue(edit.hasFocus())

            # Braced ${...} completion
            edit.setText("")
            edit.setCursorPosition(0)
            QTest.keyClicks(edit, "${L")
            self.app.processEvents()
            self.assertTrue(edit.popup.isVisible())
            QTest.keyClick(edit, Qt.Key_Return)
            self.app.processEvents()
            self.assertEqual(edit.text(), "${LASTPRIM}")

            # Chained '%' -> click '%type:' -> popup MUST remain visible with concrete types
            edit.setText("")
            edit.setCursorPosition(0)
            QTest.keyClicks(edit, "%")
            self.app.processEvents()
            self.assertTrue(edit.popup.isVisible())

            type_row = -1
            for r in range(edit.popup.count()):
                if edit.popup.item(r).data(ExpressionPopup._ROLE_TOKEN) == "%type:":
                    type_row = r
                    break
            self.assertGreaterEqual(type_row, 0)
            edit.popup._on_item_clicked(edit.popup.item(type_row))
            self.app.processEvents()
            self.assertEqual(edit.text(), "%type:")
            self.assertTrue(edit.popup.isVisible())
            chained_tokens = [
                edit.popup.item(r).data(ExpressionPopup._ROLE_TOKEN)
                for r in range(edit.popup.count())
            ]
            self.assertIn("Mesh", chained_tokens)

            # Confirm 'Mesh' -> produces '%type:Mesh'
            mesh_row = chained_tokens.index("Mesh")
            edit.popup._on_item_clicked(edit.popup.item(mesh_row))
            self.app.processEvents()
            self.assertEqual(edit.text(), "%type:Mesh")
            self.assertFalse(edit.popup.isVisible())

            # '@' includes context prim property names (e.g. 'points' on /World/Hero Mesh)
            edit.setText("")
            edit.setCursorPosition(0)
            QTest.keyClicks(edit, "@poi")
            self.app.processEvents()
            self.assertTrue(edit.popup.isVisible())
            at_tokens = [
                edit.popup.item(r).data(ExpressionPopup._ROLE_TOKEN)
                for r in range(edit.popup.count())
            ]
            self.assertIn("@points", at_tokens)

            # Pressing Esc closes popup cleanly
            QTest.keyClick(edit, Qt.Key_Escape)
            self.app.processEvents()
            self.assertFalse(edit.popup.isVisible())

            # Genuine focus loss to sibling widget closes an open popup cleanly
            edit.setText("")
            QTest.keyClicks(edit, "$")
            self.app.processEvents()
            self.assertTrue(edit.popup.isVisible())
            sibling.setFocus()
            self.app.processEvents()
            self.assertFalse(edit.popup.isVisible())

            # Clicking directly on sibling closes open popup cleanly via global filter
            edit.setFocus()
            edit.setText("")
            self.app.processEvents()
            QTest.keyClicks(edit, "$")
            self.app.processEvents()
            self.assertTrue(edit.popup.isVisible())
            QTest.mouseClick(sibling, Qt.LeftButton)
            self.app.processEvents()
            self.assertFalse(edit.popup.isVisible())

            # Single-fire check: typing one character calls _perform_autocomplete once (no duplicate fire)
            edit.setFocus()
            edit.setText("")
            call_count = 0
            orig_perf = edit._perform_autocomplete

            def _spy_perf():
                nonlocal call_count
                call_count += 1
                return orig_perf()

            edit._perform_autocomplete = _spy_perf
            try:
                QTest.keyClicks(edit, "$")
                self.app.processEvents()
                self.assertEqual(call_count, 1)
            finally:
                edit._perform_autocomplete = orig_perf
        finally:
            host.close()
            host.deleteLater()

    def test_code_editor_tab_accept_and_escape_close(self):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(stage, "/World")
        UsdGeom.Cube.Define(stage, "/World/Box")
        node = _MockStageNode(stage, name="CODE")
        host = QWidget()
        layout = QHBoxLayout(host)
        code = CodeEditorWidget("", node=node, parent=host)
        sibling = QLineEdit(host)
        layout.addWidget(code)
        layout.addWidget(sibling)
        host.show()
        code.setFocus()
        self.app.processEvents()

        try:
            QTest.keyClicks(code, "$O")
            self.app.processEvents()
            self.assertIsNotNone(code._popup)
            self.assertTrue(code._popup.isVisible())
            QTest.keyClick(code, Qt.Key_Tab)
            self.app.processEvents()
            self.assertEqual(code.toPlainText(), "$OS")
            self.assertTrue(code.hasFocus())
        finally:
            host.close()
            host.deleteLater()

    def test_houdini_numeric_edit_accepts_dollar_via_tab_and_enter(self):
        stage = Usd.Stage.CreateInMemory()
        node = _MockStageNode(stage, name="NUMNODE")
        host = QWidget()
        layout = QHBoxLayout(host)
        num = HoudiniNumericEdit("1.0", node=node, parent=host)
        sibling = QLineEdit(host)
        layout.addWidget(num)
        layout.addWidget(sibling)
        host.show()
        num.setFocus()
        self.app.processEvents()

        try:
            num.setText("")
            QTest.keyClicks(num, "$O")
            self.app.processEvents()
            self.assertIsNotNone(num._popup)
            self.assertTrue(num._popup.isVisible())

            QTest.keyClick(num, Qt.Key_Tab)
            self.app.processEvents()
            self.assertEqual(num.text(), "$OS")
            self.assertTrue(num.hasFocus())

            # Reset and verify Enter confirmation too
            num.setText("")
            QTest.keyClicks(num, "$L")
            self.app.processEvents()
            self.assertTrue(num._popup.isVisible())
            QTest.keyClick(num, Qt.Key_Return)
            self.app.processEvents()
            self.assertEqual(num.text(), "$LASTPRIM")
        finally:
            host.close()
            host.deleteLater()

    def test_5000_prim_stage_hierarchical_slash_never_calls_traverse_all(self):
        stage = _build_5000_prim_stage()
        node = _MockStageNode(stage)
        edit = ExpressionLineEdit("", node=node)
        edit.show()
        edit.setFocus()
        self.app.processEvents()

        def _forbid_traverse_all(*_args, **_kwargs):
            raise AssertionError("stage.TraverseAll() must NOT be called during autocomplete!")

        try:
            with patch.object(Usd.Stage, "TraverseAll", side_effect=_forbid_traverse_all):
                t0 = time.perf_counter()
                edit.setText("")
                QTest.keyClicks(edit, "/")
                self.app.processEvents()
                elapsed_root_ms = (time.perf_counter() - t0) * 1000.0

                self.assertTrue(edit.popup.isVisible())
                root_tokens = [
                    edit.popup.item(r).data(ExpressionPopup._ROLE_TOKEN)
                    for r in range(edit.popup.count())
                ]
                self.assertEqual(set(root_tokens), {"/Wide", "/World"})
                self.assertLess(elapsed_root_ms, 50.0)

                # Drill down to /World/ -> 50 direct groups only, < 50 ms, visual trailing '/' indicator
                t1 = time.perf_counter()
                edit.setText("/World")
                edit.setCursorPosition(len("/World"))
                QTest.keyClicks(edit, "/")
                self.app.processEvents()
                elapsed_world_ms = (time.perf_counter() - t1) * 1000.0

                self.assertTrue(edit.popup.isVisible())
                self.assertEqual(edit.popup.count(), 50)
                self.assertTrue(edit.popup.item(0).text().endswith("/"))
                self.assertLess(elapsed_world_ms, 50.0)

                # Overflow cap at 80 + 1 non-selectable overflow notice row on 120 siblings
                t2 = time.perf_counter()
                res_wide = get_child_prim_completions(stage, "/Wide/", limit=DEFAULT_COMPLETION_LIMIT)
                self.assertIsNotNone(res_wide)
                self.assertEqual(len(res_wide[1]), 80)
                self.assertEqual(res_wide[2], 40)

                edit.setText("/Wide")
                edit.setCursorPosition(len("/Wide"))
                QTest.keyClicks(edit, "/")
                self.app.processEvents()
                elapsed_wide_ms = (time.perf_counter() - t2) * 1000.0

                self.assertTrue(edit.popup.isVisible())
                self.assertEqual(edit.popup.count(), 81)
                overflow_item = edit.popup.item(80)
                self.assertIn("+40 more", overflow_item.text())
                self.assertFalse(bool(overflow_item.flags() & Qt.ItemIsSelectable))
                self.assertLess(elapsed_wide_ms, 50.0)

                # %type: metadata lookup also avoids TraverseAll and uses capped PrimRange + cache
                res_pct_type = compute_pattern_completions("%type:", stage, eval_version=1)
                self.assertIsNotNone(res_pct_type)
                self.assertIn(("Cube", "Cube"), res_pct_type[1])
                self.assertIn(("Mesh", "Mesh"), res_pct_type[1])
        finally:
            edit.close()
            edit.deleteLater()

    def test_file_picker_suppresses_slash_prim_paths_but_keeps_dollar(self):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(stage, "/World/Asset")
        node = _MockStageNode(stage)

        picker = FilePickerWidget(default_val="")
        picker.set_node_context(node, None)
        picker.show()
        picker.line_edit.setFocus()
        self.app.processEvents()

        try:
            self.assertFalse(picker.line_edit.allow_prim_paths)

            QTest.keyClicks(picker.line_edit, "/Wor")
            self.app.processEvents()
            self.assertTrue(picker._popup_is_visible() if hasattr(picker, "_popup_is_visible") else (picker.line_edit._popup is None or not picker.line_edit._popup.isVisible()))

            picker.line_edit.setText("")
            picker.line_edit.setCursorPosition(0)
            QTest.keyClicks(picker.line_edit, "$")
            self.app.processEvents()
            self.assertIsNotNone(picker.line_edit._popup)
            self.assertTrue(picker.line_edit._popup.isVisible())
        finally:
            picker.close()
            picker.deleteLater()

    def test_scene_graph_tree_filter_status_bar_counts_stage_switch_and_reset(self):
        stage_a = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(stage_a, "/World")
        Usd.ModelAPI(stage_a.GetPrimAtPath("/World")).SetKind("group")
        p_mesh = UsdGeom.Mesh.Define(stage_a, "/World/HeroMesh").GetPrim()
        Usd.ModelAPI(p_mesh).SetKind("component")
        UsdGeom.Sphere.Define(stage_a, "/World/Ball")

        stage_b = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(stage_b, "/Root")
        p_comp_b = UsdGeom.Mesh.Define(stage_b, "/Root/PropB").GetPrim()
        Usd.ModelAPI(p_comp_b).SetKind("component")

        tree = SceneGraphTree()
        tree.show()
        self.app.processEvents()

        try:
            self.assertTrue(tree.search_edit.isClearButtonEnabled())
            self.assertFalse(tree.filter_status_bar.isVisible())
            self.assertFalse(tree.btn_reset_filter.isEnabled())

            tree.set_stage(stage_a)
            self.app.processEvents()
            self.assertFalse(tree.filter_status_bar.isVisible())

            # Filter by Type=Mesh -> /World + /World/HeroMesh shown (2), /World/Ball hidden (1)
            tree.type_filter_combo.setCurrentText("Mesh")
            self.app.processEvents()
            self.assertTrue(tree.filter_status_bar.isVisible())
            self.assertTrue(tree.btn_reset_filter.isEnabled())
            status = tree.filter_status_label.text()
            self.assertIn("2 shown / 1 hidden", status)
            self.assertIn("Type: Mesh", status)
            self.assertIn("#e57e25", tree.type_filter_combo.styleSheet())

            # Stage switch preserves filter warning banner and recomputes counts for stage_b
            tree.set_stage(stage_b)
            self.app.processEvents()
            self.assertTrue(tree.filter_status_bar.isVisible())
            self.assertIn("2 shown / 0 hidden", tree.filter_status_label.text())

            # Switching to None while filter still active updates warning to 0 shown / 0 hidden
            tree.set_stage(None)
            self.app.processEvents()
            self.assertTrue(tree.filter_status_bar.isVisible())
            self.assertIn("0 shown / 0 hidden", tree.filter_status_label.text())

            # Restore stage_a, test Kind + Search combined, then Reset via button click
            tree.set_stage(stage_a)
            tree.kind_filter_combo.setCurrentText("component")
            tree.search_edit.setText("Hero")
            self.app.processEvents()
            status2 = tree.filter_status_label.text()
            self.assertIn("Kind: component", status2)
            self.assertIn("Type: Mesh", status2)
            self.assertIn("Search: 'Hero'", status2)

            QTest.mouseClick(tree.btn_status_reset_filter, Qt.LeftButton)
            self.app.processEvents()
            self.assertEqual(tree.kind_filter_combo.currentText(), "All")
            self.assertEqual(tree.type_filter_combo.currentText(), "All Types")
            self.assertEqual(tree.search_edit.text(), "")
            self.assertFalse(tree.filter_status_bar.isVisible())
            self.assertFalse(tree.btn_reset_filter.isEnabled())
            self.assertEqual(tree.type_filter_combo.styleSheet(), "")
            self.assertFalse(tree._prim_items_map["/World/Ball"].isHidden())

            # Verify paged __show_more__ accounting
            big_stage = Usd.Stage.CreateInMemory()
            UsdGeom.Xform.Define(big_stage, "/Looks")
            for i in range(1100):
                UsdGeom.Scope.Define(big_stage, f"/Looks/Item_{i:04d}")
            tree.set_stage(big_stage)
            tree.search_edit.setText("Item_1099")
            self.app.processEvents()
            self.assertTrue(tree.filter_status_bar.isVisible())
            # 1101 total real prims (/Looks + 1100 items): 2 shown (/Looks + Item_1099), 1099 hidden
            self.assertIn("2 shown / 1099 hidden", tree.filter_status_label.text())
            tree.reset_filters()
            self.app.processEvents()
            self.assertFalse(tree.filter_status_bar.isVisible())
        finally:
            tree.close()
            tree.deleteLater()


if __name__ == "__main__":
    unittest.main()
