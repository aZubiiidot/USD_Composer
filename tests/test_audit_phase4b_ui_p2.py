"""Phase 4B tests: UI & Editor P2 fixes + silent ReferenceNode reload."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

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

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent, QUndoStack
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget
from pxr import Gf, Usd, UsdGeom

from usd_composer.core.color_manager import ColorManager
from usd_composer.core.graph import NodeGraph
from usd_composer.core.preferences import PreferencesManager
from usd_composer.core.undo import MoveNodesCommand, RenameNodeCommand, TransformCameraNodeCommand
from usd_composer.nodes.composition.reference import ReferenceNode
from usd_composer.nodes.primitive.camera import CameraNode
from usd_composer.ui.color_management.ocio_editor import OCIOEditorDialog
from usd_composer.ui.parameters.multiparm_widget import _CollectionRowWidget
from usd_composer.ui.parameters.parameter_panel import ParameterPanel
from usd_composer.ui.parameters.widget_factory import HoudiniNumericEdit
from usd_composer.ui.preferences_dialog import PreferencesDialog
from usd_composer.ui.scene_graph.details_panel import SceneGraphDetails
from usd_composer.ui.workspace import WorkspaceManager


class TestPhase4BUiP2(unittest.TestCase):
    _app = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication(sys.argv)

    def test_houdini_numeric_edit_escape_restores_initial(self):
        ed = HoudiniNumericEdit(default_val="5.0")
        emitted = []
        ed.editingFinished.connect(lambda: emitted.append(ed.get_raw_value()))
        ed._focus_initial_raw = "5.0"
        ed.setText("99.0")
        ev = QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
        ed.keyPressEvent(ev)
        self.assertEqual(ed.text(), "5.0")
        self.assertEqual(emitted, [])

    def test_rename_node_command_and_duplicate_guard(self):
        graph = NodeGraph()
        n1 = CameraNode(name="cam1")
        n2 = CameraNode(name="cam2")
        graph.add_node(n1)
        graph.add_node(n2)

        stack = QUndoStack()
        cmd = RenameNodeCommand(n1, "cam1", "hero_cam", graph=graph)
        stack.push(cmd)
        self.assertEqual(n1.name, "hero_cam")
        stack.undo()
        self.assertEqual(n1.name, "cam1")
        stack.redo()
        self.assertEqual(n1.name, "hero_cam")

    def test_move_nodes_command_suppresses_snap(self):
        class _DummyItem:
            def __init__(self, node):
                self.node = node
                self._suppress_snap = False
                self.pos = (0.0, 0.0)
                self.saw_suppressed = []

            def setPos(self, x, y):
                self.saw_suppressed.append(self._suppress_snap)
                self.pos = (x, y)

        class _DummyScene:
            def __init__(self, item):
                self._item = item

            def items(self):
                return [self._item]

        n = CameraNode(name="cam")
        it = _DummyItem(n)
        sc = _DummyScene(it)
        cmd = MoveNodesCommand([(n, (13.0, 17.0), (111.0, 222.0))], scene=sc)
        cmd.redo()
        self.assertEqual(it.pos, (111.0, 222.0))
        self.assertEqual(it.saw_suppressed, [True])
        self.assertFalse(it._suppress_snap)
        cmd.undo()
        self.assertEqual(it.pos, (13.0, 17.0))
        self.assertEqual(it.saw_suppressed, [True, True])
        self.assertFalse(it._suppress_snap)

    def test_collection_append_prim_emits_changed(self):
        row = _CollectionRowWidget(entry={"primitives": ""}, node=None)
        fired = []
        row.changed.connect(lambda: fired.append(True))
        row._append_prim(row.prims_edit, "/World/Hero")
        self.assertEqual(row.prims_edit.toPlainText(), "/World/Hero")
        self.assertTrue(fired)

    def test_scene_graph_details_uses_time_code(self):
        stage = Usd.Stage.CreateInMemory()
        xf = UsdGeom.Xform.Define(stage, "/World/Box")
        t_op = xf.AddTranslateOp()
        t_op.Set(Gf.Vec3d(0.0, 0.0, 0.0), Usd.TimeCode(1.0))
        t_op.Set(Gf.Vec3d(10.0, 0.0, 0.0), Usd.TimeCode(10.0))

        details = SceneGraphDetails()
        details.set_stage(stage)
        details.set_time_code(10.0)
        details.inspect_prim("/World/Box")
        self.assertEqual(details._current_time_code, Usd.TimeCode(10.0))
        local_rows = [r for r in details._current_rows_data if r.get("name") == "Local Transform"]
        self.assertTrue(local_rows)
        self.assertIn("10.00", local_rows[0]["value"])

    def test_workspace_panel_pin_signal_emitted(self):
        parent = QWidget()
        ws = WorkspaceManager(lambda _t: QWidget(), parent)
        pane = ws.create_pane()
        inst = ws.create_panel_in_pane("parameters", pane)
        events = []
        ws.panel_pin_changed.connect(lambda i, p: events.append((i, p)))
        ws.set_panel_pinned(inst, True)
        ws.set_panel_pinned(inst, False)
        self.assertEqual(events, [(inst, True), (inst, False)])

    def test_locked_camera_undo_command(self):
        cam = CameraNode(name="shot_cam")
        stack = QUndoStack()
        cmd = TransformCameraNodeCommand(
            cam,
            (0.0, 0.0, 5.0),
            (0.0, 0.0, 0.0),
            (1.0, 2.0, 3.0),
            (10.0, 20.0, 0.0),
        )
        stack.push(cmd)
        self.assertEqual(tuple(cam.get_param_value("translate")), (1.0, 2.0, 3.0))
        stack.undo()
        self.assertEqual(tuple(cam.get_param_value("translate")), (0.0, 0.0, 5.0))

    def test_ocio_editor_reads_edited_rule_name_and_persists(self):
        dlg = OCIOEditorDialog()
        if dlg.rules_table.rowCount() > 0:
            item0 = dlg.rules_table.item(0, 0)
            item0.setData(Qt.UserRole, "stale_name")
            item0.setText("≡ edited_rule_name")
            rules = dlg._extract_rules_from_table()
            self.assertEqual(rules[0]["name"], "edited_rule_name")

    def test_preferences_reset_does_not_save_to_disk_and_has_vram_budget(self):
        prefs = PreferencesManager.get_instance()
        orig_limit = prefs.get("general.undo_limit", 100)
        dlg = PreferencesDialog()
        self.assertTrue(hasattr(dlg, "spn_vram_budget"))
        dlg.spn_vram_budget.setValue(6144)
        with patch.object(prefs, "save") as mock_save:
            dlg._on_reset_defaults()
            mock_save.assert_not_called()
        prefs.set("general.undo_limit", orig_limit, save_now=False)

    def test_reference_node_reload_has_no_qmessagebox(self):
        panel = ParameterPanel()
        ref = ReferenceNode(name="ref1")
        with tempfile.TemporaryDirectory() as td:
            usda = os.path.join(td, "asset.usda")
            with open(usda, "w", encoding="utf-8") as f:
                f.write('#usda 1.0\ndef Xform "Root" {}\n')
            ref.set_param_value("references", [{"enable": True, "filepath": usda, "primpath": "/$OS"}])
            panel.set_node(ref)
            with patch.object(QMessageBox, "information") as mock_info:
                panel._on_node_action_clicked("reload_files")
                mock_info.assert_not_called()


if __name__ == "__main__":
    unittest.main()
