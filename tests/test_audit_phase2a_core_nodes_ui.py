"""Audit Phase 2A regression tests for core/, nodes/, and ui/ P1 fixes."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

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


class TestAuditPhase2aCoreAndNodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls._app = QApplication.instance() or QApplication([])

    def test_p1_3_cycle_check_preserves_wire_undo_and_merge_order(self):
        from PySide6.QtGui import QUndoStack
        from usd_composer.core.graph import NodeGraph
        from usd_composer.core.evaluator import Evaluator
        from usd_composer.core.undo import ConnectCommand, DeleteNodesCommand
        from usd_composer.nodes.base import NodeRegistry

        graph = NodeGraph()
        ev = Evaluator(graph)

        a = NodeRegistry.create("cube", name="cubeA")
        b = NodeRegistry.create("cube", name="cubeB")
        c = NodeRegistry.create("transform", name="xformC")
        d = NodeRegistry.create("transform", name="xformD")
        m = NodeRegistry.create("merge", name="mergeM")
        for n in (a, b, c, d, m):
            graph.add_node(n)

        # A -> C -> D
        self.assertTrue(graph.connect(a.id, "output", c.id, "input"))
        self.assertTrue(graph.connect(c.id, "output", d.id, "input"))

        # Illegal cycle: D -> C must fail AND must NOT drop A -> C!
        self.assertFalse(graph.connect(d.id, "output", c.id, "input"))
        inc_c = graph.get_incoming_connections(c.id)
        self.assertEqual(len(inc_c), 1)
        self.assertEqual(inc_c[0].source_node_id, a.id)

        # ConnectCommand displacing A -> C with B -> C must restore A -> C on Undo
        stack = QUndoStack()
        stack.push(ConnectCommand(graph, b.id, "output", c.id, "input"))
        self.assertEqual(graph.get_incoming_connections(c.id)[0].source_node_id, b.id)
        stack.undo()
        self.assertEqual(graph.get_incoming_connections(c.id)[0].source_node_id, a.id)

        # Multi-input MergeNode connection order preserved across DeleteNodesCommand Undo
        self.assertTrue(graph.connect(a.id, "output", m.id, "inputs"))
        self.assertTrue(graph.connect(b.id, "output", m.id, "inputs"))
        self.assertEqual(
            [conn.source_node_id for conn in graph.get_incoming_connections(m.id)],
            [a.id, b.id],
        )
        stack.push(DeleteNodesCommand(graph, [a]))
        self.assertEqual(
            [conn.source_node_id for conn in graph.get_incoming_connections(m.id)],
            [b.id],
        )
        stack.undo()
        self.assertEqual(
            [conn.source_node_id for conn in graph.get_incoming_connections(m.id)],
            [a.id, b.id],
        )

        # StageCache invalidated on node deletion
        ev.evaluate_to_node(d.id)
        self.assertIsNotNone(ev.stage_cache.get_stage(d.id))
        graph.remove_node(d.id)
        self.assertIsNone(ev.stage_cache.get_stage(d.id))

    def test_p1_4_and_p1_5_project_and_configure_layer(self):
        from usd_composer.core.graph import NodeGraph
        from usd_composer.core.project import Project
        from usd_composer.nodes.base import NodeRegistry

        graph = NodeGraph()
        proj = Project(graph)
        proj.settings["fps"] = 60.0
        proj.settings["up_axis"] = "Z"

        with tempfile.TemporaryDirectory() as td:
            p_path = os.path.join(td, "test_scene.aZusd")
            self.assertTrue(proj.save_project(p_path))
            self.assertTrue(os.path.isfile(p_path))
            self.assertFalse(os.path.exists(p_path + ".tmp"))

        proj.new_project()
        self.assertEqual(proj.settings["fps"], 24.0)
        self.assertEqual(proj.settings["up_axis"], "Y")

        # ConfigureLayerNode: start_time=0.0 preserved & upstream layer customLayerData not mutated
        cube = NodeRegistry.create("cube", name="c1")
        st0, lyr0 = cube.cook(None, None, 0.0)
        lyr0.customLayerData = {"marker": "orig"}

        cfg = NodeRegistry.create("configure_layer", name="cfg1")
        cfg.set_param_value("start_new_layer", True)
        cfg.set_param_value("set_input_explicit", True)
        cfg.set_param_value("enable_start_time", True)
        cfg.set_param_value("start_time", 0.0)

        out_st, out_lyr = cfg.cook(st0, lyr0, 0.0)
        self.assertEqual(out_st.GetStartTimeCode(), 0.0)
        self.assertEqual(out_lyr.startTimeCode, 0.0)
        self.assertNotIn("saveControl", lyr0.customLayerData)

    def test_p1_6_validate_prim_path_guards(self):
        from usd_composer.nodes.base import NodeRegistry

        cube = NodeRegistry.create("cube", name="c1")
        st, lyr = cube.cook(None, None, 0.0)

        for ntype, pname in (
            ("instancer", "prim_path"),
            ("domelight", "prim_path"),
            ("distantlight", "prim_path"),
            ("material_library", "mat_path"),
            ("assign_material", "prim_path"),
        ):
            n = NodeRegistry.create(ntype, name=f"bad_{ntype}")
            n.set_param_value(pname, "relative_invalid_path")
            out_st, out_lyr = n.cook(st, lyr, 0.0)
            self.assertIsNotNone(out_st)

    def test_p1_15_expressions_and_color_manager(self):
        from usd_composer.core.expressions import ExpressionEngine
        from usd_composer.core.color_manager import ColorManager

        self.assertEqual(ExpressionEngine.resolve("keep=$F/$T/$HIP"), "keep=$F/$T/$HIP")

        cm = ColorManager.get_instance()
        views = cm.get_views("sRGB - Display")
        self.assertTrue(len(views) >= 1)
        self.assertIn("ACES", cm.active_view)
        lut = cm.get_display_lut_3d(size=9)
        self.assertIsNotNone(lut)
        self.assertEqual(lut.shape, (9, 9, 9, 3))


class TestAuditPhase2aUi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls._app = QApplication.instance() or QApplication([])

    def test_ui_workspace_timeline_prefs_recent_and_node_editor(self):
        from usd_composer.core.preferences import PreferencesManager
        from usd_composer.core.undo import AddNodeCommand
        from usd_composer.nodes.base import NodeRegistry
        from usd_composer.ui.main_window import ComposerMainWindow

        win = ComposerMainWindow()
        win.show()
        self._app.processEvents()
        try:
            # 1. PreferencesManager listener signature (1 arg dict vs 2 arg) -> 0 TypeError
            prefs = PreferencesManager.get_instance()
            prefs.save()

            # 2. Open Recent calls _confirm_save_if_modified()
            with patch.object(win, "_confirm_save_if_modified", return_value=False) as m_confirm:
                with patch.object(win, "_load_project_from_path") as m_load:
                    self.assertFalse(win._open_recent_project("dummy.aZusd"))
                    m_confirm.assert_called_once()
                    m_load.assert_not_called()

            # 3. Timeline _on_frame_changed updates viewport time code
            cube = NodeRegistry.create("cube", name="anim_cube")
            cube.set_param_value("prim_path", "/World/geo/$OS")
            win.graph.add_node(cube)
            win.graph.set_display_node(cube.id)
            win._cook_graph()

            win._on_frame_changed(5.0)
            vp = win.viewport_3d
            self.assertIsNotNone(vp)
            self.assertTrue(vp.stage.GetPrimAtPath("/World/geo/anim_cube").IsValid())

            # 4. Copy / Paste uses undo_stack and preserves bypass_flag
            cube.bypass_flag = True
            win.node_view.node_scene.clearSelection()
            win.node_view.node_scene.node_items[cube.id].setSelected(True)
            win.node_view.copy_selected()
            n_before = len(win.graph.nodes)
            win.node_view.paste_at(win.node_view.mapToScene(win.node_view.viewport().rect().center()))
            self.assertEqual(len(win.graph.nodes), n_before + 1)
            pasted = [n for n in win.graph.nodes.values() if n.id != cube.id][0]
            self.assertTrue(pasted.bypass_flag)
            win.undo_stack.undo()
            self.assertEqual(len(win.graph.nodes), n_before)

            # 5. Drop-on-wire works on MergeNode ("inputs" socket)
            c1 = NodeRegistry.create("cube", name="c_src")
            xf = NodeRegistry.create("transform", name="xf_dst")
            mg = NodeRegistry.create("merge", name="mg_mid")
            win.graph.add_node(c1)
            win.graph.add_node(xf)
            win.graph.add_node(mg)
            win.graph.connect(c1.id, "output", xf.id, "input")
            ci = next(
                item for item in win.node_view.node_scene.connection_items
                if item.connection.source_node_id == c1.id and item.connection.target_node_id == xf.id
            )
            win.node_view.node_scene.active_drop_target_connection = ci
            self.assertTrue(win.node_view.node_scene.commit_drop_on_wire(mg))
            self.assertEqual(win.graph.get_incoming_connections(mg.id)[0].target_input, "inputs")

            # 6. Closing workspace tab does NOT leave dangling C++ pointer RuntimeError
            vp_insts = win.workspace.get_instances_by_type("viewport")
            self.assertEqual(len(vp_insts), 1)
            vp_w = vp_insts[0].widget
            pane = win.workspace.panes[0]
            for p in win.workspace.panes:
                if p.indexOf(vp_w) >= 0:
                    pane = p
                    break
            win.workspace.remove_panel_by_widget(vp_w, pane)
            self._app.processEvents()
            self.assertIsNone(win.viewport_3d)
            state = win.collect_ui_state()
            self.assertIsInstance(state, dict)
        finally:
            win._skip_close_save_prompt = True
            win.close()
            self._app.processEvents()


if __name__ == "__main__":
    unittest.main()
