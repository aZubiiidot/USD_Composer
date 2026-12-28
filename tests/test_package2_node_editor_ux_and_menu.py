"""Package 2 verification tests: Unified TAB/RMB menu, category hygiene, and NodeEditor wire/node interactions."""

from __future__ import annotations

import gc
import os
import shutil
import sys
import tempfile
import unittest

from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QContextMenuEvent, QKeyEvent, QMouseEvent, QUndoStack
from PySide6.QtWidgets import QApplication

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


from usd_composer.core.graph import NodeGraph
from usd_composer.nodes import discover_nodes, NodeRegistry
from usd_composer.nodes.base import BaseNode, SocketDef
from usd_composer.ui.icon_manager import IconManager
from usd_composer.ui.material_network.tab_menu import MaterialTabMenu
from usd_composer.ui.node_editor.view import NodeView


class _ZeroOutputSinkNode(BaseNode):
    node_type = "_test_zero_output_sink"
    nice_name = "Zero Out Sink"
    category = "Export"

    def _init_sockets(self):
        self.inputs.append(SocketDef(name="input", socket_type="stage"))
        self.outputs = []


class TestPackage2NodeEditorUxAndMenu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication([])

    def _flush_qt(self):
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self._app.processEvents()
        gc.collect()

    @staticmethod
    def _send_view_mouse(view: NodeView, ev_type: QEvent.Type, scene_pt: QPointF, button=Qt.LeftButton, buttons=Qt.LeftButton):
        vpt = QPointF(view.mapFromScene(scene_pt))
        gpt = QPointF(view.viewport().mapToGlobal(vpt.toPoint()))
        ev = QMouseEvent(ev_type, vpt, gpt, button, buttons, Qt.NoModifier)
        if ev_type == QEvent.MouseButtonPress:
            view.mousePressEvent(ev)
        elif ev_type == QEvent.MouseMove:
            view.mouseMoveEvent(ev)
        elif ev_type == QEvent.MouseButtonRelease:
            view.mouseReleaseEvent(ev)

    def test_01_category_hygiene_and_every_node_has_icon(self):
        discover_nodes()
        registry = NodeRegistry.get_all()
        self.assertGreaterEqual(len(registry), 33)

        categories = {getattr(cls, "category", "") for cls in registry.values()}
        self.assertNotIn("Primitive", categories)
        self.assertNotIn("Lights & Cameras", categories)
        self.assertIn("Primitives", categories)
        self.assertIn("Cameras", categories)

        for cat in categories:
            self.assertNotIn("&", cat, f"Category '{cat}' contains Qt mnemonic '&'")

        for ntype in ("primitive", "configure_primitive", "instancer", "cube", "sphere", "plane"):
            self.assertEqual(registry[ntype].category, "Primitives")
        self.assertEqual(registry["camera"].category, "Cameras")

        for ntype, node_cls in registry.items():
            icon = IconManager.get_node_icon(
                ntype,
                size=16,
                icon_name=getattr(node_cls, "icon_name", None),
                category=getattr(node_cls, "category", ""),
            )
            self.assertFalse(icon.isNull(), f"Missing icon for {ntype}")

    def test_02_unified_tab_and_rmb_menu_and_material_eventfilter(self):
        graph = NodeGraph()
        stack = QUndoStack()
        n = NodeRegistry.create("cube", name="cube1")
        n.pos_x = 120.0
        n.pos_y = 120.0
        graph.add_node(n)

        view = NodeView(graph, undo_stack=stack)
        view.resize(700, 500)
        view.show()
        self._app.processEvents()
        try:
            # 1. TAB opens unified categorized menu
            tab_ev = QKeyEvent(QEvent.KeyPress, Qt.Key_Tab, Qt.NoModifier)
            self.assertTrue(view.event(tab_ev))
            self._app.processEvents()
            menu = view.tab_menu
            self.assertTrue(menu.isVisible())
            self.assertEqual(menu.mode_stack.currentIndex(), 0)
            self.assertGreater(menu.cat_list.count(), 0)
            for i in range(menu.cat_list.count()):
                self.assertTrue(menu.cat_list.item(i).icon().isNull(), "Category items must not have category icons")
            self.assertGreater(menu.cat_items_list.count(), 0)
            for i in range(menu.cat_items_list.count()):
                self.assertFalse(menu.cat_items_list.item(i).icon().isNull())

            # Typing switches to flat ranked search, clearing returns to categories
            menu.search_edit.setText("cube")
            self.assertEqual(menu.mode_stack.currentIndex(), 1)
            self.assertGreater(menu.list_widget.count(), 0)
            self.assertEqual(menu.list_widget.item(0).data(Qt.UserRole), "cube")
            menu.search_edit.clear()
            self.assertEqual(menu.mode_stack.currentIndex(), 0)
            menu.close()

            # 2. Right-click on empty canvas opens the EXACT SAME menu widget
            empty_pt = view.mapFromScene(QPointF(-200, -200))
            rmb_empty = QContextMenuEvent(
                QContextMenuEvent.Mouse,
                empty_pt,
                view.viewport().mapToGlobal(empty_pt),
            )
            view.contextMenuEvent(rmb_empty)
            self.assertTrue(view.tab_menu.isVisible())
            self.assertIs(view.tab_menu, menu)
            menu.search_edit.setText("camera")
            enter_ev = QKeyEvent(QEvent.KeyPress, Qt.Key_Return, Qt.NoModifier)
            menu.eventFilter(menu.search_edit, enter_ev)
            self.assertFalse(menu.isVisible())
            self.assertEqual(view._ghost_node_type, "camera")
            view._cancel_ghost_placement()

            # 3. Right-click on NodeItem child (name_proxy / socket) must NOT open canvas menu
            ni = view.node_scene.node_items[n.id]
            proxy_pt = view.mapFromScene(ni.name_proxy.sceneBoundingRect().center())
            rmb_child = QContextMenuEvent(
                QContextMenuEvent.Mouse,
                proxy_pt,
                view.viewport().mapToGlobal(proxy_pt),
            )
            view.contextMenuEvent(rmb_child)
            self.assertFalse(view.tab_menu.isVisible())

            sock = next(iter(ni.input_sockets.values()))
            sock_pt = view.mapFromScene(sock.scenePos())
            rmb_sock = QContextMenuEvent(
                QContextMenuEvent.Mouse,
                sock_pt,
                view.viewport().mapToGlobal(sock_pt),
            )
            view.contextMenuEvent(rmb_sock)
            self.assertFalse(view.tab_menu.isVisible())

            # 4. Screen clamp keeps menu inside available screen bounds
            huge_pos = QPoint(999999, 999999)
            clamped = menu._clamp_to_screen(huge_pos)
            self.assertLess(clamped.x(), 999999)
            self.assertLess(clamped.y(), 999999)

            # 5. MaterialTabMenu bonus fix: Left/Right not swallowed when search text exists, Backspace forwards
            mtab = MaterialTabMenu(view)
            mtab.open_for_builders(view.viewport().mapToGlobal(view.viewport().rect().center()))
            mtab.search_edit.setText("mtlx")
            left_ev = QKeyEvent(QEvent.KeyPress, Qt.Key_Left, Qt.NoModifier)
            self.assertFalse(mtab.eventFilter(mtab.search_edit, left_ev))
            mtab.cat_list.setFocus()
            bs_ev = QKeyEvent(QEvent.KeyPress, Qt.Key_Backspace, Qt.NoModifier)
            self.assertTrue(mtab.eventFilter(mtab.cat_list, bs_ev))
            self.assertEqual(mtab.search_edit.text(), "mtl")
            mtab.close()
        finally:
            view.close()
            del view
            self._flush_qt()

    def test_03_node_shape_tight_and_wire_end_grab_rewire_detach_undo(self):
        graph = NodeGraph()
        stack = QUndoStack()
        c1 = NodeRegistry.create("cube", name="cube1")
        c1.pos_x, c1.pos_y = 100.0, 50.0
        xf1 = NodeRegistry.create("transform", name="xform1")
        xf1.pos_x, xf1.pos_y = 100.0, 220.0
        xf2 = NodeRegistry.create("transform", name="xform2")
        xf2.pos_x, xf2.pos_y = 260.0, 220.0
        for n in (c1, xf1, xf2):
            graph.add_node(n)
        graph.connect(c1.id, "output", xf1.id, "input")

        view = NodeView(graph, undo_stack=stack)
        view.resize(700, 500)
        view.show()
        self._app.processEvents()
        try:
            it_xf1 = view.node_scene.node_items[xf1.id]
            shape = it_xf1.shape()
            self.assertTrue(shape.contains(QPointF(10.0, 12.0)))
            self.assertFalse(shape.contains(QPointF(43.0, -10.0)))
            self.assertFalse(shape.contains(QPointF(43.0, it_xf1.HEIGHT + 10.0)))

            # Grab wire target end 10px above xf1 input socket (previously swallowed by NodeItem.boundingRect)
            in_sock_xf1 = next(iter(it_xf1.input_sockets.values()))
            grab_pt = in_sock_xf1.scenePos() + QPointF(0.0, -10.0)
            self._send_view_mouse(view, QEvent.MouseButtonPress, grab_pt)
            self.assertIsNotNone(view.node_scene.active_rewire_connection)
            self.assertEqual(view.node_scene._rewire_detached_end, "target")
            self.assertIsNone(view._pending_unselected_node)

            # Rewire to xf2 input zone -> cube1 -> xform2
            it_xf2 = view.node_scene.node_items[xf2.id]
            in_sock_xf2 = next(iter(it_xf2.input_sockets.values()))
            drop_pt = in_sock_xf2.scenePos() + QPointF(0.0, -15.0)
            self._send_view_mouse(view, QEvent.MouseMove, drop_pt)
            self.assertEqual(view.node_scene.rewire_mode, "target_socket")
            self._send_view_mouse(view, QEvent.MouseButtonRelease, drop_pt, buttons=Qt.NoButton)

            self.assertEqual(
                [(c.source_node_id, c.target_node_id) for c in graph.connections],
                [(c1.id, xf2.id)],
            )
            stack.undo()
            self.assertEqual(
                [(c.source_node_id, c.target_node_id) for c in graph.connections],
                [(c1.id, xf1.id)],
            )
            stack.redo()
            self.assertEqual(
                [(c.source_node_id, c.target_node_id) for c in graph.connections],
                [(c1.id, xf2.id)],
            )

            # Detach wire end by dropping on empty canvas -> DisconnectCommand (Undo-safe)
            grab_pt2 = in_sock_xf2.scenePos() + QPointF(0.0, -10.0)
            empty_pt = QPointF(420.0, 120.0)
            self._send_view_mouse(view, QEvent.MouseButtonPress, grab_pt2)
            self._send_view_mouse(view, QEvent.MouseMove, empty_pt)
            self._send_view_mouse(view, QEvent.MouseButtonRelease, empty_pt, buttons=Qt.NoButton)
            self.assertEqual(len(graph.connections), 0)

            stack.undo()
            self.assertEqual(
                [(c.source_node_id, c.target_node_id) for c in graph.connections],
                [(c1.id, xf2.id)],
            )
        finally:
            view.close()
            del view
            self._flush_qt()

    def test_04_placed_node_drop_on_wire_unselected_and_selected(self):
        graph = NodeGraph()
        stack = QUndoStack()
        c1 = NodeRegistry.create("cube", name="cube1")
        c1.pos_x, c1.pos_y = 100.0, 50.0
        c2 = NodeRegistry.create("transform", name="end_xf")
        c2.pos_x, c2.pos_y = 100.0, 270.0
        xf_unsel = NodeRegistry.create("transform", name="xf_unsel")
        xf_unsel.pos_x, xf_unsel.pos_y = 300.0, 150.0
        xf_sel = NodeRegistry.create("transform", name="xf_sel")
        xf_sel.pos_x, xf_sel.pos_y = 300.0, 240.0
        for n in (c1, c2, xf_unsel, xf_sel):
            graph.add_node(n)
        graph.connect(c1.id, "output", c2.id, "input")

        view = NodeView(graph, undo_stack=stack)
        view.resize(700, 500)
        view.show()
        self._app.processEvents()
        try:
            scene = view.node_scene
            it_u = scene.node_items[xf_unsel.id]
            start_pt = it_u.scenePos() + QPointF(it_u.WIDTH * 0.5, it_u.HEIGHT * 0.5)
            mid_wire = QPointF(100.0 + it_u.WIDTH * 0.5, 160.0 + it_u.HEIGHT * 0.5)

            # A. Drag UNSELECTED already-placed node onto wire
            self._send_view_mouse(view, QEvent.MouseButtonPress, start_pt)
            self.assertIs(view._pending_unselected_node, it_u)
            self._send_view_mouse(view, QEvent.MouseMove, start_pt + QPointF(-20.0, 0.0))
            self._send_view_mouse(view, QEvent.MouseMove, mid_wire)
            self.assertFalse(it_u.isSelected())
            self.assertEqual(len(scene.preview_connection_items), 2)
            self.assertIsNotNone(scene.active_drop_target_connection)

            self._send_view_mouse(view, QEvent.MouseButtonRelease, mid_wire, buttons=Qt.NoButton)
            edges = {(c.source_node_id, c.target_node_id) for c in graph.connections}
            self.assertEqual(edges, {(c1.id, xf_unsel.id), (xf_unsel.id, c2.id)})

            stack.undo()
            self.assertEqual({(c.source_node_id, c.target_node_id) for c in graph.connections}, {(c1.id, c2.id)})

            # B. Drag ALREADY-SELECTED node onto wire in a single move jump (no 1-event lag!)
            it_s = scene.node_items[xf_sel.id]
            scene.clearSelection()
            it_s.setSelected(True)
            s_start = it_s.scenePos() + QPointF(it_s.WIDTH * 0.5, it_s.HEIGHT * 0.5)
            self._send_view_mouse(view, QEvent.MouseButtonPress, s_start)
            self._send_view_mouse(view, QEvent.MouseMove, mid_wire)
            self.assertEqual(len(scene.preview_connection_items), 2)
            self.assertIsNotNone(scene.active_drop_target_connection)
            self._send_view_mouse(view, QEvent.MouseButtonRelease, mid_wire, buttons=Qt.NoButton)

            edges_b = {(c.source_node_id, c.target_node_id) for c in graph.connections}
            self.assertEqual(edges_b, {(c1.id, xf_sel.id), (xf_sel.id, c2.id)})
        finally:
            view.close()
            del view
            self._flush_qt()

    def test_05_shake_disconnect_unselected_and_selected_single_cook_no_reinsert(self):
        graph = NodeGraph()
        stack = QUndoStack()
        c1 = NodeRegistry.create("cube", name="cube1")
        c1.pos_x, c1.pos_y = 100.0, 50.0
        xf_mid = NodeRegistry.create("transform", name="xf_mid")
        xf_mid.pos_x, xf_mid.pos_y = 100.0, 160.0
        xf_end = NodeRegistry.create("transform", name="xf_end")
        xf_end.pos_x, xf_end.pos_y = 100.0, 270.0
        for n in (c1, xf_mid, xf_end):
            graph.add_node(n)
        graph.connect(c1.id, "output", xf_mid.id, "input")
        graph.connect(xf_mid.id, "output", xf_end.id, "input")

        dirty_events = []
        graph.on_graph_dirty.append(lambda: dirty_events.append(1))

        view = NodeView(graph, undo_stack=stack)
        view.resize(700, 500)
        view.show()
        self._app.processEvents()
        try:
            scene = view.node_scene
            it_mid = scene.node_items[xf_mid.id]

            # 1. Unselected inline shake directly over the wire, ending back over x=100 wire center!
            dirty_events.clear()
            base_pt = it_mid.scenePos() + QPointF(it_mid.WIDTH * 0.5, it_mid.HEIGHT * 0.5)
            self._send_view_mouse(view, QEvent.MouseButtonPress, base_pt)
            for dx in (-24.0, 24.0, -24.0, 24.0, 0.0):
                self._send_view_mouse(view, QEvent.MouseMove, base_pt + QPointF(dx, 0.0))

            # Single coalesced dirty notify via batch_updates()
            self.assertEqual(len(dirty_events), 1)
            self.assertEqual(scene._just_shook_node_id, xf_mid.id)
            self.assertEqual(len(scene.preview_connection_items), 0)
            self.assertIsNone(scene.active_drop_target_connection)

            # Releasing right over the newly bridged c1->xf_end wire must NOT re-insert xf_mid!
            self._send_view_mouse(view, QEvent.MouseButtonRelease, base_pt, buttons=Qt.NoButton)
            self.assertEqual(
                [(c.source_node_id, c.target_node_id) for c in graph.connections],
                [(c1.id, xf_end.id)],
            )
            self.assertIsNone(scene._just_shook_node_id)

            # Undo restores inline node
            stack.undo()
            self.assertEqual(
                {(c.source_node_id, c.target_node_id) for c in graph.connections},
                {(c1.id, xf_mid.id), (xf_mid.id, xf_end.id)},
            )

            # 2. Selected inline shake also coalesces & stays detached after release
            scene.clearSelection()
            it_mid.setSelected(True)
            dirty_events.clear()
            base_pt2 = it_mid.scenePos() + QPointF(it_mid.WIDTH * 0.5, it_mid.HEIGHT * 0.5)
            self._send_view_mouse(view, QEvent.MouseButtonPress, base_pt2)
            for dx in (-26.0, 26.0, -26.0, 26.0, 0.0):
                self._send_view_mouse(view, QEvent.MouseMove, base_pt2 + QPointF(dx, 0.0))
            self.assertEqual(len(dirty_events), 1)
            self.assertEqual(len(scene.preview_connection_items), 0)
            self._send_view_mouse(view, QEvent.MouseButtonRelease, base_pt2, buttons=Qt.NoButton)
            self.assertEqual(
                [(c.source_node_id, c.target_node_id) for c in graph.connections],
                [(c1.id, xf_end.id)],
            )
        finally:
            view.close()
            del view
            self._flush_qt()

    def test_06_rewire_preview_refresh_zero_output_node_and_cycle_guard(self):
        graph = NodeGraph()
        stack = QUndoStack()
        c1 = NodeRegistry.create("cube", name="cube1")
        c1.pos_x, c1.pos_y = 100.0, 50.0
        xf_end = NodeRegistry.create("transform", name="xf_end")
        xf_end.pos_x, xf_end.pos_y = 100.0, 260.0
        xf_a = NodeRegistry.create("transform", name="xf_a")
        xf_a.pos_x, xf_a.pos_y = 260.0, 150.0
        xf_b = NodeRegistry.create("transform", name="xf_b")
        xf_b.pos_x, xf_b.pos_y = 260.0, 190.0
        sink = _ZeroOutputSinkNode(name="sink1")
        sink.pos_x, sink.pos_y = 400.0, 160.0
        rop = NodeRegistry.create("rop_usd", name="rop1")
        rop.pos_x, rop.pos_y = 400.0, 260.0
        for n in (c1, xf_end, xf_a, xf_b, sink, rop):
            graph.add_node(n)
        graph.connect(c1.id, "output", xf_end.id, "input")

        view = NodeView(graph, undo_stack=stack)
        view.resize(700, 500)
        view.show()
        self._app.processEvents()
        try:
            scene = view.node_scene
            ci = scene.connection_items[0]

            # 1. Rewire preview updates when dragging straight from xf_a onto adjacent xf_b
            self._send_view_mouse(view, QEvent.MouseButtonPress, QPointF(143.0, 150.0))
            pt_a = QPointF(xf_a.pos_x + 43.0, xf_a.pos_y + 12.0)
            self._send_view_mouse(view, QEvent.MouseMove, pt_a)
            self.assertEqual(scene.rewire_mode, "insert_node")
            self.assertEqual(len(scene.preview_connection_items), 2)
            preview_in_a = scene.preview_connection_items[0].target_socket

            pt_b = QPointF(xf_b.pos_x + 43.0, xf_b.pos_y + 12.0)
            self._send_view_mouse(view, QEvent.MouseMove, pt_b)
            self.assertEqual(scene.rewire_mode, "insert_node")
            self.assertEqual(len(scene.preview_connection_items), 2)
            preview_in_b = scene.preview_connection_items[0].target_socket
            self.assertIsNot(preview_in_a, preview_in_b)
            self.assertIs(preview_in_b.node_item.node, xf_b)

            # 2. Genuine 0-output sink node shows target_socket instead of invalid insert_node, and connects cleanly
            self.assertEqual(len(sink.outputs), 0)
            pt_sink = QPointF(sink.pos_x + 43.0, sink.pos_y + 12.0)
            self._send_view_mouse(view, QEvent.MouseMove, pt_sink)
            self.assertEqual(scene.rewire_mode, "target_socket")
            self.assertIs(scene.rewire_candidate_node.node, sink)
            self._send_view_mouse(view, QEvent.MouseButtonRelease, pt_sink, buttons=Qt.NoButton)
            self.assertEqual(
                [(c.source_node_id, c.target_node_id) for c in graph.connections],
                [(c1.id, sink.id)],
            )

            # Drop-on-wire preview must also stay suppressed for 0-output sink nodes
            scene.update_drop_on_wire_preview(scene.node_items[sink.id], QPointF(143.0, 150.0))
            self.assertIsNone(scene.active_drop_target_connection)
            self.assertEqual(len(scene.preview_connection_items), 0)

            # 3. Cycle guard: c1 -> xf_end -> xf_a; trying to rewire xf_end->xf_a into c1 (cycle!) preserves wire intact
            graph.disconnect(graph.connections[0])
            graph.connect(c1.id, "output", xf_end.id, "input")
            graph.connect(xf_end.id, "output", xf_a.id, "input")
            ci_tail = next(item for item in scene.connection_items if item.connection.source_node_id == xf_end.id)
            it_c1 = scene.node_items[c1.id]
            in_c1 = next(iter(it_c1.input_sockets.values()))

            # Even if forced onto cyclic target_socket before release, DisconnectCommand must NOT run
            scene.active_rewire_connection = ci_tail
            scene.rewire_mode = "target_socket"
            scene.rewire_candidate_node = it_c1
            scene.rewire_candidate_socket = in_c1
            rel_ev = QMouseEvent(
                QEvent.MouseButtonRelease,
                QPointF(10, 10),
                QPointF(10, 10),
                Qt.LeftButton,
                Qt.NoButton,
                Qt.NoModifier,
            )
            scene.mouseReleaseEvent(rel_ev)
            self.assertEqual(
                {(c.source_node_id, c.target_node_id) for c in graph.connections},
                {(c1.id, xf_end.id), (xf_end.id, xf_a.id)},
            )
        finally:
            view.close()
            del view
            self._flush_qt()


if __name__ == "__main__":
    unittest.main(verbosity=2)
