"""Phase 5 unified Parameter UI tests: all 33 nodes, MMB grab, Vec3 resolved toggle, clickable labels, dimming."""
from __future__ import annotations

import sys
import unittest

import usd_composer.nodes  # noqa: F401
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QGroupBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QTabWidget,
)

from usd_composer.nodes.base import NodeRegistry
from usd_composer.ui.parameters.parameter_panel import ClickableParamLabel, ParameterPanel
from usd_composer.ui.parameters.widget_factory import (
    BaseMultiparmWidget,
    CollapsibleSectionCard,
    GenericMultiparmWidget,
    HoudiniNumericEdit,
    MultiparmListContainer,
    NumericSliderWidget,
    ParameterWidgetSpec,
    PlainSectionCard,
    Vec3Widget,
    VectorWidget,
    register_palette_widget,
    unregister_palette_widget,
)
from usd_composer.ui.theme import HOUDINI_DARK_QSS


class TestUnifiedParamUI(unittest.TestCase):
    _app = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication(sys.argv)
        cls._app.setStyleSheet(HOUDINI_DARK_QSS)

    def test_all_33_registered_nodes_build_cleanly(self):
        panel = ParameterPanel()
        self.addCleanup(panel.close)
        panel.resize(420, 700)
        panel.show()
        node_types = NodeRegistry.get_all()
        self.assertGreaterEqual(len(node_types), 33)

        for nt in node_types:
            node = NodeRegistry.create(nt)
            panel.set_node(node)
            self._app.processEvents()
            for w in panel.form_container.findChildren(QLineEdit):
                if w.isVisible():
                    self.assertLessEqual(w.height(), 21, f"{nt} QLineEdit height={w.height()}")
            for w in panel.form_container.findChildren(QComboBox):
                if w.isVisible():
                    self.assertLessEqual(w.height(), 21, f"{nt} QComboBox height={w.height()}")

    def test_mmb_press_grabs_mouse_immediately(self):
        panel = ParameterPanel()
        self.addCleanup(panel.close)
        dome = NodeRegistry.create("domelight")
        panel.set_node(dome)
        panel.show()
        self._app.processEvents()

        edits = panel.form_container.findChildren(HoudiniNumericEdit)
        self.assertTrue(edits)
        ed = edits[0]
        press_ev = QMouseEvent(
            QMouseEvent.MouseButtonPress,
            QPointF(10.0, 10.0),
            QPointF(10.0, 10.0),
            Qt.MiddleButton,
            Qt.MiddleButton,
            Qt.NoModifier,
        )
        ed.mousePressEvent(press_ev)
        self.assertIs(ed.mouseGrabber(), ed)
        rel_ev = QMouseEvent(
            QMouseEvent.MouseButtonRelease,
            QPointF(10.0, 10.0),
            QPointF(10.0, 10.0),
            Qt.MiddleButton,
            Qt.NoButton,
            Qt.NoModifier,
        )
        ed.mouseReleaseEvent(rel_ev)
        self.assertIsNone(ed.mouseGrabber())

    def test_vec3_and_custom_panels_have_clickable_labels_and_dimmed_inactive(self):
        panel = ParameterPanel()
        dome = NodeRegistry.create("domelight")
        panel.set_node(dome)
        vec_w = panel.param_widgets.get("position")
        self.assertIsInstance(vec_w, Vec3Widget)
        pos_lbl = panel._param_labels.get("position")
        self.assertIsInstance(pos_lbl, ClickableParamLabel)
        self.assertFalse(vec_w.is_resolved_view())
        pos_lbl.clicked.emit()
        self.assertTrue(vec_w.is_resolved_view())
        pos_lbl.clicked.emit()
        self.assertFalse(vec_w.is_resolved_view())

        # ConfigurePrimitive unchecked options are dimmed & collapsible cards have no checkbox
        cfg = NodeRegistry.create("configure_primitive")
        panel.set_node(cfg)
        cards = panel.form_container.findChildren(CollapsibleSectionCard)
        self.assertGreaterEqual(len(cards), 3)
        kind_w = panel.param_widgets.get("kind")
        self.assertIsNotNone(kind_w)
        self.assertFalse(kind_w.isEnabled())
        self.assertIsNotNone(kind_w.graphicsEffect())

        # Reference uses ClickableParamLabel and CollapsibleSectionCard too
        ref = NodeRegistry.create("reference")
        panel.set_node(ref)
        ref_cards = panel.form_container.findChildren(CollapsibleSectionCard)
        self.assertGreaterEqual(len(ref_cards), 2)
        ref_labels = panel.form_container.findChildren(ClickableParamLabel)
        self.assertGreaterEqual(len(ref_labels), 8)

    def test_single_float_and_int_use_numeric_slider_widget(self):
        panel = ParameterPanel()
        self.addCleanup(panel.close)
        dome = NodeRegistry.create("domelight")
        panel.set_node(dome)
        panel.show()
        self._app.processEvents()

        intensity_w = panel.param_widgets.get("intensity")
        self.assertIsInstance(intensity_w, NumericSliderWidget)
        self.assertIsInstance(intensity_w.edit, HoudiniNumericEdit)
        self.assertIsInstance(intensity_w.slider, QSlider)
        self.assertLessEqual(intensity_w.edit.height(), 21)

        # Slider -> edit + node param sync (50% of slider range)
        expected_mid = 0.5 * (intensity_w._slider_min + intensity_w._slider_max)
        intensity_w.slider.setValue(500)
        self._app.processEvents()
        self.assertAlmostEqual(float(intensity_w.get_raw_value()), expected_mid, places=2)
        self.assertAlmostEqual(float(dome.parameters["intensity"].value), expected_mid, places=2)

        # Out-of-slider-range numeric value stays unclamped on edit
        intensity_w.set_raw_value("250.0")
        self.assertAlmostEqual(float(intensity_w.get_raw_value()), 250.0, places=2)

        # TypedKeyValueMultiparm (ConfigureLayerNode custom data) uses NumericSliderWidget & CollapsibleSectionCard
        cfg_layer = NodeRegistry.create("configure_layer")
        cfg_layer.parameters["custom_data"].value = [{"name": "myFloat", "type": "Float", "value": "2.5"}]
        panel.set_node(cfg_layer)
        self._app.processEvents()
        self.assertEqual(len(panel.form_container.findChildren(QGroupBox)), 0)
        kv_sliders = panel.form_container.findChildren(NumericSliderWidget)
        self.assertGreaterEqual(len(kv_sliders), 1)

        # ReferenceNode numeric fields use NumericSliderWidget
        ref = NodeRegistry.create("reference")
        panel.set_node(ref)
        self._app.processEvents()
        ref_sliders = panel.form_container.findChildren(NumericSliderWidget)
        self.assertGreaterEqual(len(ref_sliders), 4)

    def test_multiparm_cards_have_drag_handle_delete_and_reorder(self):
        panel = ParameterPanel()

        # 1. TypedKeyValueMultiparm (ConfigureLayer custom_data)
        cfg = NodeRegistry.create("configure_layer")
        cfg.parameters["custom_data"].value = [
            {"name": "k0", "type": "String", "value": "v0"},
            {"name": "k1", "type": "String", "value": "v1"},
            {"name": "k2", "type": "String", "value": "v2"},
        ]
        panel.set_node(cfg)
        self._app.processEvents()
        containers = panel.form_container.findChildren(MultiparmListContainer)
        self.assertGreaterEqual(len(containers), 1)
        cards = [w for w in containers[0].findChildren(CollapsibleSectionCard) if w.drag_handle is not None]
        self.assertEqual(len(cards), 3)
        self.assertIsNotNone(cards[1].delete_btn)
        # Top drop-slot indicator must be at y=0 (never occluded by card 0)
        slot0, line_y0 = containers[0]._compute_drop_slot(1.0)
        self.assertEqual((slot0, line_y0), (0, 0))
        # Collapse card 2 before deleting middle item (#2 -> index 1), verify collapsed state persists
        cards[2].set_expanded(False)
        self.assertFalse(cards[2]._expanded)
        cards[1].delete_btn.click()
        self._app.processEvents()
        names = [e["name"] for e in cfg.parameters["custom_data"].value]
        self.assertEqual(names, ["k0", "k2"])
        cards_after_del = [w for w in containers[0].findChildren(CollapsibleSectionCard) if w.drag_handle is not None]
        self.assertTrue(cards_after_del[0]._expanded)
        self.assertFalse(cards_after_del[1]._expanded)
        # Reorder index 1 -> 0 and keep collapsed state on the moved card
        containers[0].prepare_reorder(1, 0)
        containers[0].reordered.emit(1, 0)
        self._app.processEvents()
        names_reordered = [e["name"] for e in cfg.parameters["custom_data"].value]
        self.assertEqual(names_reordered, ["k2", "k0"])
        cards_after_move = [w for w in containers[0].findChildren(CollapsibleSectionCard) if w.drag_handle is not None]
        self.assertFalse(cards_after_move[0]._expanded)
        self.assertTrue(cards_after_move[1]._expanded)

        # 2. SublayerNode multiparm UI
        sub = NodeRegistry.create("sublayer")
        sub.parameters["sublayers"].value = [
            {"enable": True, "file_path": "a.usda", "position": "Top (Strongest)", "mute": False},
            {"enable": True, "file_path": "b.usda", "position": "Top (Strongest)", "mute": False},
        ]
        panel.set_node(sub)
        self._app.processEvents()
        sub_containers = panel.form_container.findChildren(MultiparmListContainer)
        self.assertEqual(len(sub_containers), 1)
        sub_cards = [w for w in sub_containers[0].findChildren(CollapsibleSectionCard) if w.drag_handle is not None]
        self.assertEqual(len(sub_cards), 2)
        sub_containers[0].reordered.emit(1, 0)
        self._app.processEvents()
        self.assertEqual([e["file_path"] for e in sub.parameters["sublayers"].value], ["b.usda", "a.usda"])
        sub_cards_after = [w for w in sub_containers[0].findChildren(CollapsibleSectionCard) if w.drag_handle is not None]
        sub_cards_after[0].delete_btn.click()
        self._app.processEvents()
        self.assertEqual([e["file_path"] for e in sub.parameters["sublayers"].value], ["a.usda"])

        # 3. SetVariantNode multiparm UI (collapsible, reorderable, deletable)
        sv = NodeRegistry.create("set_variant")
        sv.parameters["variants"].value = [
            {"prim_path": "/World/A", "variant_set": "geo", "variant_name": "v1"},
            {"prim_path": "/World/B", "variant_set": "geo", "variant_name": "v2"},
        ]
        panel.set_node(sv)
        self._app.processEvents()
        sv_containers = panel.form_container.findChildren(MultiparmListContainer)
        self.assertEqual(len(sv_containers), 1)
        sv_cards = [w for w in sv_containers[0].findChildren(CollapsibleSectionCard) if w.drag_handle is not None]
        self.assertEqual(len(sv_cards), 2)
        sv_cards[1].set_expanded(False)
        sv_containers[0].prepare_reorder(1, 0)
        sv_containers[0].reordered.emit(1, 0)
        self._app.processEvents()
        self.assertEqual([e["prim_path"] for e in sv.parameters["variants"].value], ["/World/B", "/World/A"])
        sv_cards_after = [w for w in sv_containers[0].findChildren(CollapsibleSectionCard) if w.drag_handle is not None]
        self.assertFalse(sv_cards_after[0]._expanded)
        sv_cards_after[0].delete_btn.click()
        self._app.processEvents()
        self.assertEqual([e["prim_path"] for e in sv.parameters["variants"].value], ["/World/A"])

    def test_no_clipped_labels_or_checkboxes_across_all_nodes(self):
        panel = ParameterPanel()
        self.addCleanup(panel.close)
        panel.resize(420, 720)
        panel.show()
        clipped: list[str] = []
        for nt in NodeRegistry.get_all():
            node = NodeRegistry.create(nt)
            panel.set_node(node)
            self._app.processEvents()
            tabs = panel.form_container.findChildren(QTabWidget)
            tab_widgets = tabs if tabs else [None]
            for tw in tab_widgets:
                indices = range(tw.count()) if tw is not None else [0]
                for ti in indices:
                    if tw is not None:
                        tw.setCurrentIndex(ti)
                        self._app.processEvents()
                    for chk in panel.form_container.findChildren(QCheckBox):
                        if chk.isVisible() and chk.text():
                            needed = chk.sizeHint().width()
                            if chk.width() + 2 < needed:
                                clipped.append(f"{nt} QCheckBox {chk.text()!r}: w={chk.width()} needed={needed}")
                    for lbl in panel.form_container.findChildren(QLabel):
                        if lbl.isVisible() and lbl.text() and not lbl.wordWrap():
                            need = lbl.fontMetrics().horizontalAdvance(lbl.text())
                            avail = lbl.contentsRect().width()
                            if avail + 2 < need and lbl.minimumWidth() == 0:
                                clipped.append(f"{nt} QLabel {lbl.text()!r}: avail={avail} need={need}")
        self.assertEqual(clipped, [], f"Clipped labels/checkboxes at 420px width: {clipped}")

    def test_solaris_inline_checkboxes_align_with_editable_controls(self):
        panel = ParameterPanel()
        self.addCleanup(panel.close)
        panel.resize(420, 720)
        panel.show()

        for nt in ("reference", "configure_layer", "configure_primitive", "collection"):
            node = NodeRegistry.create(nt)
            panel.set_node(node)
            self._app.processEvents()
            custom_w = panel.param_widgets.get("__custom_node_widget__")
            self.assertIsNotNone(custom_w)
            wmap = custom_w._widget_by_param
            # Every BOOL value checkbox in a Solaris node grid must share column 2 with combos/edits
            chk_xs = []
            ctrl_xs = []
            for p_name, w in wmap.items():
                p = node.parameters.get(p_name)
                if p is None or not w.isVisible():
                    continue
                x = w.mapTo(panel.form_container, w.rect().topLeft()).x()
                if isinstance(w, QCheckBox) and w.text():
                    chk_xs.append((p_name, x))
                elif isinstance(w, (QComboBox, QLineEdit, NumericSliderWidget)):
                    ctrl_xs.append((p_name, x))
            if chk_xs and ctrl_xs:
                base_ctrl_x = ctrl_xs[0][1]
                for p_name, cx in chk_xs:
                    self.assertLessEqual(
                        abs(cx - base_ctrl_x),
                        2,
                        f"{nt}.{p_name} checkbox x={cx} misaligned with controls {ctrl_xs}",
                    )

    def test_multiparm_add_entry_creates_no_visible_top_level_flash(self):
        panel = ParameterPanel()
        self.addCleanup(panel.close)
        panel.resize(420, 700)
        panel.show()
        self._app.processEvents()

        for nt, param_name in (("collection", "collections"), ("set_variant", "variants"), ("configure_layer", "custom_data")):
            node = NodeRegistry.create(nt)
            panel.set_node(node)
            self._app.processEvents()
            before = set(QApplication.topLevelWidgets())
            mws = [w for w in panel.form_container.findChildren(BaseMultiparmWidget)]
            self.assertTrue(mws, f"{nt} expected at least one BaseMultiparmWidget")
            mw = mws[0]
            mw.add_entry()
            visible_orphans = [
                w for w in QApplication.topLevelWidgets()
                if w is not panel and w not in before and w.isVisible()
            ]
            self.assertEqual(visible_orphans, [], f"{nt}.{param_name} left visible top-level widgets on add_entry: {visible_orphans}")
            self._app.processEvents()
            visible_after = [
                w for w in QApplication.topLevelWidgets()
                if w is not panel and w not in before and w.isVisible()
            ]
            self.assertEqual(visible_after, [], f"{nt}.{param_name} leaked visible top-level widgets: {visible_after}")

    def test_sync_from_node_preserves_button_and_checkbox_labels_across_all_nodes(self):
        panel = ParameterPanel()
        self.addCleanup(panel.close)
        panel.resize(400, 720)
        panel.show()

        for nt in NodeRegistry.get_all():
            node = NodeRegistry.create(nt)
            panel.set_node(node)
            self._app.processEvents()
            before_btns = [b.text() for b in panel.findChildren(QPushButton)]
            before_chks = [(c.text(), c.isChecked()) for c in panel.findChildren(QCheckBox)]
            panel.sync_from_node()
            self._app.processEvents()
            after_btns = [b.text() for b in panel.findChildren(QPushButton)]
            after_chks = [(c.text(), c.isChecked()) for c in panel.findChildren(QCheckBox)]
            self.assertEqual(after_btns, before_btns, f"{nt} button labels changed on sync_from_node")
            self.assertEqual(after_chks, before_chks, f"{nt} checkbox labels/states changed on sync_from_node")
            if nt == "reference":
                reload_btns = [b for b in panel.findChildren(QPushButton) if b.text() == "Reload Files"]
                self.assertEqual(len(reload_btns), 1, "Reference node must keep 'Reload Files' button label")

    def test_mmb_drag_blocks_cross_widget_hijack_and_wheel_scroll(self):
        from PySide6.QtCore import QEvent, QPoint, QPointF
        from PySide6.QtGui import QFocusEvent, QMouseEvent, QWheelEvent
        from PySide6.QtTest import QTest
        from usd_composer.ui.parameters.widget_factory import HoudiniNumericEdit

        panel = ParameterPanel()
        self.addCleanup(panel.close)
        panel.resize(400, 180)
        panel.show()
        cube = NodeRegistry.create("cube")
        panel.set_node(cube)
        self._app.processEvents()

        edits = panel.form_container.findChildren(HoudiniNumericEdit)
        self.assertGreaterEqual(len(edits), 2)
        ed1, ed2 = edits[0], edits[1]
        ed2_initial = ed2.text()

        HoudiniNumericEdit._active_mmb_editor = None
        QTest.mousePress(ed1, Qt.MiddleButton, Qt.NoModifier, ed1.rect().center())
        self._app.processEvents()
        self.assertIs(HoudiniNumericEdit._active_mmb_editor, ed1)
        self.assertIs(ed1.mouseGrabber(), ed1)

        # Transient FocusOut mid-MMB-drag must NOT release grab or switch targets
        QApplication.sendEvent(ed1, QFocusEvent(QEvent.FocusOut, Qt.ActiveWindowFocusReason))
        self.assertIs(HoudiniNumericEdit._active_mmb_editor, ed1)
        self.assertIs(ed1.mouseGrabber(), ed1)

        # Wheel tick on neighbor numeric box and scroll viewport must be ignored during active MMB drag
        wheel_ev = QWheelEvent(
            QPointF(4, 4), QPointF(4, 4), QPoint(0, 120), QPoint(0, 120),
            Qt.MiddleButton, Qt.NoModifier, Qt.NoScrollPhase, False,
        )
        QApplication.sendEvent(ed2, wheel_ev)
        self.assertEqual(ed2.text(), ed2_initial)
        sb = panel.scroll_area.verticalScrollBar()
        sb_before = sb.value()
        QApplication.sendEvent(panel.scroll_area.viewport(), wheel_ev)
        self.assertEqual(sb.value(), sb_before)

        # Synthetic stray MMB move on ed2 cannot hijack while ed1 holds active MMB
        stray_move = QMouseEvent(
            QEvent.MouseMove, QPointF(25, 4), QPointF(25, 4),
            Qt.NoButton, Qt.MiddleButton, Qt.NoModifier,
        )
        QApplication.sendEvent(ed2, stray_move)
        self.assertEqual(ed2.text(), ed2_initial)

        QTest.mouseRelease(ed1, Qt.MiddleButton, Qt.NoModifier, ed1.rect().center() + QPoint(20, 0))
        self._app.processEvents()
        self.assertIsNone(HoudiniNumericEdit._active_mmb_editor)
        self.assertIsNone(ed1.mouseGrabber())

        # Ensure stray LMB click clears _drag_button cleanly on release
        QTest.mousePress(ed2, Qt.LeftButton, Qt.NoModifier, ed2.rect().center())
        QTest.mouseRelease(ed2, Qt.LeftButton, Qt.NoModifier, ed2.rect().center())
        self._app.processEvents()
        self.assertIsNone(ed2._drag_button)

    def test_interactive_cook_updates_cube_size_before_mouse_release(self):
        from pxr import UsdGeom
        from usd_composer.core.evaluator import Evaluator
        from usd_composer.core.graph import NodeGraph
        from usd_composer.ui.graph_viewport_bridge import GraphViewportBridgeMixin

        graph = NodeGraph()
        cube = NodeRegistry.create("cube")
        graph.add_node(cube)
        graph.display_node_id = cube.id
        ev = Evaluator(graph)

        stages = []

        class _DummyVP:
            def set_stage(self, st):
                stages.append(st)

        class _DummyInst:
            widget = _DummyVP()

        class _DummyWorkspace:
            def get_instances_by_type(self, t):
                return [_DummyInst()] if t == "viewport" else []

        class _DummyTransport:
            current_frame = 0.0

        class _Harness(GraphViewportBridgeMixin):
            def __init__(self):
                self.graph = graph
                self.evaluator = ev
                self.workspace = _DummyWorkspace()
                self.transport_bar = _DummyTransport()
                self.scene_inspector_dock = None

        h = _Harness()
        cube_prim_path = cube.get_target_prim_paths(evaluate=True)[0]
        init_stage = ev.evaluate_to_node(cube.id, time_code=0.0)
        self.assertAlmostEqual(UsdGeom.Cube(init_stage.GetPrimAtPath(cube_prim_path)).GetSizeAttr().Get(), 2.0)

        h._on_parameter_interactive_changed(cube.id, "size", 5.5)
        self.assertTrue(stages, "Cube size interactive scrub must cook and push updated stage immediately")
        self.assertAlmostEqual(UsdGeom.Cube(stages[-1].GetPrimAtPath(cube_prim_path)).GetSizeAttr().Get(), 5.5)

    def test_interactive_light_radius_syncs_wireframe_shading_and_dirty_bits(self):
        from pxr import Usd, UsdGeom, UsdLux
        from usd_composer.renderer.dirty_tracker import DirtyBits, StageDeltaTracker
        from usd_composer.renderer.geometry import RenderLightBatch, RenderLightInfo
        from usd_composer.renderer.pipeline import UsdStageGLRenderer

        # 1. Verify DirtyBits keeps geometry radius separate from light radius
        st = Usd.Stage.CreateInMemory()
        sph_geom = UsdGeom.Sphere.Define(st, "/World/geo_sphere")
        sp_light = UsdLux.SphereLight.Define(st, "/World/sph_light")
        tracker = StageDeltaTracker()
        tracker.attach(st)
        tracker.consume()
        sph_geom.GetRadiusAttr().Set(3.0)
        bits_geom, _ = tracker.consume()
        self.assertTrue(bits_geom & DirtyBits.TOPOLOGY)
        self.assertFalse(bits_geom & DirtyBits.LIGHT)
        sp_light.GetRadiusAttr().Set(2.0)
        bits_light, _ = tracker.consume()
        self.assertTrue(bits_light & DirtyBits.LIGHT)

        # 2. Verify SphereLight.radius interactive sync updates RenderLightInfo + RenderLightBatch + Pathtracer
        renderer = UsdStageGLRenderer()
        renderer.stage_meters_per_unit = 1.0
        node = NodeRegistry.create("spherelight")
        prim_path = node.get_target_prim_paths(evaluate=True)[0]
        sl = RenderLightInfo(
            prim_path=prim_path,
            position=(0.0, 2.0, 0.0),
            light_type=1,
            direction=(0.0, -1.0, 0.0),
            intensity=1.0,
            color=(1.0, 1.0, 1.0),
            radius=0.5,
            size=(1.0, 1.0),
        )
        sl.raw_area_scale = 1.0
        lb = RenderLightBatch(
            prim_path=prim_path,
            light_type="SphereLight",
            wire_lines=None,
            transform_matrix=None,
            color=(1.0, 0.8, 0.2),
            world_pos=None,
        )
        renderer.scene_lights.append(sl)
        renderer.light_batches.append(lb)

        pt_calls = []

        class _MockPT:
            def mark_stage_changed(self, r):
                pt_calls.append(("mark", r is renderer))

        class _MockVP:
            def __init__(self):
                self.renderer = renderer
                self.pathtracer = _MockPT()
                self.updates = 0
                self.pt_interactive = []

            def notify_pathtracer_interactive(self, geometry_changed=False):
                self.pt_interactive.append(geometry_changed)

            def update(self):
                self.updates += 1

        vp = _MockVP()
        handled = node.apply_interactive_viewport_sync("radius", 2.5, [vp], [])
        self.assertTrue(handled)
        self.assertAlmostEqual(sl.radius, 2.5)
        self.assertEqual(sl.size, (5.0, 5.0))
        self.assertIsNotNone(lb.wire_lines)
        self.assertAlmostEqual(float(lb.wire_lines[:, 0].max()), 2.5, places=4)
        self.assertGreater(vp.updates, 0)
        self.assertEqual(pt_calls, [("mark", True)])
        self.assertEqual(vp.pt_interactive, [False])

    def test_solaris_declarative_and_multiparm_interactive_sliders_do_not_spam_undo(self):
        from PySide6.QtGui import QUndoStack

        panel = ParameterPanel()
        self.addCleanup(panel.close)
        undo_stack = QUndoStack(panel)
        panel.undo_stack = undo_stack

        ref = NodeRegistry.create("reference")
        panel.set_node(ref)
        self._app.processEvents()

        interactive_events = []
        panel.parameter_interactive_changed.connect(
            lambda nid, pname, val: interactive_events.append((nid, pname, val))
        )

        # 1. Declarative Solaris grid slider (multiinput_primcount) must emit interactive signal without pushing Undo
        mi_cnt_w = panel.param_widgets.get("multiinput_primcount")
        self.assertIsNotNone(mi_cnt_w)
        mi_cnt_w.interactiveValueChanged.emit(3)
        self.assertEqual(undo_stack.count(), 0)
        self.assertTrue(any(e[1] == "multiinput_primcount" and e[2] == 3 for e in interactive_events))

        # 2. Multiparm entry slider (timeoffset) must emit interactive signal without pushing Undo
        from usd_composer.ui.parameters.solaris_ui import ReferenceEntriesMultiparmWidget
        ref_mp = panel.form_container.findChild(ReferenceEntriesMultiparmWidget)
        self.assertIsNotNone(ref_mp)
        sliders = ref_mp.findChildren(NumericSliderWidget)
        self.assertTrue(sliders)
        sliders[0].interactiveValueChanged.emit(2)
        self.assertEqual(undo_stack.count(), 0)
        self.assertTrue(any(e[1] == "references" for e in interactive_events))

    def test_inherits_and_specializes_shared_arc_base(self):
        from pxr import Sdf, Usd, UsdGeom
        from usd_composer.nodes.composition.inherits import InheritsNode
        from usd_composer.nodes.composition.specializes import SpecializesNode

        st = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(st, "/_class_prop")
        UsdGeom.Xform.Define(st, "/_base_prop")
        UsdGeom.Xform.Define(st, "/World/geo/prop1")

        inh = InheritsNode()
        out_st, _ = inh.cook(st, st.GetRootLayer())
        prim_inh = out_st.GetPrimAtPath("/World/geo/prop1")
        self.assertEqual([str(p) for p in prim_inh.GetInherits().GetAllDirectInherits()], ["/_class_prop"])

        spec = SpecializesNode()
        out_st2, _ = spec.cook(out_st, out_st.GetRootLayer())
        prim_spec = out_st2.GetPrimAtPath("/World/geo/prop1")
        spec_list = out_st2.GetEditTarget().GetPrimSpecForScenePath("/World/geo/prop1").specializesList
        self.assertIn(Sdf.Path("/_base_prop"), list(spec_list.prependedItems) + list(spec_list.addedItems))
        self.assertTrue(prim_spec.HasAuthoredSpecializes())

    def test_join_next_and_plain_section_card_declarative_layouts(self):
        from PySide6.QtWidgets import QHBoxLayout, QLabel
        from usd_composer.core.parameters import Parameter, ParamType
        from usd_composer.nodes.base import BaseNode
        from usd_composer.ui.parameters.widget_factory import CollapsibleSectionCard, PlainSectionCard

        class _GenericJoinedNode(BaseNode):
            node_type = "_test_generic_joined"
            nice_name = "Generic Joined"

            def _init_parameters(self):
                self.add_parameter(Parameter("gate", "Gate", ParamType.BOOL, False))
                self.add_parameter(Parameter("left_str", "Left", ParamType.STRING, "a", join_next=True))
                self.add_parameter(Parameter("right_str", "Right", ParamType.STRING, "b", enabled_when_param="gate"))

        panel = ParameterPanel()
        self.addCleanup(panel.close)
        gnode = _GenericJoinedNode()
        panel.set_node(gnode)
        self._app.processEvents()

        lw = panel.param_widgets.get("left_str")
        rw = panel.param_widgets.get("right_str")
        self.assertIsNotNone(lw)
        self.assertIsNotNone(rw)
        # Same immediate parent container & QHBoxLayout in generic ParameterPanel
        self.assertIs(lw.parentWidget(), rw.parentWidget())
        self.assertIsInstance(lw.parentWidget().layout(), QHBoxLayout)
        self.assertFalse(rw.isEnabled())
        gnode.set_param_value("gate", True)
        panel.set_node(gnode)
        self._app.processEvents()
        self.assertTrue(panel.param_widgets["right_str"].isEnabled())

        class _PlainAndJoinedSolarisNode(BaseNode):
            node_type = "_test_plain_joined_solaris"
            nice_name = "Plain & Joined Solaris"

            def _init_parameters(self):
                self.add_parameter(Parameter("a", "First", ParamType.STRING, "x", section="Block", section_style="plain", join_next=True))
                self.add_parameter(Parameter("b", "Second", ParamType.STRING, "y", section="Block", section_style="plain"))
                self.add_parameter(Parameter("c", "Frameless", ParamType.FLOAT, 1.0, section="", section_style="plain"))

        snode = _PlainAndJoinedSolarisNode()
        panel.set_node(snode)
        self._app.processEvents()

        plain_cards = panel.form_container.findChildren(PlainSectionCard)
        self.assertEqual(len(plain_cards), 2)
        self.assertEqual(len(panel.form_container.findChildren(CollapsibleSectionCard)), 0)
        hdrs = [c.findChild(QLabel, "UcPlainSectionHeader") for c in plain_cards]
        self.assertIsNotNone(hdrs[0])
        self.assertIn("Block", hdrs[0].text())
        self.assertIsNone(hdrs[1])
        self.assertIs(panel.param_widgets["a"].parentWidget(), panel.param_widgets["b"].parentWidget())
        self.assertIsInstance(panel.param_widgets["a"].parentWidget().layout(), QHBoxLayout)

    def test_generic_multiparm_widget_schema_add_edit_interactive_and_remove(self):
        from PySide6.QtGui import QUndoStack
        from PySide6.QtWidgets import QHBoxLayout, QLineEdit
        from usd_composer.core.parameters import Parameter, ParamType
        from usd_composer.nodes.base import BaseNode

        class _GenericMultiparmNode(BaseNode):
            node_type = "_test_generic_multiparm"
            nice_name = "Generic Multiparm"

            def _init_parameters(self):
                self.add_parameter(
                    Parameter(
                        name="rules",
                        label="Rules",
                        param_type=ParamType.MULTIPARM,
                        default=[],
                        multiparm_item_label="Rule",
                        multiparm_schema=[
                            Parameter("key", "Key", ParamType.STRING, "k0", join_next=True),
                            Parameter("weight", "Weight", ParamType.FLOAT, 2.5, min_value=0.0, max_value=10.0),
                        ],
                    )
                )

        panel = ParameterPanel()
        self.addCleanup(panel.close)
        undo_stack = QUndoStack(panel)
        panel.undo_stack = undo_stack
        mnode = _GenericMultiparmNode()
        panel.set_node(mnode)
        self._app.processEvents()

        mp = panel.form_container.findChild(GenericMultiparmWidget)
        self.assertIsNotNone(mp)

        interactive_events = []
        panel.parameter_interactive_changed.connect(lambda nid, pname, val: interactive_events.append((nid, pname, val)))

        from usd_composer.ui.parameters.widget_factory import CollapsibleSectionCard

        mp.add_entry()
        self._app.processEvents()
        self.assertEqual(len(mnode.get_param_value("rules")), 1)
        self.assertEqual(mnode.get_param_value("rules")[0]["key"], "k0")
        self.assertAlmostEqual(mnode.get_param_value("rules")[0]["weight"], 2.5)

        cards = mp.findChildren(CollapsibleSectionCard)
        self.assertEqual(len(cards), 1)
        card = cards[0]
        edits = card.body.findChildren(QLineEdit)
        sliders = card.body.findChildren(NumericSliderWidget)
        self.assertTrue(edits and sliders)
        # First child (key) and second child (weight) share horizontal row layout
        self.assertIsInstance(edits[0].parentWidget().layout(), QHBoxLayout)

        before_undo = undo_stack.count()
        sliders[0].interactiveValueChanged.emit(4.25)
        self.assertEqual(undo_stack.count(), before_undo)
        self.assertTrue(any(p == "rules" for _, p, _ in interactive_events))

        card.delete_btn.click()
        self._app.processEvents()
        self.assertEqual(len(mnode.get_param_value("rules")), 0)

    def test_vectors_2d_3d_4d_label_inline_show_label_and_nested_containers(self):
        from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QTabWidget
        from usd_composer.core.parameters import Parameter, ParamType
        from usd_composer.nodes.base import BaseNode

        class _RichLayoutNode(BaseNode):
            node_type = "_test_rich_layout"
            nice_name = "Rich Layout"

            def _init_parameters(self):
                c_nested = [("Main Tab", "tab"), ("Outer Collapsible", "collapsible"), ("Inner Simple", "simple")]
                self.add_parameter(Parameter("v2", "Float 2", ParamType.VEC2, [1.5, 2.5], containers=c_nested))
                self.add_parameter(Parameter("v4", "Float 4", ParamType.VEC4, [1.0, 2.0, 3.0, 4.0], containers=c_nested))
                self.add_parameter(Parameter("i2", "Int 2", ParamType.INT2, [10, 20], containers=c_nested))
                self.add_parameter(Parameter("i4", "Int 4", ParamType.INT4, [1, 2, 3, 4], containers=c_nested))
                self.add_parameter(Parameter("note", "Centered Note", ParamType.LABEL, "Centered Note", label_align="center", containers=c_nested))
                self.add_parameter(Parameter("nolbl", "Hidden Lbl", ParamType.FLOAT, 3.0, show_label=False, containers=c_nested))
                self.add_parameter(Parameter("chk_std", "Standard Bool", ParamType.BOOL, False, inline=False, containers=c_nested))
                self.add_parameter(Parameter("chk_inl", "Inline Bool", ParamType.BOOL, True, inline=True, containers=c_nested))
                self.add_parameter(Parameter("btn_a", "Run A", ParamType.BUTTON, "", join_next=True, containers=c_nested))
                self.add_parameter(Parameter("btn_b", "Run B", ParamType.BUTTON, "", containers=c_nested))

        panel = ParameterPanel()
        self.addCleanup(panel.close)
        rnode = _RichLayoutNode()
        panel.set_node(rnode)
        self._app.processEvents()

        # Verify nested containers: QTabWidget -> CollapsibleSectionCard -> PlainSectionCard
        tabs = panel.form_container.findChildren(QTabWidget)
        self.assertEqual(len(tabs), 1)
        colls = tabs[0].findChildren(CollapsibleSectionCard)
        self.assertEqual(len(colls), 1)
        plains = colls[0].findChildren(PlainSectionCard)
        self.assertEqual(len(plains), 1)

        # Verify 2D/4D float & int vectors + integer rounding semantics
        v2w = panel.param_widgets["v2"]
        i4w = panel.param_widgets["i4"]
        self.assertIsInstance(v2w, VectorWidget)
        self.assertEqual(len(v2w.edits), 2)
        self.assertFalse(v2w.is_int)
        self.assertIsInstance(i4w, VectorWidget)
        self.assertEqual(len(i4w.edits), 4)
        self.assertTrue(i4w.is_int)
        self.assertEqual(i4w._collect_values(), [1, 2, 3, 4])

        # Verify Label alignment + hidden row label + inline vs non-inline checkbox + joined buttons
        note_w = panel.param_widgets["note"]
        self.assertIsInstance(note_w, QLabel)
        self.assertTrue(bool(note_w.alignment() & Qt.AlignHCenter))
        self.assertNotIn("nolbl", panel.param_widgets.get("__custom_node_widget__")._label_by_param)
        self.assertEqual(panel.param_widgets["chk_std"].text(), "")
        self.assertEqual(panel.param_widgets["chk_inl"].text(), "Inline Bool")

        btn_a = panel.param_widgets["btn_a"]
        btn_b = panel.param_widgets["btn_b"]
        self.assertIsInstance(btn_a, QPushButton)
        self.assertIsInstance(btn_b, QPushButton)
        self.assertIs(btn_a.parentWidget(), btn_b.parentWidget())
        self.assertIsInstance(btn_a.parentWidget().layout(), QHBoxLayout)

    def test_dynamic_widget_catalog_discovery_in_node_builder(self):
        import ast
        import importlib.util
        import os

        spec_id = "_test_dynamic_widget"
        register_palette_widget(
            ParameterWidgetSpec(
                id=spec_id,
                label="Dynamic Test Widget",
                category="Custom Dynamic",
                param_type="string",
                base_name="dyn_val",
                base_label="Dynamic Value",
                default="hello",
                supports_placeholder=True,
            )
        )
        try:
            nb_path = os.path.join(os.path.dirname(__file__), "..", "scratch", "poc_node_builder.py")
            mod_spec = importlib.util.spec_from_file_location("_poc_node_builder_test", nb_path)
            nb_mod = importlib.util.module_from_spec(mod_spec)
            sys.modules[mod_spec.name] = nb_mod
            mod_spec.loader.exec_module(nb_mod)

            win = nb_mod.NodeBuilderWindow()
            self.addCleanup(win.close)
            self._app.processEvents()

            found = False
            for i in range(win.palette.topLevelItemCount()):
                cat_it = win.palette.topLevelItem(i)
                if cat_it.text(0) == "Custom Dynamic":
                    for j in range(cat_it.childCount()):
                        if cat_it.child(j).data(0, Qt.UserRole) == spec_id:
                            found = True
            self.assertTrue(found, "Newly registered ParameterWidgetSpec must appear dynamically in NodeBuilderWindow palette")

            win._on_palette_dropped(spec_id, None, 0)
            self._app.processEvents()
            code = win.code_edit.toPlainText()
            ast.parse(code)
            self.assertIn("dyn_val_1", code)
        finally:
            unregister_palette_widget(spec_id)


if __name__ == "__main__":
    unittest.main()
