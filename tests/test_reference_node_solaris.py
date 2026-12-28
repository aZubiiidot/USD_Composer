import os
import shutil
import tempfile
import unittest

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
from PySide6.QtWidgets import QApplication
from pxr import Usd
from usd_composer.core.graph import NodeGraph
from usd_composer.core.evaluator import Evaluator
from usd_composer.core.stage_cache import StageCache
from usd_composer.nodes.base import NodeRegistry
from usd_composer.ui.parameters.parameter_panel import ParameterPanel
from usd_composer.ui.parameters.solaris_ui import MultiInputOverridesWidget, SolarisDeclarativeNodeWidget
from usd_composer.ui.parameters.widget_factory import BaseMultiparmWidget


class TestReferenceNodeSolaris(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_dual_sockets_and_multi_input_cook(self):
        graph = NodeGraph()
        ref = NodeRegistry.create("reference", name="reference1")
        self.assertEqual(len(ref.inputs), 2)
        self.assertEqual(ref.inputs[0].name, "input")
        self.assertFalse(ref.inputs[0].multi_input)
        self.assertEqual(ref.inputs[1].name, "multi_inputs")
        self.assertTrue(ref.inputs[1].multi_input)

        p_base = NodeRegistry.create("primitive", name="base_prim")
        p_base.set_param_value("prim_path", "/Base")
        p1 = NodeRegistry.create("primitive", name="null2")
        p1.set_param_value("prim_path", "/CubeA")
        p2 = NodeRegistry.create("primitive", name="null3")
        p2.set_param_value("prim_path", "/SphereB")

        graph.add_node(p_base)
        graph.add_node(p1)
        graph.add_node(p2)
        graph.add_node(ref)

        graph.connect(p_base.id, "output", ref.id, "input")
        graph.connect(p1.id, "output", ref.id, "multi_inputs")
        graph.connect(p2.id, "output", ref.id, "multi_inputs")

        ev = Evaluator(graph, StageCache())
        stage = ev.evaluate_to_node(ref.id)
        self.assertIsNotNone(stage)
        self.assertTrue(stage.GetPrimAtPath("/Base").IsValid())
        self.assertTrue(stage.GetPrimAtPath("/null2").IsValid())
        self.assertTrue(stage.GetPrimAtPath("/null3").IsValid())
        self.assertEqual(ref.get_param_value("multiinput_primpath"), "/@sourcename")
        self.assertEqual(len(ref.get_param_value("references")), 1)

    def test_multiparm_count_and_internal_arcs(self):
        graph = NodeGraph()
        p_base = NodeRegistry.create("primitive", name="src")
        p_base.set_param_value("prim_path", "/ProtoPrim")
        ref = NodeRegistry.create("reference", name="ref_multi")
        ref.set_param_value("references", [
            {
                "enable": True,
                "action": "Create New Primitives",
                "primpath": "/Inst",
                "primcount": 3,
                "reftype": "Inherit From First Input",
                "refprim": "Reference Specific Primitive",
                "refprimpath": "/ProtoPrim",
            }
        ])
        graph.add_node(p_base)
        graph.add_node(ref)
        graph.connect(p_base.id, "output", ref.id, "input")

        ev = Evaluator(graph, StageCache())
        stage = ev.evaluate_to_node(ref.id)
        self.assertIsNotNone(stage)
        for idx in (1, 2, 3):
            prim = stage.GetPrimAtPath(f"/Inst{idx}")
            self.assertTrue(prim.IsValid())
            self.assertIn("/ProtoPrim", [str(p) for p in prim.GetInherits().GetAllDirectInherits()])

    def test_parameter_panel_renders_three_tabs(self):
        ref = NodeRegistry.create("reference", name="reference_ui")
        panel = ParameterPanel()
        panel.set_node(ref)
        widgets = panel.findChildren(SolarisDeclarativeNodeWidget)
        self.assertEqual(len(widgets), 1)
        tabs = widgets[0].tabs
        self.assertIsNotNone(tabs)
        self.assertEqual(tabs.count(), 3)
        self.assertEqual(tabs.tabText(0), "References")
        self.assertEqual(tabs.tabText(1), "Created Primitives")
        self.assertEqual(tabs.tabText(2), "Composition")
        from usd_composer.ui.parameters.expression_completer import ExpressionLineEdit
        edits = widgets[0].findChildren(ExpressionLineEdit)
        self.assertGreaterEqual(len(edits), 5)
        self.assertTrue(all(e.node is ref for e in edits))

    def test_undo_command_and_tree_expand_referenced_file(self):
        import os
        import tempfile
        from PySide6.QtGui import QUndoStack
        from usd_composer.core.undo import SetParameterCommand
        from usd_composer.ui.scene_graph.outliner_tree import SceneGraphTree

        with tempfile.TemporaryDirectory() as td:
            usd_path = os.path.join(td, "asset.usda").replace("\\", "/")
            s = Usd.Stage.CreateNew(usd_path)
            root = s.DefinePrim("/AssetRoot", "Xform")
            s.DefinePrim("/AssetRoot/ChildMesh", "Mesh")
            s.SetDefaultPrim(root)
            s.GetRootLayer().Save()

            graph = NodeGraph()
            ref = NodeRegistry.create("reference", name="reference1")
            graph.add_node(ref)
            undo = QUndoStack()
            entries = [{"enable": True, "primpath": "/$OS", "primcount": 1, "reftype": "Reference File", "filepath": usd_path}]
            undo.push(SetParameterCommand(ref, "references", ref.get_param_value("references"), entries))

            ev = Evaluator(graph, StageCache())
            stage = ev.evaluate_to_node(ref.id)
            self.assertTrue(stage.GetPrimAtPath("/reference1/ChildMesh").IsValid())

            tree = SceneGraphTree()
            tree.set_stage(stage)
            ref_item = tree._prim_items_map.get("/reference1")
            self.assertIsNotNone(ref_item)
            self.assertGreater(ref_item.childCount(), 0)
            tree._on_item_expanded(ref_item)
            self.assertIn("/reference1/ChildMesh", tree._prim_items_map)

    def test_multiple_reference_entries_do_not_mix_parameters(self):
        from usd_composer.ui.parameters.widget_factory import FilePickerWidget

        ref = NodeRegistry.create("reference", name="ref_multi_ui")
        panel = ParameterPanel()
        panel.set_node(ref)
        rw = panel.findChild(SolarisDeclarativeNodeWidget)
        self.assertIsNotNone(rw)
        mp = rw.findChild(BaseMultiparmWidget)
        self.assertIsNotNone(mp)
        mp.add_entry()
        QApplication.processEvents()

        pickers = rw.findChildren(FilePickerWidget)
        self.assertEqual(len(pickers), 2)
        pickers[0].valueChanged.emit("C:/first_asset.usda")
        pickers[1].valueChanged.emit("C:/second_asset.usda")

        entries = ref.get_param_value("references")
        self.assertEqual(entries[0]["filepath"], "C:/first_asset.usda")
        self.assertEqual(entries[1]["filepath"], "C:/second_asset.usda")

        # Updating entry 0 again must not overwrite entry 1
        pickers[0].valueChanged.emit("C:/updated_first.usda")
        entries = ref.get_param_value("references")
        self.assertEqual(entries[0]["filepath"], "C:/updated_first.usda")
        self.assertEqual(entries[1]["filepath"], "C:/second_asset.usda")

    def test_scene_graph_layers_preserves_selection_across_recook(self):
        from usd_composer.ui.scene_graph.layers_panel import SceneGraphLayers

        graph = NodeGraph()
        p = NodeRegistry.create("primitive", name="prim1")
        graph.add_node(p)
        ev = Evaluator(graph, StageCache())
        st1 = ev.evaluate_to_node(p.id)

        layers_panel = SceneGraphLayers()
        layers_panel.set_stage(st1)
        root_it = layers_panel.tree.topLevelItem(0)
        self.assertIsNotNone(root_it)
        self.assertGreater(root_it.childCount(), 0)
        lop_it = root_it.child(0)
        lop_it.setSelected(True)
        layers_panel._on_item_clicked(lop_it, 0)

        # Re-cook with updated stage
        p.set_param_value("prim_path", "/UpdatedPrim")
        st2 = ev.evaluate_to_node(p.id)
        layers_panel.set_stage(st2)

        selected = layers_panel.tree.selectedItems()
        self.assertEqual(len(selected), 1)
        self.assertIn("prim1", selected[0].text(0))

    def test_keep_last_param_panel_and_tree_layers_follow_node_selection(self):
        from usd_composer.ui.main_window import ComposerMainWindow

        win = ComposerMainWindow()
        n1 = NodeRegistry.create("primitive", name="nodeA")
        n1.set_param_value("prim_path", "/PrimA")
        n2 = NodeRegistry.create("primitive", name="nodeB")
        n2.set_param_value("prim_path", "/PrimB")
        win.graph.add_node(n1)
        win.graph.add_node(n2)
        win.graph.set_display_node(n1.id)
        win._cook_graph()

        # Select n2 while display flag stays on n1
        win._on_node_selected(n2.id)
        self.assertEqual(win.param_panel.current_node.id, n2.id)
        self.assertIn("/PrimB", win.scene_tree._prim_items_map)
        self.assertIsNotNone(win.viewport_3d.stage)
        self.assertTrue(win.viewport_3d.stage.GetPrimAtPath("/PrimA").IsValid())
        self.assertFalse(win.viewport_3d.stage.GetPrimAtPath("/PrimB").IsValid())

        # Deselect in node editor (click empty space): ParameterPanel keeps n2
        win._on_node_selected("")
        self.assertEqual(win.param_panel.current_node.id, n2.id)
        win.close()

    def test_tree_solaris_color_coding_and_invalid_kind(self):
        from usd_composer.ui.scene_graph.outliner_tree import SceneGraphTree

        st = Usd.Stage.CreateInMemory()
        # 1. Invalid: Xform (no kind) -> component
        xf = st.DefinePrim("/BadParent", "Xform")
        bad_comp = st.DefinePrim("/BadParent/Chair", "Xform")
        Usd.ModelAPI(bad_comp).SetKind("component")

        # 2. Valid: assembly -> group -> component -> subcomponent
        asm = st.DefinePrim("/Set", "Xform")
        Usd.ModelAPI(asm).SetKind("assembly")
        grp = st.DefinePrim("/Set/Props", "Xform")
        Usd.ModelAPI(grp).SetKind("group")
        good_comp = st.DefinePrim("/Set/Props/Table", "Xform")
        Usd.ModelAPI(good_comp).SetKind("component")
        subc = st.DefinePrim("/Set/Props/Table/Leg", "Xform")
        Usd.ModelAPI(subc).SetKind("subcomponent")

        # 3. Invalid: subcomponent outside component
        bad_sub = st.DefinePrim("/Set/LooseSub", "Xform")
        Usd.ModelAPI(bad_sub).SetKind("subcomponent")

        # 4. Composition & Inactive colors
        ref_p = st.DefinePrim("/RefPrim", "Xform")
        ref_p.GetReferences().AddReference("", "/Set")
        pay_p = st.DefinePrim("/PayPrim", "Xform")
        pay_p.GetPayloads().AddPayload("", "/Set")
        inact_p = st.DefinePrim("/InactivePrim", "Xform")
        inact_p.SetActive(False)

        tree = SceneGraphTree()
        tree._expanded_paths.update({"/BadParent", "/Set", "/Set/Props", "/Set/Props/Table"})
        tree.set_stage(st)

        self.assertEqual(tree._prim_items_map["/BadParent/Chair"].text(2), "! component")
        self.assertEqual(tree._prim_items_map["/BadParent/Chair"].foreground(2).color().name(), "#e05d36")
        self.assertEqual(tree._prim_items_map["/Set/Props/Table"].text(2), "component")
        self.assertEqual(tree._prim_items_map["/Set/Props/Table/Leg"].text(2), "subcomponent")
        self.assertEqual(tree._prim_items_map["/Set/LooseSub"].text(2), "! subcomponent")
        self.assertEqual(tree._prim_items_map["/RefPrim"].foreground(0).color().name(), "#33c433")
        self.assertEqual(tree._prim_items_map["/PayPrim"].foreground(0).color().name(), "#dcb135")
        self.assertEqual(tree._prim_items_map["/InactivePrim"].foreground(0).color().name(), "#777777")

    def test_reference_auto_parent_kinds_automatic_and_subcomponent(self):
        import os
        import tempfile
        from usd_composer.ui.scene_graph.outliner_tree import SceneGraphTree

        with tempfile.TemporaryDirectory() as td:
            usd_path = os.path.join(td, "prop.usda").replace("\\", "/")
            s = Usd.Stage.CreateNew(usd_path)
            root = s.DefinePrim("/PropAsset", "Xform")
            Usd.ModelAPI(root).SetKind("component")
            s.SetDefaultPrim(root)
            s.GetRootLayer().Save()

            # Case 1: Automatic -> /Hello (group) / Bello (group) / PropAsset (component)
            graph = NodeGraph()
            ref = NodeRegistry.create("reference", name="reference1")
            ref.set_param_value("references", [{
                "enable": True,
                "action": "Create New Primitives",
                "primpath": "/Hello/Bello/$DEFAULTPRIMITIVE",
                "primcount": 1,
                "reftype": "Reference File",
                "filepath": usd_path,
                "refprim": "Reference Automatically Chosen Primitive",
            }])
            graph.add_node(ref)
            ev = Evaluator(graph, StageCache())
            st = ev.evaluate_to_node(ref.id)
            self.assertEqual(Usd.ModelAPI(st.GetPrimAtPath("/Hello")).GetKind(), "group")
            self.assertEqual(Usd.ModelAPI(st.GetPrimAtPath("/Hello/Bello")).GetKind(), "group")
            self.assertEqual(Usd.ModelAPI(st.GetPrimAtPath("/Hello/Bello/PropAsset")).GetKind(), "component")

            tree = SceneGraphTree()
            tree._expanded_paths.update({"/Hello", "/Hello/Bello"})
            tree.set_stage(st)
            self.assertEqual(tree._prim_items_map["/Hello/Bello/PropAsset"].text(2), "component")

            # Case 2: Subcomponent -> /Hello (group) / Bello (component) / PropAsset (subcomponent)
            ref.set_param_value("prim_kind", "Subcomponent")
            st2 = ev.evaluate_to_node(ref.id)
            self.assertEqual(Usd.ModelAPI(st2.GetPrimAtPath("/Hello")).GetKind(), "group")
            self.assertEqual(Usd.ModelAPI(st2.GetPrimAtPath("/Hello/Bello")).GetKind(), "component")
            self.assertEqual(Usd.ModelAPI(st2.GetPrimAtPath("/Hello/Bello/PropAsset")).GetKind(), "subcomponent")

            tree.set_stage(st2)
            self.assertEqual(tree._prim_items_map["/Hello/Bello/PropAsset"].text(2), "subcomponent")

    def test_project_save_load_restores_ui_camera_flags_and_selection(self):
        import os
        import tempfile
        from pxr import Gf
        from usd_composer.ui.main_window import ComposerMainWindow

        with tempfile.TemporaryDirectory() as td:
            proj_path = os.path.join(td, "workspace_state.aZusd")
            w1 = ComposerMainWindow()
            n1 = NodeRegistry.create("primitive", name="p1")
            n1.set_param_value("prim_path", "/P1")
            n2 = NodeRegistry.create("primitive", name="p2")
            n2.set_param_value("prim_path", "/P2")
            w1.graph.add_node(n1)
            w1.graph.add_node(n2)
            w1.graph.set_display_node(n1.id)
            w1._cook_graph()
            w1._on_node_selected(n2.id)

            w1.viewport_3d.camera.target = Gf.Vec3d(1.0, 2.0, 3.0)
            w1.viewport_3d.camera.distance = 25.5
            w1.viewport_3d.camera.yaw = 120.0
            w1.viewport_3d.camera.active_camera_path = "/cam1"
            w1.viewport_3d.show_grid = False
            w1.viewport_3d.renderer.lighting_mode = "Default Lights"
            w1.viewport_3d.renderer.enable_shadows = True
            w1.scene_details.btn_show_right.setChecked(True)
            w1.scene_layers.btn_hide_ascii.setChecked(True)
            w1.scene_tree.select_prims(["/P2"])

            self.assertTrue(w1.project.save_project(proj_path, ui_state=w1.collect_ui_state()))
            w1.close()

            w2 = ComposerMainWindow()
            self.assertTrue(w2.project.load_project(proj_path))
            w2._cook_graph()
            w2.apply_ui_state(w2.project.ui_state)

            self.assertEqual(w2.graph.display_node_id, n1.id)
            self.assertEqual(w2.param_panel.current_node.id, n2.id)
            self.assertEqual(list(w2.viewport_3d.camera.target), [1.0, 2.0, 3.0])
            self.assertAlmostEqual(w2.viewport_3d.camera.distance, 25.5)
            self.assertAlmostEqual(w2.viewport_3d.camera.yaw, 120.0)
            self.assertEqual(w2.viewport_3d.camera.active_camera_path, "/cam1")
            self.assertFalse(w2.viewport_3d.show_grid)
            self.assertEqual(w2.viewport_3d.renderer.lighting_mode, "Default Lights")
            self.assertTrue(w2.viewport_3d.renderer.enable_shadows)
            self.assertTrue(w2.scene_details.btn_show_right.isChecked())
            self.assertFalse(w2.scene_layers.btn_show_ascii.isChecked())
            self.assertEqual(w2.scene_tree.get_selected_prims(), ["/P2"])
            w2.close()

    def test_multi_node_wire_drag_and_override_reorder(self):
        from PySide6.QtCore import Qt, QPointF
        from PySide6.QtWidgets import QGraphicsSceneMouseEvent
        from PySide6.QtCore import QEvent
        from usd_composer.ui.main_window import ComposerMainWindow

        win = ComposerMainWindow()
        p1 = NodeRegistry.create("primitive", name="prim1")
        p2 = NodeRegistry.create("primitive", name="prim2")
        ref = NodeRegistry.create("reference", name="ref_multi")
        p1.pos_x, p1.pos_y = 0.0, 0.0
        p2.pos_x, p2.pos_y = 140.0, 0.0
        ref.pos_x, ref.pos_y = 70.0, 140.0
        win.graph.add_node(p1)
        win.graph.add_node(p2)
        win.graph.add_node(ref)

        scene = win.shared_node_scene
        ni1 = scene.node_items[p1.id]
        ni2 = scene.node_items[p2.id]
        ni_ref = scene.node_items[ref.id]
        ni1.setSelected(True)
        ni2.setSelected(True)

        # Simulate multi-node output drag from ni1's output to ni_ref's multi_inputs
        out1 = ni1.output_sockets["output"]
        in_multi = ni_ref.input_sockets["multi_inputs"]

        ev_press = QGraphicsSceneMouseEvent(QEvent.GraphicsSceneMousePress)
        ev_press.setScenePos(out1.scenePos())
        ev_press.setButton(Qt.LeftButton)
        scene.mousePressEvent(ev_press)
        self.assertIsNotNone(scene.active_drag_connection)
        self.assertEqual(len(scene.extra_drag_connections), 1)

        ev_rel = QGraphicsSceneMouseEvent(QEvent.GraphicsSceneMouseRelease)
        ev_rel.setScenePos(in_multi.scenePos())
        ev_rel.setButton(Qt.LeftButton)
        scene.mouseReleaseEvent(ev_rel)

        mi_conns = [c for c in win.graph.connections if c.target_node_id == ref.id and c.target_input == "multi_inputs"]
        self.assertEqual(len(mi_conns), 2)
        end_xs_before = {
            ci.connection.source_node_id: ci.path().pointAtPercent(1.0).x()
            for ci in scene.connection_items
            if ci.connection and ci.connection.target_node_id == ref.id
        }
        self.assertNotAlmostEqual(end_xs_before[p1.id], end_xs_before[p2.id])

        # Check compact override table & reorder
        win._on_node_selected(ref.id)
        ov_w = win.param_panel.findChild(MultiInputOverridesWidget)
        self.assertIsNotNone(ov_w)
        self.assertEqual(ov_w.override_table.verticalHeader().defaultSectionSize(), 15)
        self.assertEqual(ov_w.override_table.verticalScrollBarPolicy(), Qt.ScrollBarAlwaysOff)
        ov_w._on_override_rows_reordered([p2.id, p1.id])
        mi_conns_after = [c.source_node_id for c in win.graph.connections if c.target_node_id == ref.id and c.target_input == "multi_inputs"]
        self.assertEqual(mi_conns_after, [p2.id, p1.id])
        end_xs_after = {
            ci.connection.source_node_id: ci.path().pointAtPercent(1.0).x()
            for ci in scene.connection_items
            if ci.connection and ci.connection.target_node_id == ref.id
        }
        self.assertLess(end_xs_after[p2.id], end_xs_after[p1.id])
        win.close()

    def test_configure_layer_solaris_save_path_custom_data_and_ui(self):
        from PySide6.QtCore import Qt
        from usd_composer.ui.parameters.solaris_ui import SolarisDeclarativeNodeWidget
        from usd_composer.ui.scene_graph.layers_panel import SceneGraphLayers

        cfg = NodeRegistry.create("configure_layer", name="configurelayer1")
        self.assertFalse(cfg.get_param_value("enable_save_path"))
        self.assertEqual(cfg.get_param_value("up_axis"), "Z Axis")
        self.assertAlmostEqual(cfg.get_param_value("meters_per_unit"), 0.01)

        panel = ParameterPanel()
        panel.set_node(cfg)
        cw = panel.findChild(SolarisDeclarativeNodeWidget)
        self.assertIsNotNone(cw)

        # Wire primitive -> configure_layer (with Save Path) -> reference (multi_inputs)
        graph = NodeGraph()
        prim = NodeRegistry.create("primitive", name="primitive3")
        cfg.set_param_value("save_path", "C:/Users/test/temp.usd")
        cfg.set_param_value("custom_data", [{"name": "myInt", "type": "Integer", "value": "42"}])
        cfg.set_param_value("stage_variables", [{"name": "VAR_A", "type": "String", "value": "hello"}])
        ref = NodeRegistry.create("reference", name="reference2")
        graph.add_node(prim)
        graph.add_node(cfg)
        graph.add_node(ref)
        graph.connect(prim.id, "output", cfg.id, "input")
        graph.connect(cfg.id, "output", ref.id, "multi_inputs")

        ev = Evaluator(graph, StageCache())
        st = ev.evaluate_to_node(ref.id)
        self.assertIsNotNone(st)

        lp = SceneGraphLayers()
        lp.set_stage(st)
        root_it = lp.tree.topLevelItem(0)
        ref_it = root_it.child(0)
        self.assertEqual(ref_it.childCount(), 1)
        prim_it = ref_it.child(0)
        self.assertEqual(prim_it.text(1), "Explicit")
        self.assertEqual(prim_it.text(2), "C:/Users/test/temp.usd")

        prim_lyr = prim_it.data(0, Qt.UserRole)
        self.assertEqual(prim_lyr.customLayerData.get("myInt"), 42)
        if hasattr(prim_lyr, "expressionVariables"):
            self.assertEqual(prim_lyr.expressionVariables.get("VAR_A"), "hello")

    def test_configure_primitive_solaris_and_centralized_ui(self):
        graph = NodeGraph()
        p = NodeRegistry.create("primitive", name="prim1")
        p.set_param_value("prim_path", "/Root/GroupA/Prop")
        cfg = NodeRegistry.create("configure_primitive", name="cfgprim1")
        cfg.set_param_value("prim_path", "/Root/GroupA/Prop")
        cfg.set_param_value("kind", "Component")
        cfg.set_param_value("fix_kind_hierarchy", True)
        cfg.set_param_value("apply_draw_mode", True)
        cfg.set_param_value("draw_mode", "Bounding Box")
        cfg.set_param_value("draw_mode_color", [0.5, 0.25, 0.1])
        cfg.set_param_value("asset_name", "MyProp")
        cfg.set_param_value("custom_data", [{"name": "isHero", "type": "Boolean", "value": "true"}])

        graph.add_node(p)
        graph.add_node(cfg)
        graph.connect(p.id, "output", cfg.id, "input")

        ev = Evaluator(graph, StageCache())
        st = ev.evaluate_to_node(cfg.id)
        self.assertIsNotNone(st)
        self.assertEqual(Usd.ModelAPI(st.GetPrimAtPath("/Root")).GetKind(), "group")
        self.assertEqual(Usd.ModelAPI(st.GetPrimAtPath("/Root/GroupA")).GetKind(), "group")
        prop_prim = st.GetPrimAtPath("/Root/GroupA/Prop")
        self.assertEqual(Usd.ModelAPI(prop_prim).GetKind(), "component")
        self.assertTrue(Usd.ModelAPI(prop_prim) is not None)
        from pxr import UsdGeom
        self.assertIn("GeomModelAPI", prop_prim.GetAppliedSchemas())
        self.assertTrue(UsdGeom.ModelAPI(prop_prim).GetModelApplyDrawModeAttr().Get())
        self.assertEqual(UsdGeom.ModelAPI(prop_prim).GetModelDrawModeAttr().Get(), UsdGeom.Tokens.bounds)
        self.assertEqual(Usd.ModelAPI(prop_prim).GetAssetName(), "MyProp")
        self.assertEqual(prop_prim.GetCustomDataByKey("isHero"), True)

        # Test Textured Cards & Apply API Schemas
        cfg.set_param_value("draw_mode", "Textured Cards")
        cfg.set_param_value("card_geometry", "Box")
        cfg.set_param_value("card_texture_xneg", "C:/tex/xneg.png")
        cfg.set_param_value("api_schemas", "MaterialBindingAPI")
        st2 = ev.evaluate_to_node(cfg.id)
        p2 = st2.GetPrimAtPath("/Root/GroupA/Prop")
        self.assertIn("MaterialBindingAPI", p2.GetAppliedSchemas())
        self.assertEqual(UsdGeom.ModelAPI(p2).GetModelDrawModeAttr().Get(), UsdGeom.Tokens.cards)
        self.assertEqual(UsdGeom.ModelAPI(p2).GetModelCardGeometryAttr().Get(), UsdGeom.Tokens.box)
        self.assertEqual(UsdGeom.ModelAPI(p2).GetModelCardTextureXNegAttr().Get().path, "C:/tex/xneg.png")

        panel = ParameterPanel()
        panel.set_node(cfg)
        self.assertIsNotNone(panel.findChild(SolarisDeclarativeNodeWidget))

    def test_codeless_schema_plugin_registry_and_apply(self):
        from usd_composer.schemas import get_applied_api_schemas

        schemas = get_applied_api_schemas()
        self.assertIn("USDComposerAssetAPI", schemas)
        self.assertIn("GeomModelAPI", schemas)
        self.assertIn("MaterialBindingAPI", schemas)
        for forbidden_prefix in ("Houdini", "Husk", "Karma", "Ri"):
            self.assertFalse(
                any(s.startswith(forbidden_prefix) for s in schemas),
                f"Unexpected DCC schema with prefix {forbidden_prefix}: {schemas}",
            )

        graph = NodeGraph()
        p = NodeRegistry.create("primitive", name="prim1")
        p.set_param_value("prim_path", "/Asset")
        cfg = NodeRegistry.create("configure_primitive", name="cfg1")
        cfg.set_param_value("prim_path", "/Asset")
        cfg.set_param_value("api_schemas", "USDComposerAssetAPI")

        graph.add_node(p)
        graph.add_node(cfg)
        graph.connect(p.id, "output", cfg.id, "input")

        ev = Evaluator(graph, StageCache())
        st = ev.evaluate_to_node(cfg.id)
        self.assertIsNotNone(st)
        prim = st.GetPrimAtPath("/Asset")
        self.assertTrue(prim.IsValid())
        self.assertIn("USDComposerAssetAPI", prim.GetAppliedSchemas())
        self.assertIn("usdComposer:assetTag", prim.GetPropertyNames())
        self.assertIn("usdComposer:notes", prim.GetPropertyNames())
        self.assertIn("USDComposerAssetAPI", st.Flatten().ExportToString())

    def test_qlayout_no_warnings_on_solaris_widgets(self):
        from PySide6.QtCore import qInstallMessageHandler

        captured = []
        prev = qInstallMessageHandler(lambda mode, ctx, msg: captured.append(msg))
        try:
            panel = ParameterPanel()
            cfg_prim = NodeRegistry.create("configure_primitive", name="cfg_prim_ui")
            cfg_layer = NodeRegistry.create("configure_layer", name="cfg_layer_ui")
            panel.set_node(cfg_prim)
            panel.set_node(cfg_layer)
        finally:
            qInstallMessageHandler(prev)

        qlayout_msgs = [m for m in captured if "QLayout:" in m]
        self.assertEqual(qlayout_msgs, [], f"Unexpected QLayout warnings: {qlayout_msgs}")

    def test_viewport_geom_model_api_draw_modes(self):
        import os
        import tempfile
        from PIL import Image
        from pxr import Gf, UsdGeom
        from usd_composer.renderer import UsdStageGLRenderer

        graph = NodeGraph()
        p = NodeRegistry.create("primitive", name="prim1")
        p.set_param_value("prim_path", "/Asset/Geo")
        p.set_param_value("prim_type", "Cube")
        cfg = NodeRegistry.create("configure_primitive", name="cfg1")
        cfg.set_param_value("prim_path", "/Asset")
        cfg.set_param_value("kind", "Component")
        cfg.set_param_value("apply_draw_mode", True)
        cfg.set_param_value("draw_mode", "Bounding Box")
        cfg.set_param_value("draw_mode_color", [0.9, 0.3, 0.1])

        graph.add_node(p)
        graph.add_node(cfg)
        graph.connect(p.id, "output", cfg.id, "input")

        ev = Evaluator(graph, StageCache())
        renderer = UsdStageGLRenderer()

        # 1. Bounding Box mode: child mesh pruned, 1 bounds wire batch with custom color
        st_bounds = ev.evaluate_to_node(cfg.id)
        renderer.rebuild_from_stage(st_bounds)
        self.assertEqual(len(renderer.batches), 0)
        self.assertEqual(len(renderer.draw_mode_wire_batches), 1)
        dw = renderer.draw_mode_wire_batches[0]
        self.assertEqual(dw.prim_path, "/Asset")
        self.assertEqual(dw.mode, "bounds")
        self.assertAlmostEqual(dw.segments[0][1][0], 0.9, places=3)
        # Pick edge of bounding box (local cube [-1..1], top-front edge midpoint (0, 1, 1))
        hit_bounds = renderer.pick_prim(Gf.Ray(Gf.Vec3d(0.0, 1.0, 5.0), Gf.Vec3d(0.0, 0.0, -1.0)))
        self.assertEqual(hit_bounds, "/Asset")

        # 2. Origin Axes mode: 3 RGB axis segments
        cfg.set_param_value("draw_mode", "Origin Axes")
        st_origin = ev.evaluate_to_node(cfg.id)
        renderer.rebuild_from_stage(st_origin)
        self.assertEqual(len(renderer.batches), 0)
        self.assertEqual(len(renderer.draw_mode_wire_batches), 1)
        self.assertEqual(renderer.draw_mode_wire_batches[0].mode, "origin")
        self.assertEqual(len(renderer.draw_mode_wire_batches[0].segments), 3)
        self.assertTrue(renderer.refresh_transforms_from_stage(st_origin))

        # 3. Textured Cards mode ('Box' + real temporary PNG texture on +Z)
        with tempfile.TemporaryDirectory() as tmpdir:
            tex_path = os.path.join(tmpdir, "card_zpos.png")
            Image.new("RGBA", (8, 8), (255, 0, 0, 255)).save(tex_path)
            cfg.set_param_value("draw_mode", "Textured Cards")
            cfg.set_param_value("card_geometry", "Box")
            cfg.set_param_value("card_texture_zpos", tex_path)
            st_cards = ev.evaluate_to_node(cfg.id)
            renderer.rebuild_from_stage(st_cards)
            self.assertEqual(len(renderer.draw_mode_wire_batches), 0)
            self.assertEqual(len(renderer.batches), 6)
            self.assertTrue(all(b.prim_path == "/Asset" for b in renderer.batches))
            zpos_batches = [b for b in renderer.batches if b.diffuse_tex_path]
            self.assertEqual(len(zpos_batches), 1)
            self.assertEqual(os.path.normpath(zpos_batches[0].diffuse_tex_path), os.path.normpath(tex_path))
            self.assertTrue(zpos_batches[0].alpha_cutout)
            # Pick +Z card face at z=+1
            hit_card = renderer.pick_prim(Gf.Ray(Gf.Vec3d(0.0, 0.0, 5.0), Gf.Vec3d(0.0, 0.0, -1.0)))
            self.assertEqual(hit_card, "/Asset")

        # 4. Disable Apply Draw Mode -> normal geometry restored
        cfg.set_param_value("apply_draw_mode", False)
        st_full = ev.evaluate_to_node(cfg.id)
        renderer.rebuild_from_stage(st_full)
        self.assertEqual(len(renderer.draw_mode_wire_batches), 0)
        self.assertEqual(len(renderer.batches), 1)
        self.assertEqual(renderer.batches[0].prim_path, "/Asset/Geo")

    def test_declarative_solaris_widgets_and_clean_prim_types(self):
        from usd_composer.schemas import get_available_primitive_types
        from usd_composer.ui.parameters.solaris_ui import SolarisDeclarativeNodeWidget, has_declarative_solaris_ui

        prim_types = get_available_primitive_types()
        self.assertEqual(prim_types[0], "None")
        for forbidden in ("HoudiniFieldAsset", "HoudiniLayerInfo", "KarmaSkyDomeLight", "Capsule_1", "Cylinder_1", "DomeLight_1"):
            self.assertNotIn(forbidden, prim_types)

        cfg_layer = NodeRegistry.create("configure_layer", name="cl1")
        cfg_prim = NodeRegistry.create("configure_primitive", name="cp1")
        self.assertTrue(has_declarative_solaris_ui(cfg_layer))
        self.assertTrue(has_declarative_solaris_ui(cfg_prim))

        panel = ParameterPanel()
        panel.set_node(cfg_layer)
        self.assertIsNotNone(panel.findChild(SolarisDeclarativeNodeWidget))
        panel.set_node(cfg_prim)
        self.assertIsNotNone(panel.findChild(SolarisDeclarativeNodeWidget))

    def test_schema_pack_hot_reload_and_usda_bootstrap(self):
        from usd_composer.core.preferences import PreferencesManager
        from usd_composer.schemas import get_applied_api_schemas, apply_api_schema

        with tempfile.TemporaryDirectory() as tmpdir:
            pack_dir = os.path.join(tmpdir, "customStudioPack")
            os.makedirs(pack_dir, exist_ok=True)
            usda_file = os.path.join(pack_dir, "studio_schema.usda")
            with open(usda_file, "w", encoding="utf-8") as f:
                f.write(
                    '#usda 1.0\n'
                    'class "StudioPipelineAPI" (\n'
                    '    inherits = </APISchemaBase>\n'
                    ') {\n'
                    '    string studio:department = "layout"\n'
                    '}\n'
                )

            prefs = PreferencesManager.get_instance()
            old_dirs = list(prefs.get("usd.custom_schema_dirs", []) or [])
            try:
                prefs.set("usd.custom_schema_dirs", old_dirs + [tmpdir], save_now=False)
                schemas = get_applied_api_schemas()
                self.assertIn("StudioPipelineAPI", schemas)
                self.assertTrue(os.path.isfile(os.path.join(pack_dir, "plugInfo.json")))
                self.assertTrue(os.path.isfile(os.path.join(pack_dir, "generatedSchema.usda")))

                st = Usd.Stage.CreateInMemory()
                prim = st.DefinePrim("/TestAsset", "Xform")
                self.assertTrue(apply_api_schema(prim, "StudioPipelineAPI"))
                usda_txt = st.GetRootLayer().ExportToString()
                self.assertIn("StudioPipelineAPI", usda_txt)
                self.assertIn('studio:department = "layout"', usda_txt)
            finally:
                prefs.set("usd.custom_schema_dirs", old_dirs, save_now=False)

    def test_preferences_and_recent_projects(self):
        from usd_composer.core.preferences import PreferencesManager
        from usd_composer.ui.preferences_dialog import PreferencesDialog

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_file = os.path.join(tmpdir, "prefs.json")
            pm = PreferencesManager(config_path=cfg_file)
            self.assertEqual(pm.get("viewport.default_renderer"), "OpenGL")
            pm.set("viewport.default_renderer", "RTX")
            pm.set("viewport.low_spec_mode", True)

            proj_a = os.path.join(tmpdir, "sceneA.aZusd")
            proj_b = os.path.join(tmpdir, "sceneB.aZusd")
            with open(proj_a, "w", encoding="utf-8") as f:
                f.write("{}")
            with open(proj_b, "w", encoding="utf-8") as f:
                f.write("{}")
            pm.add_recent_project(proj_a)
            pm.add_recent_project(proj_b)

            pm2 = PreferencesManager(config_path=cfg_file)
            self.assertEqual(pm2.get("viewport.default_renderer"), "RTX")
            self.assertTrue(pm2.get("viewport.low_spec_mode"))
            recents = pm2.get_recent_projects(existing_only=True)
            self.assertEqual(len(recents), 2)
            self.assertEqual(recents[0], os.path.normpath(proj_b))

            dlg = PreferencesDialog(prefs=pm2)
            self.assertEqual(dlg.cmb_default_renderer.currentText(), "RTX")
            self.assertTrue(dlg.chk_low_spec.isChecked())
            dlg.close()

    def test_viewport_pathtracer_and_rtx_modes(self):
        from pxr import Gf, UsdGeom
        from usd_composer.renderer.pathtracer import FlatBVHBuilder
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        st = Usd.Stage.CreateInMemory()
        UsdGeom.Cube.Define(st, "/World/Cube")
        vp = GLViewportWidget()
        vp.set_stage(st)
        self.assertEqual(vp.render_engine, "OpenGL")

        bvh_arr, tris_v, tris_n, tris_m, num_nodes, num_tris = FlatBVHBuilder.build(
            vp.renderer.batches, vp.renderer.active_purposes
        )
        self.assertGreater(num_nodes, 0)
        self.assertEqual(num_tris, 12)

        vp.set_render_engine("Path Tracer")
        self.assertEqual(vp.render_engine, "RTX")
        self.assertEqual(vp.render_engine_combo.currentText(), "RTX")

        vp.set_render_engine("RTX")
        self.assertEqual(vp.render_engine, "RTX")
        self.assertEqual(vp.render_engine_combo.currentText(), "RTX")
        vp.close()

    def test_subdiv_auto_mode_and_loop_triangle_subdivision(self):
        import numpy as np
        from usd_composer.renderer.prim_extractors import GprimBatchExtractor
        from usd_composer.ui.viewport.display_panel import ViewportDisplayPanel
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        vp = GLViewportWidget()
        self.assertEqual(vp.renderer.subdiv_level, 0)
        self.assertFalse(vp.renderer.auto_subdiv_active)

        panel = ViewportDisplayPanel(vp)
        panel.sync_from_renderer()
        self.assertEqual(panel.cmb_subdiv.currentData(), 0)
        self.assertEqual(panel.cmb_subdiv.currentText(), "Level 0")
        auto_idx = panel.cmb_subdiv.findData(-1)
        self.assertGreaterEqual(auto_idx, 0)
        self.assertEqual(panel.cmb_subdiv.itemText(auto_idx), "Auto (0 in GL / 2 in RTX)")
        panel.cmb_subdiv.setCurrentIndex(auto_idx)
        self.assertEqual(vp.renderer.subdiv_level, -1)

        vp.set_render_engine("Path Tracer")
        self.assertTrue(vp.renderer.auto_subdiv_active)
        vp.set_render_engine("RTX")
        self.assertTrue(vp.renderer.auto_subdiv_active)
        vp.set_render_engine("OpenGL")
        self.assertFalse(vp.renderer.auto_subdiv_active)

        # Single tetrahedron / 4 triangles -> 16 triangles via 4-to-1 Loop step
        pts = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.5, 0.5, 1.0]],
            dtype=np.float32,
        )
        tris = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int32)
        uvs = np.tile([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]], (4, 1)).astype(np.float32)
        new_pts, new_tris, new_uvs = GprimBatchExtractor._subdivide_tris_step(pts, tris, uvs, smooth_loop=True)
        self.assertEqual(len(new_tris), 16)
        self.assertGreater(len(new_pts), len(pts))
        self.assertEqual(len(new_uvs), 48)
        panel.close()
        vp.close()

    def test_materialx_displacement_null_input_safety(self):
        import numpy as np
        from pxr import Sdf, UsdGeom, UsdShade
        from usd_composer.renderer.prim_extractors import MaterialResolver

        st = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(st, "/Mesh")
        mat = UsdShade.Material.Define(st, "/Mtl")
        disp_sh = UsdShade.Shader.Define(st, "/Mtl/Disp")
        disp_sh.CreateIdAttr("ND_displacement_float")
        pow_sh = UsdShade.Shader.Define(st, "/Mtl/Pow")
        pow_sh.CreateIdAttr("ND_power_float")  # Deliberately omit inputs:in2 (null input test)
        pow_sh.CreateInput("in1", Sdf.ValueTypeNames.Float).Set(0.25)
        disp_sh.CreateInput("displacement", Sdf.ValueTypeNames.Float).ConnectToSource(pow_sh.ConnectableAPI(), "out")
        disp_sh.CreateInput("scale", Sdf.ValueTypeNames.Float).Set(2.0)
        mat.CreateDisplacementOutput("mtlx").ConnectToSource(disp_sh.ConnectableAPI(), "out")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

        mr = MaterialResolver()
        uvs = np.array([[0.1, 0.2], [0.5, 0.5]], dtype=np.float32)
        vals = mr.evaluate_displacement(mesh.GetPrim(), Usd.TimeCode.Default(), st, uvs)
        self.assertIsNotNone(vals)
        self.assertTrue(np.allclose(vals, [0.5, 0.5], atol=1e-5))

    def test_rtx_mrt_denoise_and_interactive_light_scrubbing(self):
        from PySide6.QtWidgets import QApplication
        from pxr import UsdGeom
        from usd_composer.nodes.lighting.lights import DomeLightNode
        from usd_composer.renderer.pathtracer import FlatBVHBuilder
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        app = QApplication.instance() or QApplication([])
        st = Usd.Stage.CreateInMemory()
        UsdGeom.Cube.Define(st, "/World/Cube")
        vp = GLViewportWidget()
        vp.resize(160, 120)
        vp.show()
        app.processEvents()
        vp.set_stage(st)
        vp.set_render_engine("RTX")
        vp.makeCurrent()
        vp.repaint()
        app.processEvents()

        if vp.pathtracer._use_optix_active():
            self.assertTrue(vp.pathtracer._optix_active)
            eng = getattr(vp.pathtracer, "_optix_engine", None)
            self.assertIsNotNone(eng)
            self.assertTrue(bool(getattr(eng, "_initialized", False)))
        else:
            self.assertTrue(vp.pathtracer.pt_shader.is_valid)
            self.assertTrue(vp.pathtracer.denoise_shader.is_valid)
        self.assertTrue(vp.pathtracer.display_shader.is_valid)
        self.assertGreaterEqual(vp.pathtracer.sample_count, 1)

        out10 = FlatBVHBuilder.build(vp.renderer.batches, vp.renderer.active_purposes, include_uvs=True)
        self.assertEqual(len(out10), 10)
        self.assertEqual(out10[5] > 0, True)  # num_nodes > 0

        dome = DomeLightNode("dome1")
        dome.set_param_value("prim_path", "/World/lights/dome1")
        dome.apply_interactive_viewport_sync("rotation", (0.0, 125.0, 0.0), [vp], [])
        self.assertEqual(vp.pathtracer.sample_count, 0)
        self.assertTrue(vp.pathtracer._interactive_active)
        vp.close()

    def test_morton_lbvh_speed_and_validity(self):
        import time
        import numpy as np
        from usd_composer.renderer.geometry import RenderPrimBatch
        from usd_composer.renderer.pathtracer import FlatBVHBuilder

        n_tris = 12000
        # Build 12,000 triangles spread along a 3D grid (> 10k fast LBVH leaf=8 threshold)
        idx = np.arange(n_tris, dtype=np.float32)
        ox = (idx % 40.0) * 2.0
        oy = ((idx // 40.0) % 30.0) * 2.0
        oz = (idx // 1200.0) * 2.0
        v0 = np.stack([ox, oy, oz], axis=1)
        v1 = np.stack([ox + 1.0, oy, oz], axis=1)
        v2 = np.stack([ox, oy + 1.0, oz + 0.5], axis=1)
        verts = np.empty((n_tris * 3, 3), dtype=np.float32)
        verts[0::3] = v0
        verts[1::3] = v1
        verts[2::3] = v2

        batch = RenderPrimBatch(
            prim_path="/World/DenseGrid",
            transform_matrix=np.eye(4, dtype=np.float32),
            world_bbox_min=None,
            world_bbox_max=None,
            local_bbox_min=None,
            local_bbox_max=None,
            vertices=verts,
            smooth_normals=None,
            flat_normals=None,
            uvs=None,
            tangents=None,
            colors=None,
            wire_vertices=None,
            base_color=(0.5, 0.5, 0.5),
            roughness=0.5,
            metallic=0.0,
            opacity=0.25,
        )
        t0 = time.perf_counter()
        out = FlatBVHBuilder.build([batch], {"default"}, include_uvs=True)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.5)
        bvh_arr, _v4, _n4, _t4, mats5, num_nodes, num_tris, _dp, _np, _rp = out
        self.assertEqual(num_tris, n_tris)
        self.assertGreater(num_nodes, 0)
        self.assertEqual(bvh_arr.shape, (num_nodes * 2, 4))
        # Root node finite bounds covering [0..79, 0..59, 0..18.5] (includes 1e-4 epsilon padding)
        self.assertTrue(np.all(np.isfinite(bvh_arr[:2])))
        self.assertAlmostEqual(float(bvh_arr[0, 0]), 0.0, places=3)
        self.assertGreaterEqual(float(bvh_arr[1, 0]), 78.9)
        # Opacity packed into mats5 m2.w (row stride 5, offset 2)
        self.assertAlmostEqual(float(mats5[2, 3]), 0.25, places=5)
        # Leaf count check: bvh_arr[1::2, 3] stores +tri_count for leaves and -right_child for internal nodes
        counts = bvh_arr[1::2, 3]
        leaf_counts = counts[counts > 0.0]
        self.assertEqual(int(leaf_counts.sum()), n_tris)
        self.assertLessEqual(int(leaf_counts.max()), 8)

    def test_ocio_lut_3d_generation_and_display_colors(self):
        import numpy as np
        from usd_composer.core.color_manager import ColorManager

        cm = ColorManager.get_instance()
        lut = cm.get_display_lut_3d(33)
        self.assertEqual(lut.shape, (33, 33, 33, 3))
        self.assertEqual(lut.dtype, np.float32)
        # Black preservation at (0, 0, 0)
        self.assertTrue(np.allclose(lut[0, 0, 0], [0.0, 0.0, 0.0], atol=1e-4))
        self.assertGreaterEqual(float(lut.min()), 0.0)
        self.assertLessEqual(float(lut.max()), 1.0001)

        # Sample the 3D LUT using exact log2 shaper from get_display_lut_3d (min_ev=-10, max_ev=6)
        def _sample_lut(rgb):
            min_ev, max_ev, n = -10.0, 6.0, 33
            lo, hi = 2.0 ** min_ev, 2.0 ** max_ev
            u = np.clip((np.log2(np.maximum(np.asarray(rgb, np.float32), lo)) - min_ev) / (max_ev - min_ev), 0.0, 1.0)
            u = np.where(np.asarray(rgb, np.float32) <= 0.0, 0.0, u) * (n - 1)
            i0 = np.clip(np.floor(u).astype(np.int32), 0, n - 2)
            f = u - i0
            out = np.zeros(3, dtype=np.float32)
            for db in (0, 1):
                wb = f[2] if db else (1.0 - f[2])
                for dg in (0, 1):
                    wg = f[1] if dg else (1.0 - f[1])
                    for dr in (0, 1):
                        wr = f[0] if dr else (1.0 - f[0])
                        out += (wr * wg * wb) * lut[i0[2] + db, i0[1] + dg, i0[0] + dr]
            return out

        grey_18 = _sample_lut([0.18, 0.18, 0.18])
        self.assertTrue(0.32 <= float(grey_18.mean()) <= 0.41, f"Unexpected 18% grey LUT out: {grey_18}")
        cyan_blue = _sample_lut([0.08, 0.35, 0.65])
        self.assertGreater(float(cyan_blue[2]), float(cyan_blue[0]) + 0.2)

    def test_gate_fit_and_hud_sample_counter(self):
        from PySide6.QtWidgets import QApplication
        from usd_composer.ui.viewport.camera_controller import CameraController
        from usd_composer.ui.viewport.display_panel import ViewportDisplayPanel
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        cam = CameraController()
        cam.active_camera_path = "/cameras/camera2"
        cam.focal_length = 50.0
        cam.horizontal_aperture = 20.955
        cam.vertical_aperture = 11.7872
        cam.aspect_ratio = cam.horizontal_aperture / cam.vertical_aperture

        cam.gate_fit = "best"
        p_best = cam.get_projection_matrix(2.15)
        cam.gate_fit = "vertical"
        p_vert = cam.get_projection_matrix(2.15)
        cam.gate_fit = "horizontal"
        p_horiz = cam.get_projection_matrix(2.15)
        # At aspect=2.15 (>16/9), "best" matches "vertical" and "horizontal" zooms tighter
        self.assertAlmostEqual(float(p_best[1][1]), float(p_vert[1][1]), places=5)
        self.assertGreater(float(p_horiz[1][1]), float(p_best[1][1]) * 1.15)

        app = QApplication.instance() or QApplication([])
        vp = GLViewportWidget()
        vp.resize(320, 180)
        panel = ViewportDisplayPanel(vp)
        idx_h = panel.cmb_gate_fit.findData("horizontal")
        self.assertGreaterEqual(idx_h, 0)
        panel.cmb_gate_fit.setCurrentIndex(idx_h)
        self.assertEqual(vp.camera.gate_fit, "horizontal")

        vp.render_engine = "RTX"
        vp.pathtracer.max_samples = 512
        vp.pathtracer.sample_count = 128
        vp._update_hud()
        self.assertIn("Samples: 128/512", vp.hud_render_label.text())

        vp.pathtracer.sample_count = 512
        vp._update_hud()
        self.assertIn("Samples: 512/512", vp.hud_render_label.text())
        panel.close()
        vp.close()


if __name__ == "__main__":
    unittest.main()
