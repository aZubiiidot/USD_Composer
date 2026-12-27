"""
Automated unit tests for:
1. ColorManager with OpenColorIO (OCIO) ACES 1.3 CG pipeline and sRGB linearizer.
2. The 6 official UsdLux light nodes (DomeLight, DistantLight, SphereLight, RectLight, DiskLight, CylinderLight).
3. 3D Viewport lighting modes (Scene Lights, Headlight, Unlit), Dome BG toggle, and Color modes (ACES, sRGB, Raw).
4. Scene Graph Details panel: Bound Material, API Schemas, Mesh Topology, Primvars, Layer Stack, and Composition tree.
5. Layer click forwarding to ASCII Inspector.
"""

import os
import shutil
import tempfile
import unittest
from PySide6.QtWidgets import QApplication
from pxr import Usd, UsdLux, UsdGeom, Sdf, Gf

from usd_composer.core.color_manager import ColorManager, HAS_OCIO
from usd_composer.nodes.base import NodeRegistry
from usd_composer.ui.main_window import ComposerMainWindow
from usd_composer.ui.inspector.ascii_inspector import AsciiInspector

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

app = QApplication.instance()
if not app:
    app = QApplication([])


class TestLightsAndColorManagement(unittest.TestCase):
    def setUp(self):
        self.win = ComposerMainWindow()

    def tearDown(self):
        self.win._skip_close_save_prompt = True
        self.win.close()

    def test_color_manager_aces_ocio(self):
        """Test ColorManager initializes with built-in ACES 1.3 CG configuration."""
        cm = ColorManager.get_instance()
        self.assertIsNotNone(cm)
        self.assertTrue(HAS_OCIO)
        self.assertIsNotNone(cm.config)

        displays = cm.get_displays()
        self.assertGreater(len(displays), 0)
        self.assertTrue(any("sRGB" in d for d in displays))

        srgb_display = next(d for d in displays if "sRGB" in d)
        views = cm.get_views(srgb_display)
        self.assertGreater(len(views), 0)

        # Test linearizer
        lin_white = cm.linearize_srgb_color((1.0, 1.0, 1.0))
        self.assertAlmostEqual(lin_white[0], 1.0)
        lin_mid = cm.linearize_srgb_color((0.5, 0.5, 0.5))
        self.assertLess(lin_mid[0], 0.5)  # 0.5 sRGB is ~0.214 in linear

        # Test GLSL ACES code
        glsl = ColorManager.get_glsl_aces_functions()
        self.assertIn("ACEScg_to_sRGB", glsl)
        self.assertIn("srgbToLinear", glsl)

    def test_usd_lux_light_nodes_authoring(self):
        """Test all 6 official UsdLux light nodes create valid, DCC-interoperable USD light prims."""
        light_types = [
            ("domelight", UsdLux.DomeLight, "/World/lights/domelight1"),
            ("distantlight", UsdLux.DistantLight, "/World/lights/distantlight1"),
            ("spherelight", UsdLux.SphereLight, "/World/lights/spherelight1"),
            ("rectlight", UsdLux.RectLight, "/World/lights/rectlight1"),
            ("disklight", UsdLux.DiskLight, "/World/lights/disklight1"),
            ("cylinderlight", UsdLux.CylinderLight, "/World/lights/cylinderlight1"),
        ]

        for node_type, expected_schema, expected_prim_path in light_types:
            with self.subTest(node_type=node_type):
                node = NodeRegistry.create(node_type, name=f"{node_type}1")
                self.assertIsNotNone(node, f"Failed to create node of type '{node_type}'")
                self.win.graph.add_node(node)
                self.win.graph.set_display_node(node.id)

                stage = self.win.evaluator.evaluate_to_node(node.id)
                self.assertIsNotNone(stage)

                prim = stage.GetPrimAtPath(expected_prim_path)
                self.assertTrue(prim.IsValid(), f"Prim not found at {expected_prim_path}")
                self.assertTrue(prim.IsA(expected_schema), f"Prim is not {expected_schema.__name__}")

                # Verify common LightAPI inputs exist
                light_api = UsdLux.LightAPI(prim)
                self.assertTrue(light_api.GetIntensityAttr().HasValue())
                self.assertTrue(light_api.GetExposureAttr().HasValue())
                self.assertTrue(light_api.GetColorAttr().HasValue())

    def test_viewport_lighting_and_color_modes(self):
        """Test viewport lighting and color management toggles update renderer properties."""
        vp = self.win.viewport_3d

        # Test lighting mode
        vp.light_combo.setCurrentText("Headlight")
        self.assertEqual(vp.renderer.lighting_mode, "Headlight")

        vp.light_combo.setCurrentText("Unlit")
        self.assertEqual(vp.renderer.lighting_mode, "Unlit")

        vp.light_combo.setCurrentText("Scene Lights")
        self.assertEqual(vp.renderer.lighting_mode, "Scene Lights")

        # Test Dome BG toggle
        vp.btn_dome_bg.setChecked(True)
        self.assertTrue(vp.renderer.show_dome_background)
        vp.btn_dome_bg.setChecked(False)
        self.assertFalse(vp.renderer.show_dome_background)

        # Test Color mode
        vp.color_combo.setCurrentText("sRGB")
        self.assertEqual(vp.renderer.color_mode, "sRGB")

        vp.color_combo.setCurrentText("Raw")
        self.assertEqual(vp.renderer.color_mode, "Raw")

        vp.color_combo.setCurrentText("ACES")
        self.assertEqual(vp.renderer.color_mode, "ACES")

    def test_details_panel_solar_layer_stack_and_composition(self):
        """Test Details panel displays complete layer stack (including payloads/references) and hierarchical composition."""
        axe_path = os.path.normpath(
            os.path.join(os.path.dirname(__file__), "..", "usd_composer", "Axe", "Axe.usda")
        )
        if not os.path.exists(axe_path):
            self.skipTest(f"Axe asset not found at {axe_path}")

        stage = Usd.Stage.Open(axe_path)
        self.assertIsNotNone(stage)

        details = self.win.scene_details
        details.set_stage(stage)
        details.inspect_prim("/Axe")

        # 1. Verify Upper Table Summary Highlights
        row_names = [details.summary_table.item(r, 0).text() for r in range(details.summary_table.rowCount())]
        self.assertIn("Applied API Schemas", row_names)

        # 2. Verify Layer Stack Tab (Prim Opinions + All Stage Used Layers)
        details.tabs.setCurrentIndex(2)  # Layer Stack tab
        details._lazy_populate_current_tab()
        layer_table = details.layer_stack_table
        self.assertGreater(layer_table.rowCount(), 0)

        layer_names = [layer_table.item(r, 0).text() for r in range(layer_table.rowCount())]
        # Should include Axe root layer AND payload / geo layers
        self.assertTrue(any("Axe" in n for n in layer_names))
        self.assertTrue(any("payload" in n.lower() or "geo" in n.lower() for n in layer_names))

        # 3. Verify Composition Tab (Hierarchical Pcp tree)
        details.tabs.setCurrentIndex(3)  # Composition tab
        details._lazy_populate_current_tab()
        comp_tree = details.comp_tree
        self.assertGreater(comp_tree.topLevelItemCount(), 0)

        root_item = comp_tree.topLevelItem(0)
        self.assertEqual(root_item.text(1), "root")
        # Should have child nodes (payload arcs)
        self.assertGreater(root_item.childCount(), 0)
        child_arcs = [root_item.child(i).text(1) for i in range(root_item.childCount())]
        self.assertIn("payload", child_arcs)

        # 4. Verify Layer Selection forwards to ASCII Inspector
        selected_layer = root_item.data(0, 0x0100)  # Qt.UserRole
        self.assertIsNotNone(selected_layer)

        # Click the root item in composition tree
        details.comp_tree.itemClicked.emit(root_item, 0)
        app.processEvents()

        # AsciiInspector should now show the layer
        ascii_insp = self.win.ascii_inspector
        self.assertEqual(ascii_insp.mode_combo.currentText(), "Selected Layer (Details)")
        self.assertIn("Axe", ascii_insp.text_edit.toPlainText())

        # Click a row in layer stack table
        row_item = layer_table.item(0, 0)
        details.layer_stack_table.itemClicked.emit(row_item)
        app.processEvents()
        self.assertIn("--- Layer:", ascii_insp.text_edit.toPlainText())

        # 5. Verify Material Binding Tab & Primvars on Mesh
        details.inspect_prim("/Axe/geo/render/Axe/Axe_high")
        details.tabs.setCurrentIndex(4)  # Material Binding tab
        details._lazy_populate_current_tab()
        self.assertGreater(details.material_table.rowCount(), 0)

        # 6. Verify Primvars & Geometry Tab for a mesh
        details.tabs.setCurrentIndex(5)  # Primvars & Geometry tab
        details._lazy_populate_current_tab()
        self.assertGreater(details.primvars_table.rowCount(), 0)
        pv_names = [details.primvars_table.item(r, 0).text() for r in range(details.primvars_table.rowCount())]
        self.assertIn("st", pv_names)

        self.assertGreater(details.geom_table.rowCount(), 0)
        topo_props = [details.geom_table.item(r, 0).text() for r in range(details.geom_table.rowCount())]
        self.assertIn("Points Count", topo_props)
        self.assertIn("Quad Faces", topo_props)

    def test_scenegraph_layers_hierarchy_and_ascii_inspector(self):
        """Test SceneGraphLayers panel builds full Houdini Solaris layer tree and clicking forwards to ASCII inspector."""
        axe_path = os.path.normpath(
            os.path.join(os.path.dirname(__file__), "..", "usd_composer", "Axe", "Axe.usda")
        )
        if not os.path.exists(axe_path):
            self.skipTest(f"Axe asset not found at {axe_path}")

        stage = Usd.Stage.Open(axe_path)
        self.assertIsNotNone(stage)

        layers_panel = self.win.scene_layers
        layers_panel.set_stage(stage)

        tree = layers_panel.tree
        self.assertGreater(tree.topLevelItemCount(), 0)

        # Root item should be Root Layer (Axe.usda)
        root_item = tree.topLevelItem(0)
        self.assertIn("Axe", root_item.text(0))
        self.assertGreater(root_item.childCount(), 0)

        # Find child items (payload / reference)
        child_texts = [root_item.child(i).text(0) for i in range(root_item.childCount())]
        self.assertTrue(any("payload" in t.lower() for t in child_texts))

        # Select a child item and verify layer_selected signal forwards to ASCII Inspector
        child_item = root_item.child(0)
        layer_obj = child_item.data(0, 0x0100)
        self.assertIsNotNone(layer_obj)

        tree.itemClicked.emit(child_item, 0)
        app.processEvents()

        ascii_insp = self.win.ascii_inspector
        self.assertEqual(ascii_insp.mode_combo.currentText(), "Selected Layer (Details)")
        self.assertTrue(len(ascii_insp.text_edit.toPlainText()) > 0)

    def test_parameter_file_picker_widget_commit_and_filters(self):
        """Test FilePickerWidget commits only when editing is finished and supports custom filters."""
        from usd_composer.ui.parameters.widget_factory import FilePickerWidget

        committed = []
        picker = FilePickerWidget(
            default_val="/old/path.usd",
            file_filter="HDR/EXR Image Files (*.exr *.hdr *.hdri)",
        )
        picker.valueChanged.connect(lambda v: committed.append(v))
        self.assertEqual(picker.file_filter, "HDR/EXR Image Files (*.exr *.hdr *.hdri)")

        # Typing in line edit should NOT immediately trigger valueChanged
        picker.line_edit.setText("/typing/in_progress.hdr")
        self.assertEqual(len(committed), 0)

        # editingFinished commits the value
        picker.line_edit.editingFinished.emit()
        self.assertEqual(len(committed), 1)
        self.assertEqual(committed[0], "/typing/in_progress.hdr")

    def test_domelight_texture_manager_and_bg_toggle(self):
        """Test DomeLight loading with TextureManager and viewport dome BG toggle."""
        from usd_composer.ui.viewport.gl_renderer import TextureManager

        # Test nonexistent or None returns None without crash
        self.assertIsNone(TextureManager.get_texture(None))
        self.assertIsNone(TextureManager.get_texture("nonexistent_file.exr"))

        # Test dome background toggle on viewport renderer
        vp = self.win.viewport_3d
        vp.btn_dome_bg.setChecked(True)
        self.assertTrue(vp.renderer.show_dome_background)
        vp.btn_dome_bg.setChecked(False)
        self.assertFalse(vp.renderer.show_dome_background)

    def test_houdini_file_rules_colorspace_resolution(self):
        """Test exact Houdini OCIO pattern and extension file rules."""
        cm = ColorManager.get_instance()

        self.assertEqual(cm.resolve_file_colorspace("Axe_DefaultMaterial_BaseColor.srgb_tx.jpg"), "sRGB Encoded Rec.709 (sRGB)")
        self.assertEqual(cm.resolve_file_colorspace("wood_BaseColor_srgb_texture.png"), "sRGB Encoded Rec.709 (sRGB)")
        self.assertEqual(cm.resolve_file_colorspace("forest_ACEScg.exr"), "ACEScg")
        self.assertEqual(cm.resolve_file_colorspace("sky_lin_rec709.hdr"), "Linear Rec.709 (sRGB)")
        self.assertEqual(cm.resolve_file_colorspace("normal_lin_srgb.exr"), "Linear Rec.709 (sRGB)")
        self.assertEqual(cm.resolve_file_colorspace("photo.jpg"), "sRGB Encoded Rec.709 (sRGB)")
        self.assertEqual(cm.resolve_file_colorspace("icon.png"), "sRGB Encoded Rec.709 (sRGB)")
        self.assertEqual(cm.resolve_file_colorspace("env.exr"), "Linear Rec.709 (sRGB)")
        self.assertEqual(cm.resolve_file_colorspace("custom.unknown"), "ACES2065-1")

        self.assertTrue(cm.is_linear_colorspace("Linear Rec.709 (sRGB)"))
        self.assertTrue(cm.is_linear_colorspace("ACEScg"))
        self.assertFalse(cm.is_linear_colorspace("sRGB Encoded Rec.709 (sRGB)"))

    def test_gizmo_modes_space_toggle_and_shortcuts(self):
        """Test viewport 3D Gizmo modes (Q, W, E, R), World/Local space toggle, and hit-testing."""
        from usd_composer.ui.viewport.gizmo import GizmoMode, CoordSpace

        vp = self.win.viewport_3d
        self.assertEqual(vp.gizmo.mode, GizmoMode.TRANSLATE)
        self.assertTrue(vp.btn_gizmo_translate.isChecked())

        # Select mode (Q)
        vp._set_gizmo_mode(GizmoMode.SELECT)
        self.assertEqual(vp.gizmo.mode, GizmoMode.SELECT)
        self.assertTrue(vp.btn_gizmo_select.isChecked())

        # Scale mode (E)
        vp._set_gizmo_mode(GizmoMode.SCALE)
        self.assertEqual(vp.gizmo.mode, GizmoMode.SCALE)
        self.assertTrue(vp.btn_gizmo_scale.isChecked())

        # Rotate mode (R)
        vp._set_gizmo_mode(GizmoMode.ROTATE)
        self.assertEqual(vp.gizmo.mode, GizmoMode.ROTATE)
        self.assertTrue(vp.btn_gizmo_rotate.isChecked())

        # Space toggle (World <-> Local)
        self.assertEqual(vp.gizmo.coord_space, CoordSpace.WORLD)
        self.assertFalse(vp.btn_gizmo_space.icon().isNull())
        self.assertIn("World", vp.btn_gizmo_space.toolTip())
        vp._toggle_gizmo_space()
        self.assertEqual(vp.gizmo.coord_space, CoordSpace.LOCAL)
        self.assertFalse(vp.btn_gizmo_space.icon().isNull())
        self.assertIn("Local", vp.btn_gizmo_space.toolTip())
        vp._toggle_gizmo_space()
        self.assertEqual(vp.gizmo.coord_space, CoordSpace.WORLD)
        self.assertIn("World", vp.btn_gizmo_space.toolTip())

        # Hit testing
        vp.gizmo.mode = GizmoMode.TRANSLATE
        vp.gizmo.world_position = Gf.Vec3d(0, 0, 0)
        # Ray passing along X axis
        ray_origin = Gf.Vec3d(0.2, 0.02, 5.0)
        ray_dir = Gf.Vec3d(0, 0, -1.0)
        camera_eye = Gf.Vec3d(0, 0, 5.0)
        hit_axis = vp.gizmo.test_hit(ray_origin, ray_dir, camera_eye)
        self.assertEqual(hit_axis, "X")

    def test_all_lights_full_transforms_authoring(self):
        """Test all 6 light types author translation, rotation, and scale into USD stage."""
        light_types = ["domelight", "distantlight", "spherelight", "rectlight", "disklight", "cylinderlight"]
        for lt in light_types:
            with self.subTest(light_type=lt):
                node = NodeRegistry.create(lt, name=f"test_{lt}")
                node.set_param_value("position", (1.0, 2.0, 3.0))
                node.set_param_value("rotation", (15.0, 30.0, 45.0))
                node.set_param_value("scale", (2.0, 2.0, 2.0))
                self.win.graph.add_node(node)

                stage = self.win.evaluator.evaluate_to_node(node.id)
                prim_path = node.get_param_value("prim_path")
                prim = stage.GetPrimAtPath(prim_path)
                self.assertTrue(prim.IsValid())

                xformable = UsdGeom.Xformable(prim)
                ops = {op.GetOpName(): op for op in xformable.GetOrderedXformOps()}
                self.assertIn("xformOp:translate", ops)
                self.assertIn("xformOp:rotateXYZ", ops)
                self.assertIn("xformOp:scale", ops)

                self.assertEqual(ops["xformOp:translate"].Get(), Gf.Vec3d(1.0, 2.0, 3.0))
                self.assertEqual(ops["xformOp:rotateXYZ"].Get(), Gf.Vec3f(15.0, 30.0, 45.0))
                self.assertEqual(ops["xformOp:scale"].Get(), Gf.Vec3f(2.0, 2.0, 2.0))

    def test_interactive_gizmo_and_param_scrub_sync(self):
        """Test fast 60 FPS in-place transform sync between viewport gizmo, parameters, and stage."""
        node = NodeRegistry.create("rectlight", name="sync_rect")
        self.win.graph.add_node(node)
        self.win.graph.set_display_node(node.id)
        self.win._on_node_selected(node.id)

        prim_path = node.get_param_value("prim_path")
        vp = self.win.viewport_3d
        vp.set_selected_prim(prim_path)

        # 1. Interactive viewport transform dragging
        new_pos = Gf.Vec3d(5.0, 10.0, 15.0)
        new_rot = Gf.Vec3d(0.0, 90.0, 0.0)
        new_scale = Gf.Vec3d(3.0, 3.0, 3.0)

        vp.prim_transform_interactive.emit(prim_path, new_pos, new_rot, new_scale)
        app.processEvents()

        self.assertEqual(node.get_param_value("position"), (5.0, 10.0, 15.0))
        self.assertEqual(node.get_param_value("rotation"), (0.0, 90.0, 0.0))
        self.assertEqual(node.get_param_value("scale"), (3.0, 3.0, 3.0))

        # 2. Viewport transform committed
        vp.prim_transform_committed.emit(prim_path, new_pos, new_rot, new_scale)
        app.processEvents()

        st = self.win.evaluator.evaluate_to_node(node.id)
        p = st.GetPrimAtPath(prim_path)
        xf = UsdGeom.Xformable(p)
        ops = {op.GetOpName(): op for op in xf.GetOrderedXformOps()}
        self.assertEqual(ops["xformOp:translate"].Get(), Gf.Vec3d(5.0, 10.0, 15.0))

    def test_ocio_editor_dialog_ui_and_rules_manipulation(self):
        """Test Houdini-style OCIO Editor dialog, file rule priority reordering, add/remove, and apply."""
        from usd_composer.ui.color_management import OCIOEditorDialog

        dlg = OCIOEditorDialog(self.win)
        self.assertGreater(dlg.working_space_combo.count(), 0)
        self.assertGreater(dlg.view_transform_combo.count(), 0)
        self.assertEqual(dlg.rules_table.rowCount(), 13)

        # Reorder rule priority (Move Up / Down)
        dlg.rules_table.selectRow(2)  # ACEScg
        dlg._move_rule_up()
        rules = dlg._extract_rules_from_table()
        self.assertEqual(rules[1]["name"], "ACEScg")

        # Add rule
        init_rows = dlg.rules_table.rowCount()
        dlg._add_rule()
        self.assertEqual(dlg.rules_table.rowCount(), init_rows + 1)

        # Remove rule
        dlg.rules_table.selectRow(init_rows - 1)
        dlg._remove_rule()
        self.assertEqual(dlg.rules_table.rowCount(), init_rows)

        # Apply settings
        dlg._apply()
        self.assertEqual(ColorManager.get_instance().render_working_space, dlg.working_space_combo.currentText())
        dlg.close()

    def test_compact_viewport_and_realtime_scrubbing(self):
        """Test viewport allows small sizes for splitters and parameter panel scrubs in real-time."""
        vp = self.win.viewport_3d
        self.assertLessEqual(vp.minimumSize().width(), 50)
        self.assertLessEqual(vp.minimumSize().height(), 50)

        # Verify left toolbar buttons are fixed 22x22
        self.assertEqual(vp.btn_gizmo_select.width(), 22)
        self.assertEqual(vp.btn_gizmo_select.height(), 22)
        self.assertEqual(vp.btn_gizmo_space.width(), 22)
        self.assertEqual(vp.btn_gizmo_space.height(), 22)

        # DomeLight rotation_y scrubbing
        dome = NodeRegistry.create("domelight", name="test_dome_scrub")
        self.win.graph.add_node(dome)
        self.win.graph.set_display_node(dome.id)
        self.win._cook_graph()

        self.win._on_parameter_interactive_changed(dome.id, "rotation_y", 125.0)
        app.processEvents()
        self.assertEqual(vp.renderer.dome_rotation_y, 125.0)

    def test_menubar_overflow_button_hidden(self):
        """Test top menu bar does not overflow or show the extension button."""
        self.win.show()
        app.processEvents()
        mb = self.win.menuBar()
        ext = mb.findChild(object, "qt_menubar_ext_button")
        self.assertTrue(ext is None or not ext.isVisible())

    def test_rotate_gizmo_torus_picking(self):
        """Test picking the circular tracks of the rotate gizmo."""
        from usd_composer.ui.viewport.gizmo import TransformGizmo, GizmoMode
        gizmo = TransformGizmo()
        gizmo.mode = GizmoMode.ROTATE
        gizmo.world_position = Gf.Vec3d(0, 0, 0)
        camera_eye = Gf.Vec3d(0, 0, 5)
        scale = gizmo.compute_screen_scale(camera_eye)

        # Hit testing Z ring at (scale, 0, 0)
        ray_origin = Gf.Vec3d(0, 0, 5)
        ray_dir = (Gf.Vec3d(scale, 0, 0) - ray_origin).GetNormalized()
        hit = gizmo.test_hit(ray_origin, ray_dir, camera_eye)
        self.assertEqual(hit, "Z")

    def test_undo_redo_wire_connection_and_node_deletion(self):
        """Test undo and redo for wire connections and deleting multiple nodes."""
        n1 = NodeRegistry.create("domelight", name="light_A")
        n2 = NodeRegistry.create("domelight", name="light_B")
        self.win.graph.add_node(n1)
        self.win.graph.add_node(n2)

        # Connect with ConnectCommand
        from usd_composer.core.undo import ConnectCommand, DeleteNodesCommand
        self.win.undo_stack.push(ConnectCommand(self.win.graph, n1.id, "output", n2.id, "input"))
        self.assertEqual(len(self.win.graph.connections), 1)

        # Undo connect
        self.win.undo_stack.undo()
        self.assertEqual(len(self.win.graph.connections), 0)

        # Redo connect
        self.win.undo_stack.redo()
        self.assertEqual(len(self.win.graph.connections), 1)

        # Delete nodes
        self.win.undo_stack.push(DeleteNodesCommand(self.win.graph, [n1, n2]))
        self.assertIsNone(self.win.graph.get_node(n1.id))
        self.assertIsNone(self.win.graph.get_node(n2.id))
        self.assertEqual(len(self.win.graph.connections), 0)

        # Undo delete
        self.win.undo_stack.undo()
        self.assertIsNotNone(self.win.graph.get_node(n1.id))
        self.assertIsNotNone(self.win.graph.get_node(n2.id))
        self.assertEqual(len(self.win.graph.connections), 1)

    def test_realtime_light_transform_update(self):
        """Test set_prim_transform_matrix updates scene_lights direction, position, and dome rotation."""
        import numpy as np
        from usd_composer.ui.viewport.gl_renderer import UsdStageGLRenderer, RenderLightInfo, RenderLightBatch
        renderer = UsdStageGLRenderer()
        renderer.scene_lights.append(
            RenderLightInfo(
                light_type=0,
                position=(0.0, 0.0, 0.0),
                direction=(0.0, 0.0, -1.0),
                color=(1.0, 1.0, 1.0),
                intensity=1.0,
                prim_path="/World/lights/distant1",
            )
        )
        renderer.light_batches.append(
            RenderLightBatch(
                prim_path="/World/lights/distant1",
                transform_matrix=np.eye(4, dtype=np.float32),
                wire_lines=np.zeros((6, 3), dtype=np.float32),
                light_type="DistantLight",
                color=(1.0, 1.0, 1.0),
                world_pos=Gf.Vec3d(0, 0, 0),
            )
        )

        # Move to (10, 20, 30) and rotate 90 deg around Y
        rot_y_90 = np.array([
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [-1, 0, 0, 0],
            [10, 20, 30, 1]
        ], dtype=np.float32)

        renderer.set_prim_transform_matrix("/World/lights/distant1", rot_y_90)
        sl = renderer.scene_lights[0]
        self.assertAlmostEqual(sl.position[0], 10.0)
        self.assertAlmostEqual(sl.position[1], 20.0)
        self.assertAlmostEqual(sl.position[2], 30.0)
        # Direction was -Z in local, transformed by 90 deg around Y: -(-1, 0, 0) = (1, 0, 0)
        self.assertAlmostEqual(sl.direction[0], 1.0, places=4)
        self.assertAlmostEqual(sl.direction[1], 0.0, places=4)
        self.assertAlmostEqual(sl.direction[2], 0.0, places=4)

    def test_pbr_shader_compilation_with_roughness_and_aces(self):
        """Test PBRShader compiles and links successfully with the new roughness mapping and ACES matrices."""
        from OpenGL import GL
        from usd_composer.ui.viewport.gl_renderer import PBRShader, SkyShader
        self.win.show()
        QApplication.processEvents()
        vp = self.win.viewport_3d
        vp.makeCurrent()
        shader = PBRShader()
        shader.init_gl()
        self.assertTrue(shader.is_valid)
        self.assertIsNotNone(shader.program)
        self.assertNotEqual(shader.loc_dome_colorspace, -1)

        # Test SkyShader compilation and loc_dome_colorspace location
        sky = SkyShader()
        sky.init_gl()
        self.assertTrue(sky.is_valid)
        self.assertIsNotNone(sky.program)
        self.assertNotEqual(sky.loc_dome_colorspace, -1)
        GL.glDeleteProgram(shader.program)
        GL.glDeleteProgram(sky.program)
        vp.doneCurrent()

    def test_mouse_release_resets_navigation_state(self):
        """Test that mouse release always resets _is_navigating so gizmo hover highlights stay active."""
        from PySide6.QtCore import Qt, QEvent, QPointF
        from PySide6.QtGui import QMouseEvent
        vp = self.win.viewport_3d
        vp._is_navigating = True
        try:
            event = QMouseEvent(QEvent.Type.MouseButtonRelease, QPointF(100, 100), QPointF(100, 100), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        except Exception:
            event = QMouseEvent(QEvent.MouseButtonRelease, QPointF(100, 100), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        vp.mouseReleaseEvent(event)
        self.assertFalse(vp._is_navigating)

    def test_pick_prim_light_batch_no_gf_sphere(self):
        """Test that pick_prim works with Gf.Ray.Intersect directly without Gf.Sphere attribute error."""
        import numpy as np
        from usd_composer.ui.viewport.gl_renderer import RenderLightBatch
        vp = self.win.viewport_3d
        vp.renderer.light_batches.append(RenderLightBatch(
            prim_path="/World/test_light",
            transform_matrix=np.identity(4, dtype=np.float32),
            wire_lines=np.zeros((6, 3), dtype=np.float32),
            light_type="spherelight",
            color=(1.0, 1.0, 1.0),
            world_pos=Gf.Vec3d(0.0, 0.0, 0.0),
        ))
        ray = Gf.Ray(Gf.Vec3d(0.0, 0.0, 10.0), Gf.Vec3d(0.0, 0.0, -1.0))
        hit_path = vp.renderer.pick_prim(ray)
        self.assertEqual(hit_path, "/World/test_light")

        # Empty miss ray should return None cleanly without error
        miss_ray = Gf.Ray(Gf.Vec3d(100.0, 100.0, 10.0), Gf.Vec3d(0.0, 0.0, -1.0))
        hit_miss = vp.renderer.pick_prim(miss_ray)
        self.assertIsNone(hit_miss)

    def test_dome_light_zero_intensity_authored_lights(self):
        """Test that dome light at 0 intensity disables illumination and flags authored lights."""
        stage = Usd.Stage.CreateInMemory()
        dome = UsdLux.DomeLight.Define(stage, "/World/dome")
        dome.GetIntensityAttr().Set(0.0)

        vp = self.win.viewport_3d
        vp.renderer.rebuild_from_stage(stage)
        self.assertTrue(vp.renderer.has_authored_lights)
        self.assertTrue(vp.renderer.has_dome_light)
        self.assertAlmostEqual(vp.renderer.dome_intensity, 0.0)

    def test_scene_details_title_label_size_policy(self):
        """Test that SceneGraphDetails title_label has QSizePolicy.Ignored and does not expand minimum width."""
        from PySide6.QtWidgets import QSizePolicy
        details = self.win.scene_details
        self.assertEqual(details.title_label.sizePolicy().horizontalPolicy(), QSizePolicy.Ignored)
        self.assertEqual(details.minimumWidth(), 0)

    def test_viewport_and_parameter_undo_redo(self):
        """Test that Viewport gizmo transforms and Parameter edits push undo commands and revert correctly."""
        light_node = NodeRegistry.create("spherelight", name="test_sphere_undo")
        self.win.graph.add_node(light_node)
        self.win.graph.set_display_node(light_node.id)
        self.win._cook_graph()

        undo_stack = self.win.undo_stack
        initial_count = undo_stack.count()

        # 1. Test Viewport transform commit creates undo step
        vp = self.win.viewport_3d
        prim_path = "/World/lights/test_sphere_undo"
        old_pos = (0.0, 0.0, 0.0)
        new_pos = (5.0, 2.0, -3.0)
        vp.prim_transform_committed[str, object, object, object, object, object, object].emit(
            prim_path,
            old_pos, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0),
            new_pos, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0),
        )
        self.assertEqual(undo_stack.count(), initial_count + 1)
        self.assertEqual(light_node.get_param_value("position"), (5.0, 2.0, -3.0))

        # Test Undo
        undo_stack.undo()
        self.assertEqual(light_node.get_param_value("position"), (0.0, 0.0, 0.0))

        # Test Redo
        undo_stack.redo()
        self.assertEqual(light_node.get_param_value("position"), (5.0, 2.0, -3.0))

        # 2. Test ParameterPanel edit creates undo step
        param_panel = self.win.param_panel
        param_panel.set_node(light_node)
        radius_param = light_node.parameters["radius"]
        param_panel._update_param(radius_param, 4.5)

        self.assertEqual(undo_stack.count(), initial_count + 2)
        self.assertEqual(radius_param.value, 4.5)

        # Undo parameter edit
        undo_stack.undo()
        self.assertEqual(radius_param.value, 0.5)

        # Redo parameter edit
        undo_stack.redo()
        self.assertEqual(radius_param.value, 4.5)

    def test_area_lights_rect_disk_cylinder_simulation(self):
        """Test that RectLight, DiskLight, and CylinderLight have distinct area dimensions and local axes."""
        stage = Usd.Stage.CreateInMemory()
        rect = UsdLux.RectLight.Define(stage, "/World/rect")
        rect.GetWidthAttr().Set(3.0)
        rect.GetHeightAttr().Set(2.0)

        disk = UsdLux.DiskLight.Define(stage, "/World/disk")
        disk.GetRadiusAttr().Set(1.5)

        cyl = UsdLux.CylinderLight.Define(stage, "/World/cyl")
        cyl.GetRadiusAttr().Set(0.4)
        cyl.GetLengthAttr().Set(4.0)

        vp = self.win.viewport_3d
        vp.renderer.rebuild_from_stage(stage)

        self.assertEqual(len(vp.renderer.scene_lights), 3)
        light_by_type = {sl.light_type: sl for sl in vp.renderer.scene_lights}

        # Check RectLight (type 2): width 3.0, height 2.0
        self.assertIn(2, light_by_type)
        self.assertAlmostEqual(light_by_type[2].size[0], 3.0, places=4)
        self.assertAlmostEqual(light_by_type[2].size[1], 2.0, places=4)
        self.assertEqual(len(light_by_type[2].right), 3)
        self.assertEqual(len(light_by_type[2].up), 3)

        # Check DiskLight (type 3): radius 1.5
        self.assertIn(3, light_by_type)
        self.assertAlmostEqual(light_by_type[3].size[0], 1.5, places=4)

        # Check CylinderLight (type 4): radius 0.4, length 4.0
        self.assertIn(4, light_by_type)
        self.assertAlmostEqual(light_by_type[4].size[0], 0.4, places=4)
        self.assertAlmostEqual(light_by_type[4].size[1], 4.0, places=4)

    def test_numeric_edit_wheel_scroll(self):
        """Test that scrolling mouse wheel on HoudiniNumericEdit updates value interactively."""
        from PySide6.QtGui import QWheelEvent
        from PySide6.QtCore import QPointF, QPoint, Qt
        from usd_composer.ui.parameters.widget_factory import HoudiniNumericEdit

        edit = HoudiniNumericEdit(default_val="10.0", is_int=False, step=1.0)
        interactive_values = []
        edit.interactiveValueChanged.connect(lambda v: interactive_values.append(v))

        # Standard scroll up (+120 delta)
        wheel_ev = QWheelEvent(
            QPointF(10, 10), QPointF(10, 10), QPoint(0, 0), QPoint(0, 120),
            Qt.NoButton, Qt.NoModifier, Qt.ScrollUpdate, False
        )
        edit.wheelEvent(wheel_ev)
        self.assertAlmostEqual(float(edit.get_raw_value()), 11.0, places=2)
        self.assertEqual(len(interactive_values), 1)
        self.assertAlmostEqual(interactive_values[-1], 11.0, places=2)

        # Shift scroll down (fine precision 0.1x)
        wheel_shift = QWheelEvent(
            QPointF(10, 10), QPointF(10, 10), QPoint(0, 0), QPoint(0, -120),
            Qt.NoButton, Qt.ShiftModifier, Qt.ScrollUpdate, False
        )
        edit.wheelEvent(wheel_shift)
        self.assertAlmostEqual(float(edit.get_raw_value()), 10.9, places=2)
        self.assertAlmostEqual(interactive_values[-1], 10.9, places=2)

        # Ctrl scroll up (coarse precision 10x)
        wheel_ctrl = QWheelEvent(
            QPointF(10, 10), QPointF(10, 10), QPoint(0, 0), QPoint(0, 120),
            Qt.NoButton, Qt.ControlModifier, Qt.ScrollUpdate, False
        )
        edit.wheelEvent(wheel_ctrl)
        self.assertAlmostEqual(float(edit.get_raw_value()), 20.9, places=2)
        self.assertAlmostEqual(interactive_values[-1], 20.9, places=2)

    def test_dome_light_interactive_rotation_and_gizmo(self):
        """Test that DomeLight reacts immediately to rotation in viewport gizmo and parameter scrubbing."""
        dome_node = NodeRegistry.create("domelight", name="test_dome_rot")
        self.win.graph.add_node(dome_node)
        self.win.graph.set_display_node(dome_node.id)
        self.win._cook_graph()

        vp = self.win.viewport_3d
        prim_path = dome_node.get_param_value("prim_path")

        # 1. Parameter interactive scrubbing (Rotation XYZ: Y = 65 degrees)
        self.win._on_parameter_interactive_changed(dome_node.id, "rotation", (0.0, 65.0, 0.0))
        self.assertAlmostEqual(vp.renderer.dome_rotation_y, 65.0, places=1)

        # 2. Viewport Gizmo interactive rotation (Y = 120 degrees)
        rot_120 = Gf.Vec3d(0.0, 120.0, 0.0)
        vp._apply_interactive_transform(Gf.Vec3d(0, 0, 0), rot_120, Gf.Vec3d(1, 1, 1), target_prim_path=prim_path)
        self.assertAlmostEqual(vp.renderer.dome_rotation_y, 120.0, places=1)


if __name__ == "__main__":
    unittest.main()
