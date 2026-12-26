"""Tests for Material Network (PreviewSurface, MaterialX/OpenPBR, MDL Builders, Dive-In UI, and USD Authoring)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from PySide6.QtWidgets import QApplication
from pxr import UsdShade

from usd_composer.core.material_network import (
    BUILDER_TYPE_META,
    MaterialKitRegistry,
    MaterialNetworkGraph,
)
from usd_composer.nodes.base import NodeRegistry
from usd_composer.renderer.material_compiler import MaterialCompiler
from usd_composer.ui.material_network import MaterialNetworkPanel
from usd_composer.ui.material_network.tab_menu import MaterialTabMenu
from usd_composer.ui.parameters.parameter_panel import ParameterPanel
from usd_composer.ui.parameters.widget_factory import CollapsibleSectionCard
from usd_composer.ui.theme import HOUDINI_DARK_QSS


class TestMaterialNetwork(unittest.TestCase):
    _app = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication(sys.argv)
        cls._app.setStyleSheet(HOUDINI_DARK_QSS)

    def test_kit_registry_preview_materialx_and_mdl(self):
        reg = MaterialKitRegistry.get_instance()

        prev_specs = {s.spec_id for s in reg.get_specs_for_kit("preview")}
        self.assertIn("preview:UsdPreviewSurface", prev_specs)
        self.assertIn("preview:UsdUVTexture", prev_specs)
        self.assertIn("preview:UsdTransform2d", prev_specs)
        self.assertIn("preview:UsdPrimvarReader", prev_specs)
        self.assertIn("preview:__output__", prev_specs)

        mtlx_specs = {s.spec_id: s for s in reg.get_specs_for_kit("materialx")}
        self.assertIn("mtlx:open_pbr_surface", mtlx_specs)
        self.assertIn("mtlx:image", mtlx_specs)
        self.assertIn("mtlx:multiply", mtlx_specs)
        self.assertGreater(len(mtlx_specs["mtlx:multiply"].signatures), 1)

        mdl_specs = {s.spec_id for s in reg.get_specs_for_kit("mdl")}
        self.assertIn("mdl:OmniPBR", mdl_specs)
        self.assertIn("mdl:OmniGlass", mdl_specs)
        self.assertIn("mdl:CustomMDL", mdl_specs)

    def test_material_library_authors_all_three_builders_and_compiles_ir(self):
        lib = NodeRegistry.create("material_library", name="matlib1")
        net = lib.material_network

        b_mtlx = net.create_builder("materialx", name="gold_mtlx")
        b_prev = net.create_builder("preview", name="matte_prev")
        b_mdl = net.create_builder("mdl", name="omni_mdl")

        # Add an MtlX Image node and connect it to OpenPBR base_color
        openpbr = next(n for n in b_mtlx.nodes.values() if n.spec_id == "mtlx:open_pbr_surface")
        img = b_mtlx.add_node("mtlx:image", name="albedo_tex", position=(-280.0, 0.0))
        img.set_param_value("file", "textures/gold_albedo.png")
        self.assertIsNotNone(b_mtlx.connect(img.id, "out", openpbr.id, "base_color"))
        openpbr.set_param_value("base_metalness", 0.95)
        openpbr.set_param_value("specular_roughness", 0.22)

        # Rename preview builder
        final_prev_name = net.rename_builder(b_prev.id, "Clay Preview")
        self.assertEqual(final_prev_name, "Clay_Preview")

        stage, _ = lib.cook(None, None)
        self.assertIsNotNone(stage)

        mat_mtlx_prim = stage.GetPrimAtPath("/World/materials/gold_mtlx")
        mat_prev_prim = stage.GetPrimAtPath("/World/materials/Clay_Preview")
        mat_mdl_prim = stage.GetPrimAtPath("/World/materials/omni_mdl")
        self.assertTrue(mat_mtlx_prim.IsValid())
        self.assertTrue(mat_prev_prim.IsValid())
        self.assertTrue(mat_mdl_prim.IsValid())

        # Verify OpenPBR surface output & MaterialCompiler IR via bound prim
        from pxr import Usd, UsdGeom
        from usd_composer.renderer.prim_extractors import MaterialResolver
        mtlx_mat = UsdShade.Material(mat_mtlx_prim)
        self.assertTrue(mtlx_mat.GetSurfaceOutput("mtlx").HasConnectedSource())
        cube_prim = UsdGeom.Cube.Define(stage, "/World/TestCube").GetPrim()
        UsdShade.MaterialBindingAPI.Apply(cube_prim).Bind(mtlx_mat)
        resolver = MaterialResolver(material_cache={})
        ir = MaterialCompiler.compile_prim(resolver, cube_prim, Usd.TimeCode.Default(), stage=stage)
        self.assertAlmostEqual(ir.metallic, 0.95, places=2)
        self.assertAlmostEqual(ir.roughness, 0.22, places=2)

        # Verify serialization round-trip
        saved = lib.to_dict()
        lib2 = NodeRegistry.create("material_library", name="matlib_loaded")
        lib2.from_dict(saved)
        self.assertEqual(set(b.name for b in lib2.material_network.builders.values()), {"gold_mtlx", "Clay_Preview", "omni_mdl"})

    def test_ui_dive_in_up_tab_menu_filtering_and_parameter_panel(self):
        lib = NodeRegistry.create("material_library", name="matlib_ui")
        b_mtlx = lib.material_network.create_builder("materialx", name="hero_mtlx")

        mnet = MaterialNetworkPanel()
        self.addCleanup(mnet.close)
        mnet.resize(700, 500)
        mnet.show()

        # No library selected -> empty page
        self.assertEqual(mnet.stack.currentIndex(), 0)
        self.assertFalse(mnet.btn_up.isEnabled())

        mnet.set_material_library(lib)
        self._app.processEvents()
        self.assertEqual(mnet.stack.currentIndex(), 1)
        self.assertEqual(len(mnet.scene.builder_items), 1)
        self.assertFalse(mnet.btn_up.isEnabled())

        # Top-level TabMenu shows ONLY the 3 Builders in Categorized mode, and filters on type
        tab = MaterialTabMenu(mnet)
        tab.open_for_builders(mnet.mapToGlobal(mnet.rect().center()))
        self.assertEqual(tab.mode_stack.currentIndex(), 0)
        builder_ids = [tab.list_widget.item(i).data(0x0100) for i in range(tab.list_widget.count())]
        self.assertEqual(set(builder_ids), set(BUILDER_TYPE_META.keys()))
        tab.search_edit.setText("mat")
        self.assertEqual(tab.mode_stack.currentIndex(), 1)
        tab.hide()

        # Dive into MaterialX builder -> TabMenu shows ONLY materialx nodes, Up button enabled
        mnet.dive_into(b_mtlx.id)
        self._app.processEvents()
        self.assertEqual(mnet.active_builder_id, b_mtlx.id)
        self.assertTrue(mnet.btn_up.isEnabled())
        self.assertEqual(len(mnet.scene.shader_items), 2)

        tab.open_for_kit("materialx", mnet.mapToGlobal(mnet.rect().center()))
        self.assertEqual(tab.mode_stack.currentIndex(), 0)
        self.assertGreater(tab.cat_list.count(), 3)
        kit_ids = [tab.list_widget.item(i).data(0x0100) for i in range(tab.list_widget.count())]
        self.assertTrue(all(sid.startswith("mtlx:") for sid in kit_ids))
        self.assertNotIn("preview:UsdPreviewSurface", kit_ids)
        tab.hide()

        # Selecting OpenPBR Surface updates ParameterPanel with all 9 official pages
        openpbr = next(n for n in b_mtlx.nodes.values() if n.spec_id == "mtlx:open_pbr_surface")
        pp = ParameterPanel()
        self.addCleanup(pp.close)
        pp.set_node(openpbr)
        self._app.processEvents()
        cards = pp.form_container.findChildren(CollapsibleSectionCard)
        titles = [c._title for c in cards]
        self.assertIn("Base", titles)
        self.assertIn("Specular", titles)
        self.assertIn("Coat", titles)

        # Jump Up via right-side Up button
        mnet.btn_up.click()
        self._app.processEvents()
        self.assertIsNone(mnet.active_builder_id)
        self.assertFalse(mnet.btn_up.isEnabled())
        self.assertEqual(len(mnet.scene.builder_items), 1)

    def test_mainwindow_unified_diveable_node_editor_breadcrumbs(self):
        from usd_composer.ui.main_window import ComposerMainWindow
        from usd_composer.ui.workspace import PANEL_TYPES

        # Standalone material_network panel must no longer be registered in Workspace
        self.assertNotIn("material_network", PANEL_TYPES)

        win = ComposerMainWindow()
        self.addCleanup(win.close)
        self._app.processEvents()

        self.assertEqual(len(win.workspace.get_instances_by_type("material_network")), 0)
        ne_panels = win.workspace.get_instances_by_type("node_editor")
        self.assertGreaterEqual(len(ne_panels), 1)
        ne = ne_panels[0].widget

        # Root level shows 'stage' with Jump-Up disabled
        self.assertEqual(ne.get_breadcrumb_path(), "stage")
        self.assertFalse(ne.btn_up.isEnabled())
        self.assertTrue(ne.is_in_stage)

        lib = NodeRegistry.create("material_library", name="materiallibrary1")
        b = lib.material_network.create_builder("materialx", name="mtlxmaterial1")
        cube = NodeRegistry.create("cube", name="cube_mw")
        cube.pos_x = 240.0
        win.graph.add_node(lib)
        win.graph.add_node(cube)

        # Non-diveable node (cube) cannot be dived into
        self.assertFalse(ne.dive_into_stage_node(cube))
        self.assertEqual(ne.get_breadcrumb_path(), "stage")

        # Dive into MaterialLibrary -> stage/materiallibrary1
        self.assertTrue(ne.dive_into_stage_node(lib))
        self._app.processEvents()
        self.assertEqual(ne.get_breadcrumb_path(), "stage/materiallibrary1")
        self.assertTrue(ne.btn_up.isEnabled())
        self.assertFalse(ne.is_in_stage)

        # Dive into MaterialBuilder -> stage/materiallibrary1/mtlxmaterial1
        ne.dive_into_builder(b.id)
        self._app.processEvents()
        self.assertEqual(ne.get_breadcrumb_path(), "stage/materiallibrary1/mtlxmaterial1")
        self.assertTrue(ne.btn_up.isEnabled())

        # Jump up once -> stage/materiallibrary1
        ne.jump_up()
        self._app.processEvents()
        self.assertEqual(ne.get_breadcrumb_path(), "stage/materiallibrary1")

        # Jump up again -> stage
        ne.jump_up()
        self._app.processEvents()
        self.assertEqual(ne.get_breadcrumb_path(), "stage")
        self.assertTrue(ne.is_in_stage)
        self.assertFalse(ne.btn_up.isEnabled())

        # Real Qt mouseDoubleClickEvent on the MaterialLibrary NodeItem body must dive in!
        from PySide6.QtCore import QEvent, QPointF, Qt
        from PySide6.QtGui import QMouseEvent
        win.resize(1200, 800)
        win.show()
        self._app.processEvents()
        ni = win.shared_node_scene.node_items[lib.id]
        center_scene = ni.mapToScene(QPointF(ni.WIDTH * 0.5, ni.HEIGHT * 0.5))
        ne.stage_view.centerOn(center_scene)
        self._app.processEvents()
        vp_pt = ne.stage_view.mapFromScene(center_scene)
        dbl = QMouseEvent(
            QEvent.MouseButtonDblClick,
            QPointF(vp_pt),
            QPointF(ne.stage_view.viewport().mapToGlobal(vp_pt)),
            Qt.LeftButton,
            Qt.LeftButton,
            Qt.NoModifier,
        )
        ne.stage_view.mouseDoubleClickEvent(dbl)
        self._app.processEvents()
        self.assertEqual(ne.get_breadcrumb_path(), "stage/materiallibrary1")

    def test_interactive_tab_rmb_signature_switch_magnetic_snap_and_drop_on_wire(self):
        from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
        from PySide6.QtGui import QContextMenuEvent, QKeyEvent
        from usd_composer.ui.parameters.widget_factory import ColorPickerWidget, NumericSliderWidget, Vec3Widget

        lib = NodeRegistry.create("material_library", name="matlib_ux")
        b_mtlx = lib.material_network.create_builder("materialx", name="ux_mtlx")

        mnet = MaterialNetworkPanel()
        self.addCleanup(mnet.close)
        mnet.resize(800, 600)
        mnet.show()
        mnet.set_material_library(lib)
        self._app.processEvents()

        # 1. Tab key on MaterialNetworkView must NOT be eaten by Qt focus traversal -> opens TabMenu
        mnet.view.setFocus()
        self._app.processEvents()
        tab_ev = QKeyEvent(QEvent.KeyPress, Qt.Key_Tab, Qt.NoModifier)
        self.assertTrue(QApplication.sendEvent(mnet.view, tab_ev))
        self.assertIsNotNone(mnet.view._tab_menu)
        self.assertTrue(mnet.view._tab_menu.isVisible())
        self.assertEqual(mnet.view._tab_menu.mode_stack.currentIndex(), 0)
        mnet.view._tab_menu.hide()

        # 2. Dive in + Right-Click on empty canvas opens the same categorized TabMenu
        mnet.dive_into(b_mtlx.id)
        self._app.processEvents()
        rmb_ev = QContextMenuEvent(
            QContextMenuEvent.Mouse,
            QPoint(10, 10),
            mnet.view.viewport().mapToGlobal(QPoint(10, 10)),
        )
        mnet.view.contextMenuEvent(rmb_ev)
        self.assertTrue(mnet.view._tab_menu.isVisible())
        self.assertEqual(mnet.view._tab_menu.mode_stack.currentIndex(), 0)
        mnet.view._tab_menu.search_edit.setText("multiply")
        self.assertEqual(mnet.view._tab_menu.mode_stack.currentIndex(), 1)
        mnet.view._tab_menu.hide()

        # 3. Signature switching rebuilds ParameterPanel widgets (color3 -> float -> vector3)
        mult = mnet.scene.create_shader_node_at("mtlx:multiply", QPointF(-260.0, 0.0))
        self.assertIsNotNone(mult)
        pp = ParameterPanel()
        self.addCleanup(pp.close)
        pp.set_node(mult)
        self._app.processEvents()
        self.assertEqual(mult.signature, "color3")
        self.assertIsInstance(pp.param_widgets["in1"], ColorPickerWidget)

        pp.signature_combo.setCurrentText("float")
        self._app.processEvents()
        self.assertEqual(mult.signature, "float")
        self.assertIsInstance(pp.param_widgets["in1"], NumericSliderWidget)

        pp.signature_combo.setCurrentText("vector3")
        self._app.processEvents()
        self.assertEqual(mult.signature, "vector3")
        self.assertIsInstance(pp.param_widgets["in1"], Vec3Widget)

        # 4. Magnetic Port Snapping: find nearest compatible port within SNAP_PORT_RADIUS
        pp.signature_combo.setCurrentText("color3")
        self._app.processEvents()
        mnet.refresh_from_library()
        openpbr = next(n for n in b_mtlx.nodes.values() if n.spec_id == "mtlx:open_pbr_surface")
        mult_item = mnet.scene.shader_items[mult.id]
        opbr_item = mnet.scene.shader_items[openpbr.id]
        out_port = mult_item.output_ports["out"]
        base_in_port = opbr_item.input_ports["base_color"]
        near_pos = base_in_port.get_scene_center() + QPointF(15.0, 2.0)
        snapped = mnet.scene._find_nearest_compatible_port(near_pos, out_port)
        self.assertIs(snapped, base_in_port)

        # Connect mult -> openpbr.base_color
        self.assertIsNotNone(b_mtlx.connect(mult.id, "out", openpbr.id, "base_color"))
        mnet.refresh_from_library()
        self._app.processEvents()

        # 5. Drop-on-Wire: insert MtlX Color Correct onto mult -> openpbr.base_color wire
        cc = b_mtlx.add_node("mtlx:colorcorrect", name="cc1", position=(-130.0, 0.0))
        mnet.refresh_from_library()
        cc_item = mnet.scene.shader_items[cc.id]
        target_wire = next(
            w for w in mnet.scene.wire_items
            if w.source_port and w.source_port.node_id == mult.id and w.target_port and w.target_port.node_id == openpbr.id
        )
        mid_pt = target_wire.path().pointAtPercent(0.5)
        mnet.scene.update_drop_on_wire_preview(cc_item, mid_pt)
        self.assertIs(mnet.scene._active_drop_wire, target_wire)
        self.assertEqual(len(mnet.scene._preview_wires), 2)
        self.assertTrue(mnet.scene.commit_drop_on_wire())

        # Verify wire split: mult -> cc -> openpbr.base_color
        pairs = {(c.source_node_id, c.target_node_id, c.target_port) for c in b_mtlx.connections}
        self.assertIn((mult.id, cc.id, "in"), pairs)
        self.assertIn((cc.id, openpbr.id, "base_color"), pairs)
        self.assertNotIn((mult.id, openpbr.id, "base_color"), pairs)

        # 6. Magnetic Node Alignment Snap
        mult_item = mnet.scene.shader_items[mult.id]
        cc_item = mnet.scene.shader_items[cc.id]
        cc_item.setPos(mult_item.pos().x() + 6.0, mult_item.pos().y() - 7.0)
        mnet.scene._snap_node_alignment(cc_item)
        self.assertAlmostEqual(cc_item.pos().x(), mult_item.pos().x(), places=2)
        self.assertAlmostEqual(cc_item.pos().y(), mult_item.pos().y(), places=2)

    def test_shader_param_bounds_are_valid_across_kits(self):
        from usd_composer.ui.parameters.widget_factory import NumericSliderWidget

        net = MaterialNetworkGraph()
        b_mtlx = net.create_builder("materialx", name="bounds_mtlx")
        b_prev = net.create_builder("preview", name="bounds_prev")
        b_mdl = net.create_builder("mdl", name="bounds_mdl")

        openpbr = next(n for n in b_mtlx.nodes.values() if n.spec_id == "mtlx:open_pbr_surface")
        self.assertEqual((openpbr.parameters["base_weight"].min_value, openpbr.parameters["base_weight"].max_value), (0.0, 1.0))
        self.assertEqual((openpbr.parameters["base_metalness"].min_value, openpbr.parameters["base_metalness"].max_value), (0.0, 1.0))
        self.assertEqual((openpbr.parameters["specular_roughness"].min_value, openpbr.parameters["specular_roughness"].max_value), (0.0, 1.0))
        self.assertEqual((openpbr.parameters["specular_ior"].min_value, openpbr.parameters["specular_ior"].max_value), (1.0, 3.0))
        self.assertGreaterEqual(openpbr.parameters["emission_luminance"].max_value, 100.0)

        prev_surf = next(n for n in b_prev.nodes.values() if n.spec_id == "preview:UsdPreviewSurface")
        self.assertEqual((prev_surf.parameters["roughness"].min_value, prev_surf.parameters["roughness"].max_value), (0.0, 1.0))
        self.assertEqual((prev_surf.parameters["metallic"].min_value, prev_surf.parameters["metallic"].max_value), (0.0, 1.0))

        omnipbr = next(n for n in b_mdl.nodes.values() if n.spec_id == "mdl:OmniPBR")
        self.assertEqual((omnipbr.parameters["metallic_constant"].min_value, omnipbr.parameters["metallic_constant"].max_value), (0.0, 1.0))

        # Verify slider widget respects [0.0, 1.0] bounds
        pp = ParameterPanel()
        self.addCleanup(pp.close)
        pp.set_node(openpbr)
        self._app.processEvents()
        metal_slider: NumericSliderWidget = pp.param_widgets["base_metalness"]
        self.assertAlmostEqual(metal_slider._slider_min, 0.0, places=3)
        self.assertAlmostEqual(metal_slider._slider_max, 1.0, places=3)

    def test_3d_procedural_triplanar_and_math_nodes_compile_to_valid_ir(self):
        import tempfile
        import numpy as np
        from PIL import Image
        from pxr import Usd, UsdGeom
        from usd_composer.renderer.prim_extractors import MaterialResolver

        with tempfile.TemporaryDirectory() as tmpdir:
            tex_file = os.path.join(tmpdir, "tri_albedo.png")
            Image.fromarray(np.full((16, 16, 3), 210, dtype=np.uint8), mode="RGB").save(tex_file)

            # 1. TriplanarProjection -> OpenPBR.base_color
            lib_tri = NodeRegistry.create("material_library", name="lib_tri")
            b_tri = lib_tri.material_network.create_builder("materialx", name="tri_mat")
            opbr_tri = next(n for n in b_tri.nodes.values() if n.spec_id == "mtlx:open_pbr_surface")
            tri = b_tri.add_node("mtlx:triplanarprojection", name="tri1", signature="color3")
            self.assertIsNotNone(tri)
            tri.set_param_value("filey", tex_file)
            b_tri.connect(tri.id, "out", opbr_tri.id, "base_color")

            st_tri, _ = lib_tri.cook(None, None)
            cube_tri = UsdGeom.Cube.Define(st_tri, "/World/TriCube").GetPrim()
            UsdShade.MaterialBindingAPI.Apply(cube_tri).Bind(UsdShade.Material(st_tri.GetPrimAtPath("/World/materials/tri_mat")))
            ir_tri = MaterialCompiler.compile_prim(MaterialResolver(material_cache={}), cube_tri, Usd.TimeCode.Default(), stage=st_tri)
            # TriplanarProjection is natively evaluated in 3D world space on GPU (no 256px CPU bake)
            self.assertIsNotNone(ir_tri.proc3d_spec)
            self.assertEqual(ir_tri.proc3d_spec.get("mode"), 6)
            self.assertEqual(os.path.normpath(ir_tri.proc3d_spec.get("filey")), os.path.normpath(tex_file))

            # 2. 3D Noise + ColorCorrect + Bump -> OpenPBR base_color, roughness, normal
            lib_3d = NodeRegistry.create("material_library", name="lib_3d")
            b_3d = lib_3d.material_network.create_builder("materialx", name="noise3d_mat")
            opbr_3d = next(n for n in b_3d.nodes.values() if n.spec_id == "mtlx:open_pbr_surface")

            un3d = b_3d.add_node("mtlx:unifiednoise3d", name="noise3d_1", signature="float")
            self.assertIsNotNone(un3d)
            un3d.set_param_value("freq", [3.0, 3.0, 3.0])
            cc = b_3d.add_node("mtlx:colorcorrect", name="cc_1", signature="color3")
            bump = b_3d.add_node("mtlx:bump", name="bump_1")
            b_3d.connect(un3d.id, "out", cc.id, "in")
            b_3d.connect(cc.id, "out", opbr_3d.id, "base_color")
            b_3d.connect(un3d.id, "out", opbr_3d.id, "specular_roughness")
            b_3d.connect(un3d.id, "out", bump.id, "height")
            b_3d.connect(bump.id, "out", opbr_3d.id, "geometry_normal")

            st_3d, _ = lib_3d.cook(None, None)
            cube_3d = UsdGeom.Cube.Define(st_3d, "/World/NoiseCube").GetPrim()
            UsdShade.MaterialBindingAPI.Apply(cube_3d).Bind(UsdShade.Material(st_3d.GetPrimAtPath("/World/materials/noise3d_mat")))
            ir_3d = MaterialCompiler.compile_prim(MaterialResolver(material_cache={}), cube_3d, Usd.TimeCode.Default(), stage=st_3d)

            # Base color uses ColorCorrect (CPU bake), while direct Noise3D roughness & Bump(Noise3D) use native GPU proc3d
            self.assertIsNotNone(ir_3d.diffuse_tex_path)
            arr_diff = np.asarray(Image.open(ir_3d.diffuse_tex_path), dtype=np.float32)
            self.assertGreater(float(arr_diff.std()), 1.0)
            self.assertIsNotNone(ir_3d.proc3d_spec)
            self.assertTrue((int(ir_3d.proc3d_spec.get("channel_mask", 0)) & 2) != 0)
            self.assertTrue((int(ir_3d.proc3d_spec.get("channel_mask", 0)) & 8) != 0)

    def test_native_mtlx_udim_remap_normalmap_not_cpu_baked(self):
        """Production MaterialX chains (ND_image -> ND_remap / ND_normalmap / UDIM) must stay native GPU textures."""
        import tempfile
        from PIL import Image
        import numpy as np
        from pxr import Usd, UsdGeom, UsdShade
        from usd_composer.renderer.material_compiler import MaterialCompiler
        from usd_composer.renderer.prim_extractors import MaterialResolver

        with tempfile.TemporaryDirectory() as tmpdir:
            diff_1001 = os.path.join(tmpdir, "albedo.1001.png")
            diff_1002 = os.path.join(tmpdir, "albedo.1002.png")
            norm_path = os.path.join(tmpdir, "normal.png")
            Image.fromarray(np.full((16, 16, 3), 180, dtype=np.uint8), mode="RGB").save(diff_1001)
            Image.fromarray(np.full((16, 16, 3), 90, dtype=np.uint8), mode="RGB").save(diff_1002)
            Image.fromarray(np.full((16, 16, 3), [128, 128, 255], dtype=np.uint8), mode="RGB").save(norm_path)

            lib = NodeRegistry.create("material_library", name="lib_prod")
            b = lib.material_network.create_builder("materialx", name="prod_mat")
            opbr = next(n for n in b.nodes.values() if n.spec_id == "mtlx:open_pbr_surface")

            img_diff = b.add_node("mtlx:image", name="img_diff", signature="color3")
            img_diff.set_param_value("file", os.path.join(tmpdir, "albedo.<UDIM>.png"))
            remap = b.add_node("mtlx:remap", name="remap_diff", signature="color3")
            remap.set_param_value("outlow", [0.1, 0.1, 0.1])
            remap.set_param_value("outhigh", [0.9, 0.9, 0.9])
            b.connect(img_diff.id, "out", remap.id, "in")
            b.connect(remap.id, "out", opbr.id, "base_color")

            img_norm = b.add_node("mtlx:image", name="img_norm", signature="vector3")
            img_norm.set_param_value("file", norm_path)
            nmap = b.add_node("mtlx:normalmap", name="nmap_1")
            nmap.set_param_value("scale", 0.75)
            b.connect(img_norm.id, "out", nmap.id, "in")
            b.connect(nmap.id, "out", opbr.id, "geometry_normal")

            st, _ = lib.cook(None, None)
            cube = UsdGeom.Cube.Define(st, "/World/ProdCube").GetPrim()
            UsdShade.MaterialBindingAPI.Apply(cube).Bind(UsdShade.Material(st.GetPrimAtPath("/World/materials/prod_mat")))
            ir = MaterialCompiler.compile_prim(MaterialResolver(material_cache={}), cube, Usd.TimeCode.Default(), stage=st)

            self.assertIsNone(ir.proc3d_spec)
            self.assertIsNotNone(ir.diffuse_tex_path)
            self.assertNotIn("usd_composer_proc_mtlx", ir.diffuse_tex_path)
            self.assertIsNotNone(ir.normal_tex_path)
            self.assertEqual(os.path.normpath(ir.normal_tex_path), os.path.normpath(norm_path))
            self.assertAlmostEqual(ir.normal_scale, 0.75, places=3)
            self.assertAlmostEqual(ir.base_remap[2], 0.1, places=3)
            self.assertAlmostEqual(ir.base_remap[3], 0.9, places=3)

    def test_upstream_value_propagation_surface_reconnect_and_driven_param_lock(self):
        """
        1. Float Constant -> Combine3(vector3) -> UnifiedNoise3D.freq propagates dynamically.
        2. Upstream Constant/Combine3 nodes drive scalar/color inputs on OpenPBR surface.
        3. Surface/displacement shader outputs keep 'surfaceshader'/'displacementshader' port types for reconnect.
        4. ParameterPanel disables driven inputs and re-enables them when disconnected.
        """
        from pxr import Usd, UsdGeom, UsdShade
        from usd_composer.renderer.material_compiler import MaterialCompiler
        from usd_composer.renderer.prim_extractors import MaterialResolver
        from usd_composer.ui.material_network.port_item import are_port_types_compatible
        from usd_composer.ui.parameters.parameter_panel import ParameterPanel

        lib = NodeRegistry.create("material_library", name="lib_prop")
        b = lib.material_network.create_builder("materialx", name="prop_mat")
        opbr = next(n for n in b.nodes.values() if n.spec_id == "mtlx:open_pbr_surface")
        mout = next(n for n in b.nodes.values() if n.spec_id == "mtlx:__output__")

        # 3. Verify surface shader output port type matches material_output.surface after disconnect
        opbr_out = next(p for p in opbr.get_output_ports() if p.name == "out")
        mout_in = next(p for p in mout.get_input_ports() if p.name == "surface")
        self.assertEqual(opbr_out.data_type, "surfaceshader")
        self.assertEqual(mout_in.data_type, "surfaceshader")
        self.assertTrue(are_port_types_compatible(opbr_out.data_type, mout_in.data_type))

        # 1. Float Constant -> Combine3 (vector3) -> UnifiedNoise3D.freq -> OpenPBR.base_color
        c_freq = b.add_node("mtlx:constant", name="freq_val", signature="float")
        c_freq.set_param_value("value", 5.0)
        comb = b.add_node("mtlx:combine3", name="comb_vec", signature="vector3")
        comb.set_signature("vector3")
        b.connect(c_freq.id, "out", comb.id, "in1")
        b.connect(c_freq.id, "out", comb.id, "in2")
        b.connect(c_freq.id, "out", comb.id, "in3")

        un3d = b.add_node("mtlx:unifiednoise3d", name="noise1", signature="float")
        b.connect(comb.id, "out", un3d.id, "freq")
        b.connect(un3d.id, "out", opbr.id, "base_color")

        # 2. Constant -> OpenPBR.specular_ior & coat_weight, Combine3 -> specular_color
        c_ior = b.add_node("mtlx:constant", name="ior_val", signature="float")
        c_ior.set_param_value("value", 1.85)
        b.connect(c_ior.id, "out", opbr.id, "specular_ior")

        c_coat = b.add_node("mtlx:constant", name="coat_val", signature="float")
        c_coat.set_param_value("value", 0.75)
        b.connect(c_coat.id, "out", opbr.id, "coat_weight")

        comb_sc = b.add_node("mtlx:combine3", name="spec_col", signature="color3")
        comb_sc.set_param_value("in1", 0.2)
        comb_sc.set_param_value("in2", 0.4)
        comb_sc.set_param_value("in3", 0.8)
        b.connect(comb_sc.id, "out", opbr.id, "specular_color")

        st, _ = lib.cook(None, None)
        cube = UsdGeom.Cube.Define(st, "/World/PropCube").GetPrim()
        UsdShade.MaterialBindingAPI.Apply(cube).Bind(UsdShade.Material(st.GetPrimAtPath("/World/materials/prop_mat")))
        ir = MaterialCompiler.compile_prim(MaterialResolver(material_cache={}), cube, Usd.TimeCode.Default(), stage=st)

        self.assertIsNotNone(ir.proc3d_spec)
        self.assertEqual(tuple(round(v, 3) for v in ir.proc3d_spec["freq"]), (5.0, 5.0, 5.0))
        self.assertAlmostEqual(ir.ior, 1.85, places=3)
        self.assertAlmostEqual(ir.coat_weight, 0.75, places=3)
        self.assertEqual(tuple(round(v, 3) for v in ir.specular_color), (0.2, 0.4, 0.8))

        # Update Float Constant to 12.0 and verify freq updates live!
        c_freq.set_param_value("value", 12.0)
        st2, _ = lib.cook(None, None)
        cube2 = UsdGeom.Cube.Define(st2, "/World/PropCube").GetPrim()
        UsdShade.MaterialBindingAPI.Apply(cube2).Bind(UsdShade.Material(st2.GetPrimAtPath("/World/materials/prop_mat")))
        ir2 = MaterialCompiler.compile_prim(MaterialResolver(material_cache={}), cube2, Usd.TimeCode.Default(), stage=st2)
        self.assertEqual(tuple(round(v, 3) for v in ir2.proc3d_spec["freq"]), (12.0, 12.0, 12.0))

        # 4. Verify ParameterPanel disables driven 'freq' widget and re-enables on disconnect
        panel = ParameterPanel()
        panel.set_node(un3d)
        self.assertIn("freq", panel.param_widgets)
        self.assertFalse(panel.param_widgets["freq"].isEnabled())
        self.assertIn("offset", panel.param_widgets)
        self.assertTrue(panel.param_widgets["offset"].isEnabled())

        b.disconnect_target_port(un3d.id, "freq")
        panel.refresh_driven_inputs()
        self.assertTrue(panel.param_widgets["freq"].isEnabled())
        panel.deleteLater()


if __name__ == "__main__":
    unittest.main()
