"""
Unit tests for TransformNode, Geometric Primitives (Cube, Sphere, Cylinder, Cone, Capsule, Plane),
$DEFAULTPRIMITIVE expressions, HoudiniNumericEdit Tab navigation & float formatting,
Prim Path '/' autocomplete, Viewport top bar S/V/P/L buttons and bottom-right colorspace overlay.
"""

import unittest
from pxr import Usd, UsdGeom, Gf

from usd_composer.core.graph import NodeGraph
from usd_composer.core.evaluator import Evaluator
from usd_composer.core.stage_cache import StageCache
from usd_composer.core.expressions import ExpressionEngine
from usd_composer.nodes.base import NodeRegistry
from usd_composer.nodes.primitive.transform import TransformNode
from usd_composer.nodes.primitive.geometric_primitives import (
    CubeNode,
    SphereNode,
    CylinderNode,
    ConeNode,
    CapsuleNode,
    PlaneNode,
)
from usd_composer.ui.parameters.widget_factory import HoudiniNumericEdit, Vec3Widget, format_float
from usd_composer.ui.parameters.expression_completer import ExpressionLineEdit, ExpressionPopup
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from PySide6.QtGui import QFocusEvent

app = QApplication.instance() or QApplication(["", "-platform", "offscreen"])


class TestTransformsPrimitivesAndUI(unittest.TestCase):
    def setUp(self):
        self.graph = NodeGraph()
        self.stage_cache = StageCache()
        self.evaluator = Evaluator(self.graph, self.stage_cache)

    def test_geometric_primitives_creation_and_schemas(self):
        """Verify dedicated UsdGeom schema primitive nodes cook proper prims with origin defaults."""
        cube = NodeRegistry.create("cube", name="cube1")
        sphere = NodeRegistry.create("sphere", name="sphere1")
        cyl = NodeRegistry.create("cylinder", name="cyl1")
        cone = NodeRegistry.create("cone", name="cone1")
        capsule = NodeRegistry.create("capsule", name="capsule1")
        plane = NodeRegistry.create("plane", name="plane1")

        self.assertIsInstance(cube, CubeNode)
        self.assertIsInstance(sphere, SphereNode)
        self.assertIsInstance(cyl, CylinderNode)
        self.assertIsInstance(cone, ConeNode)
        self.assertIsInstance(capsule, CapsuleNode)
        self.assertIsInstance(plane, PlaneNode)

        # Defaults must be at origin (0, 0, 0)
        self.assertEqual(tuple(cube.get_param_value("position")), (0.0, 0.0, 0.0))
        self.assertEqual(tuple(sphere.get_param_value("position")), (0.0, 0.0, 0.0))
        self.assertEqual(tuple(plane.get_param_value("position")), (0.0, 0.0, 0.0))

        self.graph.add_node(cube)
        stage = self.evaluator.evaluate_to_node(cube.id)
        prim = stage.GetPrimAtPath("/cube1")
        self.assertTrue(prim.IsValid())
        self.assertTrue(prim.IsA(UsdGeom.Cube))

        # Check Plane creates a Mesh
        self.graph.add_node(plane)
        stage_plane = self.evaluator.evaluate_to_node(plane.id)
        prim_plane = stage_plane.GetPrimAtPath("/plane1")
        self.assertTrue(prim_plane.IsValid())
        self.assertTrue(prim_plane.IsA(UsdGeom.Mesh))

    def test_transform_node_execution(self):
        """Test TransformNode transforms target prim and its hierarchy."""
        cube = NodeRegistry.create("cube", name="box")
        cube.set_param_value("prim_path", "/World/geo/box")
        xform = NodeRegistry.create("transform", name="xform1")
        xform.set_param_value("prim_path", "/World/geo/box")
        xform.set_param_value("translate", [5.0, 2.5, -1.0])
        xform.set_param_value("rotate", [0.0, 45.0, 0.0])
        xform.set_param_value("scale", [2.0, 2.0, 2.0])

        self.graph.add_node(cube)
        self.graph.add_node(xform)
        self.graph.connect(cube.id, "output", xform.id, "input")

        stage = self.evaluator.evaluate_to_node(xform.id)
        prim = stage.GetPrimAtPath("/World/geo/box")
        self.assertTrue(prim.IsValid())

        xformable = UsdGeom.Xformable(prim)
        ops = xformable.GetOrderedXformOps()
        self.assertTrue(len(ops) >= 1)
        # Check that xformOp:transform:xform1 was authored
        self.assertTrue(any(op.GetOpName() == "xformOp:transform:xform1" for op in ops))
        # Compute local transformation
        local_xform = xformable.GetLocalTransformation()
        trans = local_xform.ExtractTranslation()
        self.assertAlmostEqual(trans[0], 5.0, places=3)
        self.assertAlmostEqual(trans[1], 2.5, places=3)
        self.assertAlmostEqual(trans[2], -1.0, places=3)

    def test_defaultprimitive_expression(self):
        """Test $DEFAULTPRIMITIVE resolves the defaultPrim name from a stage."""
        stage = Usd.Stage.CreateInMemory()
        root = stage.DefinePrim("/World/Axe", "Xform")
        stage.SetDefaultPrim(root)

        ExpressionEngine.set_last_stage(stage)
        resolved = ExpressionEngine.resolve("/Scene/$DEFAULTPRIMITIVE/Geo")
        self.assertEqual(resolved, "/Scene/Axe/Geo")

        resolved_braced = ExpressionEngine.resolve("/Scene/${DEFAULTPRIMITIVE}/Geo")
        self.assertEqual(resolved_braced, "/Scene/Axe/Geo")

    def test_float_formatting_and_numeric_edit_tab_focus(self):
        """Test format_float preserves decimals and HoudiniNumericEdit Tab navigation."""
        self.assertEqual(format_float(0.0), "0.0")
        self.assertEqual(format_float(1.0), "1.0")
        self.assertEqual(format_float(2.5), "2.5")
        self.assertEqual(format_float(-0.0), "0.0")
        self.assertEqual(format_float(12.3456), "12.346")

        edit = HoudiniNumericEdit(default_val="0.0")
        self.assertTrue(edit.isReadOnly())

        # Simulate Tab key focus reason
        focus_event = QFocusEvent(QFocusEvent.FocusIn, Qt.TabFocusReason)
        edit.focusInEvent(focus_event)
        self.assertFalse(edit.isReadOnly())
        self.assertTrue(edit._in_text_edit_mode)

    def test_prim_path_autocomplete_on_slash(self):
        """Test typing '/' in ExpressionLineEdit triggers popup with stage prim paths."""
        stage = Usd.Stage.CreateInMemory()
        stage.DefinePrim("/World", "Xform")
        stage.DefinePrim("/World/Geometry", "Xform")
        stage.DefinePrim("/World/Geometry/MeshA", "Mesh")

        edit = ExpressionLineEdit(default_val="")
        paths = edit.popup.filter_prim_paths("/", ["/World", "/World/Geometry", "/World/Geometry/MeshA"])
        self.assertTrue(paths)
        self.assertEqual(edit.popup.count(), 3)
        self.assertEqual(edit.popup.item(2).text(), "/World/Geometry/MeshA")

    def test_viewport_top_bar_modern_buttons(self):
        """Test Viewport top bar S, V, P, L buttons and bottom-right colorspace container."""
        from usd_composer.ui.viewport.hydra_viewport import HydraViewport

        vp = HydraViewport()
        self.assertTrue(hasattr(vp, "btn_selection_mode"))
        self.assertTrue(hasattr(vp, "btn_view_mode"))
        self.assertTrue(hasattr(vp, "btn_purpose_menu"))
        self.assertTrue(hasattr(vp, "btn_lighting_menu"))
        self.assertTrue(hasattr(vp, "bottom_right_bar"))

        self.assertFalse(vp.btn_selection_mode.icon().isNull())
        self.assertFalse(vp.btn_view_mode.icon().isNull())
        self.assertFalse(vp.btn_purpose_menu.icon().isNull())
        self.assertFalse(vp.btn_lighting_menu.icon().isNull())
        self.assertIn("Selection", vp.btn_selection_mode.toolTip())
        self.assertIn("Shading", vp.btn_view_mode.toolTip())
        self.assertIn("Purpose", vp.btn_purpose_menu.toolTip())
        self.assertIn("Lighting", vp.btn_lighting_menu.toolTip())

        # Check menus exist
        self.assertIsNotNone(vp.btn_selection_mode.menu())
        self.assertIsNotNone(vp.btn_view_mode.menu())
        self.assertIsNotNone(vp.btn_purpose_menu.menu())
        self.assertIsNotNone(vp.btn_lighting_menu.menu())

        # Verify bottom-right colorspace buttons are inside bottom_right_bar
        self.assertEqual(vp.btn_display.parent(), vp.bottom_right_bar)
        self.assertEqual(vp.btn_view.parent(), vp.bottom_right_bar)


if __name__ == "__main__":
    unittest.main()
