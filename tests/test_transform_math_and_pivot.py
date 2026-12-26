"""
Unit tests for Transform matrix math, shear mutation, parent-to-world transform in details panel,
transform node renaming synchronization with USD layer/ASCII inspector, and Viewport gizmo pivot position.
"""

import unittest
from pxr import Usd, UsdGeom, Sdf, Gf
from PySide6.QtWidgets import QApplication

from usd_composer.core.graph import NodeGraph
from usd_composer.core.evaluator import Evaluator
from usd_composer.nodes import NodeRegistry
from usd_composer.core.xform_utils import build_houdini_transform_matrix
from usd_composer.nodes.primitive.transform import TransformNode
from usd_composer.ui.scene_graph.details_panel import SceneGraphDetails, _format_matrix_trs
from usd_composer.ui.viewport.gizmo import TransformGizmo


app = QApplication.instance() or QApplication([])


class TestTransformMathAndPivot(unittest.TestCase):

    def test_shear_matrix_mutation_and_point_skew(self):
        """Verify that build_houdini_transform_matrix properly mutates shear in Gf.Matrix4d."""
        # Non-sheared matrix
        mat_no_shear = build_houdini_transform_matrix(
            translate=(0.0, 0.0, 0.0),
            rotate=(0.0, 0.0, 0.0),
            scale=(1.0, 1.0, 1.0),
            shear=(0.0, 0.0, 0.0),
        )
        # Sheared matrix (xy=0.7, xz=-0.3, yz=0.2)
        mat_sheared = build_houdini_transform_matrix(
            translate=(0.0, 0.0, 0.0),
            rotate=(0.0, 0.0, 0.0),
            scale=(1.0, 1.0, 1.0),
            shear=(0.7, -0.3, 0.2),
        )

        # In OpenUSD row-vector convention, row 1 col 0 is xy shear, row 2 col 0 is xz, row 2 col 1 is yz
        self.assertAlmostEqual(mat_sheared[1][0], 0.7)
        self.assertAlmostEqual(mat_sheared[2][0], -0.3)
        self.assertAlmostEqual(mat_sheared[2][1], 0.2)

        # Test point transformation: v = [0, 1, 0, 1]
        v_y = Gf.Vec4d(0.0, 1.0, 0.0, 1.0)
        p_res = v_y * mat_sheared
        # x' = 0 + 0.7 * 1 = 0.7, y' = 1, z' = 0
        self.assertAlmostEqual(p_res[0], 0.7)
        self.assertAlmostEqual(p_res[1], 1.0)
        self.assertAlmostEqual(p_res[2], 0.0)

    def test_parent_to_world_details_row(self):
        """Verify SceneGraphDetails includes Local, Local to World, and Parent to World Transform."""
        graph = NodeGraph()
        evaluator = Evaluator(graph)

        # Parent prim /World
        p = NodeRegistry.create("primitive", name="primitive1")
        graph.add_node(p)
        p.set_param_value("prim_path", "/World")

        t1 = NodeRegistry.create("transform", name="transform1")
        graph.add_node(t1)
        t1.set_param_value("prim_path", "/World")
        t1.set_param_value("translate", (0.2, 0.3, 0.5))
        t1.set_param_value("rotate", (0.0, 90.0, 10.0))
        t1.set_param_value("scale", (2.0, 2.0, 2.0))
        graph.connect(p.id, "output", t1.id, "input")

        # Child prim /World/Animal_Skull
        child = NodeRegistry.create("primitive", name="child_prim")
        graph.add_node(child)
        child.set_param_value("prim_path", "/World/Animal_Skull")
        graph.connect(t1.id, "output", child.id, "input")

        t2 = NodeRegistry.create("transform", name="transform2")
        graph.add_node(t2)
        t2.set_param_value("prim_path", "/World/Animal_Skull")
        t2.set_param_value("translate", (0.1, 0.2, 0.3))
        graph.connect(child.id, "output", t2.id, "input")

        stage = evaluator.evaluate_to_node(t2.id)

        panel = SceneGraphDetails()
        panel.set_stage(stage)
        panel.inspect_prim("/World/Animal_Skull")

        row_names = [r["name"] for r in panel._current_rows_data]
        self.assertIn("Local Transform", row_names)
        self.assertIn("Local to World Transform", row_names)
        self.assertIn("Parent to World Transform", row_names)

        # Find Parent to World Transform row and verify values match parent transform1
        parent_row = next(r for r in panel._current_rows_data if r["name"] == "Parent to World Transform")
        self.assertIn("0.20", parent_row["value"])
        self.assertIn("0.30", parent_row["value"])
        self.assertIn("0.50", parent_row["value"])
        self.assertIn("90.0", parent_row["value"])
        self.assertIn("2.00", parent_row["value"])

    def test_transform_node_rename_updates_xform_op(self):
        """Verify renaming a transform node cleans up the old xformOp and authors the new one."""
        graph = NodeGraph()
        evaluator = Evaluator(graph)

        p = NodeRegistry.create("primitive", name="primitive1")
        graph.add_node(p)
        p.set_param_value("prim_path", "/World/Skull")

        t = NodeRegistry.create("transform", name="transform2")
        graph.add_node(t)
        t.set_param_value("prim_path", "/World/Skull")
        t.set_param_value("translate", (1.0, 2.0, 3.0))
        graph.connect(p.id, "output", t.id, "input")

        stage1 = evaluator.evaluate_to_node(t.id)
        layer1 = evaluator.stage_cache.get_layer(t.id)
        layer1_str = layer1.ExportToString()

        self.assertIn("matrix4d xformOp:transform:transform2", layer1_str)
        self.assertIn('uniform token[] xformOpOrder = ["xformOp:transform:transform2"]', layer1_str)

        # Rename node to Skull_TX
        old_name = t.name
        t.name = "Skull_TX"
        t._last_op_suffix = old_name
        evaluator.stage_cache.invalidate(t.id)
        t.mark_dirty()

        stage2 = evaluator.evaluate_to_node(t.id)
        layer2 = evaluator.stage_cache.get_layer(t.id)
        layer2_str = layer2.ExportToString()

        # Old op suffix must be removed
        self.assertNotIn("transform2", layer2_str)
        # New op suffix must be present
        self.assertIn("matrix4d xformOp:transform:Skull_TX", layer2_str)
        self.assertIn('uniform token[] xformOpOrder = ["xformOp:transform:Skull_TX"]', layer2_str)

    def test_gizmo_world_position_with_pivot(self):
        """Verify gizmo world position updates to the offset pivot coordinate."""
        gizmo = TransformGizmo()
        world_mat = Gf.Matrix4d().SetTranslate(Gf.Vec3d(10.0, 20.0, 30.0))

        # Default without pivot: gizmo is at translation (10, 20, 30)
        gizmo.set_transform(world_mat)
        self.assertEqual(gizmo.world_position, Gf.Vec3d(10.0, 20.0, 30.0))

        # With pivot offset: P_world = (11, 22, 33)
        pivot_world = Gf.Vec3d(11.0, 22.0, 33.0)
        gizmo.set_transform(world_mat, pivot_world_pos=pivot_world)
        self.assertEqual(gizmo.world_position, Gf.Vec3d(11.0, 22.0, 33.0))


if __name__ == "__main__":
    unittest.main()
