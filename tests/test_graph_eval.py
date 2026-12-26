"""
Unit tests for USD Composer DAG evaluation, dirty caching, and flags.
"""

import unittest
from usd_composer.core.graph import NodeGraph
from usd_composer.core.evaluator import Evaluator
from usd_composer.nodes import NodeRegistry
from pxr import Usd, UsdGeom


class TestGraphEvaluation(unittest.TestCase):
    def setUp(self):
        self.graph = NodeGraph()
        self.evaluator = Evaluator(self.graph)

    def test_primitive_and_configure_nodes(self):
        # 1. Primitive node
        prim_node = NodeRegistry.create("primitive", name="cube_geo")
        prim_node.set_param_value("prim_path", "/World/geo/test_cube")
        prim_node.set_param_value("prim_type", "Cube")
        prim_node.set_param_value("size", 3.0)
        self.graph.add_node(prim_node)

        # 2. ConfigurePrimitive node
        cfg_node = NodeRegistry.create("configure_primitive", name="cfg_geo")
        cfg_node.set_param_value("prim_path", "/World/geo/test_cube")
        cfg_node.set_param_value("set_kind", True)
        cfg_node.set_param_value("kind", "component")
        cfg_node.set_param_value("translate", [5.0, 0.0, 0.0])
        self.graph.add_node(cfg_node)

        # Connect
        connected = self.graph.connect(prim_node.id, "output", cfg_node.id, "input")
        self.assertTrue(connected)
        self.graph.set_display_node(cfg_node.id)

        # Cook
        stage = self.evaluator.evaluate_to_node()
        self.assertIsNotNone(stage)

        # Check stage content
        cube_prim = stage.GetPrimAtPath("/World/geo/test_cube")
        self.assertTrue(cube_prim.IsValid())
        self.assertEqual(cube_prim.GetTypeName(), "Cube")

        # Check Kind
        self.assertEqual(Usd.ModelAPI(cube_prim).GetKind(), "component")

        # Check Transform
        xform_api = UsdGeom.XformCommonAPI(cube_prim)
        trans, rot, scale, pivot, rot_order = xform_api.GetXformVectors(Usd.TimeCode.Default())
        self.assertAlmostEqual(trans[0], 5.0)

    def test_bypass_flag(self):
        prim_node = NodeRegistry.create("primitive", name="cube1")
        prim_node.set_param_value("prim_path", "/World/geo/box")
        self.graph.add_node(prim_node)

        cfg_node = NodeRegistry.create("configure_primitive", name="cfg1")
        cfg_node.set_param_value("prim_path", "/World/geo/box")
        cfg_node.set_param_value("translate", [10.0, 0.0, 0.0])
        self.graph.add_node(cfg_node)

        self.graph.connect(prim_node.id, "output", cfg_node.id, "input")
        self.graph.set_display_node(cfg_node.id)

        # Cook without bypass
        stage = self.evaluator.evaluate_to_node()
        cube_prim = stage.GetPrimAtPath("/World/geo/box")
        trans, _, _, _, _ = UsdGeom.XformCommonAPI(cube_prim).GetXformVectors(Usd.TimeCode.Default())
        self.assertAlmostEqual(trans[0], 10.0)

        # Set bypass flag on cfg_node
        cfg_node.bypass_flag = True
        cfg_node.mark_dirty()

        stage_bypassed = self.evaluator.evaluate_to_node()
        cube_prim_bypassed = stage_bypassed.GetPrimAtPath("/World/geo/box")
        trans_b, _, _, _, _ = UsdGeom.XformCommonAPI(cube_prim_bypassed).GetXformVectors(Usd.TimeCode.Default())
        # Transform should be 0 because cfg_node was bypassed
        self.assertAlmostEqual(trans_b[0], 0.0)


if __name__ == "__main__":
    unittest.main()
