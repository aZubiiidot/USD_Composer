"""
Unit tests for USD Layer Stacking, Merge, Shading, and Export.
"""

import os
import tempfile
import unittest
from usd_composer.core.graph import NodeGraph
from usd_composer.core.evaluator import Evaluator
from usd_composer.nodes import NodeRegistry
from pxr import Usd, UsdGeom, UsdShade


class TestUsdLayers(unittest.TestCase):
    def setUp(self):
        self.graph = NodeGraph()
        self.evaluator = Evaluator(self.graph)

    def test_merge_branches(self):
        # Branch A: Cube
        node_a = NodeRegistry.create("primitive", name="cube_branch")
        node_a.set_param_value("prim_path", "/World/geo/boxA")
        node_a.set_param_value("prim_type", "Cube")
        self.graph.add_node(node_a)

        # Branch B: Sphere
        node_b = NodeRegistry.create("primitive", name="sphere_branch")
        node_b.set_param_value("prim_path", "/World/geo/sphereB")
        node_b.set_param_value("prim_type", "Sphere")
        self.graph.add_node(node_b)

        # Merge Node
        merge_node = NodeRegistry.create("merge", name="merge1")
        self.graph.add_node(merge_node)

        self.graph.connect(node_a.id, "output", merge_node.id, "inputs")
        self.graph.connect(node_b.id, "output", merge_node.id, "inputs")
        self.graph.set_display_node(merge_node.id)

        stage = self.evaluator.evaluate_to_node()
        self.assertIsNotNone(stage)

        # Both prims from both branches must be present in the composed stage!
        prim_a = stage.GetPrimAtPath("/World/geo/boxA")
        prim_b = stage.GetPrimAtPath("/World/geo/sphereB")
        self.assertTrue(prim_a.IsValid())
        self.assertTrue(prim_b.IsValid())

    def test_configure_layer(self):
        prim_node = NodeRegistry.create("primitive", name="cube")
        prim_node.set_param_value("prim_path", "/World/mesh")
        self.graph.add_node(prim_node)

        layer_cfg = NodeRegistry.create("configure_layer", name="layer_cfg")
        layer_cfg.set_param_value("default_prim", "/World/mesh")
        layer_cfg.set_param_value("up_axis", "Z")
        layer_cfg.set_param_value("meters_per_unit", 0.01)
        layer_cfg.set_param_value("time_codes_per_second", 30.0)
        self.graph.add_node(layer_cfg)

        self.graph.connect(prim_node.id, "output", layer_cfg.id, "input")
        self.graph.set_display_node(layer_cfg.id)

        stage = self.evaluator.evaluate_to_node()
        self.assertEqual(stage.GetDefaultPrim().GetPath().pathString, "/World/mesh")
        self.assertEqual(UsdGeom.GetStageUpAxis(stage), UsdGeom.Tokens.z)
        self.assertAlmostEqual(UsdGeom.GetStageMetersPerUnit(stage), 0.01)
        self.assertAlmostEqual(stage.GetTimeCodesPerSecond(), 30.0)

    def test_material_library_and_assignment(self):
        prim_node = NodeRegistry.create("primitive", name="cube")
        prim_node.set_param_value("prim_path", "/World/geo/box")
        self.graph.add_node(prim_node)

        mat_node = NodeRegistry.create("material_library", name="mat1")
        mat_node.set_param_value("mat_path", "/World/materials/red_mat")
        mat_node.set_param_value("diffuse_color", [1.0, 0.0, 0.0])
        self.graph.add_node(mat_node)

        assign_node = NodeRegistry.create("assign_material", name="assign1")
        assign_node.set_param_value("prim_path", "/World/geo/box")
        assign_node.set_param_value("material_path", "/World/materials/red_mat")
        self.graph.add_node(assign_node)

        self.graph.connect(prim_node.id, "output", mat_node.id, "input")
        self.graph.connect(mat_node.id, "output", assign_node.id, "input")
        self.graph.set_display_node(assign_node.id)

        stage = self.evaluator.evaluate_to_node()
        box_prim = stage.GetPrimAtPath("/World/geo/box")
        mat_prim = stage.GetPrimAtPath("/World/materials/red_mat")

        self.assertTrue(box_prim.IsValid())
        self.assertTrue(mat_prim.IsValid())

        # Validate Material Binding
        binding_api = UsdShade.MaterialBindingAPI(box_prim)
        bound_mat = binding_api.ComputeBoundMaterial()[0]
        self.assertTrue(bound_mat)
        self.assertEqual(bound_mat.GetPath().pathString, "/World/materials/red_mat")

    def test_rop_usd_export(self):
        prim_node = NodeRegistry.create("primitive", name="cube")
        prim_node.set_param_value("prim_path", "/World/geo/export_box")
        self.graph.add_node(prim_node)

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_file = os.path.join(tmp_dir, "test_export.usda")

            rop_node = NodeRegistry.create("rop_usd", name="rop1")
            rop_node.set_param_value("output_file", out_file)
            self.graph.add_node(rop_node)

            self.graph.connect(prim_node.id, "output", rop_node.id, "input")
            self.graph.set_display_node(rop_node.id)

            stage = self.evaluator.evaluate_to_node()
            success, msg = rop_node.export_to_disk(stage)

            self.assertTrue(success)
            self.assertTrue(os.path.isfile(out_file))

            # Verify exported file opens in fresh Usd.Stage
            exported_stage = Usd.Stage.Open(out_file)
            self.assertIsNotNone(exported_stage)
            self.assertTrue(exported_stage.GetPrimAtPath("/World/geo/export_box").IsValid())


if __name__ == "__main__":
    unittest.main()
