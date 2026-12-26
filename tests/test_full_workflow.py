"""
End-to-End integration test simulating a complete Houdini Solaris workflow in USD Composer.
"""

import os
import tempfile
import unittest
from usd_composer.core.graph import NodeGraph
from usd_composer.core.evaluator import Evaluator
from usd_composer.core.project import Project
from usd_composer.nodes import NodeRegistry
from pxr import Usd, UsdGeom, UsdShade


class TestFullSolarisWorkflow(unittest.TestCase):
    def test_complete_solaris_pipeline(self):
        graph = NodeGraph()
        evaluator = Evaluator(graph)
        project = Project(graph)

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_usd_path = os.path.join(tmp_dir, "composed_scene.usda")
            proj_path = os.path.join(tmp_dir, "solaris_project.usdcmp")

            # 1. Cube Primitive
            cube_node = NodeRegistry.create("primitive", name="cube1")
            cube_node.pos_x = 50.0
            cube_node.pos_y = 50.0
            cube_node.set_param_value("prim_path", "/World/geo/cube")
            cube_node.set_param_value("size", 2.0)
            graph.add_node(cube_node)

            # 2. Sphere Primitive
            sphere_node = NodeRegistry.create("primitive", name="sphere1")
            sphere_node.pos_x = 250.0
            sphere_node.pos_y = 50.0
            sphere_node.set_param_value("prim_path", "/World/geo/sphere")
            sphere_node.set_param_value("radius", 1.2)
            graph.add_node(sphere_node)

            # 3. Merge branches
            merge_node = NodeRegistry.create("merge", name="merge1")
            merge_node.pos_x = 150.0
            merge_node.pos_y = 150.0
            graph.add_node(merge_node)
            graph.connect(cube_node.id, "output", merge_node.id, "inputs")
            graph.connect(sphere_node.id, "output", merge_node.id, "inputs")

            # 4. Configure Sphere Transform
            cfg_sphere = NodeRegistry.create("configure_primitive", name="cfg_sphere")
            cfg_sphere.pos_x = 150.0
            cfg_sphere.pos_y = 250.0
            cfg_sphere.set_param_value("prim_path", "/World/geo/sphere")
            cfg_sphere.set_param_value("kind", "component")
            cfg_sphere.set_param_value("translate", [5.0, 0.0, 0.0])
            graph.add_node(cfg_sphere)
            graph.connect(merge_node.id, "output", cfg_sphere.id, "input")

            # 5. Material Library
            mat_node = NodeRegistry.create("material_library", name="gold_mat")
            mat_node.pos_x = 150.0
            mat_node.pos_y = 350.0
            mat_node.set_param_value("mat_path", "/World/materials/gold")
            mat_node.set_param_value("diffuse_color", [1.0, 0.84, 0.0])
            mat_node.set_param_value("metallic", 1.0)
            mat_node.set_param_value("roughness", 0.2)
            graph.add_node(mat_node)
            graph.connect(cfg_sphere.id, "output", mat_node.id, "input")

            # 6. Assign Material
            assign_node = NodeRegistry.create("assign_material", name="assign_gold")
            assign_node.pos_x = 150.0
            assign_node.pos_y = 450.0
            assign_node.set_param_value("prim_path", "/World/geo/cube")
            assign_node.set_param_value("material_path", "/World/materials/gold")
            graph.add_node(assign_node)
            graph.connect(mat_node.id, "output", assign_node.id, "input")

            # 7. Configure Layer
            cfg_layer = NodeRegistry.create("configure_layer", name="layer_settings")
            cfg_layer.pos_x = 150.0
            cfg_layer.pos_y = 550.0
            cfg_layer.set_param_value("default_prim", "/World/geo/cube")
            cfg_layer.set_param_value("up_axis", "Y")
            cfg_layer.set_param_value("meters_per_unit", 1.0)
            graph.add_node(cfg_layer)
            graph.connect(assign_node.id, "output", cfg_layer.id, "input")

            # 8. ROP USD Export
            rop_node = NodeRegistry.create("rop_usd", name="usd_export")
            rop_node.pos_x = 150.0
            rop_node.pos_y = 650.0
            rop_node.set_param_value("output_file", out_usd_path)
            graph.add_node(rop_node)
            graph.connect(cfg_layer.id, "output", rop_node.id, "input")

            # Set Display Flag to ROP
            graph.set_display_node(rop_node.id)

            # Evaluate DAG
            stage = evaluator.evaluate_to_node()
            self.assertIsNotNone(stage)

            # Verify geometry and transforms
            cube_prim = stage.GetPrimAtPath("/World/geo/cube")
            sphere_prim = stage.GetPrimAtPath("/World/geo/sphere")
            self.assertTrue(cube_prim.IsValid())
            self.assertTrue(sphere_prim.IsValid())

            trans, _, _, _, _ = UsdGeom.XformCommonAPI(sphere_prim).GetXformVectors(Usd.TimeCode.Default())
            self.assertAlmostEqual(trans[0], 5.0)

            # Verify material binding
            binding = UsdShade.MaterialBindingAPI(cube_prim).ComputeBoundMaterial()[0]
            self.assertTrue(binding)
            self.assertEqual(binding.GetPath().pathString, "/World/materials/gold")

            # Verify ROP export execution
            ok, msg = rop_node.export_to_disk(stage)
            self.assertTrue(ok)
            self.assertTrue(os.path.isfile(out_usd_path))

            # Verify project save & reload
            save_ok = project.save_project(proj_path)
            self.assertTrue(save_ok)

            reloaded_graph = NodeGraph()
            reloaded_proj = Project(reloaded_graph)
            load_ok = reloaded_proj.load_project(proj_path)
            self.assertTrue(load_ok)
            self.assertEqual(len(reloaded_graph.nodes), len(graph.nodes))
            self.assertEqual(len(reloaded_graph.connections), len(graph.connections))

    def test_primitive_node_defaults(self):
        """Verify default parameters of Primitive node match requested Solaris specifications."""
        node = NodeRegistry.create("primitive", name="ASSET")
        self.assertEqual(node.get_param_value("prim_paths", evaluate=False), "/$OS")
        self.assertEqual(node.get_param_value("prim_paths", evaluate=True), "/ASSET")
        self.assertEqual(node.get_param_value("prim_kind"), "None")
        self.assertEqual(node.get_param_value("parent_prim_type"), "Xform")
        self.assertEqual(node.get_param_value("prim_type"), "Xform")
        self.assertEqual(node.get_param_value("prim_specifier"), "Define")

    def test_main_window_startup_empty_and_param_dock_active(self):
        """Verify main window starts with an empty node graph and Parameters dock active."""
        from PySide6.QtWidgets import QApplication
        from usd_composer.ui.main_window import ComposerMainWindow
        app = QApplication.instance() or QApplication([])
        win = ComposerMainWindow()
        self.assertEqual(len(win.graph.nodes), 0)
        self.assertEqual(len(win.graph.connections), 0)
        self.assertFalse(win.dock_params.isHidden())


if __name__ == "__main__":
    unittest.main()
