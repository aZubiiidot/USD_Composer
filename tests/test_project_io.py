"""
Unit tests for USD Composer project save and load (.usdcmp).
"""

import os
import tempfile
import unittest
from usd_composer.core.graph import NodeGraph
from usd_composer.core.project import Project
from usd_composer.nodes import NodeRegistry


class TestProjectIO(unittest.TestCase):
    def test_save_and_load_project(self):
        graph = NodeGraph()
        project = Project(graph)

        # Build graph
        n1 = NodeRegistry.create("primitive", name="my_cube")
        n1.pos_x = 120.0
        n1.pos_y = 60.0
        n1.set_param_value("prim_path", "/World/geo/cube")
        graph.add_node(n1)

        n2 = NodeRegistry.create("configure_primitive", name="my_config")
        n2.pos_x = 120.0
        n2.pos_y = 200.0
        n2.set_param_value("kind", "assembly")
        n2.set_param_value("translate", [1.0, 2.0, 3.0])
        graph.add_node(n2)

        graph.connect(n1.id, "output", n2.id, "input")
        graph.set_display_node(n2.id)

        with tempfile.TemporaryDirectory() as tmp_dir:
            proj_file = os.path.join(tmp_dir, "test_proj.usdcmp")

            # Save
            saved = project.save_project(proj_file)
            self.assertTrue(saved)
            self.assertTrue(os.path.isfile(proj_file))

            # New fresh graph
            new_graph = NodeGraph()
            new_project = Project(new_graph)

            # Load
            loaded = new_project.load_project(proj_file)
            self.assertTrue(loaded)

            # Verify loaded graph matches
            self.assertEqual(len(new_graph.nodes), 2)
            self.assertEqual(len(new_graph.connections), 1)
            self.assertEqual(new_graph.display_node_id, n2.id)

            loaded_n1 = new_graph.get_node(n1.id)
            loaded_n2 = new_graph.get_node(n2.id)

            self.assertIsNotNone(loaded_n1)
            self.assertIsNotNone(loaded_n2)

            self.assertEqual(loaded_n1.name, "my_cube")
            self.assertEqual(loaded_n1.pos_x, 120.0)
            self.assertEqual(loaded_n2.get_param_value("kind"), "assembly")
            self.assertEqual(loaded_n2.get_param_value("translate"), [1.0, 2.0, 3.0])


if __name__ == "__main__":
    unittest.main()
