"""
Unit tests for project cleanup (preventing ghost connection wires)
and selection decoupling (preventing node selection from hijacking Stage Tree/Viewport).
"""

import unittest
from PySide6.QtWidgets import QApplication
from usd_composer.core.graph import NodeGraph
from usd_composer.core.project import Project
from usd_composer.nodes import NodeRegistry
from usd_composer.ui.node_editor.scene import NodeScene
from usd_composer.ui.node_editor.view import NodeView
from usd_composer.ui.parameters.parameter_panel import ParameterPanel

# Ensure QApplication exists for UI tests
app = QApplication.instance() or QApplication([])


class TestProjectCleanupAndSelection(unittest.TestCase):
    def setUp(self):
        self.graph = NodeGraph()
        self.project = Project(self.graph)
        self.scene = NodeScene(self.graph)

    def test_new_project_clears_all_scene_connections(self):
        """Verify that clearing the graph or new project leaves zero orphan connection wires."""
        # 1. Add two nodes and connect them
        n1 = NodeRegistry.create("cube", name="cube1")
        n2 = NodeRegistry.create("transform", name="transform1")
        self.graph.add_node(n1)
        self.graph.add_node(n2)
        connected = self.graph.connect(n1.id, "output", n2.id, "input")
        self.assertTrue(connected)

        # Verify items exist in scene
        self.assertEqual(len(self.scene.node_items), 2)
        self.assertEqual(len(self.scene.connection_items), 1)

        # 2. Call new project
        self.project.new_project()

        # 3. Verify graph is empty
        self.assertEqual(len(self.graph.nodes), 0)
        self.assertEqual(len(self.graph.connections), 0)

        # 4. Verify scene has completely purged connection items and node items
        self.assertEqual(len(self.scene.connection_items), 0)
        self.assertEqual(len(self.scene.node_items), 0)
        self.assertEqual(len(self.scene.items()), 0)

    def test_multi_node_selection_and_rubberband_throttling(self):
        """Verify multi-selection emits __MULTIPLE__ and parameter panel shows clean summary."""
        n1 = NodeRegistry.create("cube", name="cube1")
        n2 = NodeRegistry.create("sphere", name="sphere1")
        self.graph.add_node(n1)
        self.graph.add_node(n2)

        view = NodeView(self.graph, shared_scene=self.scene)

        emitted_signals = []
        view.node_selected.connect(lambda nid: emitted_signals.append(nid))

        # Test rubberband throttling:
        view._is_rubberband_active = True
        # Select both nodes
        self.scene.node_items[n1.id].setSelected(True)
        self.scene.node_items[n2.id].setSelected(True)

        # Since rubberband is active, no signals should have been emitted
        self.assertEqual(len(emitted_signals), 0)

        # Release rubberband
        view._is_rubberband_active = False
        view._update_node_selection_ui()

        # The active node (the most recently selected node) must have been emitted
        self.assertTrue(len(emitted_signals) > 0)
        self.assertIn(emitted_signals[-1], [n1.id, n2.id])

        # Parameter panel behavior with multi-selection
        param_panel = ParameterPanel()
        param_panel.set_node(n2, selected_nodes=[n1, n2])
        self.assertEqual(param_panel.current_node, n2)
        self.assertFalse(param_panel.multi_badge.isHidden())
        self.assertIn("1 Sphere / 2 total", param_panel.multi_badge.text())
        self.assertFalse(param_panel.header_widget.isHidden())
        self.assertFalse(param_panel.scroll_area.isHidden())

    def test_single_node_selection_signal(self):
        """Verify selecting a single node properly emits that node's id."""
        n1 = NodeRegistry.create("cube", name="cube1")
        self.graph.add_node(n1)

        view = NodeView(self.graph, shared_scene=self.scene)
        emitted_signals = []
        view.node_selected.connect(lambda nid: emitted_signals.append(nid))

        self.scene.node_items[n1.id].setSelected(True)
        view._update_node_selection_ui()

        self.assertEqual(emitted_signals[-1], n1.id)

    def test_node_selection_does_not_hijack_stage_tree_or_viewport(self):
        """Verify that selecting a node in the DAG does not alter tree prim selection or active prim."""
        from usd_composer.ui.main_window import ComposerMainWindow
        win = ComposerMainWindow()

        # Add a cube node
        n1 = NodeRegistry.create("cube", name="cube1")
        n1.set_param_value("prim_path", "/World/geo/cube1")
        win.graph.add_node(n1)
        win._cook_graph()

        # Set active prim selection manually to something else (e.g. via tree or viewport)
        win._active_selected_prim_path = "/World"
        tree_panel = win.workspace.get_instances_by_type("scene_tree")[0].widget
        tree_panel.select_prim("/World")

        # Now select the node in Node Editor
        win._on_node_selected(n1.id)

        # The active prim selection must NOT have been overridden to "/World/geo/cube1"!
        self.assertEqual(win._active_selected_prim_path, "/World")
        selected_items = tree_panel.tree.selectedItems()
        self.assertTrue(len(selected_items) > 0)
        self.assertEqual(selected_items[0].data(0, 0x0100), "/World")

        # Parameter panel should have the node
        param_panel = win.workspace.get_instances_by_type("parameters")[0].widget
        self.assertEqual(param_panel.current_node.id, n1.id)

        win.close()

    def test_tree_default_collapsed_and_persisted_expansion(self):
        """Verify tree is collapsed by default, preserves user-opened state across cooks, and doesn't auto-expand on select."""
        from usd_composer.ui.scene_graph.outliner_tree import SceneGraphTree
        from pxr import Usd, UsdGeom
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(stage, "/World")
        UsdGeom.Scope.Define(stage, "/World/geo")
        UsdGeom.Cube.Define(stage, "/World/geo/cube1")

        tree_panel = SceneGraphTree()
        tree_panel.set_stage(stage)

        # Root "/" should be expanded, but "/World" should be collapsed by default!
        root_item = tree_panel.tree.topLevelItem(0)
        self.assertEqual(root_item.text(0), "/")
        self.assertTrue(root_item.isExpanded())

        world_item = root_item.child(0)
        self.assertEqual(world_item.text(0), "World")
        self.assertFalse(world_item.isExpanded())  # Must be collapsed by default!

        # Now simulate user manually expanding "/World"
        world_item.setExpanded(True)
        tree_panel._on_item_expanded(world_item)
        self.assertIn("/World", tree_panel._expanded_paths)

        # Cook / stage refresh:
        tree_panel.set_stage(stage)
        root_item = tree_panel.tree.topLevelItem(0)
        world_item = root_item.child(0)
        # "/World" must REMAIN expanded because user expanded it!
        self.assertTrue(world_item.isExpanded())
        # But "/World/geo" must still be collapsed!
        geo_item = world_item.child(0)
        self.assertEqual(geo_item.text(0), "geo")
        self.assertFalse(geo_item.isExpanded())

        # Now test select_prim on "/World/geo/cube1" while "geo" is collapsed:
        # It must NOT force-expand "geo"!
        tree_panel.select_prim("/World/geo/cube1")
        self.assertFalse(geo_item.isExpanded())

        # Verify expandsOnDoubleClick is False
        self.assertFalse(tree_panel.tree.expandsOnDoubleClick())


if __name__ == "__main__":
    unittest.main()
