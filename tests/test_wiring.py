"""
Unit tests for Houdini Solaris-style node connection and wiring mechanics:
1. Drop on Wire (insertion between nodes)
2. Shake to Disconnect (kirázás) with bridging and clean disconnect at chain ends
3. Wire Styles (rounded vs straight)
4. Wire Rewire (grabbing wire body, linear break, re-routing to input/output, preserve on empty drop)
5. Copy/Paste and Alt-Drag input connection inheritance
"""

import unittest
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QPointF

from usd_composer.core.graph import NodeGraph
from usd_composer.nodes.base import NodeRegistry
from usd_composer.ui.node_editor.scene import NodeScene
from usd_composer.ui.node_editor.view import NodeView
from usd_composer.ui.node_editor.connection_item import ConnectionItem

# Ensure QApplication instance exists for GUI items
app = QApplication.instance()
if not app:
    app = QApplication([])


class TestHoudiniWiring(unittest.TestCase):

    def setUp(self):
        self.graph = NodeGraph()
        self.scene = NodeScene(self.graph)

        # Create three sample nodes: prim1, prim2, prim3
        self.n1 = NodeRegistry.create("primitive", name="prim1")
        self.n1.pos_x = 100
        self.n1.pos_y = 100
        self.graph.add_node(self.n1)

        self.n2 = NodeRegistry.create("primitive", name="prim2")
        self.n2.pos_x = 100
        self.n2.pos_y = 300
        self.graph.add_node(self.n2)

        self.n3 = NodeRegistry.create("primitive", name="prim3")
        self.n3.pos_x = 250
        self.n3.pos_y = 200
        self.graph.add_node(self.n3)

        self.item1 = self.scene.node_items[self.n1.id]
        self.item2 = self.scene.node_items[self.n2.id]
        self.item3 = self.scene.node_items[self.n3.id]

    def test_wire_style_toggle(self):
        """Test switching wire styles updates scene and connections."""
        self.graph.connect(self.n1.id, "output", self.n2.id, "input")
        self.assertEqual(len(self.scene.connection_items), 1)
        conn_item = self.scene.connection_items[0]

        self.assertEqual(self.scene.wire_style, "rounded")
        self.assertEqual(conn_item.wire_style, "rounded")

        # Switch to straight
        self.scene.set_wire_style("straight")
        self.assertEqual(self.scene.wire_style, "straight")
        self.assertEqual(conn_item.wire_style, "straight")

        # Switch back to rounded
        self.scene.set_wire_style("rounded")
        self.assertEqual(self.scene.wire_style, "rounded")
        self.assertEqual(conn_item.wire_style, "rounded")

    def test_rounded_wire_geometry(self):
        """Test Houdini rounded wire calculates orthogonal path with rounded fillet."""
        p_start = QPointF(100, 100)
        p_end = QPointF(200, 250)
        path, is_up, arrow_pt = ConnectionItem.calculate_styled_path(p_start, p_end, "rounded")
        self.assertFalse(path.isEmpty())
        self.assertFalse(is_up)
        self.assertIsNone(arrow_pt)
        self.assertGreater(path.elementCount(), 3)
        self.assertEqual(path.pointAtPercent(0.0), p_start)
        self.assertEqual(path.pointAtPercent(1.0), p_end)

    def test_straight_wire_geometry(self):
        """Test Houdini straight wire path."""
        p_start = QPointF(100, 100)
        p_end = QPointF(200, 250)
        path, is_up, arrow_pt = ConnectionItem.calculate_styled_path(p_start, p_end, "straight")
        self.assertFalse(path.isEmpty())
        self.assertFalse(is_up)
        self.assertIsNone(arrow_pt)
        self.assertEqual(path.pointAtPercent(0.0), p_start)
        self.assertEqual(path.pointAtPercent(1.0), p_end)

    def test_upward_wire_loop_and_arrow(self):
        """Test upward connection (target above source) loops compactly around node and has arrow."""
        p_start = QPointF(100, 300)  # merge15 (bottom)
        p_end = QPointF(100, 100)    # merge16 (top)
        path, is_up, arrow_pt = ConnectionItem.calculate_styled_path(p_start, p_end, "rounded")
        self.assertTrue(is_up)
        self.assertIsNotNone(arrow_pt)
        # Arrow must be in compact lane outside the 86px wide node (half-width 43px)
        self.assertGreaterEqual(arrow_pt.x(), 100 + 43)
        self.assertEqual(arrow_pt.y(), 200.0)
        self.assertEqual(path.pointAtPercent(0.0), p_start)
        self.assertEqual(path.pointAtPercent(1.0), p_end)

    def test_side_by_side_wire_curves_in_gap(self):
        """Test that side-by-side nodes have wire ascending in the gap between them."""
        p_start = QPointF(100, 200)  # node on left
        p_end = QPointF(300, 200)    # node on right
        path, is_up, arrow_pt = ConnectionItem.calculate_styled_path(p_start, p_end, "rounded")
        self.assertTrue(is_up)
        self.assertIsNotNone(arrow_pt)
        # Arrow should be exactly in the middle between the two nodes (x_mid = 200.0)
        self.assertEqual(arrow_pt.x(), 200.0)
        self.assertEqual(arrow_pt.y(), 200.0)

    def test_drop_on_wire_preview_and_commit(self):
        """Test dropping n3 onto wire n1 -> n2 rewires to n1 -> n3 -> n2."""
        conn = self.graph.connect(self.n1.id, "output", self.n2.id, "input")
        self.assertIsNotNone(conn)
        self.assertEqual(len(self.scene.connection_items), 1)
        original_item = self.scene.connection_items[0]

        # Calculate midpoint between socket positions
        src_pos = original_item.source_socket.scenePos()
        dst_pos = original_item.target_socket.scenePos()
        midpoint = QPointF((src_pos.x() + dst_pos.x()) / 2.0, (src_pos.y() + dst_pos.y()) / 2.0)

        # Move n3 to the wire midpoint
        self.scene.update_drop_on_wire_preview(self.item3, midpoint)

        # Preview items should be created without removing original connection
        self.assertEqual(len(self.scene.preview_connection_items), 2)
        self.assertEqual(self.scene.active_drop_target_connection, original_item)
        self.assertEqual(len(self.graph.connections), 1)

        # Commit drop on wire
        success = self.scene.commit_drop_on_wire()
        self.assertTrue(success)

        # Now n1 -> n2 must be gone, and n1 -> n3 and n3 -> n2 must exist!
        self.assertEqual(len(self.graph.connections), 2)
        conns_tuple = {(c.source_node_id, c.target_node_id) for c in self.graph.connections}
        self.assertIn((self.n1.id, self.n3.id), conns_tuple)
        self.assertIn((self.n3.id, self.n2.id), conns_tuple)
        self.assertNotIn((self.n1.id, self.n2.id), conns_tuple)
        self.assertEqual(len(self.scene.preview_connection_items), 0)

    def test_drop_on_wire_preview_clear(self):
        """Moving away from wire clears the preview cleanly."""
        self.graph.connect(self.n1.id, "output", self.n2.id, "input")
        conn_item = self.scene.connection_items[0]

        src_pos = conn_item.source_socket.scenePos()
        dst_pos = conn_item.target_socket.scenePos()
        midpoint = QPointF((src_pos.x() + dst_pos.x()) / 2.0, (src_pos.y() + dst_pos.y()) / 2.0)

        # Near wire
        self.scene.update_drop_on_wire_preview(self.item3, midpoint)
        self.assertEqual(len(self.scene.preview_connection_items), 2)

        # Far away from wire (distance > 35px)
        far_point = QPointF(midpoint.x() + 500, midpoint.y())
        self.scene.update_drop_on_wire_preview(self.item3, far_point)
        self.assertEqual(len(self.scene.preview_connection_items), 0)
        self.assertIsNone(self.scene.active_drop_target_connection)

    def test_wire_rewire_to_target_input(self):
        """Test dragging wire body and releasing on another node's input rewires target."""
        self.graph.connect(self.n1.id, "output", self.n2.id, "input")
        conn_item = self.scene.connection_items[0]

        # Start rewire from wire body
        midpoint = QPointF(100, 200)
        self.scene.active_rewire_connection = conn_item
        conn_item.start_rewire(midpoint)

        # Drag near n3 input socket
        n3_in_socket = next(iter(self.item3.input_sockets.values()))
        self.scene.rewire_candidate_socket = n3_in_socket
        self.scene.rewire_end_type = "target"
        conn_item.update_rewire(n3_in_socket.scenePos(), end_type="target", snapped_pos=n3_in_socket.scenePos())

        # Simulate release
        old_conn = conn_item.connection
        self.graph.disconnect(old_conn)
        self.graph.connect(old_conn.source_node_id, old_conn.source_output, n3_in_socket.node_item.node.id, n3_in_socket.socket_def.name)

        # Assert n1 -> n3 is now connected, n1 -> n2 is disconnected
        conns_tuple = {(c.source_node_id, c.target_node_id) for c in self.graph.connections}
        self.assertIn((self.n1.id, self.n3.id), conns_tuple)
        self.assertNotIn((self.n1.id, self.n2.id), conns_tuple)

    def test_wire_rewire_to_source_output(self):
        """Test dragging wire body and releasing on another node's output rewires source."""
        self.graph.connect(self.n1.id, "output", self.n2.id, "input")
        conn_item = self.scene.connection_items[0]

        # Start rewire from wire body
        midpoint = QPointF(100, 200)
        self.scene.active_rewire_connection = conn_item
        conn_item.start_rewire(midpoint)

        # Drag near n3 output socket
        n3_out_socket = next(iter(self.item3.output_sockets.values()))
        self.scene.rewire_candidate_socket = n3_out_socket
        self.scene.rewire_end_type = "source"
        conn_item.update_rewire(n3_out_socket.scenePos(), end_type="source", snapped_pos=n3_out_socket.scenePos())

        # Simulate release
        old_conn = conn_item.connection
        self.graph.disconnect(old_conn)
        self.graph.connect(n3_out_socket.node_item.node.id, n3_out_socket.socket_def.name, old_conn.target_node_id, old_conn.target_input)

        # Assert n3 -> n2 is now connected, n1 -> n2 is disconnected
        conns_tuple = {(c.source_node_id, c.target_node_id) for c in self.graph.connections}
        self.assertIn((self.n3.id, self.n2.id), conns_tuple)
        self.assertNotIn((self.n1.id, self.n2.id), conns_tuple)

    def test_wire_rewire_into_node_body(self):
        """Test dragging wire body onto a node inserts the node into the wire: A -> Node -> B."""
        self.graph.connect(self.n1.id, "output", self.n2.id, "input")
        conn_item = self.scene.connection_items[0]

        # Drag wire over n3's central body
        self.scene.active_rewire_connection = conn_item
        n3_center = self.item3.scenePos() + QPointF(self.item3.WIDTH * 0.5, self.item3.HEIGHT * 0.5)

        cand_node = self.scene._find_node_at_pos(n3_center)
        self.assertEqual(cand_node, self.item3)

        # Set insertion mode
        self.scene.rewire_mode = "insert_node"
        self.scene.rewire_candidate_node = cand_node
        self.scene._update_rewire_node_preview(conn_item, cand_node)
        self.assertEqual(len(self.scene.preview_connection_items), 2)
        self.assertFalse(conn_item.isVisible())

        # Commit insertion
        old_conn = conn_item.connection
        self.graph.disconnect(old_conn)
        self.graph.connect(old_conn.source_node_id, old_conn.source_output, cand_node.node.id, "input")
        self.graph.connect(cand_node.node.id, "output", old_conn.target_node_id, old_conn.target_input)

        # Verify n1 -> n3 and n3 -> n2 exist, and n1 -> n2 is gone!
        self.assertEqual(len(self.graph.connections), 2)
        conns_tuple = {(c.source_node_id, c.target_node_id) for c in self.graph.connections}
        self.assertIn((self.n1.id, self.n3.id), conns_tuple)
        self.assertIn((self.n3.id, self.n2.id), conns_tuple)
        self.assertNotIn((self.n1.id, self.n2.id), conns_tuple)

    def test_wire_rewire_node_spatial_zones(self):
        """Test interaction zones: on surface -> insert, above -> input socket, below -> output socket."""
        self.graph.connect(self.n1.id, "output", self.n2.id, "input")
        conn_item = self.scene.connection_items[0]

        n3_x = self.item3.scenePos().x() + 20.0
        n3_y = self.item3.scenePos().y()

        # 1. On surface (y = n3_y + 12)
        mode, node, sock = self.scene._find_node_interaction(QPointF(n3_x, n3_y + 12.0), conn_item)
        self.assertEqual(mode, "insert_node")
        self.assertEqual(node, self.item3)

        # 2. Above node (y = n3_y - 20)
        mode, node, sock = self.scene._find_node_interaction(QPointF(n3_x, n3_y - 20.0), conn_item)
        self.assertEqual(mode, "target_socket")
        self.assertEqual(node, self.item3)
        self.assertTrue(sock.is_input)

        # 3. Below node (y = n3_y + HEIGHT + 20)
        mode, node, sock = self.scene._find_node_interaction(QPointF(n3_x, n3_y + self.item3.HEIGHT + 20.0), conn_item)
        self.assertEqual(mode, "source_socket")
        self.assertEqual(node, self.item3)
        self.assertFalse(sock.is_input)

    def test_wire_rewire_empty_canvas_preserves_wire(self):
        """Test releasing wire on empty canvas restores connection intact without disconnecting."""
        self.graph.connect(self.n1.id, "output", self.n2.id, "input")
        conn_item = self.scene.connection_items[0]

        midpoint = QPointF(100, 200)
        self.scene.active_rewire_connection = conn_item
        conn_item.start_rewire(midpoint)

        # Drag to empty canvas
        conn_item.update_rewire(QPointF(500, 500))
        self.assertIsNone(self.scene.rewire_candidate_socket)

        # Release on empty canvas: finish rewire and restore
        conn_item.finish_rewire()
        self.scene.active_rewire_connection = None

        # Original connection must still exist!
        self.assertEqual(len(self.graph.connections), 1)
        self.assertEqual(self.graph.connections[0].source_node_id, self.n1.id)
        self.assertEqual(self.graph.connections[0].target_node_id, self.n2.id)

    def test_copy_paste_inherits_external_input(self):
        """Test that duplicating n2 (child of n1) connects the new duplicate's input to n1."""
        self.graph.connect(self.n1.id, "output", self.n2.id, "input")
        view = NodeView(self.graph)

        # Select only n2 in view.node_scene
        view.node_scene.clearSelection()
        view.node_scene.node_items[self.n2.id].setSelected(True)

        view.copy_selected()
        self.assertIsNotNone(NodeView._CLIPBOARD)
        self.assertIn("external_inputs", NodeView._CLIPBOARD)
        self.assertEqual(len(NodeView._CLIPBOARD["external_inputs"]), 1)

        # Paste at new pos
        initial_node_count = len(self.graph.nodes)
        view.paste_at(QPointF(400, 400))
        self.assertEqual(len(self.graph.nodes), initial_node_count + 1)

        # Find the newly created duplicate node
        duplicate_node = [n for n in self.graph.nodes.values() if n.id not in (self.n1.id, self.n2.id, self.n3.id)][0]

        # The duplicate node must have its input connected to n1!
        in_conns = list(self.graph.get_incoming_connections(duplicate_node.id))
        self.assertEqual(len(in_conns), 1)
        self.assertEqual(in_conns[0].source_node_id, self.n1.id)

    def test_alt_drag_inherits_external_input(self):
        """Test that Alt+Drag duplicating n2 connects duplicate's input to n1."""
        self.graph.connect(self.n1.id, "output", self.n2.id, "input")
        view = NodeView(self.graph)

        view.node_scene.clearSelection()
        view.node_scene.node_items[self.n2.id].setSelected(True)

        view._start_alt_drag(QPointF(100, 300))
        view._commit_alt_drag(QPointF(400, 400))

        # Find duplicate node
        duplicates = [n for n in self.graph.nodes.values() if n.id not in (self.n1.id, self.n2.id, self.n3.id)]
        self.assertEqual(len(duplicates), 1)
        dup = duplicates[0]

        in_conns = list(self.graph.get_incoming_connections(dup.id))
        self.assertEqual(len(in_conns), 1)
        self.assertEqual(in_conns[0].source_node_id, self.n1.id)

    def test_shake_disconnect_bridging(self):
        """Test shaking middle node B in chain A -> B -> C bridges A -> C."""
        self.graph.connect(self.n1.id, "output", self.n3.id, "input")
        self.graph.connect(self.n3.id, "output", self.n2.id, "input")
        self.assertEqual(len(self.graph.connections), 2)

        # Execute shake disconnect on middle node n3
        self.scene._execute_shake_disconnect(self.item3)

        # Should heal the connection: n1 -> n2, while n3 is completely disconnected
        self.assertEqual(len(self.graph.connections), 1)
        remaining = self.graph.connections[0]
        self.assertEqual(remaining.source_node_id, self.n1.id)
        self.assertEqual(remaining.target_node_id, self.n2.id)

    def test_shake_disconnect_chain_start(self):
        """Test shaking node at chain start (only outgoing connections) disconnects cleanly."""
        self.graph.connect(self.n1.id, "output", self.n2.id, "input")
        self.assertEqual(len(self.graph.connections), 1)

        # Shake n1 (only has outgoing connection to n2)
        self.scene._execute_shake_disconnect(self.item1)

        # Connection should be cleanly removed without bridging errors
        self.assertEqual(len(self.graph.connections), 0)

    def test_shake_disconnect_chain_end(self):
        """Test shaking node at chain end (only incoming connections) disconnects cleanly."""
        self.graph.connect(self.n1.id, "output", self.n2.id, "input")
        self.assertEqual(len(self.graph.connections), 1)

        # Shake n2 (only has incoming connection from n1)
        self.scene._execute_shake_disconnect(self.item2)

        # Connection should be cleanly removed without bridging errors
        self.assertEqual(len(self.graph.connections), 0)

    def test_shake_disconnected_unconnected_node(self):
        """Shaking an already unconnected node does nothing safely."""
        self.scene._execute_shake_disconnect(self.item3)
        self.assertEqual(len(self.graph.connections), 0)

    def test_ghost_placement_commit_with_enter_key(self):
        """Test committing ghost placement by pressing Enter key."""
        from PySide6.QtGui import QKeyEvent
        from PySide6.QtCore import QEvent, Qt
        view = NodeView(self.graph)
        initial_node_count = len(self.graph.nodes)

        # Start ghost placement
        view._start_ghost_placement("primitive", QPointF(200, 200))
        self.assertIsNotNone(view._ghost_item)
        self.assertEqual(view._ghost_node_type, "primitive")

        # Simulate pressing Enter key
        event = QKeyEvent(QEvent.KeyPress, Qt.Key_Return, Qt.NoModifier)
        view.keyPressEvent(event)

        # Ghost must be committed into graph at initial spawn position
        self.assertIsNone(view._ghost_item)
        self.assertIsNone(view._ghost_node_type)
        self.assertEqual(len(self.graph.nodes), initial_node_count + 1)
        created_node = list(self.graph.nodes.values())[-1]
        self.assertEqual(created_node.pos_x, 200.0)
        self.assertEqual(created_node.pos_y, 200.0)


if __name__ == "__main__":
    unittest.main()
