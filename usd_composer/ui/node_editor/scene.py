"""
Custom QGraphicsScene managing nodes, connections, interactive wiring,
Drop on Wire (with yellow dashed preview), Shake to Disconnect, and Wire Styles.
"""

import time
from typing import Dict, List, Optional, Tuple
from PySide6.QtWidgets import QGraphicsScene, QGraphicsSceneMouseEvent
from PySide6.QtCore import QRectF, QPointF, Qt
from PySide6.QtGui import QPainter, QColor, QPen
from usd_composer.core.graph import NodeGraph, NodeConnection
from usd_composer.core.undo import ConnectCommand, DisconnectCommand, SetDisplayFlagCommand
from usd_composer.nodes.base import BaseNode
from usd_composer.ui.node_editor.node_item import NodeItem
from usd_composer.ui.node_editor.socket_item import SocketItem
from usd_composer.ui.node_editor.connection_item import ConnectionItem


class NodeScene(QGraphicsScene):
    GRID_SIZE = 24

    def __init__(self, graph: NodeGraph, parent=None):
        super().__init__(parent)
        self.graph = graph
        self.setSceneRect(-5000, -5000, 10000, 10000)

        self.node_items: Dict[str, NodeItem] = {}
        self.connection_items: List[ConnectionItem] = []

        # Wire style: 'rounded' (default) or 'straight'
        self.wire_style: str = "rounded"

        # Interactive wire drag state (rewiring / creating)
        self.active_drag_connection: Optional[ConnectionItem] = None
        self.drag_source_socket: Optional[SocketItem] = None
        self.is_drag_from_input: bool = False
        self.extra_drag_connections: List[ConnectionItem] = []
        self.extra_drag_sockets: List[SocketItem] = []
        self.snap_to_grid: bool = False

        # Drop on Wire prospective state & preview items
        self.active_drop_target_connection: Optional[ConnectionItem] = None
        self.active_drop_candidate_node: Optional[NodeItem] = None
        self.preview_connection_items: List[ConnectionItem] = []

        # Wire rewire state (dragging an existing connection line directly)
        self.active_rewire_connection: Optional[ConnectionItem] = None
        self.rewire_candidate_socket: Optional[SocketItem] = None
        self.rewire_candidate_node: Optional[NodeItem] = None
        self.rewire_mode: Optional[str] = None  # 'target_socket', 'source_socket', 'insert_node'
        self.rewire_end_type: Optional[str] = None
        self._rewire_preview_node: Optional[NodeItem] = None
        self._rewire_detached_end: Optional[str] = None
        self._rewire_start_pos: Optional[QPointF] = None

        # Shake to disconnect history (timestamp, x, y) & post-shake cooldown
        self._shake_samples: List[Tuple[float, float, float]] = []
        self._just_shook_node_id: Optional[str] = None

        # Colors for grid
        self.bg_color = QColor("#1f1f1f")
        self.grid_fine_color = QColor("#292929")

        # Hook graph events
        self.graph.on_node_added.append(self._on_graph_node_added)
        self.graph.on_node_removed.append(self._on_graph_node_removed)
        self.graph.on_connected.append(self._on_graph_connected)
        self.graph.on_disconnected.append(self._on_graph_disconnected)
        self.graph.on_display_changed.append(self._on_graph_display_changed)
        if hasattr(self.graph, "on_graph_cleared"):
            self.graph.on_graph_cleared.append(self._on_graph_cleared)

        self._populate_from_graph()

    def set_wire_style(self, style: str):
        if self.wire_style != style:
            self.wire_style = style
            for ci in self.connection_items:
                ci.set_wire_style(style)
            for pi in self.preview_connection_items:
                pi.set_wire_style(style)
            self.update()

    def rebuild(self):
        """Full canvas rebuild from underlying graph state."""
        self._populate_from_graph()
        self.update()

    def _populate_from_graph(self):
        self.clear()
        self.node_items.clear()
        self.connection_items.clear()
        self.preview_connection_items.clear()
        for node in self.graph.nodes.values():
            self._add_node_item(node)
        for conn in self.graph.connections:
            self._add_connection_item(conn)

    def _add_node_item(self, node: BaseNode) -> NodeItem:
        if node.id in self.node_items:
            return self.node_items[node.id]
        item = NodeItem(node)
        self.addItem(item)
        self.node_items[node.id] = item
        return item

    def _add_connection_item(self, conn: NodeConnection) -> Optional[ConnectionItem]:
        src_item = self.node_items.get(conn.source_node_id)
        dst_item = self.node_items.get(conn.target_node_id)
        if not src_item or not dst_item:
            return None

        src_socket = src_item.output_sockets.get(conn.source_output)
        dst_socket = dst_item.input_sockets.get(conn.target_input)
        if not src_socket or not dst_socket:
            return None

        src_socket.is_connected = True
        dst_socket.is_connected = True
        src_socket.update()
        dst_socket.update()

        conn_item = ConnectionItem(conn, src_socket, dst_socket, wire_style=self.wire_style)
        self.addItem(conn_item)
        self.connection_items.append(conn_item)
        if dst_socket.socket_def.multi_input:
            for s_ci in self.connection_items:
                if s_ci.target_socket is dst_socket:
                    s_ci.update_path()
        return conn_item

    def _on_graph_node_added(self, node: BaseNode):
        self._add_node_item(node)

    def _on_graph_node_removed(self, node_id: str):
        item = self.node_items.pop(node_id, None)
        if item:
            item.setSelected(False)
            item.setParentItem(None)
            self.removeItem(item)
            self.update()

    def _on_graph_connected(self, conn: NodeConnection):
        self._add_connection_item(conn)

    def _on_graph_disconnected(self, conn: NodeConnection):
        to_remove = [ci for ci in self.connection_items if ci.connection == conn]
        for ci in to_remove:
            self.removeItem(ci)
            self.connection_items.remove(ci)
            src_has_other = any(c.source_socket == ci.source_socket for c in self.connection_items)
            dst_has_other = any(c.target_socket == ci.target_socket for c in self.connection_items)
            if ci.source_socket:
                ci.source_socket.is_connected = src_has_other
                ci.source_socket.update()
            if ci.target_socket:
                ci.target_socket.is_connected = dst_has_other
                ci.target_socket.update()
                if ci.target_socket.socket_def.multi_input:
                    for s_ci in self.connection_items:
                        if s_ci.target_socket is ci.target_socket:
                            s_ci.update_path()

    def _on_graph_cleared(self):
        """Purges all visual nodes, connections, drag states, and previews upon graph reset."""
        self.clear_drop_preview()
        self.active_drag_connection = None
        self.drag_source_socket = None
        self.extra_drag_connections.clear()
        self.extra_drag_sockets.clear()
        self.active_rewire_connection = None
        self.rewire_candidate_socket = None
        self.rewire_candidate_node = None
        self.rewire_mode = None
        self.rewire_end_type = None
        self._rewire_preview_node = None
        self._rewire_detached_end = None
        self._rewire_start_pos = None
        self._shake_samples.clear()
        self._just_shook_node_id = None

        for ci in list(self.connection_items):
            self.removeItem(ci)
        self.connection_items.clear()

        for ni in list(self.node_items.values()):
            self.removeItem(ni)
        self.node_items.clear()
        self.preview_connection_items.clear()

        self.clear()
        self.update()

    def selected_node_items(self) -> List[NodeItem]:
        """Returns the list of currently selected NodeItem graphics items."""
        return [item for item in self.selectedItems() if isinstance(item, NodeItem)]

    def _on_graph_display_changed(self, node_id: Optional[str]):
        for item in self.node_items.values():
            item.update()

    def sync_node_error_states(self):
        """Updates visual error borders, badges, and tooltips for all node items."""
        for item in self.node_items.values():
            if hasattr(item, "sync_error_state"):
                item.sync_error_state()
            item.update()

    def on_display_flag_clicked(self, node_id: str):
        old_id = self.graph.display_node_id
        if old_id == node_id:
            return
        ust = self._get_undo_stack()
        if ust is not None:
            ust.push(SetDisplayFlagCommand(self.graph, old_id, node_id))
        else:
            self.graph.set_display_node(node_id)

    def on_node_dirtied(self):
        self.graph._notify_dirty()

    def update_wires_for_node(self, node_id: str):
        for ci in self.connection_items:
            if (
                ci.connection
                and (ci.connection.source_node_id == node_id
                or ci.connection.target_node_id == node_id)
            ):
                ci.update_path()

    def drawBackground(self, painter: QPainter, rect: QRectF):
        painter.fillRect(rect, self.bg_color)
        left = int(rect.left()) - (int(rect.left()) % self.GRID_SIZE)
        top = int(rect.top()) - (int(rect.top()) % self.GRID_SIZE)

        fine_pen = QPen(self.grid_fine_color, 1.0)
        painter.setPen(fine_pen)

        for x in range(left, int(rect.right()), self.GRID_SIZE):
            for y in range(top, int(rect.bottom()), self.GRID_SIZE):
                painter.drawPoint(x, y)

    def _find_closest_input_socket(self, scene_pos: QPointF, max_distance: float = 60.0) -> Optional[SocketItem]:
        closest_socket: Optional[SocketItem] = None
        closest_dist = max_distance

        for node_item in self.node_items.values():
            if self.drag_source_socket and node_item == self.drag_source_socket.node_item:
                continue

            for in_socket in node_item.input_sockets.values():
                sock_pos = in_socket.scenePos()
                dx = sock_pos.x() - scene_pos.x()
                dy = sock_pos.y() - scene_pos.y()
                dist = (dx * dx + dy * dy) ** 0.5

                if dist < closest_dist:
                    closest_dist = dist
                    closest_socket = in_socket

        return closest_socket

    def _find_closest_output_socket(self, scene_pos: QPointF, max_distance: float = 60.0) -> Optional[SocketItem]:
        closest_socket: Optional[SocketItem] = None
        closest_dist = max_distance

        for node_item in self.node_items.values():
            if self.drag_source_socket and node_item == self.drag_source_socket.node_item:
                continue

            for out_socket in node_item.output_sockets.values():
                sock_pos = out_socket.scenePos()
                dx = sock_pos.x() - scene_pos.x()
                dy = sock_pos.y() - scene_pos.y()
                dist = (dx * dx + dy * dy) ** 0.5

                if dist < closest_dist:
                    closest_dist = dist
                    closest_socket = out_socket

        return closest_socket

    def _find_connection_near_point(self, scene_pos: QPointF, max_distance: float = 14.0) -> Optional[ConnectionItem]:
        """Check if scene_pos is within max_distance of any existing connection line."""
        closest_ci: Optional[ConnectionItem] = None
        min_dist = max_distance
        for ci in self.connection_items:
            if not ci.connection:
                continue
            dist = ci.distance_to_point(scene_pos)
            if dist < min_dist:
                min_dist = dist
                closest_ci = ci
        return closest_ci

    def _find_node_at_pos(self, scene_pos: QPointF) -> Optional[NodeItem]:
        """Finds if scene_pos is over the central body of any NodeItem."""
        for node_item in self.node_items.values():
            pos = node_item.scenePos()
            body_rect = QRectF(pos.x(), pos.y(), node_item.WIDTH, node_item.HEIGHT)
            if body_rect.contains(scene_pos):
                return node_item
        return None

    def _find_node_interaction(
        self, cur_pos: QPointF, ci: ConnectionItem
    ) -> Tuple[Optional[str], Optional[NodeItem], Optional[SocketItem]]:
        """
        Determines how cur_pos interacts with nodes during wire rewiring:
        - On node surface (y_top <= y <= y_bottom): 'insert_node' (node goes into the wire)
        - Above node (y_top - 50 <= y < y_top): 'target_socket' (snap to input socket)
        - Below node (y_bottom < y <= y_bottom + 50): 'source_socket' (snap to output socket)
        Returns (mode, node_item, socket_item).
        """
        src_id = ci.connection.source_node_id if ci.connection else None
        dst_id = ci.connection.target_node_id if ci.connection else None

        for node_item in self.node_items.values():
            pos = node_item.scenePos()
            x_left = pos.x() - 15.0
            x_right = pos.x() + node_item.WIDTH + 15.0
            y_top = pos.y()
            y_bottom = pos.y() + node_item.HEIGHT

            # Must align horizontally with the node (with small margin)
            if not (x_left <= cur_pos.x() <= x_right):
                continue

            y = cur_pos.y()
            # 1. On node surface -> In-Out activation (insert node into wire)
            if y_top <= y <= y_bottom:
                if node_item.node.id not in (src_id, dst_id):
                    return "insert_node", node_item, None

            # 2. Above node -> In-be szaladjon (input socket rewire)
            elif (y_top - 50.0) <= y < y_top:
                if node_item.node.id != src_id:
                    in_sock = next(iter(node_item.input_sockets.values()), None)
                    if in_sock:
                        return "target_socket", node_item, in_sock

            # 3. Below node -> Out-ba szaladjon (output socket rewire)
            elif y_bottom < y <= (y_bottom + 50.0):
                if node_item.node.id != dst_id:
                    out_sock = next(iter(node_item.output_sockets.values()), None)
                    if out_sock:
                        return "source_socket", node_item, out_sock

        return None, None, None

    @staticmethod
    def _resolve_preferred_io_sockets(node: BaseNode) -> Tuple[Optional[str], Optional[str]]:
        in_sock = next((s.name for s in node.inputs if s.name == "input"), None)
        if in_sock is None and node.inputs:
            in_sock = node.inputs[0].name
        out_sock = next((s.name for s in node.outputs if s.name == "output"), None)
        if out_sock is None and node.outputs:
            out_sock = node.outputs[0].name
        return in_sock, out_sock

    def _would_rewire_create_cycle(
        self,
        source_id: str,
        target_id: str,
        exclude_conn: Optional[NodeConnection] = None,
    ) -> bool:
        if source_id == target_id:
            return True
        visited = set()
        queue = [target_id]
        while queue:
            curr = queue.pop(0)
            if curr == source_id:
                return True
            if curr not in visited:
                visited.add(curr)
                for conn in self.graph.get_outgoing_connections(curr):
                    if exclude_conn is not None and conn == exclude_conn:
                        continue
                    queue.append(conn.target_node_id)
        return False

    def _trigger_cook_fallback(self):
        views = self.views()
        if views:
            win = views[0].window()
            cook_fn = getattr(win, "_cook_graph", None)
            if cook_fn is not None and cook_fn not in self.graph.on_graph_dirty:
                cook_fn()

    def _find_node_interaction(
        self, cur_pos: QPointF, ci: ConnectionItem
    ) -> Tuple[Optional[str], Optional[NodeItem], Optional[SocketItem]]:
        """
        Determines how cur_pos interacts with nodes during wire rewiring:
        - Pass 1 (On node surface y_top <= y <= y_bottom): 'insert_node' when node has input+output,
          or 'target_socket' on 0-output sink nodes (e.g. RopUsdNode). Always takes priority over overhang zones.
        - Pass 2 (Above/Below overhang +-50 px): closest 'target_socket' or 'source_socket'.
        Returns (mode, node_item, socket_item).
        """
        conn = ci.connection
        src_id = conn.source_node_id if conn else None
        dst_id = conn.target_node_id if conn else None
        y = cur_pos.y()

        candidates = []
        for node_item in self.node_items.values():
            pos = node_item.scenePos()
            x_left = pos.x() - 15.0
            x_right = pos.x() + node_item.WIDTH + 15.0
            if not (x_left <= cur_pos.x() <= x_right):
                continue

            nid = node_item.node.id
            in_name, out_name = self._resolve_preferred_io_sockets(node_item.node)
            in_sock = node_item.input_sockets.get(in_name) if in_name else None
            out_sock = node_item.output_sockets.get(out_name) if out_name else None
            y_top = pos.y()
            y_bottom = pos.y() + node_item.HEIGHT
            candidates.append((node_item, nid, y_top, y_bottom, in_sock, out_sock))

        # Pass 1: Direct body hover (always beats overhang zones of neighboring nodes)
        for node_item, nid, y_top, y_bottom, in_sock, out_sock in candidates:
            if y_top <= y <= y_bottom and nid not in (src_id, dst_id):
                if in_sock and out_sock:
                    if src_id and dst_id and not (
                        self._would_rewire_create_cycle(src_id, nid, conn)
                        or self._would_rewire_create_cycle(nid, dst_id, conn)
                    ):
                        return "insert_node", node_item, None
                elif in_sock and not out_sock:
                    if src_id and not self._would_rewire_create_cycle(src_id, nid, conn):
                        return "target_socket", node_item, in_sock

        # Pass 2: Closest overhang socket zone
        best_dist = float("inf")
        best_hit: Tuple[Optional[str], Optional[NodeItem], Optional[SocketItem]] = (None, None, None)
        for node_item, nid, y_top, y_bottom, in_sock, out_sock in candidates:
            if (y_top - 50.0) <= y < y_top:
                if nid != src_id and in_sock and not (src_id and self._would_rewire_create_cycle(src_id, nid, conn)):
                    d = (cur_pos - in_sock.scenePos()).manhattanLength()
                    if d < best_dist:
                        best_dist = d
                        best_hit = ("target_socket", node_item, in_sock)
            elif y_bottom < y <= (y_bottom + 50.0):
                if nid != dst_id and out_sock and not (dst_id and self._would_rewire_create_cycle(nid, dst_id, conn)):
                    d = (cur_pos - out_sock.scenePos()).manhattanLength()
                    if d < best_dist:
                        best_dist = d
                        best_hit = ("source_socket", node_item, out_sock)

        return best_hit

    def _update_rewire_node_preview(self, ci: ConnectionItem, node_item: NodeItem):
        """Displays prospective insertion connections when dragging a wire over a node's body."""
        src_sock = ci.source_socket
        dst_sock = ci.target_socket
        in_name, out_name = self._resolve_preferred_io_sockets(node_item.node)
        in_sock = node_item.input_sockets.get(in_name) if in_name else None
        out_sock = node_item.output_sockets.get(out_name) if out_name else None

        if not (src_sock and dst_sock and in_sock and out_sock):
            self.clear_drop_preview()
            return

        if self._rewire_preview_node is not node_item:
            self.clear_drop_preview()

        ci.setVisible(False)
        if not self.preview_connection_items:
            self._rewire_preview_node = node_item
            p1 = ConnectionItem(
                source_socket=src_sock,
                target_socket=in_sock,
                wire_style=self.wire_style,
                is_preview=True,
            )
            p2 = ConnectionItem(
                source_socket=out_sock,
                target_socket=dst_sock,
                wire_style=self.wire_style,
                is_preview=True,
            )
            self.addItem(p1)
            self.addItem(p2)
            self.preview_connection_items = [p1, p2]
        else:
            for p in self.preview_connection_items:
                p.update_path()

    # --- Drop on Wire (Insertion Preview & Commit) ---

    def update_drop_on_wire_preview(self, node_item: NodeItem, center_pos: QPointF):
        """
        Tests if node_item is hovering near an existing connection wire.
        Displays dashed yellow preview connections when within proximity.
        """
        nid = node_item.node.id if (hasattr(node_item, "node") and node_item.node) else None
        if nid and nid == getattr(self, "_just_shook_node_id", None):
            self.clear_drop_preview()
            return

        node = getattr(node_item, "node", None)
        if node is None:
            self.clear_drop_preview()
            return
        in_name, out_name = self._resolve_preferred_io_sockets(node)
        in_sock = node_item.input_sockets.get(in_name) if in_name else None
        out_sock = node_item.output_sockets.get(out_name) if out_name else None
        if not (in_sock and out_sock):
            self.clear_drop_preview()
            return

        closest_conn: Optional[ConnectionItem] = None
        closest_dist = 40.0

        for ci in self.connection_items:
            if not ci.connection:
                continue
            # Avoid self-loops and cycles
            if nid and (ci.connection.source_node_id == nid or ci.connection.target_node_id == nid):
                continue
            if nid and (
                self._would_rewire_create_cycle(ci.connection.source_node_id, nid, ci.connection)
                or self._would_rewire_create_cycle(nid, ci.connection.target_node_id, ci.connection)
            ):
                continue
            dist = ci.distance_to_point(center_pos)
            if dist < closest_dist:
                closest_dist = dist
                closest_conn = ci

        if closest_conn != self.active_drop_target_connection or (
            closest_conn is not None and self.active_drop_candidate_node is not node_item
        ):
            self.clear_drop_preview()
            if closest_conn:
                self.active_drop_target_connection = closest_conn
                self.active_drop_candidate_node = node_item
                src_sock = closest_conn.source_socket
                dst_sock = closest_conn.target_socket

                if src_sock and dst_sock and in_sock and out_sock:
                    p1 = ConnectionItem(source_socket=src_sock, target_socket=in_sock,
                                        wire_style=self.wire_style, is_preview=True)
                    p2 = ConnectionItem(source_socket=out_sock, target_socket=dst_sock,
                                        wire_style=self.wire_style, is_preview=True)
                    self.addItem(p1)
                    self.addItem(p2)
                    self.preview_connection_items = [p1, p2]
        else:
            for p in self.preview_connection_items:
                p.update_path()

    def clear_drop_preview(self):
        for p in self.preview_connection_items:
            if p.scene() == self:
                self.removeItem(p)
        self.preview_connection_items.clear()
        self.active_drop_target_connection = None
        self.active_drop_candidate_node = None
        self._rewire_preview_node = None

    def _get_undo_stack(self):
        views = self.views()
        if views and hasattr(views[0], "undo_stack"):
            return views[0].undo_stack
        return None

    def commit_drop_on_wire(self, target_node: Optional[BaseNode] = None) -> bool:
        if not self.active_drop_target_connection:
            self.clear_drop_preview()
            return False

        ci = self.active_drop_target_connection
        node_item = self.active_drop_candidate_node
        node = target_node or (node_item.node if node_item else None)

        if not ci or not ci.connection or not node:
            self.clear_drop_preview()
            return False

        if node.id == getattr(self, "_just_shook_node_id", None):
            self.clear_drop_preview()
            return False

        src_id = ci.connection.source_node_id
        src_out = ci.connection.source_output
        dst_id = ci.connection.target_node_id
        dst_in = ci.connection.target_input

        # Guard against self connection and cycles
        if node.id in (src_id, dst_id) or (
            self._would_rewire_create_cycle(src_id, node.id, ci.connection)
            or self._would_rewire_create_cycle(node.id, dst_id, ci.connection)
        ):
            self.clear_drop_preview()
            return False

        in_sock, out_sock = self._resolve_preferred_io_sockets(node)
        if not in_sock or not out_sock:
            self.clear_drop_preview()
            return False

        ust = self._get_undo_stack()
        with self.graph.batch_updates():
            if ust:
                ust.beginMacro("Drop on Wire")
                ust.push(DisconnectCommand(self.graph, ci.connection))
                ust.push(ConnectCommand(self.graph, src_id, src_out, node.id, in_sock))
                ust.push(ConnectCommand(self.graph, node.id, out_sock, dst_id, dst_in))
                ust.endMacro()
            else:
                self.graph.disconnect(ci.connection)
                self.graph.connect(src_id, src_out, node.id, in_sock)
                self.graph.connect(node.id, out_sock, dst_id, dst_in)

        self.clear_drop_preview()
        self._trigger_cook_fallback()
        return True

    # --- Shake to Disconnect ---

    def _check_shake_gesture(self, node_item: NodeItem, pos: QPointF):
        if node_item.node.id == getattr(self, "_just_shook_node_id", None):
            return
        now = time.time()
        self._shake_samples.append((now, pos.x(), pos.y()))
        # Keep samples from last 0.45s
        self._shake_samples = [s for s in self._shake_samples if now - s[0] <= 0.45]

        if len(self._shake_samples) < 5:
            return

        reversals = 0
        last_dir = 0
        prev_x = self._shake_samples[0][1]

        for s in self._shake_samples[1:]:
            cur_x = s[1]
            dx = cur_x - prev_x
            if abs(dx) >= 16.0:
                cur_dir = 1 if dx > 0 else -1
                if last_dir != 0 and cur_dir != last_dir:
                    reversals += 1
                last_dir = cur_dir
                prev_x = cur_x

        if reversals >= 3:
            self._execute_shake_disconnect(node_item)

    def _execute_shake_disconnect(self, node_item: NodeItem):
        nid = node_item.node.id
        incoming = list(self.graph.get_incoming_connections(nid))
        outgoing = list(self.graph.get_outgoing_connections(nid))

        if not incoming and not outgoing:
            return

        self._just_shook_node_id = nid
        ust = self._get_undo_stack()
        with self.graph.batch_updates():
            can_bridge = bool(
                incoming
                and outgoing
                and not self._would_rewire_create_cycle(
                    incoming[0].source_node_id,
                    outgoing[0].target_node_id,
                    exclude_conn=incoming[0],
                )
            )
            if ust:
                ust.beginMacro("Shake to Disconnect")
                for conn in incoming + outgoing:
                    ust.push(DisconnectCommand(self.graph, conn))
                if can_bridge:
                    ust.push(ConnectCommand(
                        self.graph,
                        incoming[0].source_node_id,
                        incoming[0].source_output,
                        outgoing[0].target_node_id,
                        outgoing[0].target_input,
                    ))
                ust.endMacro()
            else:
                for conn in incoming + outgoing:
                    self.graph.disconnect(conn)
                if can_bridge:
                    self.graph.connect(
                        incoming[0].source_node_id,
                        incoming[0].source_output,
                        outgoing[0].target_node_id,
                        outgoing[0].target_input,
                    )

        self.clear_drop_preview()
        self._shake_samples.clear()
        self._trigger_cook_fallback()

    # --- Mouse Event Handling ---

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent):
        self._just_shook_node_id = None
        # 1. Detect socket click FIRST - always pulls a new connection branch! Never detaches!
        item = self.itemAt(event.scenePos(), self.views()[0].transform() if self.views() else None)
        socket_item = item if isinstance(item, SocketItem) else (item.parentItem() if item and isinstance(item.parentItem(), SocketItem) else None)
        if socket_item:
            self.extra_drag_connections.clear()
            self.extra_drag_sockets.clear()
            selected_node_items = [i for i in self.selectedItems() if isinstance(i, NodeItem)]
            origin_ni = socket_item.node_item
            other_selected = [ni for ni in selected_node_items if ni is not origin_ni] if origin_ni in selected_node_items else []

            if not socket_item.is_input:
                self.drag_source_socket = socket_item
                self.is_drag_from_input = False
                self.active_drag_connection = ConnectionItem(source_socket=socket_item, wire_style=self.wire_style)
                self.addItem(self.active_drag_connection)
                self.active_drag_connection.set_temp_end_pos(event.scenePos())
                for other_ni in other_selected:
                    o_sock = other_ni.output_sockets.get(socket_item.socket_def.name) or next(iter(other_ni.output_sockets.values()), None)
                    if o_sock:
                        ci_extra = ConnectionItem(source_socket=o_sock, wire_style=self.wire_style)
                        self.addItem(ci_extra)
                        ci_extra.set_temp_end_pos(event.scenePos())
                        self.extra_drag_connections.append(ci_extra)
                        self.extra_drag_sockets.append(o_sock)
                event.accept()
                return
            else:
                self.drag_source_socket = socket_item
                self.is_drag_from_input = True
                self.active_drag_connection = ConnectionItem(target_socket=socket_item, is_reversed_drag=True, wire_style=self.wire_style)
                self.addItem(self.active_drag_connection)
                self.active_drag_connection.set_temp_end_pos(event.scenePos())
                for other_ni in other_selected:
                    i_sock = other_ni.input_sockets.get(socket_item.socket_def.name) or next(iter(other_ni.input_sockets.values()), None)
                    if i_sock:
                        ci_extra = ConnectionItem(target_socket=i_sock, is_reversed_drag=True, wire_style=self.wire_style)
                        self.addItem(ci_extra)
                        ci_extra.set_temp_end_pos(event.scenePos())
                        self.extra_drag_connections.append(ci_extra)
                        self.extra_drag_sockets.append(i_sock)
                event.accept()
                return

        # 2. Clicking directly on an existing wire (or wire end) to rewire / unplug
        if event.button() == Qt.LeftButton:
            node_item = item if isinstance(item, NodeItem) else (item.parentItem() if item and isinstance(item.parentItem(), NodeItem) else None)
            if not node_item:
                ci = self._find_connection_near_point(event.scenePos(), max_distance=14.0)
                if ci and ci.connection:
                    self.active_rewire_connection = ci
                    self.rewire_candidate_socket = None
                    self.rewire_end_type = None
                    self._rewire_start_pos = event.scenePos()
                    p_src = ci.source_socket.get_scene_pos() if ci.source_socket else event.scenePos()
                    p_dst = ci.target_socket.get_scene_pos() if ci.target_socket else event.scenePos()
                    wire_span = (p_dst - p_src).manhattanLength()
                    end_thresh = min(28.0, max(12.0, wire_span * 0.35))
                    d_src = (event.scenePos() - p_src).manhattanLength()
                    d_dst = (event.scenePos() - p_dst).manhattanLength()
                    if min(d_src, d_dst) <= end_thresh:
                        self._rewire_detached_end = "target" if d_dst <= d_src else "source"
                    else:
                        self._rewire_detached_end = None
                    ci.start_rewire(event.scenePos(), end_type=self._rewire_detached_end)
                    event.accept()
                    return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QGraphicsSceneMouseEvent):
        # Wire rewire in progress: breaks linearly at cursor until near target socket or candidate node
        if self.active_rewire_connection:
            cur_pos = event.scenePos()
            ci = self.active_rewire_connection

            mode, cand_node, cand_sock = self._find_node_interaction(cur_pos, ci)

            if mode == "insert_node":
                self.rewire_mode = "insert_node"
                self.rewire_candidate_node = cand_node
                self.rewire_candidate_socket = None
                self._update_rewire_node_preview(ci, cand_node)
            elif mode == "target_socket":
                self.clear_drop_preview()
                ci.setVisible(True)
                self.rewire_mode = "target_socket"
                self.rewire_candidate_socket = cand_sock
                self.rewire_candidate_node = cand_node
                ci.update_rewire(cur_pos, end_type="target", snapped_pos=cand_sock.scenePos())
            elif mode == "source_socket":
                self.clear_drop_preview()
                ci.setVisible(True)
                self.rewire_mode = "source_socket"
                self.rewire_candidate_socket = cand_sock
                self.rewire_candidate_node = cand_node
                ci.update_rewire(cur_pos, end_type="source", snapped_pos=cand_sock.scenePos())
            else:
                self.clear_drop_preview()
                ci.setVisible(True)
                self.rewire_mode = None
                self.rewire_candidate_socket = None
                self.rewire_candidate_node = None
                ci.update_rewire(cur_pos, end_type=self._rewire_detached_end)

            event.accept()
            return

        if self.active_drag_connection:
            cur_pos = event.scenePos()
            if not self.is_drag_from_input:
                snapped_socket = self._find_closest_input_socket(cur_pos, max_distance=50.0)
                end_pt = snapped_socket.scenePos() if snapped_socket else cur_pos
            else:
                snapped_socket = self._find_closest_output_socket(cur_pos, max_distance=50.0)
                end_pt = snapped_socket.scenePos() if snapped_socket else cur_pos
            self.active_drag_connection.set_temp_end_pos(end_pt)
            for ci_extra in self.extra_drag_connections:
                ci_extra.set_temp_end_pos(end_pt)
            event.accept()
            return

        super().mouseMoveEvent(event)

        # Moving selected nodes -> Evaluate Drop on Wire and Shake AFTER Qt updates item position (eliminates 1-event lag)
        if (event.buttons() & Qt.LeftButton) and not self.active_drag_connection:
            selected_nodes = [i for i in self.selectedItems() if isinstance(i, NodeItem)]
            if len(selected_nodes) == 1:
                node_item = selected_nodes[0]
                node_center = node_item.scenePos() + QPointF(node_item.WIDTH * 0.5, node_item.HEIGHT * 0.5)
                self.update_drop_on_wire_preview(node_item, node_center)
                self._check_shake_gesture(node_item, event.scenePos())

    def mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent):
        # 0. Releasing wire rewire
        if self.active_rewire_connection:
            ci = self.active_rewire_connection
            mode = self.rewire_mode
            cand_sock = self.rewire_candidate_socket
            cand_node = self.rewire_candidate_node
            detached_end = self._rewire_detached_end
            moved_dist = (
                (event.scenePos() - self._rewire_start_pos).manhattanLength()
                if self._rewire_start_pos is not None
                else 0.0
            )

            self.clear_drop_preview()
            ci.setVisible(True)
            ci.finish_rewire()

            self.active_rewire_connection = None
            self.rewire_candidate_socket = None
            self.rewire_candidate_node = None
            self.rewire_mode = None
            self._rewire_detached_end = None
            self._rewire_start_pos = None

            ust = self._get_undo_stack()
            if mode == "insert_node" and cand_node and ci.connection:
                old_conn = ci.connection
                c_node = cand_node.node
                nid = c_node.id
                in_sock, out_sock = self._resolve_preferred_io_sockets(c_node)
                src_id = old_conn.source_node_id
                src_out = old_conn.source_output
                dst_id = old_conn.target_node_id
                dst_in = old_conn.target_input

                valid_insert = (
                    bool(in_sock and out_sock)
                    and nid not in (src_id, dst_id)
                    and not self._would_rewire_create_cycle(src_id, nid, old_conn)
                    and not self._would_rewire_create_cycle(nid, dst_id, old_conn)
                )
                if valid_insert:
                    with self.graph.batch_updates():
                        if ust:
                            ust.beginMacro("Rewire Insert Node")
                            ust.push(DisconnectCommand(self.graph, old_conn))
                            ust.push(ConnectCommand(self.graph, src_id, src_out, nid, in_sock))
                            ust.push(ConnectCommand(self.graph, nid, out_sock, dst_id, dst_in))
                            ust.endMacro()
                        else:
                            self.graph.disconnect(old_conn)
                            self.graph.connect(src_id, src_out, nid, in_sock)
                            self.graph.connect(nid, out_sock, dst_id, dst_in)
                    self._trigger_cook_fallback()
                else:
                    ci.setSelected(True)
                    ci.update_path()

            elif mode == "target_socket" and cand_sock and ci.connection:
                old_conn = ci.connection
                new_dst_id = cand_sock.node_item.node.id
                new_dst_in = cand_sock.socket_def.name
                same_wire = (new_dst_id == old_conn.target_node_id and new_dst_in == old_conn.target_input)
                has_in_sock = any(s.name == new_dst_in for s in cand_sock.node_item.node.inputs)
                valid_target = (
                    not same_wire
                    and has_in_sock
                    and old_conn.source_node_id != new_dst_id
                    and not self._would_rewire_create_cycle(old_conn.source_node_id, new_dst_id, old_conn)
                )
                if valid_target:
                    with self.graph.batch_updates():
                        if ust:
                            ust.beginMacro("Rewire Target")
                            ust.push(DisconnectCommand(self.graph, old_conn))
                            ust.push(ConnectCommand(
                                self.graph,
                                old_conn.source_node_id,
                                old_conn.source_output,
                                new_dst_id,
                                new_dst_in,
                            ))
                            ust.endMacro()
                        else:
                            self.graph.disconnect(old_conn)
                            self.graph.connect(
                                old_conn.source_node_id,
                                old_conn.source_output,
                                new_dst_id,
                                new_dst_in,
                            )
                    self._trigger_cook_fallback()
                else:
                    ci.setSelected(True)
                    ci.update_path()

            elif mode == "source_socket" and cand_sock and ci.connection:
                old_conn = ci.connection
                new_src_id = cand_sock.node_item.node.id
                new_src_out = cand_sock.socket_def.name
                same_wire = (new_src_id == old_conn.source_node_id and new_src_out == old_conn.source_output)
                has_out_sock = any(s.name == new_src_out for s in cand_sock.node_item.node.outputs)
                valid_source = (
                    not same_wire
                    and has_out_sock
                    and new_src_id != old_conn.target_node_id
                    and not self._would_rewire_create_cycle(new_src_id, old_conn.target_node_id, old_conn)
                )
                if valid_source:
                    with self.graph.batch_updates():
                        if ust:
                            ust.beginMacro("Rewire Source")
                            ust.push(DisconnectCommand(self.graph, old_conn))
                            ust.push(ConnectCommand(
                                self.graph,
                                new_src_id,
                                new_src_out,
                                old_conn.target_node_id,
                                old_conn.target_input,
                            ))
                            ust.endMacro()
                        else:
                            self.graph.disconnect(old_conn)
                            self.graph.connect(
                                new_src_id,
                                new_src_out,
                                old_conn.target_node_id,
                                old_conn.target_input,
                            )
                    self._trigger_cook_fallback()
                else:
                    ci.setSelected(True)
                    ci.update_path()

            elif detached_end in ("target", "source") and moved_dist >= 8.0 and ci.connection:
                old_conn = ci.connection
                with self.graph.batch_updates():
                    if ust:
                        ust.push(DisconnectCommand(self.graph, old_conn, "Detach Wire"))
                    else:
                        self.graph.disconnect(old_conn)
                self._trigger_cook_fallback()

            else:
                # Released on empty canvas from midpoint (or plain click): restore original connection intact
                ci.setSelected(True)
                ci.update_path()

            self._just_shook_node_id = None
            event.accept()
            return

        # 1. Commit active drop on wire if releasing node over connection
        if self.active_drop_target_connection and self.active_drop_candidate_node:
            self.commit_drop_on_wire()
        self.clear_drop_preview()
        self._shake_samples.clear()
        self._just_shook_node_id = None

        # 2. Releasing active wire drag
        if self.active_drag_connection:
            cur_pos = event.scenePos()
            drag_was_from_input = self.is_drag_from_input
            origin_socket = self.drag_source_socket
            extra_sockets = list(self.extra_drag_sockets)

            self.removeItem(self.active_drag_connection)
            for ci_extra in self.extra_drag_connections:
                if ci_extra.scene() == self:
                    self.removeItem(ci_extra)
            self.extra_drag_connections.clear()
            self.extra_drag_sockets.clear()
            self.active_drag_connection = None
            self.drag_source_socket = None
            self.is_drag_from_input = False

            connected_without_undo = False
            if not drag_was_from_input and origin_socket:
                target_socket = self._find_closest_input_socket(cur_pos, max_distance=60.0)
                if not target_socket:
                    target_item = self.itemAt(cur_pos, self.views()[0].transform() if self.views() else None)
                    if isinstance(target_item, SocketItem) and target_item.is_input:
                        target_socket = target_item

                if target_socket and target_socket.is_input:
                    all_sources = [origin_socket] + extra_sockets
                    dst_node_id = target_socket.node_item.node.id
                    dst_in = target_socket.socket_def.name
                    ust = self._get_undo_stack()
                    if ust:
                        if len(all_sources) > 1:
                            ust.beginMacro("Connect Multiple")
                        for s_sock in all_sources:
                            ust.push(ConnectCommand(
                                self.graph,
                                s_sock.node_item.node.id,
                                s_sock.socket_def.name,
                                dst_node_id,
                                dst_in,
                            ))
                        if len(all_sources) > 1:
                            ust.endMacro()
                    else:
                        for s_sock in all_sources:
                            self.graph.connect(
                                s_sock.node_item.node.id,
                                s_sock.socket_def.name,
                                dst_node_id,
                                dst_in,
                            )
                        connected_without_undo = True

            elif drag_was_from_input and origin_socket:
                target_socket = self._find_closest_output_socket(cur_pos, max_distance=60.0)
                if not target_socket:
                    target_item = self.itemAt(cur_pos, self.views()[0].transform() if self.views() else None)
                    if isinstance(target_item, SocketItem) and not target_item.is_input:
                        target_socket = target_item

                if target_socket and not target_socket.is_input:
                    all_targets = [origin_socket] + extra_sockets
                    src_node_id = target_socket.node_item.node.id
                    src_out = target_socket.socket_def.name
                    ust = self._get_undo_stack()
                    if ust:
                        if len(all_targets) > 1:
                            ust.beginMacro("Connect Multiple")
                        for t_sock in all_targets:
                            ust.push(ConnectCommand(
                                self.graph,
                                src_node_id,
                                src_out,
                                t_sock.node_item.node.id,
                                t_sock.socket_def.name,
                            ))
                        if len(all_targets) > 1:
                            ust.endMacro()
                    else:
                        for t_sock in all_targets:
                            self.graph.connect(
                                src_node_id,
                                src_out,
                                t_sock.node_item.node.id,
                                t_sock.socket_def.name,
                            )
                        connected_without_undo = True

            # Recook graph only if no undo stack was present (undo_stack.push already recooks via indexChanged)
            if connected_without_undo:
                views = self.views()
                if views:
                    win = views[0].window()
                    if hasattr(win, "_cook_graph"):
                        win._cook_graph()

            event.accept()
            return

        super().mouseReleaseEvent(event)
