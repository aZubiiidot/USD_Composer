"""
NodeGraph data model for USD Composer.
"""

from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Set, Callable, Tuple, TYPE_CHECKING
if TYPE_CHECKING:
    from usd_composer.nodes.base import BaseNode


class NodeConnection:
    def __init__(
        self,
        source_node_id: str,
        source_output: str,
        target_node_id: str,
        target_input: str,
    ):
        self.source_node_id = source_node_id
        self.source_output = source_output
        self.target_node_id = target_node_id
        self.target_input = target_input

    def __eq__(self, other):
        if not isinstance(other, NodeConnection):
            return False
        return (
            self.source_node_id == other.source_node_id
            and self.source_output == other.source_output
            and self.target_node_id == other.target_node_id
            and self.target_input == other.target_input
        )

    def to_dict(self) -> dict:
        return {
            "source_node_id": self.source_node_id,
            "source_output": self.source_output,
            "target_node_id": self.target_node_id,
            "target_input": self.target_input,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "NodeConnection":
        return cls(
            source_node_id=data["source_node_id"],
            source_output=data["source_output"],
            target_node_id=data["target_node_id"],
            target_input=data["target_input"],
        )


class NodeGraph:
    """Manages the network of nodes and connections."""

    def __init__(self):
        self.nodes: Dict[str, "BaseNode"] = {}
        self.connections: List[NodeConnection] = []
        self.display_node_id: Optional[str] = None
        self._display_history: List[str] = []
        self._node_param_cbs: Dict[str, List[Tuple[Any, Any]]] = {}
        self._batch_depth: int = 0
        self._batch_dirty: bool = False

        # Event callbacks
        self.on_node_added: List[Callable[["BaseNode"], None]] = []
        self.on_node_removed: List[Callable[[str], None]] = []
        self.on_connected: List[Callable[[NodeConnection], None]] = []
        self.on_disconnected: List[Callable[[NodeConnection], None]] = []
        self.on_display_changed: List[Callable[[Optional[str]], None]] = []
        self.on_graph_dirty: List[Callable[[], None]] = []
        self.on_graph_cleared: List[Callable[[], None]] = []

    def add_node(self, node: "BaseNode") -> "BaseNode":
        self.nodes[node.id] = node
        node.graph = self
        # Automatically hook node parameter change to mark downstream dirty
        cb_records = []
        for param in node.parameters.values():
            cb = lambda val, nid=node.id: self._on_node_param_changed(nid)
            param.add_callback(cb)
            cb_records.append((param, cb))
        self._node_param_cbs[node.id] = cb_records

        # If no display node is set, set first created node as display
        was_empty_display = not self.display_node_id
        if was_empty_display:
            self.set_display_node(node.id)

        for cb in self.on_node_added:
            cb(node)
        return node

    def choose_fallback_display_node(
        self, deleted_ids: set[str], current_display_id: Optional[str]
    ) -> Optional[str]:
        """Chooses the surviving upstream input node or the most recent historical display node."""
        if current_display_id and current_display_id in deleted_ids:
            # 1. Breadth-first / primary-input walk upstream from deleted display node
            visited = set(deleted_ids)
            queue = [current_display_id]
            checked = {current_display_id}
            while queue:
                cur_id = queue.pop(0)
                inc = [c for c in self.connections if c.target_node_id == cur_id]
                for c in inc:
                    src = c.source_node_id
                    if src not in deleted_ids and src in self.nodes:
                        return src
                    if src not in checked and src in self.nodes:
                        checked.add(src)
                        queue.append(src)

        # 2. Fall back to most recently active display node that survives
        for hid in reversed(self._display_history):
            if hid not in deleted_ids and hid in self.nodes:
                return hid

        # 3. Last surviving node in graph
        for nid in reversed(list(self.nodes.keys())):
            if nid not in deleted_ids:
                return nid
        return None

    def _detach_node_internal(self, node_id: str) -> List[NodeConnection]:
        conns_to_remove = [
            c for c in self.connections
            if c.source_node_id == node_id or c.target_node_id == node_id
        ]
        for conn in conns_to_remove:
            if conn in self.connections:
                self.connections.remove(conn)
                self._mark_node_and_downstream_dirty(conn.target_node_id)
                for cb in self.on_disconnected:
                    cb(conn)

        for param, cb in self._node_param_cbs.pop(node_id, ()):
            cbs = getattr(param, "_change_callbacks", None)
            if isinstance(cbs, list) and cb in cbs:
                cbs.remove(cb)

        del self.nodes[node_id]
        return conns_to_remove

    def remove_nodes(self, node_ids: List[str]):
        """Removes one or more nodes atomically, transferring display flag cleanly before a single dirty notify."""
        target_set = {nid for nid in node_ids if nid in self.nodes}
        if not target_set:
            return

        need_new_disp = self.display_node_id in target_set
        fallback_id = (
            self.choose_fallback_display_node(target_set, self.display_node_id)
            if need_new_disp
            else None
        )

        removed_order: List[str] = []
        for nid in node_ids:
            if nid in self.nodes:
                self._detach_node_internal(nid)
                removed_order.append(nid)

        self._display_history = [h for h in self._display_history if h not in target_set]

        if need_new_disp:
            if fallback_id and fallback_id in self.nodes:
                self.display_node_id = None
                self.set_display_node(fallback_id)
            else:
                self.display_node_id = None
                for cb in self.on_display_changed:
                    cb(None)

        for nid in removed_order:
            for cb in self.on_node_removed:
                cb(nid)
        self._notify_dirty()

    def remove_node(self, node_id: str):
        if node_id not in self.nodes:
            return
        self.remove_nodes([node_id])

    def connect(
        self,
        source_node_id: str,
        source_output: str,
        target_node_id: str,
        target_input: str,
        insert_index: Optional[int] = None,
    ) -> bool:
        """Connects source output socket to target input socket with cycle detection."""
        if source_node_id == target_node_id:
            return False

        src_node = self.nodes.get(source_node_id)
        dst_node = self.nodes.get(target_node_id)
        if not src_node or not dst_node:
            return False

        target_socket = next((s for s in dst_node.inputs if s.name == target_input), None)
        if not target_socket:
            return False

        conn = NodeConnection(source_node_id, source_output, target_node_id, target_input)
        if conn in self.connections:
            return False

        if self._would_create_cycle(source_node_id, target_node_id):
            return False

        if not target_socket.multi_input:
            existing = [c for c in self.connections if c.target_node_id == target_node_id and c.target_input == target_input]
            for c in existing:
                self.disconnect(c)

        if insert_index is not None:
            idx = max(0, min(int(insert_index), len(self.connections)))
            self.connections.insert(idx, conn)
        else:
            self.connections.append(conn)
        self._mark_node_and_downstream_dirty(target_node_id)

        for cb in self.on_connected:
            cb(conn)
        self._notify_dirty()
        return True

    def disconnect(self, connection: NodeConnection):
        if connection in self.connections:
            self.connections.remove(connection)
            self._mark_node_and_downstream_dirty(connection.target_node_id)
            for cb in self.on_disconnected:
                cb(connection)
            self._notify_dirty()

    def set_display_node(self, node_id: Optional[str]):
        """Sets the active display flag to node_id (Solaris blue flag)."""
        if self.display_node_id == node_id:
            return
        
        if self.display_node_id and self.display_node_id in self.nodes:
            self.nodes[self.display_node_id].display_flag = False

        self.display_node_id = node_id
        if node_id and node_id in self.nodes:
            self.nodes[node_id].display_flag = True
            self._display_history = [h for h in self._display_history if h != node_id]
            self._display_history.append(node_id)

        for cb in self.on_display_changed:
            cb(node_id)
        self._notify_dirty()

    def get_node(self, node_id: str) -> Optional["BaseNode"]:
        return self.nodes.get(node_id)

    def get_display_node(self) -> Optional["BaseNode"]:
        return self.nodes.get(self.display_node_id) if self.display_node_id else None

    def get_node_by_name(self, name: str) -> Optional["BaseNode"]:
        for node in self.nodes.values():
            if node.name == name:
                return node
        return None

    def get_incoming_connections(self, node_id: str) -> List[NodeConnection]:
        return [c for c in self.connections if c.target_node_id == node_id]

    def get_outgoing_connections(self, node_id: str) -> List[NodeConnection]:
        return [c for c in self.connections if c.source_node_id == node_id]

    def _would_create_cycle(self, source_id: str, target_id: str) -> bool:
        visited: Set[str] = set()
        queue = [target_id]
        while queue:
            curr = queue.pop(0)
            if curr == source_id:
                return True
            if curr not in visited:
                visited.add(curr)
                for conn in self.get_outgoing_connections(curr):
                    queue.append(conn.target_node_id)
        return False

    def _on_node_param_changed(self, node_id: str):
        self._mark_node_and_downstream_dirty(node_id)
        self._notify_dirty()

    def _mark_node_and_downstream_dirty(self, node_id: str):
        if node_id not in self.nodes:
            return
        self.nodes[node_id].mark_dirty()
        for conn in self.get_outgoing_connections(node_id):
            self._mark_node_and_downstream_dirty(conn.target_node_id)

    @contextmanager
    def batch_updates(self):
        """Coalesces multiple graph topology edits into a single on_graph_dirty notification."""
        self._batch_depth += 1
        try:
            yield
        finally:
            self._batch_depth = max(0, self._batch_depth - 1)
            if self._batch_depth == 0 and self._batch_dirty:
                self._batch_dirty = False
                self._notify_dirty()

    def _notify_dirty(self):
        if self._batch_depth > 0:
            self._batch_dirty = True
            return
        for cb in self.on_graph_dirty:
            cb()

    def clear(self):
        # 1. Disconnect all connections properly first so callbacks fire and UI cleans up
        conns = list(self.connections)
        for conn in conns:
            self.disconnect(conn)
        self.connections.clear()

        # 2. Remove all nodes properly
        node_ids = list(self.nodes.keys())
        for nid in node_ids:
            self.remove_node(nid)
        self.display_node_id = None

        # 3. Fire graph cleared callbacks
        for cb in self.on_graph_cleared:
            cb()

        self._notify_dirty()

    def to_dict(self) -> dict:
        return {
            "display_node_id": self.display_node_id,
            "nodes": [node.to_dict() for node in self.nodes.values()],
            "connections": [c.to_dict() for c in self.connections],
        }

    def from_dict(self, data: dict):
        from usd_composer.nodes.base import NodeRegistry

        if not isinstance(data, dict):
            raise ValueError("Graph data must be a dictionary")
        nodes_data = data.get("nodes", [])
        conns_data = data.get("connections", [])
        if not isinstance(nodes_data, list) or not isinstance(conns_data, list):
            raise ValueError("Graph 'nodes' and 'connections' must be lists")

        # Stage and validate everything BEFORE mutating or clearing the current graph.
        staged_nodes = []
        for n_data in nodes_data:
            if not isinstance(n_data, dict):
                raise ValueError("Malformed node entry in graph data")
            node_type = n_data.get("type")
            if not isinstance(node_type, str) or not node_type:
                raise ValueError(f"Malformed node entry: invalid 'type' {node_type!r}")
            node = NodeRegistry.create(node_type, name=n_data.get("name"), node_id=n_data.get("id"))
            if node is not None:
                node.from_dict(n_data)
                staged_nodes.append(node)

        validated_conns = []
        for c_data in conns_data:
            if not isinstance(c_data, dict):
                raise ValueError("Malformed connection entry in graph data")
            for req_key in ("source_node_id", "source_output", "target_node_id", "target_input"):
                val = c_data.get(req_key)
                if not isinstance(val, str) or not val:
                    raise ValueError(f"Malformed connection entry: missing/invalid '{req_key}'")
            validated_conns.append(c_data)

        self.clear()
        for node in staged_nodes:
            self.add_node(node)

        for c_data in validated_conns:
            self.connect(
                c_data["source_node_id"],
                c_data["source_output"],
                c_data["target_node_id"],
                c_data["target_input"],
            )

        disp_id = data.get("display_node_id")
        if disp_id and disp_id in self.nodes:
            self.set_display_node(disp_id)
        elif self.nodes:
            self.set_display_node(next(iter(self.nodes.keys())))
