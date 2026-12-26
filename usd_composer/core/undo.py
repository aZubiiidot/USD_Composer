"""
QUndoStack commands for USD Composer graph and parameter operations.
"""

import logging
from typing import List, Tuple, Any, Optional, Set, TYPE_CHECKING

_LOGGER = logging.getLogger(__name__)
from PySide6.QtGui import QUndoCommand, QUndoStack
from usd_composer.core.graph import NodeGraph, NodeConnection
from usd_composer.core.parameters import Parameter
if TYPE_CHECKING:
    from usd_composer.nodes.base import BaseNode


class AddNodeCommand(QUndoCommand):
    def __init__(self, graph: NodeGraph, node: "BaseNode", description: str = "Add Node"):
        super().__init__(description)
        self.graph = graph
        self.node = node

    def redo(self):
        self.graph.add_node(self.node)

    def undo(self):
        self.graph.remove_node(self.node.id)


class RemoveNodeCommand(QUndoCommand):
    def __init__(self, graph: NodeGraph, node: "BaseNode", description: str = "Delete Node"):
        super().__init__(description)
        self.graph = graph
        self.node = node
        self._prev_display_id: Optional[str] = graph.display_node_id
        self.incoming = list(self.graph.get_incoming_connections(node.id))
        self.outgoing = list(self.graph.get_outgoing_connections(node.id))
        self._socket_orders: dict[Tuple[str, str], List[NodeConnection]] = {}
        for c in self.outgoing:
            key = (c.target_node_id, c.target_input)
            if key not in self._socket_orders:
                self._socket_orders[key] = [
                    conn for conn in self.graph.connections
                    if conn.target_node_id == c.target_node_id and conn.target_input == c.target_input
                ]

    def redo(self):
        self._prev_display_id = self.graph.display_node_id
        self.graph.remove_node(self.node.id)

    def undo(self):
        self.graph.add_node(self.node)
        for c in self.incoming:
            self.graph.connect(c.source_node_id, c.source_output, c.target_node_id, c.target_input)
        for c in self.outgoing:
            self.graph.connect(c.source_node_id, c.source_output, c.target_node_id, c.target_input)
        for (tgt_id, tgt_in), ordered in self._socket_orders.items():
            order_map = {
                (conn.source_node_id, conn.source_output, conn.target_node_id, conn.target_input): i
                for i, conn in enumerate(ordered)
            }
            matching = [
                conn for conn in self.graph.connections
                if conn.target_node_id == tgt_id and conn.target_input == tgt_in
            ]
            if len(matching) > 1:
                matching.sort(
                    key=lambda conn: order_map.get(
                        (conn.source_node_id, conn.source_output, conn.target_node_id, conn.target_input),
                        len(ordered),
                    )
                )
                others = [
                    conn for conn in self.graph.connections
                    if not (conn.target_node_id == tgt_id and conn.target_input == tgt_in)
                ]
                self.graph.connections = others + matching
                self.graph._mark_node_and_downstream_dirty(tgt_id)
        if self._prev_display_id and self._prev_display_id in self.graph.nodes:
            self.graph.set_display_node(self._prev_display_id)


class DeleteNodesCommand(QUndoCommand):
    """Safely deletes and restores multiple nodes along with all interconnected and external wires."""
    def __init__(self, graph: NodeGraph, nodes: List["BaseNode"], description: str = "Delete Selection"):
        super().__init__(description)
        self.graph = graph
        self.nodes = list(nodes)
        self._prev_display_id: Optional[str] = graph.display_node_id
        node_ids = {n.id for n in self.nodes}
        self.connections = [
            c for c in self.graph.connections
            if c.source_node_id in node_ids or c.target_node_id in node_ids
        ]
        self._socket_orders: dict[Tuple[str, str], List[NodeConnection]] = {}
        for c in self.connections:
            key = (c.target_node_id, c.target_input)
            if key not in self._socket_orders:
                self._socket_orders[key] = [
                    conn for conn in self.graph.connections
                    if conn.target_node_id == c.target_node_id and conn.target_input == c.target_input
                ]

    def redo(self):
        self._prev_display_id = self.graph.display_node_id
        self.graph.remove_nodes([n.id for n in self.nodes])

    def undo(self):
        for node in self.nodes:
            self.graph.add_node(node)
        for c in self.connections:
            self.graph.connect(c.source_node_id, c.source_output, c.target_node_id, c.target_input)
        for (tgt_id, tgt_in), ordered in self._socket_orders.items():
            order_map = {
                (conn.source_node_id, conn.source_output, conn.target_node_id, conn.target_input): i
                for i, conn in enumerate(ordered)
            }
            matching = [
                conn for conn in self.graph.connections
                if conn.target_node_id == tgt_id and conn.target_input == tgt_in
            ]
            if len(matching) > 1:
                matching.sort(
                    key=lambda conn: order_map.get(
                        (conn.source_node_id, conn.source_output, conn.target_node_id, conn.target_input),
                        len(ordered),
                    )
                )
                others = [
                    conn for conn in self.graph.connections
                    if not (conn.target_node_id == tgt_id and conn.target_input == tgt_in)
                ]
                self.graph.connections = others + matching
                self.graph._mark_node_and_downstream_dirty(tgt_id)
        if self._prev_display_id and self._prev_display_id in self.graph.nodes:
            self.graph.set_display_node(self._prev_display_id)


class SetNodesBypassCommand(QUndoCommand):
    """Toggles bypass state uniformly across one or more selected nodes."""
    def __init__(self, graph: NodeGraph, nodes: List["BaseNode"], target_state: bool, description: str = "Toggle Bypass"):
        super().__init__(description)
        self.graph = graph
        self.nodes = list(nodes)
        self.target_state = bool(target_state)
        self._old_states = {n.id: bool(n.bypass_flag) for n in self.nodes}

    def _apply_states(self, use_new: bool):
        for n in self.nodes:
            state = self.target_state if use_new else self._old_states.get(n.id, False)
            n.bypass_flag = state
            if self.graph is not None:
                self.graph._mark_node_and_downstream_dirty(n.id)
            else:
                n.mark_dirty()
        if self.graph is not None:
            self.graph._notify_dirty()

    def redo(self):
        self._apply_states(True)

    def undo(self):
        self._apply_states(False)


class ConnectCommand(QUndoCommand):
    def __init__(
        self,
        graph: NodeGraph,
        source_id: str,
        source_output: str,
        target_id: str,
        target_input: str,
        description: str = "Connect",
    ):
        super().__init__(description)
        self.graph = graph
        self.source_id = source_id
        self.source_output = source_output
        self.target_id = target_id
        self.target_input = target_input
        self._connection: Optional[NodeConnection] = None
        self._displaced: List[NodeConnection] = []

    def redo(self):
        self._displaced = []
        dst_node = self.graph.get_node(self.target_id)
        if dst_node is not None:
            target_socket = next((s for s in dst_node.inputs if s.name == self.target_input), None)
            if target_socket is not None and not target_socket.multi_input:
                self._displaced = [
                    c for c in self.graph.connections
                    if c.target_node_id == self.target_id and c.target_input == self.target_input
                ]
        if self.graph.connect(self.source_id, self.source_output, self.target_id, self.target_input):
            self._connection = NodeConnection(self.source_id, self.source_output, self.target_id, self.target_input)
        else:
            self._connection = None
            self._displaced = []

    def undo(self):
        if self._connection:
            self.graph.disconnect(self._connection)
            for old in self._displaced:
                self.graph.connect(
                    old.source_node_id,
                    old.source_output,
                    old.target_node_id,
                    old.target_input,
                )


class DisconnectCommand(QUndoCommand):
    def __init__(self, graph: NodeGraph, connection: NodeConnection, description: str = "Disconnect"):
        super().__init__(description)
        self.graph = graph
        self.connection = connection
        self._conn_index: Optional[int] = None

    def redo(self):
        try:
            self._conn_index = self.graph.connections.index(self.connection)
        except ValueError:
            self._conn_index = None
        self.graph.disconnect(self.connection)

    def undo(self):
        self.graph.connect(
            self.connection.source_node_id,
            self.connection.source_output,
            self.connection.target_node_id,
            self.connection.target_input,
            insert_index=self._conn_index,
        )


class SetParameterCommand(QUndoCommand):
    def __init__(
        self,
        node_or_param: Any,
        param_name_or_old_val: Any,
        old_val_or_new_val: Any = None,
        new_val: Any = None,
        main_window: Optional[Any] = None,
        description: str = "Edit Parameter",
    ):
        if isinstance(node_or_param, Parameter):
            self.parameter = node_or_param
            self.node = getattr(node_or_param, "node", None)
            self.param_name = node_or_param.name
            self.old_val = param_name_or_old_val
            self.new_val = old_val_or_new_val
            self.main_window = main_window or (new_val if hasattr(new_val, "_cook_graph") else None)
        else:
            self.node = node_or_param
            self.param_name = str(param_name_or_old_val)
            self.old_val = old_val_or_new_val
            self.new_val = new_val
            self.main_window = main_window
            self.parameter = self.node.parameters.get(self.param_name) if self.node else None

        super().__init__(f"{description}: {self.param_name}")
        self._initial_redo = True

    def _apply(self, val, is_initial_push: bool = False):
        if self.main_window is not None:
            self.main_window._undo_cmd_handled_cook = True
        if self.main_window and hasattr(self.main_window, "graph") and self.node and self.param_name in self.node.parameters:
            self.node.parameters[self.param_name].set_value_silent(val)
            self.main_window.graph._mark_node_and_downstream_dirty(self.node.id)
            if (
                hasattr(self.node, "is_transform_only_param")
                and self.node.is_transform_only_param(self.param_name)
                and hasattr(self.main_window, "_pending_transform_only_cook")
            ):
                self.main_window._pending_transform_only_cook = True
            if self.main_window.graph.on_graph_dirty:
                self.main_window.graph._notify_dirty()
            elif hasattr(self.main_window, "_cook_graph"):
                self.main_window._cook_graph()
            if hasattr(self.main_window, "_refresh_ui_after_undo"):
                self.main_window._refresh_ui_after_undo(self.node, skip_param_panel=is_initial_push)
            return

        if self.node and self.param_name in self.node.parameters:
            self.node.set_param_value(self.param_name, val, mark_dirty=True)
        elif self.parameter:
            self.parameter.value = val

        if self.main_window:
            if hasattr(self.main_window, "_cook_graph"):
                self.main_window._cook_graph()
            if hasattr(self.main_window, "_refresh_ui_after_undo"):
                self.main_window._refresh_ui_after_undo(self.node, skip_param_panel=is_initial_push)

    def redo(self):
        is_init = self._initial_redo
        self._initial_redo = False
        self._apply(self.new_val, is_initial_push=is_init)

    def undo(self):
        self._apply(self.old_val, is_initial_push=False)


class TransformNodeCommand(QUndoCommand):
    """Undoable transform operation from viewport gizmo or parameter interaction."""

    def __init__(
        self,
        node: "BaseNode",
        old_transform: Tuple[Any, Any, Any],
        new_transform: Tuple[Any, Any, Any],
        main_window: Optional[Any] = None,
        description: str = "Transform Prim",
    ):
        super().__init__(description)
        self.node = node
        self.old_pos, self.old_rot, self.old_scale = old_transform
        self.new_pos, self.new_rot, self.new_scale = new_transform
        self.main_window = main_window
        self._initial_redo = True

    def _apply(self, pos, rot, scale, is_initial_push: bool = False):
        if self.main_window is not None:
            self.main_window._undo_cmd_handled_cook = True
        self.node.apply_transform_values(pos, rot, scale, mark_dirty=True)

        if self.main_window:
            if hasattr(self.main_window, "graph"):
                self.main_window.graph._mark_node_and_downstream_dirty(self.node.id)
            if hasattr(self.main_window, "_cook_graph"):
                self.main_window._cook_graph()
            if hasattr(self.main_window, "_refresh_ui_after_undo"):
                self.main_window._refresh_ui_after_undo(self.node, skip_param_panel=is_initial_push)

    def redo(self):
        is_init = self._initial_redo
        self._initial_redo = False
        self._apply(self.new_pos, self.new_rot, self.new_scale, is_initial_push=is_init)

    def undo(self):
        self._apply(self.old_pos, self.old_rot, self.old_scale, is_initial_push=False)


class MoveNodesCommand(QUndoCommand):
    def __init__(
        self,
        nodes_positions: List[Tuple["BaseNode", Tuple[float, float], Tuple[float, float]]],
        scene: Optional[Any] = None,
    ):
        super().__init__("Move Nodes")
        self.items = nodes_positions
        self.scene = scene

    def redo(self):
        for node, _, new_pos in self.items:
            node.pos_x, node.pos_y = new_pos
            if self.scene:
                for item in self.scene.items():
                    if hasattr(item, "node") and item.node == node:
                        item._suppress_snap = True
                        try:
                            item.setPos(new_pos[0], new_pos[1])
                        finally:
                            item._suppress_snap = False
                        break

    def undo(self):
        for node, old_pos, _ in self.items:
            node.pos_x, node.pos_y = old_pos
            if self.scene:
                for item in self.scene.items():
                    if hasattr(item, "node") and item.node == node:
                        item._suppress_snap = True
                        try:
                            item.setPos(old_pos[0], old_pos[1])
                        finally:
                            item._suppress_snap = False
                        break


class RenameNodeCommand(QUndoCommand):
    """Undo/redo command for renaming a LOP BaseNode, MaterialBuilder, or ShaderNodeInstance."""

    def __init__(
        self,
        node: Any,
        old_name: str,
        new_name: str,
        graph: Optional[NodeGraph] = None,
        panel: Optional[Any] = None,
        scene: Optional[Any] = None,
        library_node: Optional[Any] = None,
        mtlx_scene: Optional[Any] = None,
        mtlx_panel: Optional[Any] = None,
    ):
        super().__init__(f"Rename {old_name} -> {new_name}")
        self.node = node
        self.old_name = old_name
        self.new_name = new_name
        self.graph = graph
        self.panel = panel
        self.scene = scene
        self.library_node = library_node
        self.mtlx_scene = mtlx_scene
        self.mtlx_panel = mtlx_panel

    def _resolve_live_target(self) -> Any:
        if self.library_node is None:
            return self.node
        net = getattr(self.library_node, "material_network", None)
        nid = getattr(self.node, "id", None)
        if net is None or not nid:
            return self.node
        if nid in net.builders:
            return net.builders[nid]
        for b in net.builders.values():
            if nid in b.nodes:
                return b.nodes[nid]
        return self.node

    def _apply_name(self, target_name: str, prev_name: str):
        live_node = self._resolve_live_target()
        live_node.name = target_name
        if live_node is not self.node:
            self.node.name = target_name
        if self.library_node is not None and hasattr(self.library_node, "mark_dirty"):
            self.library_node.mark_dirty()

        if self.panel is not None:
            try:
                import shiboken6
                panel_valid = shiboken6.isValid(self.panel)
            except Exception:
                panel_valid = True
            if panel_valid:
                cur = getattr(self.panel, "current_node", None)
                if (cur is live_node or cur is self.node or (cur is not None and getattr(cur, "id", None) == getattr(live_node, "id", object()))) and hasattr(self.panel, "name_edit"):
                    self.panel.name_edit.blockSignals(True)
                    self.panel.name_edit.setText(target_name)
                    self.panel.name_edit.blockSignals(False)
                if hasattr(self.panel, "node_renamed"):
                    self.panel.node_renamed.emit(prev_name, target_name)

        if self.mtlx_scene is not None:
            try:
                import shiboken6
                if shiboken6.isValid(self.mtlx_scene):
                    nid = getattr(self.node, "id", None)
                    it = (
                        getattr(self.mtlx_scene, "builder_items", {}).get(nid)
                        or getattr(self.mtlx_scene, "shader_items", {}).get(nid)
                    )
                    if it is not None and shiboken6.isValid(it):
                        ti = getattr(it, "title_item", None)
                        if ti is not None and shiboken6.isValid(ti):
                            ti.setPlainText(target_name)
                            ti._orig = target_name
                        it.update()
            except Exception as _exc:
                _LOGGER.debug("RenameNodeCommand MaterialNetwork title sync skipped: %s", _exc)

        if self.mtlx_panel is not None:
            try:
                import shiboken6
                if shiboken6.isValid(self.mtlx_panel) and hasattr(self.mtlx_panel, "_update_header"):
                    self.mtlx_panel._update_header()
            except Exception as _exc:
                _LOGGER.debug("RenameNodeCommand MaterialNetwork header sync skipped: %s", _exc)

        if self.scene is not None:
            for item in self.scene.items():
                if hasattr(item, "node") and item.node is self.node:
                    if hasattr(item, "name_edit"):
                        item.name_edit.blockSignals(True)
                        item.name_edit.setText(target_name)
                        item.name_edit._initial_name = target_name
                        item.name_edit.blockSignals(False)
                    item.update()
                    break

    def redo(self):
        self._apply_name(self.new_name, self.old_name)

    def undo(self):
        self._apply_name(self.old_name, self.new_name)


class TransformCameraNodeCommand(QUndoCommand):
    """Undo/redo command for locked-camera viewport navigation."""

    def __init__(
        self,
        node: "BaseNode",
        old_t: Tuple[float, float, float],
        old_r: Tuple[float, float, float],
        new_t: Tuple[float, float, float],
        new_r: Tuple[float, float, float],
        on_applied: Optional[Any] = None,
    ):
        super().__init__(f"Navigate Camera {node.name}")
        self.node = node
        self.old_t = tuple(float(v) for v in old_t)
        self.old_r = tuple(float(v) for v in old_r)
        self.new_t = tuple(float(v) for v in new_t)
        self.new_r = tuple(float(v) for v in new_r)
        self.on_applied = on_applied

    def _apply(self, t_val: Tuple[float, float, float], r_val: Tuple[float, float, float]):
        if "translate" in self.node.parameters:
            self.node.set_param_value("translate", t_val)
        elif "position" in self.node.parameters:
            self.node.set_param_value("position", t_val)
        if "rotate" in self.node.parameters:
            self.node.set_param_value("rotate", r_val)
        elif "rotation" in self.node.parameters:
            self.node.set_param_value("rotation", r_val)
        if callable(self.on_applied):
            self.on_applied(self.node, t_val, r_val)

    def redo(self):
        self._apply(self.new_t, self.new_r)

    def undo(self):
        self._apply(self.old_t, self.old_r)


class SetDisplayFlagCommand(QUndoCommand):
    def __init__(self, graph: NodeGraph, old_node_id: Optional[str], new_node_id: Optional[str]):
        super().__init__("Set Display Flag")
        self.graph = graph
        self.old_node_id = old_node_id
        self.new_node_id = new_node_id

    def redo(self):
        self.graph.set_display_node(self.new_node_id)

    def undo(self):
        self.graph.set_display_node(self.old_node_id)


class SelectNodesCommand(QUndoCommand):
    """Undo/redo command for Node Editor node selection and deselection changes."""

    def __init__(
        self,
        node_view: Any,
        old_selected_ids: Set[str],
        new_selected_ids: Set[str],
        old_order: List[str],
        new_order: List[str],
    ):
        super().__init__("Change Node Selection")
        self.node_view = node_view
        self.old_ids = set(old_selected_ids)
        self.new_ids = set(new_selected_ids)
        self.old_order = list(old_order)
        self.new_order = list(new_order)

    def redo(self):
        self._apply_selection(self.new_ids, self.new_order)

    def undo(self):
        self._apply_selection(self.old_ids, self.old_order)

    def _apply_selection(self, target_ids: Set[str], target_order: List[str]):
        if not self.node_view or not getattr(self.node_view, "node_scene", None):
            return
        self.node_view._is_applying_undo_selection = True
        try:
            scene = self.node_view.node_scene
            scene.blockSignals(True)
            for nid, item in scene.node_items.items():
                item.setSelected(nid in target_ids)
            scene.blockSignals(False)

            self.node_view._selection_order = [nid for nid in target_order if nid in target_ids]
            self.node_view._update_node_selection_ui()
            self.node_view.viewport().update()
        finally:
            self.node_view._is_applying_undo_selection = False


class SetMaterialParameterCommand(QUndoCommand):
    """Undo/Redo command for MaterialBuilder and ShaderNodeInstance parameters."""

    def __init__(
        self,
        node: Any,
        param_name: str,
        old_val: Any,
        new_val: Any,
        library_node: Any = None,
        mtlx_scene: Any = None,
        main_window: Any = None,
        description: str = "Edit Material Parameter",
    ):
        super().__init__(f"{description}: {param_name}")
        self.node = node
        self.param_name = str(param_name)
        self.old_val = old_val
        self.new_val = new_val
        self.library_node = library_node
        self.mtlx_scene = mtlx_scene
        self.main_window = main_window
        self._initial_redo = True

    def _apply(self, val: Any, is_initial_push: bool = False):
        if self.node is not None and hasattr(self.node, "set_param_value"):
            self.node.set_param_value(self.param_name, val, mark_dirty=True)
        if self.library_node is not None:
            self.library_node.mark_dirty()
            if self.main_window is not None and hasattr(self.main_window, "graph"):
                self.main_window.graph._mark_node_and_downstream_dirty(self.library_node.id)
        if self.mtlx_scene is not None:
            try:
                import shiboken6
                if shiboken6.isValid(self.mtlx_scene):
                    self.mtlx_scene.graph_modified.emit()
            except Exception as _exc:
                _LOGGER.debug("Shader param undo signal emit skipped: %s", _exc)
        if self.main_window is not None:
            self.main_window._undo_cmd_handled_cook = True
            if hasattr(self.main_window, "_cook_graph"):
                self.main_window._cook_graph()
            if hasattr(self.main_window, "_refresh_ui_after_undo"):
                self.main_window._refresh_ui_after_undo(None, skip_param_panel=is_initial_push)

    def redo(self):
        is_init = self._initial_redo
        self._initial_redo = False
        self._apply(self.new_val, is_initial_push=is_init)

    def undo(self):
        self._apply(self.old_val, is_initial_push=False)


class ReorderMultiInputCommand(QUndoCommand):
    """Undo/Redo command preserving connection list reordering on Merge/Reference multi_inputs."""

    def __init__(
        self,
        graph: NodeGraph,
        node: Any,
        target_input: str,
        old_ordered_sources: List[str],
        new_ordered_sources: List[str],
        main_window: Any = None,
    ):
        super().__init__("Reorder Multi-Input Overrides")
        self.graph = graph
        self.node = node
        self.target_input = str(target_input)
        self.old_order = list(old_ordered_sources)
        self.new_order = list(new_ordered_sources)
        self.main_window = main_window

    def _apply(self, ordered_sources: List[str]):
        if self.graph is None or self.node is None or not ordered_sources:
            return
        rank = {sid: idx for idx, sid in enumerate(ordered_sources)}
        mi_conns = [
            c for c in self.graph.connections
            if c.target_node_id == self.node.id and c.target_input == self.target_input
        ]
        if len(mi_conns) > 1:
            mi_conns_sorted = sorted(mi_conns, key=lambda c: rank.get(c.source_node_id, 9999))
            it = iter(mi_conns_sorted)
            self.graph.connections = [
                next(it) if (c.target_node_id == self.node.id and c.target_input == self.target_input) else c
                for c in self.graph.connections
            ]
        self.node.mark_dirty()
        self.graph._mark_node_and_downstream_dirty(self.node.id)
        if self.main_window is not None:
            self.main_window._undo_cmd_handled_cook = True
            sc = getattr(self.main_window, "shared_node_scene", None)
            if sc is not None:
                for ci in getattr(sc, "connection_items", []):
                    if ci.connection and ci.connection.target_node_id == self.node.id:
                        ci.update_path()
            if hasattr(self.main_window, "_cook_graph"):
                self.main_window._cook_graph()
            if hasattr(self.main_window, "_refresh_ui_after_undo"):
                self.main_window._refresh_ui_after_undo(self.node)

    def redo(self):
        self._apply(self.new_order)

    def undo(self):
        self._apply(self.old_order)

