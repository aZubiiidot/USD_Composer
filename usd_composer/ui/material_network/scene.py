"""
QGraphicsScene managing Builder-level and Dive-in Shader-level Material Networks,
with magnetic port snapping, node alignment snapping, wire rewiring, and drop-on-wire insertion.
"""

from __future__ import annotations

from contextlib import contextmanager
import copy
import math
from typing import Any, Dict, List, Optional, Tuple

import shiboken6
from PySide6.QtCore import QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QUndoCommand, QUndoStack
from PySide6.QtWidgets import QGraphicsScene, QGraphicsSceneMouseEvent

from usd_composer.core.material_network import (
    MaterialBuilder,
    MaterialNetworkGraph,
    ShaderNodeInstance,
)
from usd_composer.ui.material_network.node_item import MaterialBuilderItem, MaterialShaderNodeItem
from usd_composer.ui.material_network.port_item import MaterialPortItem, are_port_types_compatible
from usd_composer.ui.material_network.tab_menu import PortPickerPopup
from usd_composer.ui.material_network.wire_item import MaterialWireItem


class MaterialNetworkSnapshotCommand(QUndoCommand):
    """Atomic Undo/Redo command for any MaterialNetworkGraph edit."""

    def __init__(
        self,
        scene: "MaterialNetworkScene",
        library_node,
        before_state: Dict[str, Any],
        after_state: Dict[str, Any],
        description: str,
    ) -> None:
        super().__init__(description)
        self._scene = scene
        self._lib = library_node
        self._before = copy.deepcopy(before_state)
        self._after = copy.deepcopy(after_state)
        self._first_redo = True

    def _apply(self, state: Dict[str, Any]) -> None:
        if self._lib is None:
            return
        self._lib.material_network = MaterialNetworkGraph.from_dict(copy.deepcopy(state))
        self._lib.mark_dirty()
        if self._scene is not None and self._scene.library_node is self._lib:
            if (
                self._scene.active_builder_id
                and self._scene.active_builder_id not in self._lib.material_network.builders
            ):
                self._scene.active_builder_id = None
            self._scene.rebuild(preserve_selection=True)
            self._scene.graph_modified.emit()
            for v in (self._scene.views() or []):
                win = v.window()
                ws = getattr(win, "workspace", None) if win is not None else None
                if ws is not None and hasattr(ws, "get_instances_by_type"):
                    for p_inst in ws.get_instances_by_type("parameters"):
                        pw = getattr(p_inst, "widget", None)
                        if pw is not None and shiboken6.isValid(pw) and getattr(pw, "current_node", None) is not None:
                            cur_id = getattr(pw.current_node, "id", None)
                            if cur_id in self._lib.material_network.builders:
                                pw.set_node(self._lib.material_network.builders[cur_id])
                            else:
                                for nb in self._lib.material_network.builders.values():
                                    if cur_id in nb.nodes:
                                        pw.set_node(nb.nodes[cur_id])
                                        break

    def undo(self) -> None:
        self._apply(self._before)

    def redo(self) -> None:
        if self._first_redo:
            self._first_redo = False
            return
        self._apply(self._after)


class MaterialNetworkScene(QGraphicsScene):
    """Two-level interactive scene: Builder overview and left-to-right Shader graph."""

    SNAP_PORT_RADIUS = 28.0
    DROP_ON_WIRE_RADIUS = 44.0
    ALIGN_SNAP_THRESHOLD = 12.0

    # Shared clipboard across MaterialNetworkScene instances
    _CLIPBOARD: Optional[Dict[str, Any]] = None

    selection_changed = Signal(object)  # MaterialBuilder | ShaderNodeInstance | None
    dive_requested = Signal(str)        # builder_id
    jump_up_requested = Signal()
    graph_modified = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setSceneRect(-10000.0, -10000.0, 20000.0, 20000.0)
        self.library_node = None
        self.active_builder_id: Optional[str] = None
        self.undo_stack: Optional[QUndoStack] = None
        self._drag_before_state: Optional[Dict[str, Any]] = None
        self._alt_drag_before_state: Optional[Dict[str, Any]] = None

        self.builder_items: Dict[str, MaterialBuilderItem] = {}
        self.shader_items: Dict[str, MaterialShaderNodeItem] = {}
        self.wire_items: List[MaterialWireItem] = []

        # Interactive wire drag & magnetic snap
        self._temp_wire: Optional[MaterialWireItem] = None
        self._drag_src_port: Optional[MaterialPortItem] = None
        self._snap_candidate_port: Optional[MaterialPortItem] = None
        self._port_picker: Optional[PortPickerPopup] = None

        # Existing wire rewire state
        self._active_rewire_wire: Optional[MaterialWireItem] = None
        self._rewire_target_port: Optional[MaterialPortItem] = None
        self._rewire_insert_node: Optional[MaterialShaderNodeItem] = None

        # Drop-on-wire state (moving a node over an existing wire)
        self._moving_shader_item: Optional[MaterialShaderNodeItem] = None
        self._active_drop_wire: Optional[MaterialWireItem] = None
        self._drop_candidate_node: Optional[MaterialShaderNodeItem] = None
        self._preview_wires: List[MaterialWireItem] = []

        # Deferred rebuild & coalescing guards (prevents C++ UAF if Qt clear/rebuild fires during focusOut/keyPress)
        self._defer_rebuild_depth: int = 0
        self._rebuild_pending: bool = False
        self._pending_preserve_selection: bool = False
        self._pending_selected_ids: Optional[List[str]] = None

        self.selectionChanged.connect(self._on_qt_selection_changed)

    @contextmanager
    def defer_rebuild(self):
        self._defer_rebuild_depth += 1
        try:
            yield
        finally:
            self._defer_rebuild_depth = max(0, self._defer_rebuild_depth - 1)

    def _capture_selected_ids(self) -> List[str]:
        sel_ids: List[str] = []
        if not shiboken6.isValid(self):
            return sel_ids
        for it in self.selectedItems():
            if not shiboken6.isValid(it):
                continue
            if isinstance(it, MaterialBuilderItem):
                sel_ids.append(it.builder.id)
            elif isinstance(it, MaterialShaderNodeItem):
                sel_ids.append(it.shader_node.id)
        return sel_ids

    def schedule_rebuild(self, preserve_selection: bool = True) -> None:
        if not shiboken6.isValid(self):
            return
        if preserve_selection and self._pending_selected_ids is None:
            self._pending_selected_ids = self._capture_selected_ids()
        self._pending_preserve_selection = self._pending_preserve_selection or preserve_selection
        if not self._rebuild_pending:
            self._rebuild_pending = True
            QTimer.singleShot(0, self._flush_pending_rebuild)

    def _flush_pending_rebuild(self) -> None:
        if not shiboken6.isValid(self) or not self._rebuild_pending:
            return
        if self._defer_rebuild_depth > 0:
            QTimer.singleShot(0, self._flush_pending_rebuild)
            return
        self._rebuild_pending = False
        preserve = self._pending_preserve_selection
        sel_ids = self._pending_selected_ids
        self._pending_preserve_selection = False
        self._pending_selected_ids = None
        self.rebuild(preserve_selection=preserve, _restore_ids=sel_ids)

    def set_context(self, library_node, active_builder_id: Optional[str] = None) -> None:
        same_ctx = (
            library_node is self.library_node
            and active_builder_id == self.active_builder_id
        )
        self.library_node = library_node
        if active_builder_id and library_node is not None:
            if active_builder_id not in library_node.material_network.builders:
                active_builder_id = None
                same_ctx = False
        self.active_builder_id = active_builder_id
        if self._defer_rebuild_depth > 0:
            self.schedule_rebuild(preserve_selection=same_ctx)
        else:
            self.rebuild(preserve_selection=same_ctx)

    def get_active_builder(self) -> Optional[MaterialBuilder]:
        if self.library_node is None or not self.active_builder_id:
            return None
        return self.library_node.material_network.builders.get(self.active_builder_id)

    def _mat_prefix(self) -> str:
        if self.library_node is None:
            return "/World/materials"
        return str(self.library_node.get_param_value("mat_prefix", "/World/materials") or "/World/materials")

    def rebuild(
        self,
        preserve_selection: bool = False,
        _restore_ids: Optional[List[str]] = None,
    ) -> None:
        if not shiboken6.isValid(self):
            return
        if self._defer_rebuild_depth > 0:
            self.schedule_rebuild(preserve_selection=preserve_selection)
            return

        self._rebuild_pending = False
        restore_ids = _restore_ids if _restore_ids is not None else (
            self._capture_selected_ids() if preserve_selection else []
        )
        self._pending_preserve_selection = False
        self._pending_selected_ids = None

        self.blockSignals(True)
        try:
            self.clear_drop_preview()
            self.clear()
            self.builder_items.clear()
            self.shader_items.clear()
            self.wire_items.clear()
            self._temp_wire = None
            self._drag_src_port = None
            self._snap_candidate_port = None
            self._active_rewire_wire = None
            self._moving_shader_item = None

            if self.library_node is None:
                return

            net = self.library_node.material_network
            if self.active_builder_id is None:
                prefix = self._mat_prefix()
                for bid, builder in net.builders.items():
                    item = MaterialBuilderItem(builder, mat_prefix=prefix)
                    self.addItem(item)
                    self.builder_items[bid] = item
                for bid in restore_ids:
                    it = self.builder_items.get(bid)
                    if it is not None and shiboken6.isValid(it):
                        it.setSelected(True)
            else:
                builder = net.builders.get(self.active_builder_id)
                if builder is None:
                    self.active_builder_id = None
                    return
                for nid, snode in builder.nodes.items():
                    conn_ins = {c.target_port for c in builder.connections if c.target_node_id == nid}
                    sitem = MaterialShaderNodeItem(snode, connected_input_names=conn_ins)
                    self.addItem(sitem)
                    self.shader_items[nid] = sitem
                for conn in builder.connections:
                    self._add_wire_item(conn)
                for nid in restore_ids:
                    it = self.shader_items.get(nid)
                    if it is not None and shiboken6.isValid(it):
                        it.setSelected(True)
        finally:
            self.blockSignals(False)
        self._on_qt_selection_changed()

    def _add_wire_item(self, conn) -> Optional[MaterialWireItem]:
        src_item = self.shader_items.get(conn.source_node_id)
        dst_item = self.shader_items.get(conn.target_node_id)
        if not src_item or not dst_item:
            return None
        sp = src_item.output_ports.get(conn.source_port)
        dp = dst_item.input_ports.get(conn.target_port)
        if sp is None or dp is None:
            return None
        w = MaterialWireItem(conn_id=conn.id, source_port=sp, target_port=dp, data_type=sp.data_type)
        self.addItem(w)
        self.wire_items.append(w)
        return w

    def refresh_node_ports(self, node_id: str) -> None:
        builder = self.get_active_builder()
        sitem = self.shader_items.get(node_id)
        if not builder or not sitem:
            return
        conn_ins = {c.target_port for c in builder.connections if c.target_node_id == node_id}
        sitem.rebuild_ports(conn_ins)
        self._rebuild_wires()

    def _rebuild_wires(self) -> None:
        for w in self.wire_items:
            if w.scene() is self:
                self.removeItem(w)
        self.wire_items.clear()
        builder = self.get_active_builder()
        if builder is None:
            return
        for conn in builder.connections:
            self._add_wire_item(conn)

    def update_wires_for_node(self, node_id: str) -> None:
        for w in self.wire_items:
            if w.source_port and w.source_port.node_id == node_id:
                w.update_path()
            elif w.target_port and w.target_port.node_id == node_id:
                w.update_path()
        for pw in self._preview_wires:
            pw.update_path()

    def _on_qt_selection_changed(self) -> None:
        selected = self.selectedItems()
        for it in selected:
            if isinstance(it, MaterialBuilderItem):
                self.selection_changed.emit(it.builder)
                return
            if isinstance(it, MaterialShaderNodeItem):
                self.selection_changed.emit(it.shader_node)
                return
        self.selection_changed.emit(None)

    def request_dive(self, builder_id: str) -> None:
        self.dive_requested.emit(builder_id)

    def sync_diagnostics(self) -> None:
        """Refreshes diagnostic tooltips and repaint badges on all Builder and Shader items."""
        for it in self.builder_items.values():
            if shiboken6.isValid(it):
                if hasattr(it, "sync_diagnostic_tooltip"):
                    it.sync_diagnostic_tooltip()
                it.update()
        for it in self.shader_items.values():
            if shiboken6.isValid(it):
                if hasattr(it, "sync_diagnostic_tooltip"):
                    it.sync_diagnostic_tooltip()
                it.update()

    def _snapshot_state(self) -> Optional[Dict[str, Any]]:
        if self.library_node is None:
            return None
        return self.library_node.material_network.to_dict()

    def _push_undo(self, before_state: Optional[Dict[str, Any]], description: str) -> None:
        if self.undo_stack is None or self.library_node is None or before_state is None:
            return
        after_state = self.library_node.material_network.to_dict()
        if after_state != before_state:
            self.undo_stack.push(
                MaterialNetworkSnapshotCommand(self, self.library_node, before_state, after_state, description)
            )

    def select_all(self) -> None:
        items = (
            list(self.builder_items.values())
            if self.active_builder_id is None
            else list(self.shader_items.values())
        )
        for it in items:
            it.setSelected(True)

    def copy_selected(self) -> bool:
        """Copies selected Builders OR selected ShaderNodes + their internal connections."""
        if self.library_node is None:
            return False
        if self.active_builder_id is None:
            sel_builders = [
                it.builder for it in self.selectedItems() if isinstance(it, MaterialBuilderItem)
            ]
            if not sel_builders:
                return False
            MaterialNetworkScene._CLIPBOARD = {
                "level": "builders",
                "builders": [b.to_dict() for b in sel_builders],
            }
            return True

        builder = self.get_active_builder()
        if builder is None:
            return False
        sel_nodes = [
            it.shader_node
            for it in self.selectedItems()
            if isinstance(it, MaterialShaderNodeItem) and not it.shader_node.is_output_node
        ]
        if not sel_nodes:
            return False
        sel_ids = {n.id for n in sel_nodes}
        internal_conns = [
            c.to_dict()
            for c in builder.connections
            if c.source_node_id in sel_ids and c.target_node_id in sel_ids
        ]
        MaterialNetworkScene._CLIPBOARD = {
            "level": "shaders",
            "kit": builder.builder_type,
            "nodes": [n.to_dict() for n in sel_nodes],
            "connections": internal_conns,
        }
        return True

    def paste_clipboard(self, target_pos: Optional[QPointF] = None, record_undo: bool = True) -> List[str]:
        """Pastes clipboard items (preserving internal wires) centered at `target_pos` (or offset)."""
        cb = MaterialNetworkScene._CLIPBOARD
        if not cb or self.library_node is None:
            return []
        before = self._snapshot_state() if record_undo else None

        if cb.get("level") == "builders" and self.active_builder_id is None:
            src_list = cb.get("builders") or []
            if not src_list:
                return []
            xs = [float(b.get("position", [0.0, 0.0])[0]) for b in src_list]
            ys = [float(b.get("position", [0.0, 0.0])[1]) for b in src_list]
            cx = sum(xs) / len(xs)
            cy = sum(ys) / len(ys)
            dx = (float(target_pos.x()) - cx) if target_pos is not None else 40.0
            dy = (float(target_pos.y()) - cy) if target_pos is not None else 40.0
            new_ids: List[str] = []
            for bdict in src_list:
                cloned = MaterialBuilder.from_dict(copy.deepcopy(bdict))
                import uuid as _uuid
                cloned.id = str(_uuid.uuid4())
                # Remap internal node/connection UUIDs to keep cloned builders independent
                id_map_b: Dict[str, str] = {}
                new_nodes: Dict[str, ShaderNodeInstance] = {}
                for old_nid, snode in cloned.nodes.items():
                    new_nid = str(_uuid.uuid4())
                    id_map_b[old_nid] = new_nid
                    snode.id = new_nid
                    new_nodes[new_nid] = snode
                cloned.nodes = new_nodes
                for conn in cloned.connections:
                    conn.id = str(_uuid.uuid4())
                    conn.source_node_id = id_map_b.get(conn.source_node_id, conn.source_node_id)
                    conn.target_node_id = id_map_b.get(conn.target_node_id, conn.target_node_id)
                cloned.name = self.library_node.material_network._unique_builder_name(cloned.name)
                cloned.position = (cloned.position[0] + dx, cloned.position[1] + dy)
                self.library_node.material_network.builders[cloned.id] = cloned
                new_ids.append(cloned.id)
            self.rebuild()
            self.clearSelection()
            for nid in new_ids:
                if nid in self.builder_items:
                    self.builder_items[nid].setSelected(True)
            if record_undo:
                self._push_undo(before, f"Paste {len(new_ids)} Builder(s)")
            self.graph_modified.emit()
            return new_ids

        if cb.get("level") == "shaders" and self.active_builder_id is not None:
            builder = self.get_active_builder()
            if builder is None or cb.get("kit") != builder.builder_type:
                return []
            src_nodes = cb.get("nodes") or []
            if not src_nodes:
                return []
            xs = [float(n.get("position", [0.0, 0.0])[0]) for n in src_nodes]
            ys = [float(n.get("position", [0.0, 0.0])[1]) for n in src_nodes]
            cx = sum(xs) / len(xs)
            cy = sum(ys) / len(ys)
            dx = (float(target_pos.x()) - cx) if target_pos is not None else 40.0
            dy = (float(target_pos.y()) - cy) if target_pos is not None else 40.0

            id_map: Dict[str, str] = {}
            new_ids = []
            for ndict in src_nodes:
                old_id = ndict.get("id", "")
                pos = ndict.get("position", [0.0, 0.0])
                inst = builder.add_node(
                    ndict.get("spec_id", ""),
                    name=ndict.get("name", "shader"),
                    position=(float(pos[0]) + dx, float(pos[1]) + dy),
                    signature=ndict.get("signature"),
                )
                if inst is None:
                    continue
                p_dict = ndict.get("params") if isinstance(ndict.get("params"), dict) else (ndict.get("parameters") or {})
                for pname, pval in p_dict.items():
                    if pname in inst.parameters:
                        inst.parameters[pname].set_value_silent(copy.deepcopy(pval))
                id_map[old_id] = inst.id
                new_ids.append(inst.id)

            for cdict in cb.get("connections") or []:
                ns = id_map.get(cdict.get("source_node_id", ""))
                nt = id_map.get(cdict.get("target_node_id", ""))
                if ns and nt:
                    builder.connect(ns, cdict.get("source_port", ""), nt, cdict.get("target_port", ""))

            if new_ids:
                self.rebuild()
                self.clearSelection()
                for nid in new_ids:
                    if nid in self.shader_items:
                        self.shader_items[nid].setSelected(True)
                if record_undo:
                    self._push_undo(before, f"Paste {len(new_ids)} Shader Node(s)")
                self.graph_modified.emit()
            return new_ids
        return []

    def clone_selected_in_place_for_alt_drag(self) -> List[str]:
        """Clones selected items at their exact positions (for Alt+Drag) without pushing undo yet."""
        self._alt_drag_before_state = self._snapshot_state()
        if not self.copy_selected():
            self._alt_drag_before_state = None
            return []
        cb = MaterialNetworkScene._CLIPBOARD
        if not cb:
            self._alt_drag_before_state = None
            return []
        items_list = cb.get("builders") if cb.get("level") == "builders" else cb.get("nodes")
        if not items_list:
            self._alt_drag_before_state = None
            return []
        xs = [float(d.get("position", [0.0, 0.0])[0]) for d in items_list]
        ys = [float(d.get("position", [0.0, 0.0])[1]) for d in items_list]
        center = QPointF(sum(xs) / len(xs), sum(ys) / len(ys))
        return self.paste_clipboard(target_pos=center, record_undo=False)

    def commit_alt_drag_undo(self) -> None:
        if self._alt_drag_before_state is not None:
            self._push_undo(self._alt_drag_before_state, "Alt+Drag Duplicate")
            self._alt_drag_before_state = None

    def create_builder_at(self, builder_type: str, scene_pos: QPointF) -> Optional[MaterialBuilder]:
        if self.library_node is None:
            return None
        before = self._snapshot_state()
        b = self.library_node.material_network.create_builder(
            builder_type, position=(float(scene_pos.x()), float(scene_pos.y())), with_starter_nodes=True
        )
        self.rebuild()
        if b.id in self.builder_items:
            self.clearSelection()
            self.builder_items[b.id].setSelected(True)
        self._push_undo(before, f"Create Builder {b.name}")
        self.graph_modified.emit()
        return b

    def create_shader_node_at(self, spec_id: str, scene_pos: QPointF) -> Optional[ShaderNodeInstance]:
        builder = self.get_active_builder()
        if builder is None:
            return None
        before = self._snapshot_state()
        inst = builder.add_node(spec_id, position=(float(scene_pos.x()), float(scene_pos.y())))
        if inst is None:
            return None
        self.rebuild()
        if inst.id in self.shader_items:
            self.clearSelection()
            sitem = self.shader_items[inst.id]
            sitem.setSelected(True)
            # Also check if spawned directly on top of an existing wire -> auto-insert!
            center = sitem.pos() + QPointF(sitem.WIDTH * 0.5, sitem._height * 0.5)
            self.update_drop_on_wire_preview(sitem, center)
            if self._active_drop_wire is not None:
                self.commit_drop_on_wire(record_undo=False)
        self._push_undo(before, f"Create Shader {inst.name}")
        self.graph_modified.emit()
        return inst

    def rename_builder(self, builder_id: str, new_name: str) -> str:
        if self.library_node is None:
            return new_name
        b_cur = self.library_node.material_network.builders.get(builder_id)
        if b_cur is None:
            return new_name
        clean_req = (new_name or "").strip()
        if not clean_req or clean_req == b_cur.name:
            return b_cur.name
        with self.defer_rebuild():
            old_name = b_cur.name
            final_name = self.library_node.material_network.rename_builder(builder_id, clean_req)
            if final_name != old_name:
                if self.undo_stack is not None:
                    from usd_composer.core.undo import RenameNodeCommand
                    cmd = RenameNodeCommand(
                        b_cur,
                        old_name,
                        final_name,
                        library_node=self.library_node,
                        mtlx_scene=self,
                    )
                    self.undo_stack.push(cmd)
                self.graph_modified.emit()
        return final_name

    def rename_shader_node(self, node_id: str, new_name: str) -> str:
        builder = self.get_active_builder()
        if builder is None:
            return new_name
        n_cur = builder.nodes.get(node_id)
        if n_cur is None:
            return new_name
        clean_req = (new_name or "").strip()
        if not clean_req or clean_req == n_cur.name:
            return n_cur.name
        with self.defer_rebuild():
            old_name = n_cur.name
            final_name = builder.rename_node(node_id, clean_req)
            if final_name != old_name:
                if self.undo_stack is not None:
                    from usd_composer.core.undo import RenameNodeCommand
                    cmd = RenameNodeCommand(
                        n_cur,
                        old_name,
                        final_name,
                        library_node=self.library_node,
                        mtlx_scene=self,
                    )
                    self.undo_stack.push(cmd)
                self.graph_modified.emit()
        return final_name

    def delete_selected(self) -> None:
        if self.library_node is None:
            return
        before = self._snapshot_state()
        changed = False
        if self.active_builder_id is None:
            for it in list(self.selectedItems()):
                if isinstance(it, MaterialBuilderItem):
                    self.library_node.material_network.remove_builder(it.builder.id)
                    changed = True
        else:
            builder = self.get_active_builder()
            if builder is not None:
                for it in list(self.selectedItems()):
                    if isinstance(it, MaterialShaderNodeItem):
                        builder.remove_node(it.shader_node.id)
                        changed = True
                    elif isinstance(it, MaterialWireItem) and it.conn_id:
                        builder.disconnect(it.conn_id)
                        changed = True
        if changed:
            self.rebuild()
            self._push_undo(before, "Delete Material Selection")
            self.graph_modified.emit()

    def duplicate_selected(self) -> None:
        if self.copy_selected():
            self.paste_clipboard(target_pos=None, record_undo=True)

    def auto_layout_active(self) -> None:
        builder = self.get_active_builder()
        if builder is not None:
            before = self._snapshot_state()
            builder.auto_layout()
            self.rebuild()
            self._push_undo(before, "Auto-Layout Material Network")
            self.graph_modified.emit()

    # ------------------------------------------------------------------
    # Magnetic Alignment, Magnetic Port Snap, Drop-on-Wire & Rewiring
    # ------------------------------------------------------------------
    def _port_at(self, scene_pos: QPointF) -> Optional[MaterialPortItem]:
        for it in self.items(scene_pos):
            if isinstance(it, MaterialPortItem):
                return it
        return None

    def _shader_item_at(self, scene_pos: QPointF) -> Optional[MaterialShaderNodeItem]:
        for it in self.items(scene_pos):
            if isinstance(it, MaterialShaderNodeItem):
                return it
            if it.parentItem() and isinstance(it.parentItem(), MaterialShaderNodeItem):
                return it.parentItem()
        return None

    def _find_nearest_compatible_port(
        self,
        scene_pos: QPointF,
        src_port: MaterialPortItem,
        radius: float = SNAP_PORT_RADIUS,
    ) -> Optional[MaterialPortItem]:
        want_dir = "input" if src_port.direction == "output" else "output"
        best_port: Optional[MaterialPortItem] = None
        best_dist = radius
        for nid, sitem in self.shader_items.items():
            if nid == src_port.node_id:
                continue
            ports = sitem.input_ports if want_dir == "input" else sitem.output_ports
            for p in ports.values():
                if want_dir == "input":
                    ok = are_port_types_compatible(src_port.data_type, p.data_type)
                else:
                    ok = are_port_types_compatible(p.data_type, src_port.data_type)
                if not ok:
                    continue
                c = p.get_scene_center()
                d = math.hypot(c.x() - scene_pos.x(), c.y() - scene_pos.y())
                if d < best_dist:
                    best_dist = d
                    best_port = p
        return best_port

    def _set_snap_highlight(self, port: Optional[MaterialPortItem]) -> None:
        if self._snap_candidate_port is port:
            return
        if self._snap_candidate_port is not None:
            self._snap_candidate_port.is_hovered = False
            self._snap_candidate_port._update_style()
        self._snap_candidate_port = port
        if port is not None:
            port.is_hovered = True
            port._update_style()

    def _pick_insert_ports(
        self,
        node_item: MaterialShaderNodeItem,
        src_port: MaterialPortItem,
        dst_port: MaterialPortItem,
    ) -> Tuple[Optional[MaterialPortItem], Optional[MaterialPortItem]]:
        in_port = None
        for p in node_item.input_ports.values():
            if are_port_types_compatible(src_port.data_type, p.data_type):
                in_port = p
                break
        out_port = None
        for p in node_item.output_ports.values():
            if are_port_types_compatible(p.data_type, dst_port.data_type):
                out_port = p
                break
        return in_port, out_port

    def clear_drop_preview(self) -> None:
        for pw in self._preview_wires:
            if pw.scene() is self:
                self.removeItem(pw)
        self._preview_wires.clear()
        self._active_drop_wire = None
        self._drop_candidate_node = None
        self._rewire_insert_node = None

    def update_drop_on_wire_preview(self, node_item: MaterialShaderNodeItem, center_pos: QPointF) -> None:
        nid = node_item.shader_node.id
        if node_item.shader_node.is_output_node or not node_item.input_ports or not node_item.output_ports:
            self.clear_drop_preview()
            return

        closest_wire: Optional[MaterialWireItem] = None
        closest_dist = self.DROP_ON_WIRE_RADIUS
        for w in self.wire_items:
            if not w.source_port or not w.target_port or not w.conn_id:
                continue
            if w.source_port.node_id == nid or w.target_port.node_id == nid:
                continue
            d = w.distance_to_point(center_pos)
            if d < closest_dist:
                in_p, out_p = self._pick_insert_ports(node_item, w.source_port, w.target_port)
                if in_p is not None and out_p is not None:
                    closest_dist = d
                    closest_wire = w

        if closest_wire is not self._active_drop_wire:
            self.clear_drop_preview()
            if closest_wire is not None:
                self._active_drop_wire = closest_wire
                self._drop_candidate_node = node_item
                in_p, out_p = self._pick_insert_ports(node_item, closest_wire.source_port, closest_wire.target_port)
                if in_p is not None and out_p is not None:
                    p1 = MaterialWireItem(source_port=closest_wire.source_port, target_port=in_p, is_preview=True)
                    p2 = MaterialWireItem(source_port=out_p, target_port=closest_wire.target_port, is_preview=True)
                    self.addItem(p1)
                    self.addItem(p2)
                    self._preview_wires = [p1, p2]
        else:
            for pw in self._preview_wires:
                pw.update_path()

    def commit_drop_on_wire(self, record_undo: bool = True) -> bool:
        builder = self.get_active_builder()
        w = self._active_drop_wire
        node_item = self._drop_candidate_node
        if builder is None or w is None or node_item is None or not w.source_port or not w.target_port:
            self.clear_drop_preview()
            return False

        in_p, out_p = self._pick_insert_ports(node_item, w.source_port, w.target_port)
        if in_p is None or out_p is None:
            self.clear_drop_preview()
            return False

        before = self._drag_before_state or (self._snapshot_state() if record_undo else None)
        src_nid = w.source_port.node_id
        src_port = w.source_port.port_name
        dst_nid = w.target_port.node_id
        dst_port = w.target_port.port_name
        mid_nid = node_item.shader_node.id

        self.clear_drop_preview()
        if w.conn_id:
            builder.disconnect(w.conn_id)
        builder.connect(src_nid, src_port, mid_nid, in_p.port_name)
        builder.connect(mid_nid, out_p.port_name, dst_nid, dst_port)
        self.refresh_node_ports(mid_nid)
        self.refresh_node_ports(dst_nid)
        if record_undo:
            self._push_undo(before, "Insert Shader Node on Wire")
        self.graph_modified.emit()
        return True

    def _snap_node_alignment(self, item: MaterialShaderNodeItem) -> None:
        """Magnetically align dragged node vertically/horizontally with neighboring shader nodes."""
        pos = item.pos()
        best_x = pos.x()
        best_y = pos.y()
        dx_best = self.ALIGN_SNAP_THRESHOLD
        dy_best = self.ALIGN_SNAP_THRESHOLD

        for nid, other in self.shader_items.items():
            if other is item:
                continue
            op = other.pos()
            if abs(op.x() - pos.x()) < dx_best:
                dx_best = abs(op.x() - pos.x())
                best_x = op.x()
            if abs(op.y() - pos.y()) < dy_best:
                dy_best = abs(op.y() - pos.y())
                best_y = op.y()

        if best_x != pos.x() or best_y != pos.y():
            item.setPos(best_x, best_y)

    def cut_wires_along_path(self, cut_path) -> int:
        """Cuts all shader wires intersecting `cut_path` (QPainterPath). Returns count cut."""
        builder = self.get_active_builder()
        if builder is None or cut_path is None or cut_path.isEmpty():
            return 0
        from PySide6.QtGui import QPainterPathStroker

        stroker = QPainterPathStroker()
        stroker.setWidth(6.0)
        cut_band = stroker.createStroke(cut_path)

        to_cut = []
        affected_nodes = set()
        for w in list(self.wire_items):
            if not w.conn_id:
                continue
            w_path = w.path()
            if not w_path.isEmpty() and cut_band.intersects(w_path):
                to_cut.append(w.conn_id)
                if w.target_port is not None:
                    affected_nodes.add(w.target_port.node_id)

        if not to_cut:
            return 0
        before = self._snapshot_state()
        for cid in to_cut:
            builder.disconnect(cid)
        for nid in affected_nodes:
            self.refresh_node_ports(nid)
        self._rebuild_wires()
        self._push_undo(before, f"Cut {len(to_cut)} Wire(s)")
        self.graph_modified.emit()
        return len(to_cut)

    def _wire_near(self, scene_pos: QPointF) -> Optional[MaterialWireItem]:
        best_w = None
        best_d = 12.0
        for w in self.wire_items:
            if w.conn_id:
                d = w.distance_to_point(scene_pos)
                if d < best_d:
                    best_d = d
                    best_w = w
        return best_w

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if event.button() == Qt.LeftButton and self.library_node is not None:
            self._drag_before_state = self._snapshot_state()
        if event.button() == Qt.LeftButton and self.active_builder_id is not None:
            # 1. Port drag (new wire OR detach & re-drag existing input wire)
            port = self._port_at(event.scenePos())
            if port is not None:
                builder = self.get_active_builder()
                if port.direction == "output":
                    self._drag_src_port = port
                elif port.direction == "input" and builder is not None:
                    existing = next(
                        (c for c in builder.connections if c.target_node_id == port.node_id and c.target_port == port.port_name),
                        None,
                    )
                    if existing is not None:
                        src_sitem = self.shader_items.get(existing.source_node_id)
                        src_port = src_sitem.output_ports.get(existing.source_port) if src_sitem else None
                        builder.disconnect(existing.id)
                        self.refresh_node_ports(port.node_id)
                        self.graph_modified.emit()
                        if src_port is not None:
                            self._drag_src_port = src_port
                    else:
                        self._drag_src_port = port

                if self._drag_src_port is not None:
                    self._temp_wire = MaterialWireItem(data_type=self._drag_src_port.data_type)
                    self.addItem(self._temp_wire)
                    self._temp_wire.set_temp_endpoints(self._drag_src_port.get_scene_center(), event.scenePos())
                    event.accept()
                    return

            # 2. Direct wire drag (grab EITHER source/left end OR target/right end to rewire!)
            if self._shader_item_at(event.scenePos()) is None:
                w = self._wire_near(event.scenePos())
                if w is not None and w.source_port is not None and w.target_port is not None:
                    self._active_rewire_wire = w
                    w.start_rewire()
                    sp_c = w.source_port.get_scene_center()
                    tp_c = w.target_port.get_scene_center()
                    d_src = math.hypot(event.scenePos().x() - sp_c.x(), event.scenePos().y() - sp_c.y())
                    d_dst = math.hypot(event.scenePos().x() - tp_c.x(), event.scenePos().y() - tp_c.y())
                    if d_src < d_dst:
                        # Closer to left/source end -> anchor target port and move the source end!
                        self._drag_src_port = w.target_port
                        self._temp_wire = MaterialWireItem(data_type=w.source_port.data_type)
                        self.addItem(self._temp_wire)
                        self._temp_wire.set_temp_endpoints(event.scenePos(), tp_c)
                    else:
                        # Closer to right/target end -> anchor source port and move the target end!
                        self._drag_src_port = w.source_port
                        self._temp_wire = MaterialWireItem(data_type=w.source_port.data_type)
                        self.addItem(self._temp_wire)
                        self._temp_wire.set_temp_endpoints(sp_c, event.scenePos())
                    event.accept()
                    return

            # 3. Track node drag for magnetic alignment + drop-on-wire preview
            sitem = self._shader_item_at(event.scenePos())
            if sitem is not None:
                self._moving_shader_item = sitem

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if self._temp_wire is not None and self._drag_src_port is not None:
            # Check if rewiring over a shader node body to insert
            if self._active_rewire_wire is not None and self._active_rewire_wire.target_port is not None:
                dst_item = self._shader_item_at(event.scenePos())
                src_nid = self._active_rewire_wire.source_port.node_id
                dst_nid = self._active_rewire_wire.target_port.node_id
                if dst_item is not None and dst_item.shader_node.id not in (src_nid, dst_nid):
                    in_p, out_p = self._pick_insert_ports(
                        dst_item, self._active_rewire_wire.source_port, self._active_rewire_wire.target_port
                    )
                    if in_p is not None and out_p is not None:
                        self.clear_drop_preview()
                        self._rewire_insert_node = dst_item
                        p1 = MaterialWireItem(source_port=self._active_rewire_wire.source_port, target_port=in_p, is_preview=True)
                        p2 = MaterialWireItem(source_port=out_p, target_port=self._active_rewire_wire.target_port, is_preview=True)
                        self.addItem(p1)
                        self.addItem(p2)
                        self._preview_wires = [p1, p2]
                        self._temp_wire.hide()
                        self._set_snap_highlight(None)
                        event.accept()
                        return
                if self._rewire_insert_node is not None:
                    self.clear_drop_preview()
                    self._temp_wire.show()

            # Magnetic port snapping
            snap_port = self._find_nearest_compatible_port(event.scenePos(), self._drag_src_port)
            self._set_snap_highlight(snap_port)
            end_pos = snap_port.get_scene_center() if snap_port is not None else event.scenePos()
            p0 = self._drag_src_port.get_scene_center()
            if self._drag_src_port.direction == "output":
                self._temp_wire.set_temp_endpoints(p0, end_pos)
            else:
                self._temp_wire.set_temp_endpoints(end_pos, p0)
            event.accept()
            return

        super().mouseMoveEvent(event)

        if self._moving_shader_item is not None and (event.buttons() & Qt.LeftButton):
            center = self._moving_shader_item.pos() + QPointF(
                self._moving_shader_item.WIDTH * 0.5, self._moving_shader_item._height * 0.5
            )
            self.update_drop_on_wire_preview(self._moving_shader_item, center)

    def mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if self._temp_wire is not None and self._drag_src_port is not None:
            self.removeItem(self._temp_wire)
            self._temp_wire = None
            src_port = self._drag_src_port
            self._drag_src_port = None
            snap_port = self._snap_candidate_port
            self._set_snap_highlight(None)

            builder = self.get_active_builder()
            rewire_w = self._active_rewire_wire
            insert_node = self._rewire_insert_node
            self._active_rewire_wire = None
            if rewire_w is not None:
                rewire_w.finish_rewire()

            # 1. Rewire insert onto intermediate node body
            if builder is not None and rewire_w is not None and insert_node is not None:
                in_p, out_p = self._pick_insert_ports(insert_node, rewire_w.source_port, rewire_w.target_port)
                self.clear_drop_preview()
                if in_p is not None and out_p is not None and rewire_w.conn_id:
                    s_nid, s_p = rewire_w.source_port.node_id, rewire_w.source_port.port_name
                    d_nid, d_p = rewire_w.target_port.node_id, rewire_w.target_port.port_name
                    m_nid = insert_node.shader_node.id
                    builder.disconnect(rewire_w.conn_id)
                    builder.connect(s_nid, s_p, m_nid, in_p.port_name)
                    builder.connect(m_nid, out_p.port_name, d_nid, d_p)
                    self.refresh_node_ports(m_nid)
                    self.refresh_node_ports(d_nid)
                    self._push_undo(self._drag_before_state, "Insert Shader Node on Wire")
                    self._drag_before_state = None
                    self.graph_modified.emit()
                event.accept()
                return

            self.clear_drop_preview()

            # 2. Direct / Magnetically Snapped port connection
            drop_port = snap_port or self._port_at(event.scenePos())
            if builder is not None and drop_port is not None and drop_port.node_id != src_port.node_id:
                if rewire_w is not None and rewire_w.conn_id:
                    old_dst_nid = rewire_w.target_port.node_id if rewire_w.target_port else None
                    builder.disconnect(rewire_w.conn_id)
                    if old_dst_nid:
                        self.refresh_node_ports(old_dst_nid)
                if src_port.direction == "output" and drop_port.direction == "input":
                    if are_port_types_compatible(src_port.data_type, drop_port.data_type):
                        if builder.connect(src_port.node_id, src_port.port_name, drop_port.node_id, drop_port.port_name):
                            self.refresh_node_ports(drop_port.node_id)
                            self._push_undo(self._drag_before_state, "Connect Shader Ports")
                            self._drag_before_state = None
                            self.graph_modified.emit()
                elif src_port.direction == "input" and drop_port.direction == "output":
                    if are_port_types_compatible(drop_port.data_type, src_port.data_type):
                        if builder.connect(drop_port.node_id, drop_port.port_name, src_port.node_id, src_port.port_name):
                            self.refresh_node_ports(src_port.node_id)
                            self._push_undo(self._drag_before_state, "Connect Shader Ports")
                            self._drag_before_state = None
                            self.graph_modified.emit()
                event.accept()
                return

            # 3. Dropped onto a shader node body -> open searchable PortPickerPopup
            if builder is not None and src_port.direction == "output":
                dst_item = self._shader_item_at(event.scenePos())
                if dst_item is not None and dst_item.shader_node.id != src_port.node_id:
                    compat_inputs = [
                        p for p in dst_item.shader_node.get_input_ports()
                        if are_port_types_compatible(src_port.data_type, p.data_type)
                    ]
                    if compat_inputs:
                        if rewire_w is not None and rewire_w.conn_id:
                            old_dst_nid = rewire_w.target_port.node_id if rewire_w.target_port else None
                            builder.disconnect(rewire_w.conn_id)
                            if old_dst_nid:
                                self.refresh_node_ports(old_dst_nid)
                        self._open_port_picker(
                            builder,
                            src_port.node_id,
                            src_port.port_name,
                            dst_item.shader_node.id,
                            compat_inputs,
                            event.screenPos(),
                        )
                        event.accept()
                        return

            # 4. Rewire dropped onto empty canvas -> disconnect existing wire cleanly
            if builder is not None and rewire_w is not None and rewire_w.conn_id:
                old_dst_nid = rewire_w.target_port.node_id if rewire_w.target_port else None
                builder.disconnect(rewire_w.conn_id)
                if old_dst_nid:
                    self.refresh_node_ports(old_dst_nid)
                self._rebuild_wires()
                self._push_undo(self._drag_before_state, "Disconnect Shader Wire")
                self._drag_before_state = None
                self.graph_modified.emit()
            event.accept()
            return

        if self._moving_shader_item is not None:
            moved_item = self._moving_shader_item
            self._moving_shader_item = None
            if self._active_drop_wire is not None:
                self.commit_drop_on_wire(record_undo=True)
                self._drag_before_state = None
            else:
                self.clear_drop_preview()
                self._snap_node_alignment(moved_item)

        super().mouseReleaseEvent(event)
        if self._drag_before_state is not None:
            self._push_undo(self._drag_before_state, "Move Material Node")
            self._drag_before_state = None

    def _open_port_picker(self, builder: MaterialBuilder, src_nid: str, src_port: str, dst_nid: str, ports, global_pos) -> None:
        if self._port_picker is None:
            self._port_picker = PortPickerPopup()
        try:
            self._port_picker.port_chosen.disconnect()
        except (RuntimeError, TypeError):
            pass

        def _on_pick(target_port_name: str) -> None:
            before = copy.deepcopy(self._lib.material_network.to_dict()) if self._lib is not None else None
            if builder.connect(src_nid, src_port, dst_nid, target_port_name):
                self.refresh_node_ports(dst_nid)
                if before is not None:
                    self._push_undo(before, "Connect Shader Ports")
                self.graph_modified.emit()

        self._port_picker.port_chosen.connect(_on_pick)
        self._port_picker.open_for_ports(ports, global_pos)
