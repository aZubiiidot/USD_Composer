"""
QGraphicsView for Node Graph navigation (Pan, Zoom, TAB menu, Selection, Copy/Paste, Alt-Drag Duplicate, Cut Tool).
"""

import copy
import re
import uuid
from typing import Optional, Dict, Any, List, Set
from PySide6.QtWidgets import (
    QGraphicsView,
    QGraphicsPathItem,
    QGraphicsItem,
    QGraphicsProxyWidget,
    QGraphicsTextItem,
)
from PySide6.QtCore import Qt, QPoint, QPointF, Signal, QEvent
from PySide6.QtGui import (
    QPainter,
    QMouseEvent,
    QWheelEvent,
    QKeyEvent,
    QContextMenuEvent,
    QCursor,
    QPainterPath,
    QPen,
    QColor,
    QKeySequence,
    QUndoStack,
)
from usd_composer.core.graph import NodeGraph
from usd_composer.core.undo import (
    AddNodeCommand,
    DeleteNodesCommand,
    ConnectCommand,
    DisconnectCommand,
    MoveNodesCommand,
    SelectNodesCommand,
)
from usd_composer.nodes.base import NodeRegistry, BaseNode
from usd_composer.ui.node_editor.scene import NodeScene
from usd_composer.ui.node_editor.node_item import NodeItem
from usd_composer.ui.node_editor.tab_menu import TabMenu
from usd_composer.ui.node_editor.connection_item import ConnectionItem


class NodeView(QGraphicsView):
    node_selected = Signal(str)  # node_id
    node_dive_requested = Signal(str)  # node_id of diveable node (e.g. MaterialLibrary)

    # Internal clipboard for copy / paste
    _CLIPBOARD: Optional[Dict[str, Any]] = None

    def __init__(
        self,
        graph: NodeGraph,
        undo_stack: Optional[QUndoStack] = None,
        parent=None,
        shared_scene: Optional[NodeScene] = None,
    ):
        super().__init__(parent)
        self.graph = graph
        self.undo_stack = undo_stack
        self.node_scene = shared_scene if shared_scene is not None else NodeScene(graph, parent=self)
        self.setScene(self.node_scene)

        self.setFocusPolicy(Qt.StrongFocus)
        self.setRenderHint(QPainter.Antialiasing)
        self.setRenderHint(QPainter.TextAntialiasing)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setViewportUpdateMode(QGraphicsView.FullViewportUpdate)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.RubberBandDrag)

        # Pan state
        self._is_panning = False
        self._pan_start = QPoint()

        # TAB menu
        self.tab_menu = TabMenu(self)
        self.tab_menu.node_chosen.connect(self._start_ghost_placement)

        # Track selection
        self._selection_order: List[str] = []
        self._is_applying_undo_selection: bool = False
        self._selection_before_press: Set[str] = set()
        self._order_before_press: List[str] = []
        self._pending_unselected_node: Optional[NodeItem] = None
        self._pending_press_pos: QPoint = QPoint()
        self._pending_item_offset: QPointF = QPointF()
        self._pending_unselected_start: tuple = (0.0, 0.0)
        self._pending_unselected_moved: bool = False
        self.node_scene.selectionChanged.connect(self._on_selection_changed)

        # Cut tool state (Y key)
        self._is_cut_mode = False
        self._is_cutting = False
        self._cut_path = QPainterPath()
        self._cut_path_item: Optional[QGraphicsPathItem] = None
        self._intersected_connections: List[ConnectionItem] = []
        self._scissors_cursor = QCursor(Qt.CrossCursor)

        # Interactive ghost placement mode (for newly created nodes from TAB menu)
        self._ghost_node_type: Optional[str] = None
        self._ghost_item: Optional[NodeItem] = None
        self._ghost_spawn_pos: Optional[QPointF] = None

        # Interactive Alt+Drag clone mode
        self._alt_drag_active = False
        self._alt_ghost_items: List[NodeItem] = []
        self._alt_drag_start_scene_pos = QPointF(0, 0)
        self._alt_clipboard_data: Optional[Dict[str, Any]] = None

    def focusNextPrevChild(self, next: bool) -> bool:
        """Prevent Qt from switching focus to other panels when Tab is pressed."""
        return False

    def event(self, event: QEvent) -> bool:
        """Catch Tab and ShortcutOverride events cleanly before Qt focus traversal or WindowShortcuts steal them."""
        if event.type() == QEvent.KeyPress and event.key() == Qt.Key_Tab:
            if self._is_text_editing_active():
                return super().event(event)
            self.show_tab_menu()
            return True
        if event.type() == QEvent.ShortcutOverride and isinstance(event, QKeyEvent):
            if event.modifiers() & Qt.ControlModifier and event.key() in (
                Qt.Key_C, Qt.Key_V, Qt.Key_A, Qt.Key_Z, Qt.Key_Y
            ):
                event.accept()
                return True
            if event.key() == Qt.Key_Escape and (self._ghost_item or self._alt_drag_active or self._is_text_editing_active()):
                event.accept()
                return True
        return super().event(event)

    @staticmethod
    def _resolve_node_item(item: Optional[QGraphicsItem]) -> Optional[NodeItem]:
        cur = item
        while cur is not None and not isinstance(cur, NodeItem):
            cur = cur.parentItem()
        return cur

    def show_tab_menu(self):
        global_pos = self.cursor().pos()
        view_pos = self.viewport().mapFromGlobal(global_pos)
        if not self.viewport().rect().contains(view_pos):
            view_pos = self.viewport().rect().center()
            global_pos = self.viewport().mapToGlobal(view_pos)
        scene_pos = self.mapToScene(view_pos)
        self.tab_menu.popup_at(global_pos, scene_pos)

    def contextMenuEvent(self, event: QContextMenuEvent):
        """Right-click on empty canvas opens the unified categorized + search TAB menu."""
        if self._resolve_node_item(self.itemAt(event.pos())) is not None:
            super().contextMenuEvent(event)
            return

        scene_pos = self.mapToScene(event.pos())
        self.tab_menu.popup_at(event.globalPos(), scene_pos)

    def _on_selection_changed(self):
        if getattr(self, "_is_rubberband_active", False):
            return
        self._update_node_selection_ui()

    def _update_node_selection_ui(self):
        try:
            if not getattr(self, "node_scene", None):
                return
            selected_nodes = [
                item for item in self.node_scene.selectedItems()
                if isinstance(item, NodeItem)
            ]
        except (RuntimeError, ReferenceError):
            return
        selected_ids = {item.node.id for item in selected_nodes}
        # Retain order of selections that are still selected
        self._selection_order = [nid for nid in self._selection_order if nid in selected_ids]
        # Append newly selected nodes in deterministic order
        for item in selected_nodes:
            if item.node.id not in self._selection_order:
                self._selection_order.append(item.node.id)

        if self._selection_order:
            self.node_selected.emit(self._selection_order[-1])
        else:
            self.node_selected.emit("")

    def _snap_and_align_pos(self, scene_pos: QPointF, ignored_items: Optional[List[QGraphicsItem]] = None) -> QPointF:
        """Applies snap-to-grid and alignment rules to a candidate scene coordinate."""
        cur_x = scene_pos.x()
        cur_y = scene_pos.y()

        if getattr(self.node_scene, "snap_to_grid", False):
            grid = getattr(self.node_scene, "GRID_SIZE", 24)
            cur_x = round(cur_x / grid) * grid
            cur_y = round(cur_y / grid) * grid

        align_thresh = 8.0
        ignored = ignored_items or []
        for nid, other_item in self.node_scene.node_items.items():
            if other_item in ignored or other_item.isSelected():
                continue
            oth_pos = other_item.pos()
            if abs(cur_y - oth_pos.y()) <= align_thresh:
                cur_y = oth_pos.y()
            if abs(cur_x - oth_pos.x()) <= align_thresh:
                cur_x = oth_pos.x()

        return QPointF(cur_x, cur_y)

    # -------------------------------------------------------------
    # GHOST PLACEMENT (TAB menu -> next click places node)
    # -------------------------------------------------------------
    def _start_ghost_placement(self, node_type: str, initial_scene_pos: QPointF):
        self._cancel_ghost_placement()
        self._ghost_node_type = node_type
        self._ghost_spawn_pos = initial_scene_pos
        # Create a preview node instance (not added to graph yet)
        dummy_node = NodeRegistry.create(node_type, name=f"new_{node_type}")
        if dummy_node:
            self._ghost_item = NodeItem(dummy_node)
            self._ghost_item.setOpacity(0.55)
            self._ghost_item.setFlag(QGraphicsItem.ItemIsMovable, False)
            self._ghost_item.setFlag(QGraphicsItem.ItemIsSelectable, False)
            snapped = self._snap_and_align_pos(initial_scene_pos)
            self._ghost_item.setPos(snapped)
            self.node_scene.addItem(self._ghost_item)
            self.setCursor(Qt.CrossCursor)
            self.setFocus(Qt.OtherFocusReason)

    def _cancel_ghost_placement(self):
        if self._ghost_item:
            self.node_scene.removeItem(self._ghost_item)
            self._ghost_item = None
        self._ghost_node_type = None
        self._ghost_spawn_pos = None
        self.node_scene.clear_drop_preview()
        self.setCursor(Qt.ArrowCursor)

    def _commit_ghost_placement(self, scene_pos: QPointF):
        node_type = self._ghost_node_type
        if self._ghost_item:
            self.node_scene.removeItem(self._ghost_item)
            self._ghost_item = None
        self._ghost_node_type = None
        self._ghost_spawn_pos = None
        self.setCursor(Qt.ArrowCursor)
        has_drop = bool(self.node_scene.active_drop_target_connection)
        if node_type:
            new_node = self._create_node_at(node_type, scene_pos)
            if has_drop and new_node:
                self.node_scene.commit_drop_on_wire(new_node)
                return
        self.node_scene.clear_drop_preview()

    def _create_node_at(self, node_type: str, scene_pos: QPointF) -> Optional[BaseNode]:
        base_name = node_type.replace("_", "")
        idx = 1
        existing_names = [n.name for n in self.graph.nodes.values()]
        name = f"{base_name}{idx}"
        while name in existing_names:
            idx += 1
            name = f"{base_name}{idx}"

        node = NodeRegistry.create(node_type, name=name)
        if node:
            node.pos_x = scene_pos.x()
            node.pos_y = scene_pos.y()
            if self.undo_stack:
                cmd = AddNodeCommand(self.graph, node, f"Add {name}")
                self.undo_stack.push(cmd)
            else:
                self.graph.add_node(node)

            if node.id in self.node_scene.node_items:
                self.node_scene.clearSelection()
                item = self.node_scene.node_items[node.id]
                item.setSelected(True)
            return node
        return None

    # -------------------------------------------------------------
    # COPY & PASTE & DUPLICATION LOGIC
    # -------------------------------------------------------------
    def copy_selected(self):
        """Copies selected nodes and their internal interconnections."""
        selected_items = [i for i in self.node_scene.selectedItems() if isinstance(i, NodeItem)]
        if not selected_items:
            return

        sel_ids = {item.node.id for item in selected_items}
        nodes_data = [item.node.to_dict() for item in selected_items]

        conns_data = []
        for c in self.graph.connections:
            if c.source_node_id in sel_ids and c.target_node_id in sel_ids:
                conns_data.append(c.to_dict())

        # Also collect incoming connections from external nodes outside the selection
        external_inputs = []
        for c in self.graph.connections:
            if c.target_node_id in sel_ids and c.source_node_id not in sel_ids:
                external_inputs.append(c.to_dict())

        # Calculate bounding center to paste relative to cursor
        xs = [n["pos"][0] for n in nodes_data]
        ys = [n["pos"][1] for n in nodes_data]
        center_x = sum(xs) / len(xs) if xs else 0.0
        center_y = sum(ys) / len(ys) if ys else 0.0

        NodeView._CLIPBOARD = {
            "nodes": nodes_data,
            "connections": conns_data,
            "external_inputs": external_inputs,
            "center": (center_x, center_y),
        }

    @staticmethod
    def generate_next_node_name(base_name: str, existing_names: Set[str]) -> str:
        """
        Calculates duplicate node name by incrementing trailing number, or appending '_0':
        - primitive1 -> primitive2
        - Node_1 -> Node_3 (if Node_2 already exists)
        - prim9 -> prim10
        - node853 -> node854
        - myNode -> myNode_0 -> myNode_1
        """
        m = re.search(r"^(.*?)(\d+)$", base_name)
        if m:
            prefix = m.group(1)
            num_str = m.group(2)
            num = int(num_str)
            width = len(num_str)
            cand_num = num + 1
            cand_name = f"{prefix}{cand_num:0{width}d}"
            while cand_name in existing_names:
                cand_num += 1
                cand_name = f"{prefix}{cand_num:0{width}d}"
            return cand_name
        else:
            cand_num = 0
            cand_name = f"{base_name}_{cand_num}"
            while cand_name in existing_names:
                cand_num += 1
                cand_name = f"{base_name}_{cand_num}"
            return cand_name

    def paste_at(self, scene_target_pos: QPointF):
        """Pastes nodes from clipboard at target scene pos with unique names."""
        if not NodeView._CLIPBOARD:
            return

        data = NodeView._CLIPBOARD
        center_x, center_y = data["center"]
        offset_x = scene_target_pos.x() - center_x
        offset_y = scene_target_pos.y() - center_y

        from usd_composer.core.undo import AddNodeCommand, ConnectCommand

        id_map: Dict[str, str] = {}
        new_nodes = []
        existing_names = set(n.name for n in self.graph.nodes.values())

        ust = getattr(self, "undo_stack", None)
        if ust is not None:
            ust.beginMacro("Paste Nodes")
        try:
            for nd in data["nodes"]:
                old_id = nd["id"]
                node_type = nd["type"]
                base_name = nd["name"]

                # Generate smart sequential duplicate name
                cand_name = NodeView.generate_next_node_name(base_name, existing_names)
                existing_names.add(cand_name)

                new_node = NodeRegistry.create(node_type, name=cand_name)
                if not new_node:
                    continue

                # Load parameters, flags, and specialized node state (e.g. MaterialLibraryNode.material_network)
                cloned_nd = copy.deepcopy(nd)
                cloned_nd["id"] = new_node.id
                cloned_nd["name"] = cand_name
                cloned_nd["pos"] = [
                    nd.get("pos", [0, 0])[0] + offset_x,
                    nd.get("pos", [0, 0])[1] + offset_y,
                ]
                mnet_data = cloned_nd.get("material_network")
                if isinstance(mnet_data, dict) and isinstance(mnet_data.get("builders"), list):
                    for b_dict in mnet_data["builders"]:
                        if not isinstance(b_dict, dict):
                            continue
                        b_dict["id"] = str(uuid.uuid4())
                        sh_id_map: Dict[str, str] = {}
                        for sn in b_dict.get("nodes", []):
                            if isinstance(sn, dict) and "id" in sn:
                                new_sid = str(uuid.uuid4())
                                sh_id_map[sn["id"]] = new_sid
                                sn["id"] = new_sid
                        for sc in b_dict.get("connections", []):
                            if isinstance(sc, dict):
                                sc["id"] = str(uuid.uuid4())
                                if sc.get("source_node_id") in sh_id_map:
                                    sc["source_node_id"] = sh_id_map[sc["source_node_id"]]
                                if sc.get("target_node_id") in sh_id_map:
                                    sc["target_node_id"] = sh_id_map[sc["target_node_id"]]
                new_node.from_dict(cloned_nd)
                new_node.bypass_flag = bool(nd.get("bypass", nd.get("bypass_flag", False)))
                id_map[old_id] = new_node.id
                new_nodes.append(new_node)
                if ust is not None:
                    ust.push(AddNodeCommand(self.graph, new_node))
                else:
                    self.graph.add_node(new_node)

            # Reconnect internal connections
            for cd in data.get("connections", []):
                old_src = cd["source_node_id"]
                old_dst = cd["target_node_id"]
                if old_src in id_map and old_dst in id_map:
                    if ust is not None:
                        ust.push(ConnectCommand(
                            self.graph,
                            id_map[old_src],
                            cd["source_output"],
                            id_map[old_dst],
                            cd["target_input"],
                        ))
                    else:
                        self.graph.connect(
                            id_map[old_src],
                            cd["source_output"],
                            id_map[old_dst],
                            cd["target_input"]
                        )

            # Connect external inputs to the newly created duplicate nodes
            for cd in data.get("external_inputs", []):
                old_src = cd["source_node_id"]
                old_dst = cd["target_node_id"]
                if old_src in self.graph.nodes and old_dst in id_map:
                    if ust is not None:
                        ust.push(ConnectCommand(
                            self.graph,
                            old_src,
                            cd["source_output"],
                            id_map[old_dst],
                            cd["target_input"],
                        ))
                    else:
                        self.graph.connect(
                            old_src,
                            cd["source_output"],
                            id_map[old_dst],
                            cd["target_input"]
                        )
        finally:
            if ust is not None:
                ust.endMacro()

        # Select the pasted nodes
        self.node_scene.clearSelection()
        for nn in new_nodes:
            if nn.id in self.node_scene.node_items:
                self.node_scene.node_items[nn.id].setSelected(True)
        if new_nodes:
            self.node_selected.emit(new_nodes[0].id)

    # -------------------------------------------------------------
    # ALT+DRAG DUPLICATION LOGIC
    # -------------------------------------------------------------
    def _start_alt_drag(self, scene_pos: QPointF):
        selected_items = [i for i in self.node_scene.selectedItems() if isinstance(i, NodeItem)]
        if not selected_items:
            return

        self.copy_selected()
        if not NodeView._CLIPBOARD:
            return

        self._alt_drag_active = True
        self._alt_drag_start_scene_pos = scene_pos
        self._alt_clipboard_data = NodeView._CLIPBOARD
        self._alt_ghost_items = []

        # Create transparent ghost visual items for the drag
        existing_names = set(n.name for n in self.graph.nodes.values())
        for nd in self._alt_clipboard_data["nodes"]:
            ghost_name = NodeView.generate_next_node_name(nd["name"], existing_names)
            existing_names.add(ghost_name)
            dummy = NodeRegistry.create(nd["type"], name=ghost_name)
            if dummy:
                dummy.pos_x = nd["pos"][0]
                dummy.pos_y = nd["pos"][1]
                g_item = NodeItem(dummy)
                g_item.setOpacity(0.55)
                g_item.setFlag(QGraphicsItem.ItemIsMovable, False)
                g_item.setFlag(QGraphicsItem.ItemIsSelectable, False)
                self.node_scene.addItem(g_item)
                self._alt_ghost_items.append(g_item)

        self._update_alt_ghosts(scene_pos)

    def _update_alt_ghosts(self, scene_pos: QPointF):
        if not self._alt_drag_active or not self._alt_clipboard_data:
            return
        delta = scene_pos - self._alt_drag_start_scene_pos
        center_x, center_y = self._alt_clipboard_data["center"]
        target_center = QPointF(center_x + delta.x(), center_y + delta.y())
        snapped_center = self._snap_and_align_pos(target_center, ignored_items=self._alt_ghost_items)
        real_delta = snapped_center - QPointF(center_x, center_y)

        for g_item, nd in zip(self._alt_ghost_items, self._alt_clipboard_data["nodes"]):
            orig_x, orig_y = nd["pos"][0], nd["pos"][1]
            g_item.setPos(orig_x + real_delta.x(), orig_y + real_delta.y())

    def _commit_alt_drag(self, scene_pos: QPointF):
        if not self._alt_drag_active or not self._alt_clipboard_data:
            self._cancel_alt_drag()
            return

        delta = scene_pos - self._alt_drag_start_scene_pos
        center_x, center_y = self._alt_clipboard_data["center"]
        target_center = QPointF(center_x + delta.x(), center_y + delta.y())
        snapped_center = self._snap_and_align_pos(target_center, ignored_items=self._alt_ghost_items)

        self._cancel_alt_drag()
        self.paste_at(snapped_center)

    def _cancel_alt_drag(self):
        for gi in self._alt_ghost_items:
            self.node_scene.removeItem(gi)
        self._alt_ghost_items.clear()
        self._alt_drag_active = False
        self._alt_clipboard_data = None

    # -------------------------------------------------------------
    # MOUSE & KEY EVENTS
    # -------------------------------------------------------------
    def enterEvent(self, event):
        self.setFocus(Qt.MouseFocusReason)
        super().enterEvent(event)

    def mousePressEvent(self, event: QMouseEvent):
        self.setFocus(Qt.MouseFocusReason)
        scene_pos = self.mapToScene(event.pos())

        if event.button() == Qt.LeftButton:
            self._selection_before_press = {
                it.node.id for it in self.node_scene.selectedItems()
                if isinstance(it, NodeItem)
            }
            self._order_before_press = list(self._selection_order)

        # 1. If in Ghost Placement mode (from TAB menu), left click commits the node!
        if self._ghost_node_type and event.button() == Qt.LeftButton:
            snapped = self._snap_and_align_pos(scene_pos)
            self._commit_ghost_placement(snapped)
            event.accept()
            return

        # 2. Cut tool active (X key held)
        if self._is_cut_mode and event.button() == Qt.LeftButton:
            self._is_cutting = True
            self._cut_path = QPainterPath()
            self._cut_path.moveTo(scene_pos)
            self._intersected_connections = []

            self._cut_path_item = QGraphicsPathItem()
            pen = QPen(QColor("#ff3333"), 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            self._cut_path_item.setPen(pen)
            self._cut_path_item.setZValue(100)
            self._cut_path_item.setPath(self._cut_path)
            self.node_scene.addItem(self._cut_path_item)
            event.accept()
            return

        # 3. Alt + LMB click on a NodeItem: start Alt+Drag clone mode
        item = self.itemAt(event.pos())
        node_item = self._resolve_node_item(item)

        if event.button() == Qt.LeftButton and (event.modifiers() == Qt.AltModifier) and node_item:
            nid = node_item.node.id
            if nid in self._selection_order:
                self._selection_order.remove(nid)
            self._selection_order.append(nid)
            if not node_item.isSelected():
                self.node_scene.clearSelection()
                node_item.setSelected(True)
            self._start_alt_drag(scene_pos)
            event.accept()
            return

        # 4. Middle click -> Pan
        if event.button() == Qt.MiddleButton or (event.button() == Qt.LeftButton and event.modifiers() == Qt.AltModifier):
            self._is_panning = True
            self._pan_start = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return

        if event.button() == Qt.LeftButton:
            # Dragging an unselected node body must NOT load it into ParameterPanel;
            # only a direct clean click selects and loads it.
            if (
                isinstance(item, NodeItem)
                and not item.isSelected()
                and event.modifiers() == Qt.NoModifier
            ):
                local_pos = item.mapFromScene(scene_pos)
                on_flag = item.display_flag_rect.contains(local_pos) or item.bypass_flag_rect.contains(local_pos)
                if not on_flag:
                    self._pending_unselected_node = item
                    self._pending_press_pos = event.pos()
                    self._pending_item_offset = scene_pos - item.pos()
                    self._pending_unselected_start = (item.node.pos_x, item.node.pos_y)
                    self._pending_unselected_moved = False
                    self.node_scene.clear_drop_preview()
                    self.node_scene._shake_samples.clear()
                    self.node_scene._just_shook_node_id = None
                    event.accept()
                    return

            if node_item:
                nid = node_item.node.id
                if nid in self._selection_order:
                    self._selection_order.remove(nid)
                self._selection_order.append(nid)

            if node_item is None and (
                isinstance(item, ConnectionItem)
                or (item is None and self.node_scene._find_connection_near_point(scene_pos, max_distance=14.0) is not None)
                or (
                    item is not None
                    and item.__class__.__name__ == "SocketItem"
                )
            ):
                self.setDragMode(QGraphicsView.NoDrag)
                self._is_rubberband_active = False
            elif item is None:
                self._is_rubberband_active = True
            self._nodes_drag_start = {
                ni.node: (ni.node.pos_x, ni.node.pos_y)
                for ni in self.node_scene.items()
                if isinstance(ni, NodeItem) and ni.isSelected()
            }

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent):
        scene_pos = self.mapToScene(event.pos())

        # Follow cursor in Ghost Placement mode
        if self._ghost_item:
            snapped = self._snap_and_align_pos(scene_pos)
            self._ghost_item.setPos(snapped)
            center = snapped + QPointF(self._ghost_item.WIDTH * 0.5, self._ghost_item.HEIGHT * 0.5)
            self.node_scene.update_drop_on_wire_preview(self._ghost_item, center)
            event.accept()
            return

        # Follow cursor in Alt+Drag mode
        if self._alt_drag_active:
            self._update_alt_ghosts(scene_pos)
            event.accept()
            return

        if self._is_cutting and self._cut_path_item:
            self._cut_path.lineTo(scene_pos)
            self._cut_path_item.setPath(self._cut_path)

            # Test intersection against all connections
            for ci in self.node_scene.connection_items:
                if not ci.connection:
                    continue
                wire_path = ci.path()
                if self._cut_path.intersects(wire_path):
                    if ci not in self._intersected_connections:
                        self._intersected_connections.append(ci)
                        ci.set_cut_highlight(True)
            event.accept()
            return

        if self._pending_unselected_node is not None:
            if (event.pos() - self._pending_press_pos).manhattanLength() >= 4:
                self._pending_unselected_moved = True
            if self._pending_unselected_moved:
                ni = self._pending_unselected_node
                ni.setPos(scene_pos - self._pending_item_offset)
                self.node_scene.update_wires_for_node(ni.node.id)
                center = ni.scenePos() + QPointF(ni.WIDTH * 0.5, ni.HEIGHT * 0.5)
                self.node_scene.update_drop_on_wire_preview(ni, center)
                self.node_scene._check_shake_gesture(ni, scene_pos)
            event.accept()
            return

        if self._is_panning:
            delta = event.pos() - self._pan_start
            self._pan_start = event.pos()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            event.accept()
            return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent):
        scene_pos = self.mapToScene(event.pos())

        # Commit Alt+Drag duplication on mouse release
        if self._alt_drag_active and event.button() == Qt.LeftButton:
            self._commit_alt_drag(scene_pos)
            event.accept()
            return

        if self._is_cutting and event.button() == Qt.LeftButton:
            self._is_cutting = False
            if self._cut_path_item:
                self.node_scene.removeItem(self._cut_path_item)
                self._cut_path_item = None

            # Disconnect all intersected wires!
            for ci in list(self._intersected_connections):
                ci.set_cut_highlight(False)
                if ci.connection:
                    if self.undo_stack:
                        self.undo_stack.push(DisconnectCommand(self.graph, ci.connection, "Cut Wire"))
                    else:
                        self.graph.disconnect(ci.connection)
            self._intersected_connections = []
            self.node_scene.update()
            event.accept()
            return

        if self._is_panning and (event.button() == Qt.MiddleButton or event.button() == Qt.LeftButton):
            self._is_panning = False
            if self._is_cut_mode:
                self.setCursor(self._scissors_cursor)
            else:
                self.setCursor(Qt.ArrowCursor)
            event.accept()
            return

        if self._pending_unselected_node is not None and event.button() == Qt.LeftButton:
            ni = self._pending_unselected_node
            moved = self._pending_unselected_moved
            old_pos = self._pending_unselected_start
            self._pending_unselected_node = None
            self._pending_unselected_moved = False

            has_drop = bool(
                moved
                and self.node_scene.active_drop_target_connection
                and self.node_scene.active_drop_candidate_node is ni
                and ni.node.id != getattr(self.node_scene, "_just_shook_node_id", None)
            )
            if moved:
                cur_pos = (ni.node.pos_x, ni.node.pos_y)
                did_move = abs(cur_pos[0] - old_pos[0]) > 1.0 or abs(cur_pos[1] - old_pos[1]) > 1.0
                if self.undo_stack:
                    if has_drop and did_move:
                        self.undo_stack.beginMacro("Move and Insert Node")
                        self.undo_stack.push(MoveNodesCommand([(ni.node, old_pos, cur_pos)], self.node_scene))
                        self.node_scene.commit_drop_on_wire()
                        self.undo_stack.endMacro()
                    elif has_drop:
                        self.node_scene.commit_drop_on_wire()
                    elif did_move:
                        self.undo_stack.push(MoveNodesCommand([(ni.node, old_pos, cur_pos)], self.node_scene))
                elif has_drop:
                    self.node_scene.commit_drop_on_wire()
            self.node_scene.clear_drop_preview()
            self.node_scene._shake_samples.clear()
            self.node_scene._just_shook_node_id = None
            if not moved:
                # Direct click -> select cleanly once and notify ParameterPanel
                self.node_scene.blockSignals(True)
                self.node_scene.clearSelection()
                ni.setSelected(True)
                self.node_scene.blockSignals(False)
                nid = ni.node.id
                if nid in self._selection_order:
                    self._selection_order.remove(nid)
                self._selection_order.append(nid)
                self._update_node_selection_ui()
                if self.undo_stack and not getattr(self, "_is_applying_undo_selection", False):
                    self.undo_stack.push(
                        SelectNodesCommand(
                            self,
                            self._selection_before_press,
                            {nid},
                            self._order_before_press,
                            self._selection_order,
                        )
                    )
            event.accept()
            return

        super().mouseReleaseEvent(event)

        if self.dragMode() != QGraphicsView.RubberBandDrag:
            self.setDragMode(QGraphicsView.RubberBandDrag)

        if event.button() == Qt.LeftButton and getattr(self, "_is_rubberband_active", False):
            self._is_rubberband_active = False
            self._update_node_selection_ui()

        if event.button() == Qt.LeftButton:
            moves = []
            if hasattr(self, "_nodes_drag_start") and self._nodes_drag_start and self.undo_stack:
                for node, old_pos in self._nodes_drag_start.items():
                    cur_pos = (node.pos_x, node.pos_y)
                    if abs(cur_pos[0] - old_pos[0]) > 1.0 or abs(cur_pos[1] - old_pos[1]) > 1.0:
                        moves.append((node, old_pos, cur_pos))
                self._nodes_drag_start.clear()

            curr_selection = {
                item.node.id for item in self.node_scene.selectedItems()
                if isinstance(item, NodeItem)
            }
            selection_changed = (curr_selection != self._selection_before_press)

            if self.undo_stack and not getattr(self, "_is_applying_undo_selection", False):
                if moves and selection_changed:
                    self.undo_stack.beginMacro("Select and Move Nodes")
                    self.undo_stack.push(
                        SelectNodesCommand(
                            self,
                            self._selection_before_press,
                            curr_selection,
                            self._order_before_press,
                            self._selection_order,
                        )
                    )
                    self.undo_stack.push(MoveNodesCommand(moves, self.node_scene))
                    self.undo_stack.endMacro()
                elif selection_changed:
                    self.undo_stack.push(
                        SelectNodesCommand(
                            self,
                            self._selection_before_press,
                            curr_selection,
                            self._order_before_press,
                            self._selection_order,
                        )
                    )
                elif moves:
                    self.undo_stack.push(MoveNodesCommand(moves, self.node_scene))

    def wheelEvent(self, event: QWheelEvent):
        zoom_factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        current_scale = self.transform().m11()
        if 0.1 < current_scale * zoom_factor < 5.0:
            self.scale(zoom_factor, zoom_factor)
        event.accept()

    def _is_text_editing_active(self) -> bool:
        """Returns True if any node label is currently focused for text editing."""
        focus_w = self.scene().focusItem()
        if focus_w:
            from PySide6.QtWidgets import QGraphicsProxyWidget, QLineEdit
            if isinstance(focus_w, QGraphicsProxyWidget) and isinstance(focus_w.widget(), QLineEdit):
                return True
        return False

    def keyPressEvent(self, event: QKeyEvent):
        # If user is currently typing/editing a node's name, pass all keys directly to the text editor!
        if self._is_text_editing_active():
            super().keyPressEvent(event)
            return

        # Enter commits Ghost placement (at cursor position if inside context, or spawn position where menu opened if outside)
        if self._ghost_node_type and event.key() in (Qt.Key_Return, Qt.Key_Enter):
            global_pos = self.cursor().pos()
            view_pos = self.viewport().mapFromGlobal(global_pos)
            if self.viewport().rect().contains(view_pos):
                if self._ghost_item:
                    snapped = self._ghost_item.scenePos()
                else:
                    scene_pos = self.mapToScene(view_pos)
                    snapped = self._snap_and_align_pos(scene_pos)
            else:
                # If cursor is outside the nodegraph context window, place at the position where the menu opened
                spawn_pos = getattr(self, "_ghost_spawn_pos", None)
                if spawn_pos is not None:
                    snapped = self._snap_and_align_pos(spawn_pos)
                else:
                    center_view_pos = self.viewport().rect().center()
                    center_scene = self.mapToScene(center_view_pos)
                    snapped = self._snap_and_align_pos(center_scene)

            self._commit_ghost_placement(snapped)
            event.accept()
            return

        # Enter on a selected diveable node (e.g. MaterialLibrary) dives into it
        if not self._ghost_node_type and event.key() in (Qt.Key_Return, Qt.Key_Enter):
            sel_nodes = [it for it in self.node_scene.selectedItems() if isinstance(it, NodeItem)]
            if len(sel_nodes) == 1:
                nd = sel_nodes[0].node
                if getattr(nd, "is_diveable", False) or getattr(nd, "node_type", "") == "material_library":
                    self.node_dive_requested.emit(nd.id)
                    event.accept()
                    return

        # Escape cancels Ghost placement or Alt+Drag duplication
        if event.key() == Qt.Key_Escape:
            if self._ghost_item:
                self._cancel_ghost_placement()
                event.accept()
                return
            if self._alt_drag_active:
                self._cancel_alt_drag()
                event.accept()
                return

        # Undo: Ctrl+Z
        if event.matches(QKeySequence.Undo) or (event.key() == Qt.Key_Z and event.modifiers() == Qt.ControlModifier):
            if self.undo_stack:
                self.undo_stack.undo()
                event.accept()
                return

        # Redo: Ctrl+Y or Ctrl+Shift+Z
        if (
            event.matches(QKeySequence.Redo)
            or (event.key() == Qt.Key_Y and event.modifiers() == Qt.ControlModifier)
            or (event.key() == Qt.Key_Z and event.modifiers() == (Qt.ControlModifier | Qt.ShiftModifier))
        ):
            if self.undo_stack:
                self.undo_stack.redo()
                event.accept()
                return

        # Cut tool toggle on 'Y'
        if event.key() == Qt.Key_Y and event.modifiers() == Qt.NoModifier and not event.isAutoRepeat():
            self._is_cut_mode = True
            self.setCursor(self._scissors_cursor)
            event.accept()
            return

        # Select All: Ctrl+A
        if event.matches(QKeySequence.SelectAll) or (event.key() == Qt.Key_A and event.modifiers() == Qt.ControlModifier):
            old_ids = {it.node.id for it in self.node_scene.selectedItems() if isinstance(it, NodeItem)}
            old_order = list(self._selection_order)
            for it in self.node_scene.node_items.values():
                it.setSelected(True)
            self._update_node_selection_ui()
            new_ids = {it.node.id for it in self.node_scene.selectedItems() if isinstance(it, NodeItem)}
            if self.undo_stack and old_ids != new_ids:
                self.undo_stack.push(
                    SelectNodesCommand(self, old_ids, new_ids, old_order, self._selection_order)
                )
            event.accept()
            return

        # Frame selection or whole graph on 'F'
        if event.key() == Qt.Key_F and not event.modifiers():
            selected = [it for it in self.node_scene.selectedItems() if isinstance(it, NodeItem)]
            if selected:
                rect = selected[0].sceneBoundingRect()
                for item in selected[1:]:
                    rect = rect.united(item.sceneBoundingRect())
                self.fitInView(rect.adjusted(-60, -60, 60, 60), Qt.KeepAspectRatio)
            else:
                items_rect = self.node_scene.itemsBoundingRect()
                if not items_rect.isEmpty():
                    self.fitInView(items_rect.adjusted(-60, -60, 60, 60), Qt.KeepAspectRatio)
            event.accept()
            return

        # Copy: Ctrl+C
        if event.matches(QKeySequence.Copy) or (event.key() == Qt.Key_C and event.modifiers() == Qt.ControlModifier):
            self.copy_selected()
            event.accept()
            return

        # Paste: Ctrl+V (at current mouse location)
        if event.matches(QKeySequence.Paste) or (event.key() == Qt.Key_V and event.modifiers() == Qt.ControlModifier):
            cursor_pos = self.mapFromGlobal(self.cursor().pos())
            scene_pos = self.mapToScene(cursor_pos)
            self.paste_at(scene_pos)
            event.accept()
            return

        if event.key() == Qt.Key_Tab:
            self.show_tab_menu()
            event.accept()
            return

        if event.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            selected_items = list(self.node_scene.selectedItems())
            if selected_items:
                sel_nodes = [item.node for item in selected_items if isinstance(item, NodeItem)]
                sel_conns = [item.connection for item in selected_items if isinstance(item, ConnectionItem) and item.connection]
                if self.undo_stack:
                    self.undo_stack.beginMacro("Delete Selection")
                    if sel_nodes:
                        self.undo_stack.push(DeleteNodesCommand(self.graph, sel_nodes))
                    for conn in sel_conns:
                        if not any(conn.source_node_id == n.id or conn.target_node_id == n.id for n in sel_nodes):
                            self.undo_stack.push(DisconnectCommand(self.graph, conn))
                    self.undo_stack.endMacro()
                else:
                    for n in sel_nodes:
                        self.graph.remove_node(n.id)
                    for conn in sel_conns:
                        self.graph.disconnect(conn)

                self.node_scene.clearSelection()
                self.node_scene.update()
                self.viewport().update()
            event.accept()
            return

        super().keyPressEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent):
        if event.button() == Qt.LeftButton:
            pos_pt = event.position().toPoint() if hasattr(event, "position") else event.pos()
            item = self.itemAt(pos_pt)
            # Let double-click on editable node name label (QGraphicsProxyWidget / QGraphicsTextItem) rename inline
            if item is not None and not isinstance(item, (QGraphicsProxyWidget, QGraphicsTextItem)):
                node_item = item
                while node_item is not None and not isinstance(node_item, NodeItem):
                    node_item = node_item.parentItem()
                if node_item is not None:
                    local_pt = node_item.mapFromScene(self.mapToScene(pos_pt))
                    if not (
                        node_item.display_flag_rect.contains(local_pt)
                        or node_item.bypass_flag_rect.contains(local_pt)
                    ):
                        nd = node_item.node
                        if getattr(nd, "is_diveable", False) or getattr(nd, "node_type", "") == "material_library":
                            self.node_dive_requested.emit(nd.id)
                            event.accept()
                            return
        super().mouseDoubleClickEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent):
        if event.key() == Qt.Key_Y:
            self._is_cut_mode = False
            if not self._is_cutting:
                self.setCursor(Qt.ArrowCursor)
            event.accept()
            return
        super().keyReleaseEvent(event)

