"""
Graphics item representing a true Houdini Solaris (LOP) style node.
Design matches SideFX Houdini Solaris network view exactly:
- Wide pill/capsule body (86x24 px) with rounded outer border
- Exactly 1 marker line on left and right borders of the bypass and display flags
- Color fill neatly clipped strictly behind the marker line
- Hover effects:
  - Node body lightens slightly when mouse hovers over it
  - Display flag area fills with a soft translucent blue when hovered
  - Bypass flag area fills with a soft translucent yellow when hovered
- Center circle holding the node's SVG icon (e.g. primitive.svg)
- Display Flag: large circular ring centered on the node with bright blue right flag tab
- Bypass Flag: bright yellow angled left flag tab
- Right-side node title and cyan sub-label (prim path / fps)
- Input socket at top center, output socket at bottom center
"""

import os
from typing import Dict, List, Optional
from PySide6.QtWidgets import (
    QGraphicsItem,
    QStyleOptionGraphicsItem,
    QWidget,
    QGraphicsSceneHoverEvent,
    QGraphicsProxyWidget,
    QLineEdit,
)
from PySide6.QtCore import QRectF, QPointF, QSizeF, Qt
from PySide6.QtGui import (
    QPainter,
    QColor,
    QPen,
    QBrush,
    QFont,
    QPainterPath,
)
from PySide6.QtSvg import QSvgRenderer
from usd_composer.nodes.base import BaseNode
from usd_composer.ui.icon_manager import IconManager
from usd_composer.ui.node_editor.socket_item import SocketItem


class NodeNameEditWidget(QLineEdit):
    """
    Transparent, inline-editable node name label widget.
    Draws a Houdini-style orange border only when focused/editing.
    Only commits on Enter/Return; Escape cancels all pending edits.
    """
    def __init__(self, node_item: "NodeItem", parent=None):
        super().__init__(node_item.node.name, parent)
        self.node_item = node_item
        self.setFont(QFont("Segoe UI", 10, QFont.Normal))
        self.setFrame(False)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setReadOnly(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self._initial_name = node_item.node.name
        self._committing = False
        self._last_focus_state = None
        self._last_bypass_state = None

        # Connect edit signals: ONLY Enter commits!
        self.returnPressed.connect(lambda: self._commit(return_focus_to_view=True))
        self.textChanged.connect(self._resize_to_contents)
        self._update_appearance(force=True)

    def _update_appearance(self, force: bool = False):
        is_bypass = bool(getattr(self.node_item.node, "bypass_flag", False))
        has_foc = bool(self.hasFocus() and not self.isReadOnly())
        if not force and is_bypass == self._last_bypass_state and has_foc == self._last_focus_state:
            return
        self._last_bypass_state = is_bypass
        self._last_focus_state = has_foc
        text_color = "#888888" if is_bypass else "#f0f0f0"

        if has_foc:
            self.setStyleSheet(f"""
                QLineEdit {{
                    background-color: #181818;
                    color: {text_color};
                    border: 1px solid #e57e25;
                    border-radius: 2px;
                    padding: 1px 4px;
                }}
            """)
        else:
            self.setStyleSheet(f"""
                QLineEdit {{
                    background: transparent;
                    color: {text_color};
                    border: 1px solid transparent;
                    padding: 1px 4px;
                }}
            """)
        self._resize_to_contents()

    def _resize_to_contents(self):
        fm = self.fontMetrics()
        text = self.text() or self.placeholderText() or "node"
        width = fm.horizontalAdvance(text) + 20
        target_size = QSizeF(max(width, 60), 22)

        self.setFixedSize(target_size.toSize())

        # Also strictly update the QGraphicsProxyWidget geometry so it doesn't clip!
        if hasattr(self.node_item, "name_proxy") and self.node_item.name_proxy:
            proxy = self.node_item.name_proxy
            proxy.setMinimumSize(target_size)
            proxy.setMaximumSize(target_size)
            proxy.resize(target_size)

    def _finish_edit_focus(self, return_focus_to_view: bool):
        self.deselect()
        self.setReadOnly(True)
        scene = self.node_item.scene()
        if hasattr(self.node_item, "name_proxy") and self.node_item.name_proxy:
            self.node_item.name_proxy.clearFocus()
        if scene:
            scene.setFocusItem(None)
            scene.clearFocus()
        self.clearFocus()
        if return_focus_to_view and scene and scene.views():
            scene.views()[0].setFocus(Qt.OtherFocusReason)
        self._update_appearance(force=True)
        self.update()

    def focusInEvent(self, event):
        self._initial_name = self.node_item.node.name
        self.setReadOnly(False)
        super().focusInEvent(event)
        self._update_appearance(force=True)

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        if not self._committing:
            self._commit(return_focus_to_view=False)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self._committing = True
            try:
                self.setText(self._initial_name)
                self._finish_edit_focus(return_focus_to_view=True)
            finally:
                self._committing = False
            event.accept()
            return
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self._commit(return_focus_to_view=True)
            event.accept()
            return
        super().keyPressEvent(event)

    def _commit(self, return_focus_to_view: bool = False):
        if self._committing:
            return
        self._committing = True
        try:
            new_name = self.text().strip()
            self._finish_edit_focus(return_focus_to_view=return_focus_to_view)

            if new_name and new_name != self.node_item.node.name:
                old_name = self.node_item.node.name
                scene = self.node_item.scene()
                view = scene.views()[0] if (scene and scene.views()) else None
                main_win = view.window() if view else None
                graph = getattr(main_win, "graph", None) if main_win else None
                if graph is not None and any(
                    n is not self.node_item.node and n.name == new_name
                    for n in graph.nodes.values()
                ):
                    self.setText(old_name)
                    return

                self._initial_name = new_name
                panel = getattr(main_win, "param_panel", None) if main_win else None
                undo_stack = getattr(main_win, "undo_stack", None) if main_win else None
                if undo_stack is not None:
                    from usd_composer.core.undo import RenameNodeCommand
                    undo_stack.push(
                        RenameNodeCommand(
                            self.node_item.node,
                            old_name,
                            new_name,
                            graph=graph,
                            panel=panel,
                            scene=scene,
                        )
                    )
                else:
                    self.node_item.node.name = new_name
                    if panel is not None:
                        if getattr(panel, "current_node", None) is self.node_item.node:
                            panel.name_edit.setText(new_name)
                        panel.node_renamed.emit(old_name, new_name)
            else:
                self.setText(self.node_item.node.name)
        finally:
            self._committing = False



# Cache for loaded SVG icons to avoid re-reading disk (kept for legacy callers)
_ICON_RENDERER_CACHE: Dict[str, Optional[QSvgRenderer]] = {}


def get_node_svg_renderer(
    node_type: str,
    icon_name: Optional[str] = None,
    category: str = "",
) -> Optional[QSvgRenderer]:
    renderer = IconManager.get_node_svg_renderer(
        node_type, icon_name=icon_name, category=category
    )
    cache_key = f"{icon_name or ''}|{node_type}|{category}"
    _ICON_RENDERER_CACHE[cache_key] = renderer
    return renderer


class NodeItem(QGraphicsItem):
    WIDTH = 86.0
    HEIGHT = 24.0
    RADIUS = 6.0

    # Geometry for marker cuts (1 on left, 1 on right)
    LEFT_CUT_TOP = 14.0
    LEFT_CUT_BOTTOM = 11.0

    RIGHT_CUT_TOP = 72.0
    RIGHT_CUT_BOTTOM = 75.0

    def __init__(self, node: BaseNode):
        super().__init__()
        self.node = node

        self.setFlag(QGraphicsItem.ItemIsMovable, True)
        self.setFlag(QGraphicsItem.ItemIsSelectable, True)
        self.setFlag(QGraphicsItem.ItemSendsGeometryChanges, True)
        self.setAcceptHoverEvents(True)
        self.setZValue(3)

        self.setPos(self.node.pos_x, self.node.pos_y)

        # Hover states
        self._node_hovered = False
        self._display_flag_hovered = False
        self._bypass_flag_hovered = False

        # Sockets
        self.input_sockets: Dict[str, SocketItem] = {}
        self.output_sockets: Dict[str, SocketItem] = {}
        self._init_sockets()

        # Inline editable label widget via QGraphicsProxyWidget
        self.name_edit_widget = NodeNameEditWidget(self)
        self.name_proxy = QGraphicsProxyWidget(self)
        self.name_proxy.setWidget(self.name_edit_widget)
        self.name_proxy.setPos(self.WIDTH + 10, 1)

        # Flag button hitboxes (local coordinates)
        self.bypass_flag_rect = QRectF(0, 0, self.LEFT_CUT_TOP + 2, self.HEIGHT)
        self.display_flag_rect = QRectF(self.RIGHT_CUT_TOP - 2, 0, self.WIDTH - (self.RIGHT_CUT_TOP - 2), self.HEIGHT)
        self.error_badge_rect: Optional[QRectF] = None
        self._last_tooltip_error: Optional[str] = None
        self.sync_error_state()

    def sync_error_state(self) -> None:
        err = getattr(self.node, "last_error", None)
        err_str = str(err).strip() if err else ""
        if err_str != (self._last_tooltip_error or ""):
            self._last_tooltip_error = err_str or None
            self.setToolTip(f"Node Cook Error:\n{err_str}" if err_str else "")

    def _init_sockets(self):
        # Position input sockets on top center
        num_in = len(self.node.inputs)
        if num_in == 2 and self.node.inputs[1].multi_input and not self.node.inputs[0].multi_input:
            x_positions = [self.WIDTH * 0.20, self.WIDTH * 0.60]
            for s_def, x_pos in zip(self.node.inputs, x_positions):
                s_item = SocketItem(self, s_def, is_input=True)
                s_item.setPos(x_pos, -1)
                self.input_sockets[s_def.name] = s_item
        else:
            spacing_in = self.WIDTH / (num_in + 1)
            for i, s_def in enumerate(self.node.inputs):
                s_item = SocketItem(self, s_def, is_input=True)
                s_item.setPos((i + 1) * spacing_in, -1)
                self.input_sockets[s_def.name] = s_item

        # Position output sockets on bottom center
        num_out = len(self.node.outputs)
        spacing_out = self.WIDTH / (num_out + 1)
        for i, s_def in enumerate(self.node.outputs):
            s_item = SocketItem(self, s_def, is_input=False)
            s_item.setPos((i + 1) * spacing_out, self.HEIGHT + 1)
            self.output_sockets[s_def.name] = s_item

    def boundingRect(self) -> QRectF:
        # Strictly the capsule body + flags & ring!
        # Do not include the right-hand text so box-selection doesn't select the node by its name
        return QRectF(-25, -20, self.WIDTH + 50, self.HEIGHT + 40)

    def shape(self) -> QPainterPath:
        """Tight capsule hitbox so boundingRect margins never shield nearby wire ends."""
        path = QPainterPath()
        path.addRoundedRect(QRectF(0.0, 0.0, self.WIDTH, self.HEIGHT), self.RADIUS, self.RADIUS)
        return path

    def hoverEnterEvent(self, event: QGraphicsSceneHoverEvent):
        self._node_hovered = True
        self._check_flag_hover(event.pos())
        self.sync_error_state()
        self.update()
        super().hoverEnterEvent(event)

    def hoverMoveEvent(self, event: QGraphicsSceneHoverEvent):
        prev_df = self._display_flag_hovered
        prev_bp = self._bypass_flag_hovered
        self._check_flag_hover(event.pos())
        if self._display_flag_hovered != prev_df or self._bypass_flag_hovered != prev_bp:
            self.update()
        super().hoverMoveEvent(event)

    def hoverLeaveEvent(self, event: QGraphicsSceneHoverEvent):
        self._node_hovered = False
        self._display_flag_hovered = False
        self._bypass_flag_hovered = False
        self.update()
        super().hoverLeaveEvent(event)

    def _check_flag_hover(self, pos: QPointF):
        # Precise hover check against marker boundary
        x, y = pos.x(), pos.y()
        if 0 <= y <= self.HEIGHT:
            # Interpolated left marker X boundary
            left_t = y / self.HEIGHT
            left_marker_x = self.LEFT_CUT_TOP + left_t * (self.LEFT_CUT_BOTTOM - self.LEFT_CUT_TOP)
            self._bypass_flag_hovered = (0 <= x <= left_marker_x)

            # Interpolated right marker X boundary
            right_t = y / self.HEIGHT
            right_marker_x = self.RIGHT_CUT_TOP + right_t * (self.RIGHT_CUT_BOTTOM - self.RIGHT_CUT_TOP)
            self._display_flag_hovered = (right_marker_x <= x <= self.WIDTH)
        else:
            self._bypass_flag_hovered = False
            self._display_flag_hovered = False

    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget: Optional[QWidget] = None):
        painter.setRenderHint(QPainter.Antialiasing)

        center_x = self.WIDTH * 0.5
        center_y = self.HEIGHT * 0.5

        # -------------------------------------------------------------
        # 1. DISPLAY RING (Large outer blue disc with ring around node)
        # -------------------------------------------------------------
        if self.node.display_flag:
            ring_r = 24.0
            painter.setBrush(QBrush(QColor("#2d5f99")))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(QPointF(center_x, center_y), ring_r, ring_r)

            painter.setBrush(QBrush(QColor("#242424")))
            painter.drawEllipse(QPointF(center_x, center_y), ring_r - 6.0, ring_r - 6.0)

        # -------------------------------------------------------------
        # 2. SELECTION HALO (Houdini dark bluish/slate rounded rectangle)
        # -------------------------------------------------------------
        if self.isSelected():
            halo_rect = QRectF(-6, -6, self.WIDTH + 12, self.HEIGHT + 12)
            painter.setBrush(QBrush(QColor("#2b3a4a")))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(halo_rect, 10.0, 10.0)

        # -------------------------------------------------------------
        # 3. MAIN PILL CAPSULE BODY (with hover lightening)
        # -------------------------------------------------------------
        body_rect = QRectF(0, 0, self.WIDTH, self.HEIGHT)
        body_path = QPainterPath()
        body_path.addRoundedRect(body_rect, self.RADIUS, self.RADIUS)

        if self.node.bypass_flag:
            body_bg = QColor("#4c4c4c" if self._node_hovered else "#3d3d3d")
        else:
            body_bg = QColor("#dedede" if self._node_hovered else "#cccccc")

        painter.fillPath(body_path, QBrush(body_bg))

        # -------------------------------------------------------------
        # 4. BYPASS FLAG (Left yellow tab strictly bounded by marker line)
        # -------------------------------------------------------------
        bp_path = QPainterPath()
        bp_path.moveTo(0, 0)
        bp_path.lineTo(self.LEFT_CUT_TOP, 0)
        bp_path.lineTo(self.LEFT_CUT_BOTTOM, self.HEIGHT)
        bp_path.lineTo(0, self.HEIGHT)
        bp_path.closeSubpath()

        painter.save()
        painter.setClipPath(body_path)

        if self.node.bypass_flag:
            # Active bypass flag
            fill_c = QColor("#f5d020" if self._bypass_flag_hovered else "#e5c010")
            painter.fillPath(bp_path, QBrush(fill_c))
        elif self._bypass_flag_hovered:
            # Subtle hover preview when un-bypassed
            painter.fillPath(bp_path, QBrush(QColor(230, 195, 20, 90)))

        # -------------------------------------------------------------
        # 5. DISPLAY FLAG (Right blue tab strictly bounded by marker line)
        # -------------------------------------------------------------
        df_path = QPainterPath()
        df_path.moveTo(self.RIGHT_CUT_TOP, 0)
        df_path.lineTo(self.WIDTH, 0)
        df_path.lineTo(self.WIDTH, self.HEIGHT)
        df_path.lineTo(self.RIGHT_CUT_BOTTOM, self.HEIGHT)
        df_path.closeSubpath()

        if self.node.display_flag:
            # Active display flag
            fill_c = QColor("#3399ff" if self._display_flag_hovered else "#1e88e5")
            painter.fillPath(df_path, QBrush(fill_c))
        elif self._display_flag_hovered:
            # Subtle hover preview when not display node
            painter.fillPath(df_path, QBrush(QColor(30, 136, 229, 90)))

        # -------------------------------------------------------------
        # 6. EXACTLY ONE MARKER LINE ON LEFT AND ONE ON RIGHT
        # -------------------------------------------------------------
        marker_color = QColor("#707070" if not self.node.bypass_flag else "#222222")
        painter.setPen(QPen(marker_color, 1.2))

        # Exactly 1 Left marker line separating bypass area
        painter.drawLine(
            QPointF(self.LEFT_CUT_TOP, 0),
            QPointF(self.LEFT_CUT_BOTTOM, self.HEIGHT),
        )

        # Exactly 1 Right marker line separating display area
        painter.drawLine(
            QPointF(self.RIGHT_CUT_TOP, 0),
            QPointF(self.RIGHT_CUT_BOTTOM, self.HEIGHT),
        )

        painter.restore()

        # -------------------------------------------------------------
        # 7. PILL BORDER (Red alert border when cook error is active)
        # -------------------------------------------------------------
        err_msg = getattr(self.node, "last_error", None)
        has_error = bool(err_msg)
        if has_error:
            border_pen = QPen(QColor("#e53935"), 2.2)
        elif self.isSelected():
            border_pen = QPen(QColor("#d89e9e"), 1.6)
        else:
            border_pen = QPen(QColor("#1e1e1e"), 1.2)
        painter.setPen(border_pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawRoundedRect(body_rect, self.RADIUS, self.RADIUS)

        # -------------------------------------------------------------
        # 8. CENTER ICON (No circular background; renders full height if present)
        # -------------------------------------------------------------
        icon_cx = center_x
        icon_cy = center_y

        svg_renderer = get_node_svg_renderer(
            self.node.node_type,
            getattr(self.node, "icon_name", None),
            getattr(self.node, "category", ""),
        )
        if svg_renderer and svg_renderer.isValid():
            # Houdini Solaris icon sizing: ~19x19 px inside 24px capsule height
            icon_size = 19.0
            icon_rect = QRectF(icon_cx - icon_size * 0.5, icon_cy - icon_size * 0.5, icon_size, icon_size)
            svg_renderer.render(painter, icon_rect)
        # If no icon, leave blank body (white/light grey background)

        # -------------------------------------------------------------
        # 9. ERROR BADGE ('!') WHEN COOK FAILED
        # -------------------------------------------------------------
        if has_error:
            badge_cx = self.WIDTH - 7.0
            badge_cy = -5.0
            badge_r = 7.0
            badge_rect = QRectF(badge_cx - badge_r, badge_cy - badge_r, badge_r * 2.0, badge_r * 2.0)
            self.error_badge_rect = badge_rect
            painter.setBrush(QBrush(QColor("#e53935")))
            painter.setPen(QPen(QColor("#ffffff"), 1.2))
            painter.drawEllipse(badge_rect)
            painter.setPen(QColor("#ffffff"))
            painter.setFont(QFont("Segoe UI", 9, QFont.Bold))
            painter.drawText(badge_rect, Qt.AlignCenter, "!")
        else:
            self.error_badge_rect = None

        # Update text item color only if bypass state changed or text desynced
        if hasattr(self, "name_edit_widget"):
            self.name_edit_widget._update_appearance()
            if self.name_edit_widget.isReadOnly() and self.name_edit_widget.text() != self.node.name:
                self.name_edit_widget.setText(self.node.name)

    def itemChange(self, change: QGraphicsItem.GraphicsItemChange, value):
        if change == QGraphicsItem.ItemPositionChange and self.scene():
            new_pos = value
            scene = self.scene()
            if not getattr(self, "_suppress_snap", False):
                # Check snap to grid
                if getattr(scene, "snap_to_grid", False):
                    grid = getattr(scene, "GRID_SIZE", 24)
                    new_x = round(new_pos.x() / grid) * grid
                    new_y = round(new_pos.y() / grid) * grid
                    new_pos = QPointF(new_x, new_y)

                # Check alignment guides with other nodes (if single selected node or active dragged item)
                # Alignment snap threshold: 8px
                align_thresh = 8.0
                cur_x = new_pos.x()
                cur_y = new_pos.y()

                for nid, other_item in getattr(scene, "node_items", {}).items():
                    if other_item == self or other_item.isSelected():
                        continue
                    oth_pos = other_item.pos()
                    # Horizontal row alignment (same Y)
                    if abs(cur_y - oth_pos.y()) <= align_thresh:
                        cur_y = oth_pos.y()
                    # Vertical column alignment (same X)
                    if abs(cur_x - oth_pos.x()) <= align_thresh:
                        cur_x = oth_pos.x()

                new_pos = QPointF(cur_x, cur_y)

            self.node.pos_x = new_pos.x()
            self.node.pos_y = new_pos.y()
            if hasattr(scene, "update_wires_for_node"):
                scene.update_wires_for_node(self.node.id)
            return new_pos

        return super().itemChange(change, value)

    def mousePressEvent(self, event):
        pos = event.pos()
        # Click on right flag area -> toggle display flag
        if self._display_flag_hovered or self.display_flag_rect.contains(pos):
            event.accept()
            if hasattr(self.scene(), "on_display_flag_clicked"):
                self.scene().on_display_flag_clicked(self.node.id)
            return

        # Click on left flag area -> toggle bypass flag (across selection if multiple selected)
        if self._bypass_flag_hovered or self.bypass_flag_rect.contains(pos):
            event.accept()
            scene = self.scene()
            new_state = not self.node.bypass_flag
            target_items = [self]
            if scene and self.isSelected():
                sel = [it for it in scene.selectedItems() if isinstance(it, NodeItem)]
                if len(sel) > 1:
                    target_items = sel
            target_nodes = [it.node for it in target_items]

            view = scene.views()[0] if (scene and scene.views()) else None
            undo_stack = getattr(view, "undo_stack", None) if view else None
            graph = getattr(self.node, "graph", None)
            if undo_stack is not None and graph is not None:
                from usd_composer.core.undo import SetNodesBypassCommand
                undo_stack.push(SetNodesBypassCommand(graph, target_nodes, new_state))
            else:
                for n in target_nodes:
                    n.bypass_flag = new_state
                    if graph is not None:
                        graph._mark_node_and_downstream_dirty(n.id)
                    else:
                        n.mark_dirty()
                if graph is not None:
                    graph._notify_dirty()
                elif scene and hasattr(scene, "on_node_dirtied"):
                    scene.on_node_dirtied()

            for it in target_items:
                it.update()
            return

        super().mousePressEvent(event)
