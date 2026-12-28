"""
Graphics item representing a wire / connection between sockets.
Supports Houdini Solaris rounded and straight wire styles, cut highlighting,
dashed insertion preview for 'Drop on Wire', and linear-break rewire dragging.
"""

from typing import Optional, Tuple
from PySide6.QtWidgets import QGraphicsPathItem
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QPainter, QPainterPath, QPen, QColor, QPolygonF, QBrush
from usd_composer.core.graph import NodeConnection
from usd_composer.ui.node_editor.socket_item import SocketItem


class ConnectionItem(QGraphicsPathItem):
    def __init__(
        self,
        connection: Optional[NodeConnection] = None,
        source_socket: Optional[SocketItem] = None,
        target_socket: Optional[SocketItem] = None,
        is_reversed_drag: bool = False,
        wire_style: str = "rounded",
        is_preview: bool = False,
    ):
        super().__init__()
        self.connection = connection
        self.source_socket = source_socket
        self.target_socket = target_socket
        self.temp_end_pos: Optional[QPointF] = None
        self.is_reversed_drag = is_reversed_drag
        self.is_cut_highlighted = False
        self.wire_style = wire_style
        self.is_preview = is_preview

        # Rewire drag state
        self.is_rewire_active: bool = False
        self.rewire_cursor_pos: Optional[QPointF] = None
        self.rewire_end_type: Optional[str] = None  # 'target' or 'source'
        self.rewire_snapped_pos: Optional[QPointF] = None

        # Arrow indicator for upward/backward wires
        self._is_upward: bool = False
        self._arrow_point: Optional[QPointF] = None

        self.setZValue(1 if not is_preview else 2)
        self.setFlag(QGraphicsPathItem.ItemIsSelectable, not is_preview)

        self.normal_color = QColor("#d47a24")
        self.selected_color = QColor("#ffbf42")
        self.cut_color = QColor("#ff3333")
        self.preview_color = QColor("#ffbf42")

        self.pen = QPen(self.normal_color, 2.5)
        self.pen.setCapStyle(Qt.RoundCap)
        self.setPen(self.pen)

        self.update_path()

    def set_wire_style(self, style: str):
        if self.wire_style != style:
            self.wire_style = style
            self.update_path()

    def set_temp_end_pos(self, pos: QPointF):
        self.temp_end_pos = pos
        self.update_path()

    def set_cut_highlight(self, highlight: bool):
        if self.is_cut_highlighted != highlight:
            self.is_cut_highlighted = highlight
            self.update()

    def start_rewire(self, cursor_pos: QPointF, end_type: Optional[str] = None):
        self.is_rewire_active = True
        self.rewire_cursor_pos = cursor_pos
        self.rewire_end_type = end_type
        self.rewire_snapped_pos = None
        self.update_path()

    def update_rewire(
        self,
        cursor_pos: QPointF,
        end_type: Optional[str] = None,
        snapped_pos: Optional[QPointF] = None,
    ):
        self.is_rewire_active = True
        self.rewire_cursor_pos = cursor_pos
        self.rewire_end_type = end_type
        self.rewire_snapped_pos = snapped_pos
        self.update_path()

    def finish_rewire(self):
        self.is_rewire_active = False
        self.rewire_cursor_pos = None
        self.rewire_end_type = None
        self.rewire_snapped_pos = None
        self.update_path()

    @staticmethod
    def calculate_styled_path(
        start_pos: QPointF, end_pos: QPointF, wire_style: str = "rounded"
    ) -> Tuple[QPainterPath, bool, Optional[QPointF]]:
        """
        Calculates Houdini Solaris-matching connection paths:
        - Downward connections (dy > 15.0):
            * 'rounded': Silky-smooth, continuous S-curve (cubic bezier) with zero sharp corners.
            * 'straight': Direct straight line with subtle aesthetic tangent easing at the roots.
        - Side-by-side connections (|dx| > 80.0, dy <= 15.0):
            * Wire curves up between the two nodes in the central gap, entering target from above.
        - Stacked / near-stacked upward connections (|dx| <= 80.0, dy <= 15.0):
            * Tight, compact side-clearance lane on the right side (+52px) with direction arrow '▲'.
        Returns: (path, is_upward, arrow_point)
        """
        x1, y1 = start_pos.x(), start_pos.y()
        x2, y2 = end_pos.x(), end_pos.y()
        dx = x2 - x1
        dy = y2 - y1

        path = QPainterPath()
        path.moveTo(start_pos)

        # -------------------------------------------------------------
        # CASE 1: Downward connection (Target is below source, dy > 15)
        # -------------------------------------------------------------
        if dy > 15.0:
            if abs(dx) < 2.0:
                path.lineTo(end_pos)
                return path, False, None

            if wire_style == "straight":
                # Direct line with subtle tangent easing at roots
                offset_y = max(24.0, min(dy * 0.3, 50.0))
                c1 = QPointF(x1, y1 + offset_y)
                c2 = QPointF(x2, y2 - offset_y)
                path.cubicTo(c1, c2, end_pos)
                return path, False, None

            # Wire style: 'rounded' (Smooth S-curve cubic bezier)
            offset_y = max(dy * 0.5, 30.0)
            c1 = QPointF(x1, y1 + offset_y)
            c2 = QPointF(x2, y2 - offset_y)
            path.cubicTo(c1, c2, end_pos)
            return path, False, None

        # -------------------------------------------------------------
        # CASE 2: Side-by-side nodes (|dx| > 80.0, dy <= 15.0)
        # Wire curves up between the two nodes!
        # -------------------------------------------------------------
        if abs(dx) > 80.0:
            x_mid = (x1 + x2) * 0.5
            y_mid = (y1 + y2) * 0.5
            y_bottom = max(y1, y2) + 20.0
            y_top = min(y1, y2) - 20.0

            # From source bottom, curves up through the gap
            c1 = QPointF(x1, y_bottom + 10.0)
            c2 = QPointF(x_mid, y_bottom + 10.0)
            path.cubicTo(c1, c2, QPointF(x_mid, y_mid))

            # From midpoint, curves into target top
            c3 = QPointF(x_mid, y_top - 10.0)
            c4 = QPointF(x2, y_top - 10.0)
            path.cubicTo(c3, c4, end_pos)

            arrow_pt = QPointF(x_mid, y_mid)
            return path, True, arrow_pt

        # -------------------------------------------------------------
        # CASE 3: Stacked / near-stacked upward connection (|dx| <= 80.0, dy <= 15.0)
        # Compact side-clearance lane on the right side
        # Node WIDTH is 86 (half-width 43), lane at +52px is tight and sleek
        # -------------------------------------------------------------
        x_lane = max(x1, x2) + 52.0

        # Compact bottom U-turn
        y_bottom = y1 + 18.0
        c1 = QPointF(x1, y_bottom + 8.0)
        c2 = QPointF(x_lane, y_bottom + 8.0)
        path.cubicTo(c1, c2, QPointF(x_lane, y1))

        # Ascending straight line along x_lane
        path.lineTo(x_lane, y2)

        # Compact top U-turn into destination top socket
        y_top = y2 - 18.0
        c3 = QPointF(x_lane, y_top - 8.0)
        c4 = QPointF(x2, y_top - 8.0)
        path.cubicTo(c3, c4, end_pos)

        arrow_pt = QPointF(x_lane, (y1 + y2) * 0.5)
        return path, True, arrow_pt

    def update_path(self):
        if self.is_reversed_drag:
            fixed_pos = self.target_socket.get_scene_pos() if self.target_socket else QPointF(0, 0)
            moving_pos = self.temp_end_pos or fixed_pos
            start_pos = moving_pos
            end_pos = fixed_pos
        else:
            start_pos = (
                self.source_socket.get_scene_pos()
                if self.source_socket
                else QPointF(0, 0)
            )
            end_pos = (
                self.target_socket.get_scene_pos()
                if self.target_socket
                else (self.temp_end_pos or start_pos)
            )

        if self.is_rewire_active:
            if self.rewire_snapped_pos and self.rewire_end_type:
                if self.rewire_end_type == "target":
                    path, is_up, arrow_pt = self.calculate_styled_path(start_pos, self.rewire_snapped_pos, self.wire_style)
                else:
                    path, is_up, arrow_pt = self.calculate_styled_path(self.rewire_snapped_pos, end_pos, self.wire_style)
                self._is_upward = is_up
                self._arrow_point = arrow_pt
                self.setPath(path)
                return

            if self.rewire_cursor_pos:
                if self.rewire_end_type == "target":
                    path, is_up, arrow_pt = self.calculate_styled_path(start_pos, self.rewire_cursor_pos, self.wire_style)
                    self._is_upward = is_up
                    self._arrow_point = arrow_pt
                    self.setPath(path)
                    return
                if self.rewire_end_type == "source":
                    path, is_up, arrow_pt = self.calculate_styled_path(self.rewire_cursor_pos, end_pos, self.wire_style)
                    self._is_upward = is_up
                    self._arrow_point = arrow_pt
                    self.setPath(path)
                    return
                # Linear breakpoint at cursor: Source -> Cursor -> Target
                path = QPainterPath()
                path.moveTo(start_pos)
                path.lineTo(self.rewire_cursor_pos)
                path.lineTo(end_pos)
                self._is_upward = False
                self._arrow_point = None
                self.setPath(path)
                return

        if self.target_socket and self.target_socket.socket_def.multi_input and self.scene() and not self.is_preview:
            sc = self.scene()
            siblings = [
                it for it in getattr(sc, "connection_items", [])
                if it.target_socket is self.target_socket and not it.is_preview
            ]
            graph = getattr(sc, "graph", None)
            if graph is not None and len(siblings) > 1:
                conn_order = {id(c): i for i, c in enumerate(graph.connections)}
                siblings.sort(key=lambda it: conn_order.get(id(it.connection), 999999))
            if len(siblings) > 1 and self in siblings:
                idx = siblings.index(self)
                span = min(34.0, (len(siblings) - 1) * 8.0)
                t = idx / float(len(siblings) - 1) - 0.5
                end_pos = QPointF(end_pos.x() + t * span, end_pos.y())

        path, is_up, arrow_pt = self.calculate_styled_path(start_pos, end_pos, self.wire_style)
        self._is_upward = is_up
        self._arrow_point = arrow_pt
        self.setPath(path)

    def distance_to_point(self, pt: QPointF) -> float:
        """Calculates approximate distance from point to connection curve."""
        path = self.path()
        min_dist = float("inf")
        steps = 40
        for i in range(steps + 1):
            sample_pt = path.pointAtPercent(i / float(steps))
            dist = (pt - sample_pt).manhattanLength()
            if dist < min_dist:
                min_dist = dist
        return min_dist

    def paint(self, painter: QPainter, option, widget=None):
        painter.setRenderHint(QPainter.Antialiasing)
        if self.is_rewire_active:
            self.pen.setColor(self.selected_color)
            self.pen.setWidthF(3.0)
            self.pen.setStyle(Qt.SolidLine if self.rewire_snapped_pos else Qt.DashLine)
        elif self.is_preview:
            # Drop on wire prospective connection: dashed yellow line
            self.pen.setColor(self.preview_color)
            self.pen.setWidthF(2.5)
            self.pen.setStyle(Qt.DashLine)
        elif self.is_cut_highlighted:
            self.pen.setColor(self.cut_color)
            self.pen.setWidthF(3.5)
            self.pen.setStyle(Qt.SolidLine)
        elif self.isSelected():
            self.pen.setColor(self.selected_color)
            self.pen.setWidthF(3.5)
            self.pen.setStyle(Qt.SolidLine)
        else:
            self.pen.setColor(self.normal_color)
            self.pen.setWidthF(2.5)
            self.pen.setStyle(Qt.SolidLine)

        painter.setPen(self.pen)
        painter.drawPath(self.path())

        # Draw direction arrow for upward wires (Image 1, 2, 3)
        if self._is_upward and self._arrow_point:
            painter.save()
            painter.setBrush(QBrush(self.pen.color()))
            painter.setPen(Qt.NoPen)
            x = self._arrow_point.x()
            y = self._arrow_point.y()
            tip = QPointF(x, y - 7.0)
            base_l = QPointF(x - 5.5, y + 5.0)
            base_r = QPointF(x + 5.5, y + 5.0)
            arrow_poly = QPolygonF([tip, base_l, base_r])
            painter.drawPolygon(arrow_poly)
            painter.restore()
