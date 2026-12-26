"""
Graphics item representing node input and output sockets.
"""

from PySide6.QtWidgets import QGraphicsItem
from PySide6.QtCore import QRectF, QPointF
from PySide6.QtGui import QPainter, QColor, QPen, QBrush
from usd_composer.nodes.base import SocketDef


class SocketItem(QGraphicsItem):
    RADIUS = 3.5

    def __init__(self, node_item, socket_def: SocketDef, is_input: bool):
        super().__init__(node_item)
        self.node_item = node_item
        self.socket_def = socket_def
        self.is_input = is_input
        self.is_connected = False
        self._hovered = False

        self.setAcceptHoverEvents(True)
        self.setZValue(5)

    def boundingRect(self) -> QRectF:
        if self.socket_def.multi_input:
            return QRectF(-25, -self.RADIUS - 4, 50, (self.RADIUS + 4) * 2)
        r = self.RADIUS + 4
        return QRectF(-r, -r, 2 * r, 2 * r)

    def paint(self, painter: QPainter, option, widget=None):
        painter.setRenderHint(QPainter.Antialiasing)

        # Houdini Solaris socket colors: round dot matching node top/bottom center
        if self._hovered:
            fill_color = QColor("#55bbee")
            pen_color = QColor("#ffffff")
        elif self.is_connected:
            fill_color = QColor("#4ea8de")
            pen_color = QColor("#1e1e1e")
        else:
            fill_color = QColor("#999999")
            pen_color = QColor("#333333")

        painter.setBrush(QBrush(fill_color))
        painter.setPen(QPen(pen_color, 1.0))
        if self.socket_def.multi_input:
            painter.drawRoundedRect(QRectF(-22.0, -self.RADIUS, 44.0, self.RADIUS * 2.0), self.RADIUS, self.RADIUS)
        else:
            painter.drawEllipse(QPointF(0, 0), self.RADIUS, self.RADIUS)

    def hoverEnterEvent(self, event):
        self._hovered = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event):
        self._hovered = False
        self.update()
        super().hoverLeaveEvent(event)

    def get_scene_pos(self) -> QPointF:
        return self.mapToScene(QPointF(0, 0))
