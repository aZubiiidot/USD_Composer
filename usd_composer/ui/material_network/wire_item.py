"""
Horizontal cubic Bezier wire items for left-to-right shader connections,
supporting proximity distance queries, preview mode, and rewire dimming.
"""

from __future__ import annotations

import math
from typing import Optional

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainterPath, QPen
from PySide6.QtWidgets import QGraphicsItem, QGraphicsPathItem, QStyle, QStyleOptionGraphicsItem

from usd_composer.ui.material_network.port_item import MaterialPortItem, get_port_color


class MaterialWireItem(QGraphicsPathItem):
    """Horizontal cubic Bezier connection between an output port and an input port."""

    def __init__(
        self,
        conn_id: Optional[str] = None,
        source_port: Optional[MaterialPortItem] = None,
        target_port: Optional[MaterialPortItem] = None,
        data_type: str = "float",
        is_preview: bool = False,
    ) -> None:
        super().__init__()
        self.conn_id = conn_id
        self.source_port = source_port
        self.target_port = target_port
        self.data_type = data_type
        self.is_preview = is_preview
        self._is_rewiring = False
        self._temp_start: Optional[QPointF] = None
        self._temp_end: Optional[QPointF] = None

        self.setZValue(1.5 if is_preview else 1.0)
        if conn_id is not None and not is_preview:
            self.setFlag(QGraphicsItem.ItemIsSelectable, True)
        self.setAcceptHoverEvents(not is_preview)
        self.is_hovered = False
        self.update_path()

    def set_temp_endpoints(self, p0: QPointF, p1: QPointF) -> None:
        self._temp_start = p0
        self._temp_end = p1
        self.update_path()

    def start_rewire(self) -> None:
        self._is_rewiring = True
        self.setOpacity(0.28)
        self.update_path()

    def finish_rewire(self) -> None:
        self._is_rewiring = False
        self.setOpacity(1.0)
        self.update_path()

    def distance_to_point(self, pt: QPointF) -> float:
        p = self.path()
        if p.isEmpty():
            return 1e9
        best = 1e9
        for i in range(21):
            sample = p.pointAtPercent(i / 20.0)
            d = math.hypot(sample.x() - pt.x(), sample.y() - pt.y())
            if d < best:
                best = d
        return best

    def update_path(self) -> None:
        if self.source_port is not None and self.target_port is not None:
            p0 = self.source_port.get_scene_center()
            p1 = self.target_port.get_scene_center()
            self.data_type = self.source_port.data_type
        elif self._temp_start is not None and self._temp_end is not None:
            p0 = self._temp_start
            p1 = self._temp_end
        else:
            return

        dx = max(48.0, abs(p1.x() - p0.x()) * 0.5)
        path = QPainterPath(p0)
        path.cubicTo(
            QPointF(p0.x() + dx, p0.y()),
            QPointF(p1.x() - dx, p1.y()),
            p1,
        )
        self.setPath(path)

        base_col = get_port_color(self.data_type)
        if self.is_preview:
            pen = QPen(QColor("#f5c242"), 2.4, Qt.DashLine)
        elif self.conn_id is None:
            pen = QPen(base_col, 2.2, Qt.DashLine)
        elif self.isSelected():
            pen = QPen(QColor("#e57e25"), 2.8)
        elif self.is_hovered:
            pen = QPen(base_col.lighter(135), 2.5)
        else:
            pen = QPen(base_col, 2.0)
        pen.setCapStyle(Qt.RoundCap)
        self.setPen(pen)

    def paint(self, painter, option, widget=None) -> None:
        # Strip Qt's default dashed selection bounding rectangle; selected state is shown via pen color
        opt = QStyleOptionGraphicsItem(option)
        opt.state &= ~QStyle.State_Selected
        super().paint(painter, opt, widget)

    def hoverEnterEvent(self, event) -> None:
        self.is_hovered = True
        self.update_path()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        self.is_hovered = False
        self.update_path()
        super().hoverLeaveEvent(event)

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemSelectedHasChanged:
            self.update_path()
        return super().itemChange(change, value)
