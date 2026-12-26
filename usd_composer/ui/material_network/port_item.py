"""
Type-color-coded input/output port graphics items for the Material Network editor.
"""

from __future__ import annotations

from typing import Dict

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QPen
from PySide6.QtWidgets import QGraphicsEllipseItem


PORT_TYPE_COLORS: Dict[str, str] = {
    "float": "#56d4e8",
    "int": "#6eb5c0",
    "integer": "#6eb5c0",
    "bool": "#7fa8c9",
    "boolean": "#7fa8c9",
    "color3": "#88d47a",
    "color4": "#68b85c",
    "vector2": "#e8cf56",
    "vector3": "#e8b44c",
    "normal3": "#6c8ce6",
    "vector4": "#d99243",
    "matrix": "#c48ce8",
    "matrix33": "#c48ce8",
    "matrix44": "#c48ce8",
    "filename": "#b388eb",
    "string": "#b388eb",
    "surfaceshader": "#e57e25",
    "displacementshader": "#e05a47",
    "volumeshader": "#9d7ae8",
    "lightshader": "#f2d65c",
    "bsdf": "#5c9ce6",
    "edf": "#f2c14e",
    "vdf": "#9d7ae8",
}

_SCALAR_VECTOR_TYPES = {
    "float", "int", "integer", "bool", "boolean",
    "color3", "color4", "vector2", "vector3", "normal3", "vector4",
}


def get_port_color(data_type: str) -> QColor:
    return QColor(PORT_TYPE_COLORS.get((data_type or "").lower(), "#999999"))


def are_port_types_compatible(src_type: str, dst_type: str) -> bool:
    s = (src_type or "").lower()
    d = (dst_type or "").lower()
    if not s or not d or s == d:
        return True
    if s in _SCALAR_VECTOR_TYPES and d in _SCALAR_VECTOR_TYPES:
        return True
    return False


class MaterialPortItem(QGraphicsEllipseItem):
    """Circular left (input) or right (output) port connector on a shader node."""

    RADIUS = 5.0

    def __init__(
        self,
        node_id: str,
        port_name: str,
        port_label: str,
        data_type: str,
        direction: str,
        parent=None,
    ) -> None:
        r = self.RADIUS
        super().__init__(-r, -r, r * 2.0, r * 2.0, parent)
        self.node_id = node_id
        self.port_name = port_name
        self.port_label = port_label
        self.data_type = data_type
        self.direction = direction  # "input" | "output"
        self.is_hovered = False

        self.base_color = get_port_color(data_type)
        self.setAcceptHoverEvents(True)
        self.setZValue(3)
        self.setCursor(Qt.CrossCursor)
        self.setToolTip(f"{port_label} ({port_name}: {data_type})")
        self._update_style()

    def _update_style(self) -> None:
        if self.is_hovered:
            self.setBrush(QBrush(self.base_color.lighter(135)))
            self.setPen(QPen(QColor("#ffffff"), 1.6))
        else:
            self.setBrush(QBrush(self.base_color))
            self.setPen(QPen(QColor("#141414"), 1.2))

    def hoverEnterEvent(self, event) -> None:
        self.is_hovered = True
        self._update_style()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        self.is_hovered = False
        self._update_style()
        super().hoverLeaveEvent(event)

    def get_scene_center(self) -> QPointF:
        return self.mapToScene(QPointF(0.0, 0.0))

    def shape(self):
        from PySide6.QtGui import QPainterPath
        path = QPainterPath()
        pad = 4.0
        r = self.RADIUS + pad
        path.addEllipse(QRectF(-r, -r, r * 2.0, r * 2.0))
        return path
