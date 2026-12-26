"""
Graphics items for MaterialBuilder containers and left-to-right ShaderNodeInstance cards.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import shiboken6
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsObject,
    QGraphicsTextItem,
)

from usd_composer.core.material_network import (
    BUILDER_TYPE_META,
    MaterialBuilder,
    MaterialKitRegistry,
    ShaderNodeInstance,
    ShaderPortDef,
)
from usd_composer.ui.icon_manager import IconManager
from usd_composer.ui.material_network.port_item import MaterialPortItem


class _InlineRenameItem(QGraphicsTextItem):
    """Editable node title supporting Enter/FocusOut commit and Escape cancel."""

    def __init__(self, text: str, parent: QGraphicsItem, on_commit) -> None:
        super().__init__(text, parent)
        self._on_commit = on_commit
        self._orig = text
        self._editing = False
        self._committing = False
        self._cancelled = False
        self.setDefaultTextColor(QColor("#f0f0f0"))
        font = QFont("Segoe UI", 9, QFont.Bold)
        self.setFont(font)

    def start_edit(self) -> None:
        if not shiboken6.isValid(self):
            return
        self._orig = self.toPlainText()
        self._editing = True
        self._committing = False
        self._cancelled = False
        self.setTextInteractionFlags(Qt.TextEditorInteraction)
        self.setFocus()
        cursor = self.textCursor()
        cursor.select(cursor.SelectionType.Document)
        self.setTextCursor(cursor)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            if shiboken6.isValid(self):
                self.clearFocus()
            event.accept()
            return
        if event.key() == Qt.Key_Escape:
            self._cancelled = True
            if shiboken6.isValid(self):
                self.setPlainText(self._orig)
                self.clearFocus()
            event.accept()
            return
        super().keyPressEvent(event)

    def focusOutEvent(self, event) -> None:
        if not shiboken6.isValid(self):
            return
        was_editing = self._editing and not self._committing
        self._editing = False
        self.setTextInteractionFlags(Qt.NoTextInteraction)
        cursor = self.textCursor()
        cursor.clearSelection()
        self.setTextCursor(cursor)
        super().focusOutEvent(event)
        if not was_editing or not shiboken6.isValid(self):
            self._cancelled = False
            return
        if self._cancelled:
            self._cancelled = False
            self.setPlainText(self._orig)
            return
        self._committing = True
        sc = self.scene()
        defer_ctx = sc.defer_rebuild() if (sc is not None and hasattr(sc, "defer_rebuild")) else None
        try:
            if defer_ctx is not None:
                with defer_ctx:
                    new_txt = self.toPlainText().strip()
                    if self._on_commit is not None:
                        self._on_commit(new_txt)
            else:
                new_txt = self.toPlainText().strip()
                if self._on_commit is not None:
                    self._on_commit(new_txt)
        finally:
            if shiboken6.isValid(self):
                self._committing = False


class MaterialBuilderItem(QGraphicsObject):
    """Top-level Material Builder card (double-click to dive in, F2/title-dblclick to rename)."""

    WIDTH = 220.0
    HEIGHT = 74.0

    def __init__(self, builder: MaterialBuilder, mat_prefix: str = "/World/materials") -> None:
        super().__init__()
        self.builder = builder
        self.mat_prefix = mat_prefix
        self.setPos(builder.position[0], builder.position[1])
        self.setFlags(
            QGraphicsItem.ItemIsMovable
            | QGraphicsItem.ItemIsSelectable
            | QGraphicsItem.ItemSendsGeometryChanges
        )
        self.setZValue(2)

        nice_type, accent_hex = BUILDER_TYPE_META.get(builder.builder_type, ("MaterialX Builder", "#e57e25"))
        self.nice_type = nice_type
        self.accent_color = QColor(accent_hex)

        self.title_item = _InlineRenameItem(builder.name, self, self._commit_rename)
        self.title_item.setPos(34.0, 7.0)
        self.error_badge_rect: Optional[QRectF] = None
        self.fallback_badge_rect: Optional[QRectF] = None
        self._last_diag_tip: Optional[str] = None
        self.setAcceptHoverEvents(True)
        self.sync_diagnostic_tooltip()

    def get_diagnostic_state(self) -> Tuple[Optional[str], Optional[str]]:
        err = getattr(self.builder, "last_error", None)
        fb = getattr(self.builder, "gl_fallback_reason", None)
        try:
            from usd_composer.renderer.material_compiler import MaterialCompiler
            mpath = self.builder.get_material_prim_path(self.mat_prefix)
            diag = MaterialCompiler.get_material_diagnostic(mpath)
            if diag:
                if diag.get("error") and not err:
                    err = diag.get("error")
                if diag.get("gl_fallback_reason") and not fb:
                    fb = diag.get("gl_fallback_reason")
        except Exception:
            pass
        return (str(err).strip() if err else None, str(fb).strip() if fb else None)

    def sync_diagnostic_tooltip(self) -> None:
        err, fb = self.get_diagnostic_state()
        parts: List[str] = []
        if err:
            parts.append(f"Error: {err}")
        if fb:
            parts.append(f"OpenGL Fallback: {fb}")
        tip = "\n".join(parts)
        if tip != (self._last_diag_tip or ""):
            self._last_diag_tip = tip or None
            self.setToolTip(tip)

    def hoverEnterEvent(self, event) -> None:
        self.sync_diagnostic_tooltip()
        super().hoverEnterEvent(event)

    def _commit_rename(self, new_name: str) -> None:
        if not shiboken6.isValid(self):
            return
        sc = self.scene()
        clean_req = (new_name or "").strip()
        if not clean_req or clean_req == self.builder.name:
            if shiboken6.isValid(self.title_item):
                self.title_item.setPlainText(self.builder.name)
            return
        if sc is not None and hasattr(sc, "rename_builder"):
            final_name = sc.rename_builder(self.builder.id, clean_req)
            if shiboken6.isValid(self) and shiboken6.isValid(self.title_item):
                self.title_item.setPlainText(final_name)
                self.update()

    def begin_rename(self) -> None:
        self.title_item.start_edit()

    def boundingRect(self) -> QRectF:
        return QRectF(0.0, 0.0, self.WIDTH, self.HEIGHT)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        painter.setRenderHint(QPainter.Antialiasing, True)
        rect = self.boundingRect()
        enabled = bool(self.builder.get_param_value("enabled", True))
        err_msg, fb_msg = self.get_diagnostic_state()

        bg = QColor("#2a2a2a") if enabled else QColor("#1f1f1f")
        painter.setBrush(QBrush(bg))
        if err_msg:
            border_pen = QPen(QColor("#e53935"), 2.0)
        elif self.isSelected():
            border_pen = QPen(QColor("#e57e25"), 2.0)
        elif fb_msg:
            border_pen = QPen(QColor("#d9a326"), 1.6)
        else:
            border_pen = QPen(QColor("#484848"), 1.2)
        painter.setPen(border_pen)
        painter.drawRoundedRect(rect, 6.0, 6.0)

        # Left accent strip
        strip_path = QPainterPath()
        strip_path.addRoundedRect(QRectF(1.0, 1.0, 6.0, self.HEIGHT - 2.0), 3.0, 3.0)
        painter.fillPath(strip_path, self.accent_color)

        # Builder kit SVG icon
        kit_renderer = IconManager.get_material_builder_renderer(self.builder.builder_type)
        if kit_renderer is not None and kit_renderer.isValid():
            kit_renderer.render(painter, QRectF(12.0, 7.0, 18.0, 18.0))

        # Subtitle: Builder Type + node count
        painter.setPen(self.accent_color)
        painter.setFont(QFont("Segoe UI", 8))
        n_count = len(self.builder.nodes)
        painter.drawText(QRectF(14.0, 31.0, self.WIDTH - 24.0, 16.0), Qt.AlignLeft | Qt.AlignVCenter, f"{self.nice_type}  ({n_count} nodes)")

        # Output USD material path
        painter.setPen(QColor("#8a8a8a"))
        painter.setFont(QFont("Segoe UI", 7))
        mpath = self.builder.get_material_prim_path(self.mat_prefix)
        painter.drawText(QRectF(14.0, 49.0, self.WIDTH - 24.0, 16.0), Qt.AlignLeft | Qt.AlignVCenter, mpath)

        # Error ('!') / OpenGL Fallback ('GL') header status badges
        right_cursor = self.WIDTH - 6.0
        if err_msg:
            e_rect = QRectF(right_cursor - 14.0, 6.0, 14.0, 14.0)
            self.error_badge_rect = e_rect
            painter.setBrush(QBrush(QColor("#e53935")))
            painter.setPen(QPen(QColor("#ffffff"), 1.0))
            painter.drawEllipse(e_rect)
            painter.setPen(QColor("#ffffff"))
            painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
            painter.drawText(e_rect, Qt.AlignCenter, "!")
            right_cursor -= 18.0
        else:
            self.error_badge_rect = None

        if fb_msg:
            fb_rect = QRectF(right_cursor - 22.0, 6.0, 22.0, 14.0)
            self.fallback_badge_rect = fb_rect
            painter.setBrush(QBrush(QColor("#eab308")))
            painter.setPen(QPen(QColor("#b8860b"), 0.9))
            painter.drawRoundedRect(fb_rect, 3.0, 3.0)
            painter.setPen(QColor("#181818"))
            painter.setFont(QFont("Segoe UI", 7, QFont.Bold))
            painter.drawText(fb_rect, Qt.AlignCenter, "GL")
        else:
            self.fallback_badge_rect = None

    def mouseDoubleClickEvent(self, event) -> None:
        if event.pos().y() <= 28.0 and self.title_item.boundingRect().contains(event.pos() - self.title_item.pos()):
            self.begin_rename()
            event.accept()
            return
        sc = self.scene()
        if sc is not None and hasattr(sc, "request_dive"):
            sc.request_dive(self.builder.id)
        event.accept()

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionHasChanged:
            p = self.pos()
            self.builder.position = (float(p.x()), float(p.y()))
        return super().itemChange(change, value)


class MaterialShaderNodeItem(QGraphicsObject):
    """
    Left-to-right shader node card inside a MaterialBuilder:
    - Header with inline-renameable name + type badge + [+/-] port expand button
    - 3-state port visibility (collapsed shows connected + primary ports; expanded shows all)
    - Supports wire drop directly onto the body to open the searchable PortPickerPopup
    """

    WIDTH = 220.0
    HEADER_H = 38.0
    PORT_ROW_H = 18.0
    BOTTOM_PAD = 8.0

    def __init__(self, shader_node: ShaderNodeInstance, connected_input_names: Optional[Set[str]] = None) -> None:
        super().__init__()
        self.shader_node = shader_node
        self._connected_inputs: Set[str] = set(connected_input_names or ())
        self.input_ports: Dict[str, MaterialPortItem] = {}
        self.output_ports: Dict[str, MaterialPortItem] = {}
        self._visible_inputs: List[ShaderPortDef] = []
        self._visible_outputs: List[ShaderPortDef] = []
        self._height = 70.0
        self._expand_btn_rect = QRectF(self.WIDTH - 24.0, 7.0, 18.0, 18.0)

        self.setPos(shader_node.position[0], shader_node.position[1])
        self.setFlags(
            QGraphicsItem.ItemIsMovable
            | QGraphicsItem.ItemIsSelectable
            | QGraphicsItem.ItemSendsGeometryChanges
        )
        self.setZValue(2)

        self.title_item = _InlineRenameItem(shader_node.name, self, self._commit_rename)
        self.title_item.setPos(26.0, 3.0)
        spec = MaterialKitRegistry.get_instance().get_spec(shader_node.spec_id)
        self._category: str = spec.category if spec else ("Output" if shader_node.is_output_node else "")
        self.error_badge_rect: Optional[QRectF] = None
        self.fallback_badge_rect: Optional[QRectF] = None
        self._last_diag_tip: Optional[str] = None
        self.setAcceptHoverEvents(True)

        self.rebuild_ports(self._connected_inputs)
        self.sync_diagnostic_tooltip()

    def get_diagnostic_state(self) -> Tuple[Optional[str], Optional[str]]:
        err = getattr(self.shader_node, "last_error", None)
        fb = getattr(self.shader_node, "gl_fallback_reason", None)
        builder = getattr(self.shader_node, "_builder", None)
        if builder is not None and self.shader_node.is_output_node:
            if not err and getattr(builder, "last_error", None):
                any_child_err = any(getattr(n, "last_error", None) for n in builder.nodes.values() if not n.is_output_node)
                if not any_child_err:
                    err = getattr(builder, "last_error", None)
            if not fb and getattr(builder, "gl_fallback_reason", None):
                any_child_fb = any(getattr(n, "gl_fallback_reason", None) for n in builder.nodes.values() if not n.is_output_node)
                if not any_child_fb:
                    fb = getattr(builder, "gl_fallback_reason", None)
        return (str(err).strip() if err else None, str(fb).strip() if fb else None)

    def sync_diagnostic_tooltip(self) -> None:
        err, fb = self.get_diagnostic_state()
        parts: List[str] = []
        if err:
            parts.append(f"Error: {err}")
        if fb:
            parts.append(f"OpenGL Fallback: {fb}")
        tip = "\n".join(parts)
        if tip != (self._last_diag_tip or ""):
            self._last_diag_tip = tip or None
            self.setToolTip(tip)

    def hoverEnterEvent(self, event) -> None:
        self.sync_diagnostic_tooltip()
        super().hoverEnterEvent(event)

    def _commit_rename(self, new_name: str) -> None:
        if not shiboken6.isValid(self):
            return
        sc = self.scene()
        clean_req = (new_name or "").strip()
        if not clean_req or clean_req == self.shader_node.name:
            if shiboken6.isValid(self.title_item):
                self.title_item.setPlainText(self.shader_node.name)
            return
        if sc is not None and hasattr(sc, "rename_shader_node"):
            final_name = sc.rename_shader_node(self.shader_node.id, clean_req)
            if shiboken6.isValid(self) and shiboken6.isValid(self.title_item):
                self.title_item.setPlainText(final_name)
                self.update()

    def begin_rename(self) -> None:
        self.title_item.start_edit()

    def rebuild_ports(self, connected_input_names: Optional[Set[str]] = None) -> None:
        if connected_input_names is not None:
            self._connected_inputs = set(connected_input_names)

        for p in list(self.input_ports.values()) + list(self.output_ports.values()):
            if p.scene() is not None:
                p.scene().removeItem(p)
        self.input_ports.clear()
        self.output_ports.clear()

        all_in = self.shader_node.get_input_ports()
        all_out = self.shader_node.get_output_ports()

        if self.shader_node.expanded_ports or len(all_in) <= 6:
            self._visible_inputs = list(all_in)
        else:
            vis = [
                p for p in all_in
                if p.name in self._connected_inputs or p.is_primary
            ]
            if not vis:
                vis = all_in[:4]
            self._visible_inputs = vis

        self._visible_outputs = list(all_out)
        rows = max(len(self._visible_inputs), len(self._visible_outputs), 1)
        self.prepareGeometryChange()
        self._height = self.HEADER_H + rows * self.PORT_ROW_H + self.BOTTOM_PAD

        for idx, pdef in enumerate(self._visible_inputs):
            y = self.HEADER_H + idx * self.PORT_ROW_H + self.PORT_ROW_H * 0.5
            pitem = MaterialPortItem(
                node_id=self.shader_node.id,
                port_name=pdef.name,
                port_label=pdef.label,
                data_type=pdef.data_type,
                direction="input",
                parent=self,
            )
            pitem.setPos(0.0, y)
            self.input_ports[pdef.name] = pitem

        for idx, pdef in enumerate(self._visible_outputs):
            y = self.HEADER_H + idx * self.PORT_ROW_H + self.PORT_ROW_H * 0.5
            pitem = MaterialPortItem(
                node_id=self.shader_node.id,
                port_name=pdef.name,
                port_label=pdef.label,
                data_type=pdef.data_type,
                direction="output",
                parent=self,
            )
            pitem.setPos(self.WIDTH, y)
            self.output_ports[pdef.name] = pitem

        self.update()

    def boundingRect(self) -> QRectF:
        return QRectF(-6.0, 0.0, self.WIDTH + 12.0, self._height)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        painter.setRenderHint(QPainter.Antialiasing, True)
        body_rect = QRectF(0.0, 0.0, self.WIDTH, self._height)
        err_msg, fb_msg = self.get_diagnostic_state()

        bg = QColor("#2c241d") if self.shader_node.is_output_node else QColor("#232323")
        painter.setBrush(QBrush(bg))
        if err_msg:
            pen = QPen(QColor("#e53935"), 2.0)
        elif self.isSelected():
            pen = QPen(QColor("#e57e25"), 2.0)
        elif fb_msg:
            pen = QPen(QColor("#d9a326"), 1.6)
        else:
            pen = QPen(QColor("#444444"), 1.2)
        painter.setPen(pen)
        painter.drawRoundedRect(body_rect, 5.0, 5.0)

        # Header background
        hdr_path = QPainterPath()
        hdr_path.addRoundedRect(QRectF(1.0, 1.0, self.WIDTH - 2.0, self.HEADER_H - 2.0), 4.0, 4.0)
        hdr_col = QColor("#4d3219") if self.shader_node.is_output_node else QColor("#2e2e2e")
        painter.fillPath(hdr_path, hdr_col)

        # Category SVG icon
        cat_renderer = IconManager.get_material_category_renderer(
            getattr(self.shader_node, "category", self._category)
        )
        if cat_renderer is not None and cat_renderer.isValid():
            cat_renderer.render(painter, QRectF(8.0, 6.0, 15.0, 15.0))

        # Subtitle (nice_name + signature)
        sig = self.shader_node.signature
        sub = self.shader_node.nice_name
        if sig and sig != "default":
            sub = f"{sub} [{sig}]"
        painter.setPen(QColor("#9a9a9a"))
        painter.setFont(QFont("Segoe UI", 7))
        painter.drawText(QRectF(26.0, 21.0, self.WIDTH - 54.0, 14.0), Qt.AlignLeft | Qt.AlignVCenter, sub)

        # Expand / Collapse button when node has > 6 inputs
        all_in = self.shader_node.get_input_ports()
        has_expand_btn = len(all_in) > 6
        if has_expand_btn:
            painter.setBrush(QBrush(QColor("#3a3a3a")))
            painter.setPen(QPen(QColor("#5a5a5a"), 1.0))
            painter.drawRoundedRect(self._expand_btn_rect, 3.0, 3.0)
            ports_renderer = IconManager.get_svg_renderer("material_network/ports_toggle.svg")
            if ports_renderer is not None and ports_renderer.isValid():
                ports_renderer.render(painter, self._expand_btn_rect.adjusted(2.5, 2.5, -2.5, -2.5))
            else:
                painter.setPen(QColor("#e0e0e0"))
                painter.setFont(QFont("Segoe UI", 9, QFont.Bold))
                sym = "−" if self.shader_node.expanded_ports else "+"
                painter.drawText(self._expand_btn_rect, Qt.AlignCenter, sym)

        # Error ('!') / OpenGL Fallback ('GL') header status badges
        right_cursor = self.WIDTH - 28.0 if has_expand_btn else self.WIDTH - 6.0
        if err_msg:
            e_rect = QRectF(right_cursor - 14.0, 7.0, 14.0, 14.0)
            self.error_badge_rect = e_rect
            painter.setBrush(QBrush(QColor("#e53935")))
            painter.setPen(QPen(QColor("#ffffff"), 1.0))
            painter.drawEllipse(e_rect)
            painter.setPen(QColor("#ffffff"))
            painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
            painter.drawText(e_rect, Qt.AlignCenter, "!")
            right_cursor -= 18.0
        else:
            self.error_badge_rect = None

        if fb_msg:
            fb_rect = QRectF(right_cursor - 22.0, 7.0, 22.0, 14.0)
            self.fallback_badge_rect = fb_rect
            painter.setBrush(QBrush(QColor("#eab308")))
            painter.setPen(QPen(QColor("#b8860b"), 0.9))
            painter.drawRoundedRect(fb_rect, 3.0, 3.0)
            painter.setPen(QColor("#181818"))
            painter.setFont(QFont("Segoe UI", 7, QFont.Bold))
            painter.drawText(fb_rect, Qt.AlignCenter, "GL")
        else:
            self.fallback_badge_rect = None

        # Port labels
        painter.setFont(QFont("Segoe UI", 8))
        for idx, pdef in enumerate(self._visible_inputs):
            y = self.HEADER_H + idx * self.PORT_ROW_H
            painter.setPen(QColor("#d0d0d0"))
            painter.drawText(QRectF(10.0, y, self.WIDTH * 0.56, self.PORT_ROW_H), Qt.AlignLeft | Qt.AlignVCenter, pdef.label)

        for idx, pdef in enumerate(self._visible_outputs):
            y = self.HEADER_H + idx * self.PORT_ROW_H
            painter.setPen(QColor("#d0d0d0"))
            painter.drawText(QRectF(self.WIDTH * 0.44, y, self.WIDTH * 0.56 - 10.0, self.PORT_ROW_H), Qt.AlignRight | Qt.AlignVCenter, pdef.label)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and len(self.shader_node.get_input_ports()) > 6:
            if self._expand_btn_rect.contains(event.pos()):
                self.shader_node.expanded_ports = not self.shader_node.expanded_ports
                sc = self.scene()
                if sc is not None and hasattr(sc, "refresh_node_ports"):
                    sc.refresh_node_ports(self.shader_node.id)
                else:
                    self.rebuild_ports()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.pos().y() <= 24.0:
            self.begin_rename()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionHasChanged:
            p = self.pos()
            self.shader_node.position = (float(p.x()), float(p.y()))
            sc = self.scene()
            if sc is not None and hasattr(sc, "update_wires_for_node"):
                sc.update_wires_for_node(self.shader_node.id)
        return super().itemChange(change, value)
