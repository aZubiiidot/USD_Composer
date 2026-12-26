"""
Interactive QGraphicsView for Material Network (pan, zoom, Tab/RMB menu, shortcuts).
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QBrush, QColor, QKeyEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QApplication, QGraphicsPathItem, QGraphicsTextItem, QGraphicsView, QMenu

from usd_composer.ui.material_network.node_item import MaterialBuilderItem, MaterialShaderNodeItem
from usd_composer.ui.material_network.scene import MaterialNetworkScene
from usd_composer.ui.material_network.tab_menu import MaterialTabMenu


class MaterialNetworkView(QGraphicsView):
    """Pannable, zoomable left-to-right shader network canvas."""

    def __init__(self, scene: MaterialNetworkScene, parent=None) -> None:
        super().__init__(scene, parent)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setRenderHint(QPainter.Antialiasing, True)
        self.setViewportUpdateMode(QGraphicsView.FullViewportUpdate)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.RubberBandDrag)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setBackgroundBrush(QBrush(QColor("#181818")))

        self._panning = False
        self._pan_start = QPoint()
        self._zoom = 1.0
        self._tab_menu: Optional[MaterialTabMenu] = None
        self._pending_spawn_pos = QPointF(0.0, 0.0)
        self._is_cut_mode = False
        self._is_cutting = False
        self._cut_path = QPainterPath()
        self._cut_path_item: Optional[QGraphicsPathItem] = None
        self._is_alt_dragging = False
        self._alt_drag_last_scene = QPointF(0.0, 0.0)

    def focusNextPrevChild(self, next: bool) -> bool:
        """Prevent Qt from stealing Tab for focus navigation."""
        return False

    def event(self, event: QEvent) -> bool:
        """Intercept Tab and ShortcutOverride events cleanly before Qt navigation/menu shortcuts steal them."""
        if event.type() == QEvent.ShortcutOverride and isinstance(event, QKeyEvent):
            sc: MaterialNetworkScene = self.scene()
            focus_it = sc.focusItem() if sc else None
            if event.modifiers() & Qt.ControlModifier and event.key() in (
                Qt.Key_C, Qt.Key_V, Qt.Key_D, Qt.Key_A, Qt.Key_Z, Qt.Key_Y
            ):
                event.accept()
                return True
            if event.key() == Qt.Key_Escape and isinstance(focus_it, QGraphicsTextItem) and (
                focus_it.textInteractionFlags() & Qt.TextEditorInteraction
            ):
                event.accept()
                return True
        if event.type() == QEvent.KeyPress and event.key() == Qt.Key_Tab:
            sc: MaterialNetworkScene = self.scene()
            focus_it = sc.focusItem() if sc else None
            if not (isinstance(focus_it, QGraphicsTextItem) and (focus_it.textInteractionFlags() & Qt.TextEditorInteraction)):
                self.open_tab_menu()
                return True
        return super().event(event)

    def drawBackground(self, painter: QPainter, rect) -> None:
        super().drawBackground(painter, rect)
        minor = 24
        major = minor * 5
        left = int(rect.left()) - (int(rect.left()) % minor)
        top = int(rect.top()) - (int(rect.top()) % minor)

        painter.setPen(QPen(QColor("#202020"), 1.0))
        x = left
        while x < rect.right():
            if x % major != 0:
                painter.drawLine(x, int(rect.top()), x, int(rect.bottom()))
            x += minor
        y = top
        while y < rect.bottom():
            if y % major != 0:
                painter.drawLine(int(rect.left()), y, int(rect.right()), y)
            y += minor

        painter.setPen(QPen(QColor("#282828"), 1.0))
        x = left - (left % major)
        while x < rect.right():
            painter.drawLine(x, int(rect.top()), x, int(rect.bottom()))
            x += major
        y = top - (top % major)
        while y < rect.bottom():
            painter.drawLine(int(rect.left()), y, int(rect.right()), y)
            y += major

    def _ensure_tab_menu(self) -> MaterialTabMenu:
        if self._tab_menu is None:
            self._tab_menu = MaterialTabMenu(self)
            self._tab_menu.item_chosen.connect(self._on_tab_item_chosen)
        return self._tab_menu

    def open_tab_menu(self, global_pos: Optional[QPoint] = None, scene_pos: Optional[QPointF] = None) -> None:
        sc: MaterialNetworkScene = self.scene()
        if sc.library_node is None:
            return
        if global_pos is None:
            cursor_local = self.viewport().mapFromGlobal(self.cursor().pos())
            if self.viewport().rect().contains(cursor_local):
                global_pos = self.cursor().pos()
                scene_pos = self.mapToScene(cursor_local)
            else:
                center = self.viewport().rect().center()
                global_pos = self.viewport().mapToGlobal(center)
                scene_pos = self.mapToScene(center)
        elif scene_pos is None:
            scene_pos = self.mapToScene(self.viewport().mapFromGlobal(global_pos))

        self._pending_spawn_pos = scene_pos
        menu = self._ensure_tab_menu()
        if sc.active_builder_id is None:
            menu.open_for_builders(global_pos)
        else:
            b = sc.get_active_builder()
            if b is not None:
                menu.open_for_kit(b.builder_type, global_pos)

    def _on_tab_item_chosen(self, item_id: str) -> None:
        sc: MaterialNetworkScene = self.scene()
        if sc.active_builder_id is None:
            sc.create_builder_at(item_id, self._pending_spawn_pos)
        else:
            sc.create_shader_node_at(item_id, self._pending_spawn_pos)

    def frame_all(self) -> None:
        sc = self.scene()
        items = [it for it in sc.items() if isinstance(it, (MaterialBuilderItem, MaterialShaderNodeItem))]
        if not items:
            self.resetTransform()
            self._zoom = 1.0
            self.centerOn(0.0, 0.0)
            return
        bounds = items[0].sceneBoundingRect()
        for it in items[1:]:
            bounds = bounds.united(it.sceneBoundingRect())
        bounds.adjust(-80.0, -80.0, 80.0, 80.0)
        self.fitInView(bounds, Qt.KeepAspectRatio)

    def wheelEvent(self, event) -> None:
        factor = 1.15 if event.angleDelta().y() > 0 else (1.0 / 1.15)
        new_z = self._zoom * factor
        if 0.15 <= new_z <= 3.5:
            self._zoom = new_z
            self.scale(factor, factor)
        event.accept()

    def mousePressEvent(self, event) -> None:
        if self._is_cut_mode and event.button() == Qt.LeftButton:
            sc: MaterialNetworkScene = self.scene()
            if sc is not None and sc.active_builder_id is not None:
                scene_pos = self.mapToScene(event.pos())
                self._is_cutting = True
                self._cut_path = QPainterPath()
                self._cut_path.moveTo(scene_pos)
                if self._cut_path_item is not None:
                    sc.removeItem(self._cut_path_item)
                self._cut_path_item = QGraphicsPathItem(self._cut_path)
                cut_pen = QPen(QColor("#e54848"), 2.2, Qt.DashLine)
                cut_pen.setCapStyle(Qt.RoundCap)
                self._cut_path_item.setPen(cut_pen)
                self._cut_path_item.setZValue(100.0)
                sc.addItem(self._cut_path_item)
                event.accept()
                return
        # Alt + Left-click on a Builder or Shader node -> Alt+Drag Duplicate!
        if event.button() == Qt.LeftButton and (event.modifiers() == Qt.AltModifier):
            hit = self.itemAt(event.pos())
            node_hit = hit
            while node_hit is not None and not isinstance(node_hit, (MaterialBuilderItem, MaterialShaderNodeItem)):
                node_hit = node_hit.parentItem()
            if node_hit is not None:
                sc: MaterialNetworkScene = self.scene()
                if sc is not None:
                    if not node_hit.isSelected():
                        sc.clearSelection()
                        node_hit.setSelected(True)
                    cloned_ids = sc.clone_selected_in_place_for_alt_drag()
                    if cloned_ids:
                        self._is_alt_dragging = True
                        self._alt_drag_last_scene = self.mapToScene(event.pos())
                        self.setCursor(Qt.ClosedHandCursor)
                        event.accept()
                        return

        if event.button() == Qt.MiddleButton or (event.button() == Qt.LeftButton and (event.modifiers() & Qt.AltModifier)):
            self._panning = True
            self._pan_start = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._is_alt_dragging:
            sc: MaterialNetworkScene = self.scene()
            cur_scene = self.mapToScene(event.pos())
            delta = cur_scene - self._alt_drag_last_scene
            self._alt_drag_last_scene = cur_scene
            if sc is not None:
                for it in sc.selectedItems():
                    if isinstance(it, (MaterialBuilderItem, MaterialShaderNodeItem)):
                        it.setPos(it.pos() + delta)
            event.accept()
            return
        if self._is_cutting and self._cut_path_item is not None:
            scene_pos = self.mapToScene(event.pos())
            self._cut_path.lineTo(scene_pos)
            self._cut_path_item.setPath(self._cut_path)
            event.accept()
            return
        if self._panning:
            delta = event.pos() - self._pan_start
            self._pan_start = event.pos()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._is_alt_dragging and event.button() == Qt.LeftButton:
            self._is_alt_dragging = False
            self.setCursor(Qt.ArrowCursor)
            sc: MaterialNetworkScene = self.scene()
            if sc is not None:
                sc.commit_alt_drag_undo()
            event.accept()
            return
        if self._is_cutting and event.button() == Qt.LeftButton:
            self._is_cutting = False
            sc: MaterialNetworkScene = self.scene()
            if self._cut_path_item is not None and sc is not None:
                sc.removeItem(self._cut_path_item)
                self._cut_path_item = None
            if sc is not None:
                sc.cut_wires_along_path(self._cut_path)
            self._cut_path = QPainterPath()
            if not self._is_cut_mode:
                self.setCursor(Qt.ArrowCursor)
            event.accept()
            return
        if self._panning:
            self._panning = False
            self.setCursor(Qt.ArrowCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def contextMenuEvent(self, event) -> None:
        sc: MaterialNetworkScene = self.scene()
        if sc.library_node is None:
            return
        scene_pos = self.mapToScene(event.pos())
        hit = self.itemAt(event.pos())
        node_hit = hit
        while node_hit is not None and not isinstance(node_hit, (MaterialBuilderItem, MaterialShaderNodeItem)):
            node_hit = node_hit.parentItem()

        # Right-click on empty canvas opens the exact same categorized + type-to-filter menu as Tab
        if node_hit is None:
            self.open_tab_menu(event.globalPos(), scene_pos)
            return

        menu = QMenu(self)
        if isinstance(node_hit, MaterialBuilderItem):
            b = node_hit.builder
            menu.addAction("Dive In (Enter)", lambda: sc.request_dive(b.id))
            menu.addAction("Rename (F2)", node_hit.begin_rename)
            menu.addAction("Duplicate (Ctrl+D)", sc.duplicate_selected)
            menu.addAction(
                "Copy Material Prim Path",
                lambda: QApplication.clipboard().setText(b.get_material_prim_path(sc._mat_prefix())),
            )
            menu.addAction("Delete (Del)", sc.delete_selected)
        elif isinstance(node_hit, MaterialShaderNodeItem):
            menu.addAction("Rename (F2)", node_hit.begin_rename)
            menu.addAction("Duplicate (Ctrl+D)", sc.duplicate_selected)
            menu.addAction("Delete (Del)", sc.delete_selected)
        menu.exec(event.globalPos())

    def keyPressEvent(self, event) -> None:
        sc: MaterialNetworkScene = self.scene()
        focus_it = sc.focusItem()
        if isinstance(focus_it, QGraphicsTextItem) and (focus_it.textInteractionFlags() & Qt.TextEditorInteraction):
            super().keyPressEvent(event)
            return

        key = event.key()
        if key == Qt.Key_Tab:
            self.open_tab_menu()
            event.accept()
            return
        if key in (Qt.Key_Delete, Qt.Key_Backspace):
            if key == Qt.Key_Backspace and not sc.selectedItems():
                sc.jump_up_requested.emit()
            else:
                sc.delete_selected()
            event.accept()
            return
        if key == Qt.Key_A and (event.modifiers() & Qt.ControlModifier):
            sc.select_all()
            event.accept()
            return
        if key == Qt.Key_C and (event.modifiers() & Qt.ControlModifier):
            sc.copy_selected()
            event.accept()
            return
        if key == Qt.Key_V and (event.modifiers() & Qt.ControlModifier):
            cursor_local = self.viewport().mapFromGlobal(self.cursor().pos())
            if self.viewport().rect().contains(cursor_local):
                paste_pos = self.mapToScene(cursor_local)
            else:
                paste_pos = None
            sc.paste_clipboard(target_pos=paste_pos, record_undo=True)
            event.accept()
            return
        if key == Qt.Key_Z and (event.modifiers() & Qt.ControlModifier):
            if sc.undo_stack is not None:
                if event.modifiers() & Qt.ShiftModifier:
                    sc.undo_stack.redo()
                else:
                    sc.undo_stack.undo()
            event.accept()
            return
        if key == Qt.Key_Y and (event.modifiers() & Qt.ControlModifier):
            if sc.undo_stack is not None:
                sc.undo_stack.redo()
            event.accept()
            return
        if key == Qt.Key_D and (event.modifiers() & Qt.ControlModifier):
            sc.duplicate_selected()
            event.accept()
            return
        if key == Qt.Key_F2 and event.modifiers() == Qt.NoModifier:
            for it in sc.selectedItems():
                if isinstance(it, (MaterialBuilderItem, MaterialShaderNodeItem)):
                    it.begin_rename()
                    break
            event.accept()
            return
        if key in (Qt.Key_Return, Qt.Key_Enter) and sc.active_builder_id is None:
            for it in sc.selectedItems():
                if isinstance(it, MaterialBuilderItem):
                    sc.request_dive(it.builder.id)
                    break
            event.accept()
            return
        if key == Qt.Key_U and event.modifiers() == Qt.NoModifier:
            sc.jump_up_requested.emit()
            event.accept()
            return
        if key == Qt.Key_L and event.modifiers() == Qt.NoModifier and sc.active_builder_id is not None:
            sc.auto_layout_active()
            event.accept()
            return
        if key == Qt.Key_Y and not event.isAutoRepeat() and event.modifiers() == Qt.NoModifier:
            self._is_cut_mode = True
            self.setCursor(Qt.CrossCursor)
            event.accept()
            return
        if key == Qt.Key_F and event.modifiers() == Qt.NoModifier:
            self.frame_all()
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if event.key() == Qt.Key_Y and not event.isAutoRepeat():
            self._is_cut_mode = False
            if not self._is_cutting:
                self.setCursor(Qt.ArrowCursor)
            event.accept()
            return
        super().keyReleaseEvent(event)
