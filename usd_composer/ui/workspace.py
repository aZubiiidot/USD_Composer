"""
Houdini Solaris-style Splitter + PaneTab docking workspace system.
Supports top tabs, Pin (selection lock) button per tab, Close 'X' button per tab,
right-click context menu to add tabs next to current tab or split panes,
drag-and-drop docking (center tabify or edge split), and keyboard shortcuts.
"""

from __future__ import annotations
import uuid
from typing import Optional, Callable, List, Dict
from PySide6.QtWidgets import (
    QWidget,
    QTabWidget,
    QTabBar,
    QSplitter,
    QHBoxLayout,
    QPushButton,
    QMenu,
    QApplication,
)
from PySide6.QtCore import Qt, QObject, Signal, QPoint, QRect, QMimeData, QSize
from PySide6.QtGui import (
    QPainter,
    QColor,
    QPen,
    QBrush,
    QDrag,
    QMouseEvent,
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
)

from usd_composer.ui.icon_manager import IconManager

PANEL_TYPES: Dict[str, str] = {
    "viewport": "3D Viewport",
    "node_editor": "Node Editor",
    "parameters": "Parameters",
    "scene_tree": "Scene Graph Tree",
    "scene_details": "Scene Graph Details",
    "scene_layers": "Scene Graph Layers",
    "ascii_inspector": "ASCII Inspector",
}

PANEL_TYPE_ICON_MAP: Dict[str, str] = {
    "viewport": "panels/panel_viewport.svg",
    "node_editor": "panels/panel_node_editor.svg",
    "parameters": "panels/panel_parameters.svg",
    "scene_tree": "panels/panel_scene_tree.svg",
    "scene_details": "panels/panel_scene_details.svg",
    "scene_layers": "panels/panel_scene_layers.svg",
    "ascii_inspector": "panels/panel_ascii.svg",
}

TAB_MIME_TYPE = "application/x-usdcomposer-tab"


class PanelInstance:
    """Metadata wrapper tracking a single panel widget instance and its Pin state."""

    def __init__(self, panel_type: str, title: str, widget: QWidget):
        self.id: str = str(uuid.uuid4())
        self.panel_type: str = panel_type
        self.title: str = title
        self.widget: QWidget = widget
        self.is_pinned: bool = False
        self.pinned_node_id: Optional[str] = None
        self.pinned_prim_path: Optional[str] = None


class TabControlButtons(QWidget):
    """Compact [Pin] and [X] buttons embedded on the right side of each tab."""

    pin_toggled = Signal(bool)
    close_clicked = Signal()

    def __init__(self, is_pinned: bool = False, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 0, 0, 0)
        layout.setSpacing(2)

        self.pin_btn = QPushButton("", self)
        self.pin_btn.setCheckable(True)
        self.pin_btn.setChecked(is_pinned)
        self.pin_btn.setFixedSize(16, 16)
        self.pin_btn.setIconSize(QSize(12, 12))
        self.pin_btn.setToolTip("Pin panel (Lock current node/prim selection)")
        self._update_pin_style(is_pinned)
        self.pin_btn.toggled.connect(self._on_pin_toggled)
        layout.addWidget(self.pin_btn)

        self.close_btn = QPushButton("", self)
        self.close_btn.setIcon(IconManager.get_icon("panels/tab_close.svg", 12))
        self.close_btn.setIconSize(QSize(12, 12))
        self.close_btn.setFixedSize(16, 16)
        self.close_btn.setToolTip("Close Tab")
        self.close_btn.setStyleSheet("""
            QPushButton {
                background: transparent;
                border: none;
                color: #888888;
                font-size: 7pt;
                font-weight: bold;
                padding: 0px;
                min-height: 14px;
            }
            QPushButton:hover {
                background: #c93b2b;
                color: #ffffff;
                border-radius: 2px;
            }
        """)
        self.close_btn.clicked.connect(self.close_clicked.emit)
        layout.addWidget(self.close_btn)

    def _on_pin_toggled(self, checked: bool):
        self._update_pin_style(checked)
        self.pin_toggled.emit(checked)

    def _update_pin_style(self, pinned: bool):
        self.pin_btn.setIcon(IconManager.get_icon("panels/pin_on.svg" if pinned else "panels/pin_off.svg", 12))
        if pinned:
            self.pin_btn.setStyleSheet("""
                QPushButton {
                    background: #e57e25;
                    border: 1px solid #ff9d47;
                    border-radius: 2px;
                    color: #ffffff;
                    font-size: 6.5pt;
                    padding: 0px;
                    min-height: 14px;
                }
            """)
        else:
            self.pin_btn.setStyleSheet("""
                QPushButton {
                    background: transparent;
                    border: none;
                    color: #777777;
                    font-size: 6.5pt;
                    padding: 0px;
                    min-height: 14px;
                }
                QPushButton:hover {
                    background: #383838;
                    color: #dddddd;
                    border-radius: 2px;
                }
            """)


class DraggableTabBar(QTabBar):
    """TabBar supporting right-click menu to add/split tabs and drag-out for docking."""

    context_menu_requested = Signal(int, QPoint)  # tab_index, global_pos
    tab_drag_started = Signal(int)                # tab_index

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMovable(True)
        self.setExpanding(False)
        self.setDrawBase(True)
        self._drag_start_pos: Optional[QPoint] = None
        self._drag_tab_index: int = -1

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.RightButton:
            idx = self.tabAt(event.pos())
            self.context_menu_requested.emit(idx, event.globalPosition().toPoint())
            event.accept()
            return
        elif event.button() == Qt.LeftButton:
            self._drag_start_pos = event.pos()
            self._drag_tab_index = self.tabAt(event.pos())
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent):
        if (
            self._drag_start_pos is not None
            and self._drag_tab_index >= 0
            and (event.buttons() & Qt.LeftButton)
        ):
            # If cursor leaves the tab bar vertically or horizontally beyond threshold, initiate dock drag
            if not self.rect().adjusted(-15, -15, 15, 15).contains(event.pos()):
                idx = self._drag_tab_index
                self._drag_start_pos = None
                self._drag_tab_index = -1
                self.tab_drag_started.emit(idx)
                return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent):
        self._drag_start_pos = None
        self._drag_tab_index = -1
        super().mouseReleaseEvent(event)


class _DropZoneOverlay(QWidget):
    """Semi-transparent visual indicator for drag-and-drop docking zones."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_NoSystemBackground)
        self.zone: str = "center"  # 'center', 'left', 'right', 'top', 'bottom'
        self.hide()

    def set_zone(self, zone: str):
        self.zone = zone
        self.resize(self.parentWidget().size())
        self.show()
        self.raise_()
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        w, h = self.width(), self.height()
        if self.zone == "left":
            r = QRect(0, 0, w // 2, h)
        elif self.zone == "right":
            r = QRect(w // 2, 0, w - w // 2, h)
        elif self.zone == "top":
            r = QRect(0, 0, w, h // 2)
        elif self.zone == "bottom":
            r = QRect(0, h // 2, w, h - h // 2)
        else:
            r = QRect(4, 4, w - 8, h - 8)

        painter.setBrush(QBrush(QColor(229, 126, 37, 65)))
        painter.setPen(QPen(QColor(229, 126, 37, 220), 2))
        painter.drawRect(r)


class PaneTabWidget(QTabWidget):
    """
    A Houdini Solaris-style tabbed pane container.
    Can hold multiple panel tabs, split itself horizontally/vertically,
    and accept dragged tabs from any other PaneTabWidget.
    """

    def __init__(self, workspace: WorkspaceManager, parent=None):
        super().__init__(parent)
        self.workspace = workspace
        self.setMinimumWidth(0)
        self.setTabPosition(QTabWidget.North)
        self.setDocumentMode(True)
        self.setAcceptDrops(True)
        self.setIconSize(QSize(14, 14))

        self.custom_tab_bar = DraggableTabBar(self)
        self.setTabBar(self.custom_tab_bar)
        self.custom_tab_bar.context_menu_requested.connect(self._on_tab_context_menu)
        self.custom_tab_bar.tab_drag_started.connect(self._start_tab_drag)

        # Quick '+' button in top-right corner of the tab bar with margin padding so it's not clipped
        corner_container = QWidget(self)
        corner_layout = QHBoxLayout(corner_container)
        corner_layout.setContentsMargins(0, 0, 8, 0)
        corner_layout.setSpacing(0)

        add_btn = QPushButton("", corner_container)
        add_btn.setIcon(IconManager.get_icon("panels/tab_add.svg", 12))
        add_btn.setIconSize(QSize(12, 12))
        add_btn.setFixedSize(20, 18)
        add_btn.setToolTip("Add new panel tab")
        add_btn.setStyleSheet("""
            QPushButton {
                background: #222222;
                border: 1px solid #383838;
                color: #cccccc;
                font-weight: bold;
                padding: 0px;
                min-height: 16px;
            }
            QPushButton:hover {
                background: #e57e25;
                color: #ffffff;
            }
        """)
        add_btn.clicked.connect(lambda: self._show_add_menu(add_btn.mapToGlobal(QPoint(0, add_btn.height())), -1))
        corner_layout.addWidget(add_btn)
        self.setCornerWidget(corner_container, Qt.TopRightCorner)

        self._drop_overlay = _DropZoneOverlay(self)

    def add_panel_instance(self, instance: PanelInstance, insert_index: int = -1) -> int:
        icon_rel = PANEL_TYPE_ICON_MAP.get(instance.panel_type, "")
        tab_icon = IconManager.get_icon(icon_rel, 14) if icon_rel else None
        if insert_index >= 0 and insert_index <= self.count():
            if tab_icon and not tab_icon.isNull():
                idx = self.insertTab(insert_index, instance.widget, tab_icon, instance.title)
            else:
                idx = self.insertTab(insert_index, instance.widget, instance.title)
        else:
            if tab_icon and not tab_icon.isNull():
                idx = self.addTab(instance.widget, tab_icon, instance.title)
            else:
                idx = self.addTab(instance.widget, instance.title)

        self._attach_tab_buttons(idx, instance)
        self.setCurrentIndex(idx)
        return idx

    def _attach_tab_buttons(self, idx: int, instance: PanelInstance):
        btns = TabControlButtons(is_pinned=instance.is_pinned, parent=self.custom_tab_bar)
        btns.pin_toggled.connect(lambda checked, inst=instance: self.workspace.set_panel_pinned(inst, checked))
        btns.close_clicked.connect(lambda w=instance.widget: self.close_panel_widget(w))
        self.custom_tab_bar.setTabButton(idx, QTabBar.RightSide, btns)

    def close_panel_widget(self, widget: QWidget):
        idx = self.indexOf(widget)
        if idx < 0:
            return
        self.workspace.remove_panel_by_widget(widget, source_pane=self)

    def _show_add_menu(self, global_pos: QPoint, after_index: int):
        menu = QMenu(self)
        for p_type, p_label in PANEL_TYPES.items():
            icon_rel = PANEL_TYPE_ICON_MAP.get(p_type, "")
            act = menu.addAction(IconManager.get_icon(icon_rel, 16), p_label) if icon_rel else menu.addAction(f"+ {p_label}")
            act.triggered.connect(
                lambda checked=False, pt=p_type, idx=after_index: self.workspace.create_panel_in_pane(
                    pt, self, insert_index=(idx + 1 if idx >= 0 else -1)
                )
            )
        menu.exec(global_pos)

    def _on_tab_context_menu(self, tab_index: int, global_pos: QPoint):
        menu = QMenu(self)

        # 1. Add Panel Tab next to clicked tab
        add_menu = menu.addMenu("Add Panel Tab Next To This")
        for p_type, p_label in PANEL_TYPES.items():
            icon_rel = PANEL_TYPE_ICON_MAP.get(p_type, "")
            act = add_menu.addAction(IconManager.get_icon(icon_rel, 16), p_label) if icon_rel else add_menu.addAction(p_label)
            act.triggered.connect(
                lambda checked=False, pt=p_type, idx=tab_index: self.workspace.create_panel_in_pane(
                    pt, self, insert_index=(idx + 1 if idx >= 0 else -1)
                )
            )

        menu.addSeparator()

        # 2. Split options
        split_menu = menu.addMenu("Split Pane")
        for direction, label in [
            ("right", "Split Right (Horizontal)"),
            ("left", "Split Left (Horizontal)"),
            ("bottom", "Split Bottom (Vertical)"),
            ("top", "Split Top (Vertical)"),
        ]:
            s_act = split_menu.addAction(label)
            s_act.triggered.connect(
                lambda checked=False, d=direction, idx=tab_index: self.workspace.split_pane_from_tab(
                    self, idx, d
                )
            )

        if tab_index >= 0:
            widget = self.widget(tab_index)
            inst = self.workspace.get_instance_by_widget(widget)
            if inst:
                menu.addSeparator()
                pin_act = menu.addAction("Unpin Tab" if inst.is_pinned else "Pin Tab (Lock Selection)")
                pin_act.triggered.connect(lambda: self.workspace.set_panel_pinned(inst, not inst.is_pinned))

                close_act = menu.addAction("Close Tab")
                close_act.triggered.connect(lambda: self.close_panel_widget(widget))

        menu.exec(global_pos)

    def _start_tab_drag(self, tab_index: int):
        widget = self.widget(tab_index)
        if not widget:
            return
        inst = self.workspace.get_instance_by_widget(widget)
        if not inst:
            return

        drag = QDrag(self)
        mime = QMimeData()
        mime.setData(TAB_MIME_TYPE, inst.id.encode("utf-8"))
        drag.setMimeData(mime)
        drag.exec(Qt.MoveAction)

    def _compute_drop_zone(self, pos: QPoint) -> str:
        w = max(self.width(), 1)
        h = max(self.height(), 1)
        rx = pos.x() / float(w)
        ry = pos.y() / float(h)

        margin = 0.24
        if rx < margin:
            return "left"
        if rx > (1.0 - margin):
            return "right"
        if ry < margin and pos.y() > self.custom_tab_bar.height():
            return "top"
        if ry > (1.0 - margin):
            return "bottom"
        return "center"

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasFormat(TAB_MIME_TYPE):
            event.acceptProposedAction()
            self._drop_overlay.set_zone(self._compute_drop_zone(event.position().toPoint()))

    def dragMoveEvent(self, event: QDragMoveEvent):
        if event.mimeData().hasFormat(TAB_MIME_TYPE):
            event.acceptProposedAction()
            self._drop_overlay.set_zone(self._compute_drop_zone(event.position().toPoint()))

    def dragLeaveEvent(self, event):
        self._drop_overlay.hide()
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent):
        self._drop_overlay.hide()
        if not event.mimeData().hasFormat(TAB_MIME_TYPE):
            return
        inst_id = bytes(event.mimeData().data(TAB_MIME_TYPE)).decode("utf-8")
        zone = self._compute_drop_zone(event.position().toPoint())
        self.workspace.dock_dragged_instance(inst_id, target_pane=self, zone=zone)
        event.acceptProposedAction()


class WorkspaceManager(QObject):
    """
    Coordinates all PaneTabWidgets, QSplitters, and PanelInstances in the main window.
    """

    panel_pin_changed = Signal(object, bool)

    def __init__(self, factory_fn: Callable[[str], QWidget], root_parent: QWidget):
        super().__init__(root_parent)
        self.factory_fn = factory_fn
        self.root_parent = root_parent
        self.instances: List[PanelInstance] = []
        self.panes: List[PaneTabWidget] = []
        self.root_splitter = QSplitter(Qt.Horizontal, root_parent)

    def create_pane(self) -> PaneTabWidget:
        pane = PaneTabWidget(self)
        self.panes.append(pane)
        return pane

    def create_panel_in_pane(
        self, panel_type: str, pane: PaneTabWidget, insert_index: int = -1
    ) -> PanelInstance:
        widget = self.factory_fn(panel_type)
        base_title = PANEL_TYPES.get(panel_type, panel_type.title())
        same_type_count = sum(1 for i in self.instances if i.panel_type == panel_type)
        title = base_title if same_type_count == 0 else f"{base_title} ({same_type_count + 1})"

        inst = PanelInstance(panel_type=panel_type, title=title, widget=widget)
        self.instances.append(inst)
        pane.add_panel_instance(inst, insert_index=insert_index)
        return inst

    def get_instance_by_widget(self, widget: QWidget) -> Optional[PanelInstance]:
        for inst in self.instances:
            if inst.widget == widget:
                return inst
        return None

    def get_instance_by_id(self, inst_id: str) -> Optional[PanelInstance]:
        for inst in self.instances:
            if inst.id == inst_id:
                return inst
        return None

    def get_instances_by_type(self, panel_type: str) -> List[PanelInstance]:
        import shiboken6
        alive = [
            i for i in self.instances
            if i.widget is not None and shiboken6.isValid(i.widget)
        ]
        if len(alive) != len(self.instances):
            self.instances = alive
        matches = [i for i in self.instances if i.panel_type == panel_type]
        if not matches and panel_type in ("scene_details", "details"):
            for inst in self.instances:
                if inst.panel_type in ("scene_tree", "tree") and hasattr(inst.widget, "details_panel"):
                    dp = inst.widget.details_panel
                    if dp is not None and shiboken6.isValid(dp):
                        matches.append(
                            PanelInstance(panel_type, "Scene Graph Details", dp)
                        )
        return matches

    def set_panel_pinned(self, inst: PanelInstance, pinned: bool):
        inst.is_pinned = bool(pinned)
        # Update button visual if needed
        for pane in self.panes:
            idx = pane.indexOf(inst.widget)
            if idx >= 0:
                btn_w = pane.custom_tab_bar.tabButton(idx, QTabBar.RightSide)
                if isinstance(btn_w, TabControlButtons):
                    btn_w.pin_btn.blockSignals(True)
                    btn_w.pin_btn.setChecked(bool(pinned))
                    btn_w._update_pin_style(bool(pinned))
                    btn_w.pin_btn.blockSignals(False)
        self.panel_pin_changed.emit(inst, bool(pinned))

    def remove_panel_by_widget(self, widget: QWidget, source_pane: PaneTabWidget):
        # Prevent closing the very last panel in the workspace
        if len(self.instances) <= 1:
            return

        inst = self.get_instance_by_widget(widget)
        idx = source_pane.indexOf(widget)
        if idx >= 0:
            source_pane.removeTab(idx)

        if inst:
            if hasattr(inst.widget, "cleanup_gl"):
                inst.widget.cleanup_gl()
            self.instances.remove(inst)
            inst.widget.deleteLater()

        self._cleanup_empty_pane(source_pane)

    def _cleanup_empty_pane(self, pane: PaneTabWidget):
        if pane.count() > 0 or len(self.panes) <= 1:
            return
        if pane in self.panes:
            self.panes.remove(pane)
        parent_splitter = pane.parentWidget()
        pane.setParent(None)
        pane.deleteLater()

        # Recursively collapse single-child splitters (except root_splitter)
        while (
            isinstance(parent_splitter, QSplitter)
            and parent_splitter != self.root_splitter
            and parent_splitter.count() == 0
        ):
            grandparent = parent_splitter.parentWidget()
            parent_splitter.setParent(None)
            parent_splitter.deleteLater()
            parent_splitter = grandparent

    def split_pane(self, target_pane: PaneTabWidget, direction: str) -> PaneTabWidget:
        """
        Splits target_pane in-place inside its parent QSplitter and returns the new PaneTabWidget.
        direction: 'left', 'right', 'top', 'bottom'
        """
        orientation = Qt.Horizontal if direction in ("left", "right") else Qt.Vertical
        parent_splitter = target_pane.parentWidget()
        new_pane = self.create_pane()

        if isinstance(parent_splitter, QSplitter) and parent_splitter.orientation() == orientation:
            idx = parent_splitter.indexOf(target_pane)
            insert_idx = idx if direction in ("left", "top") else idx + 1
            parent_splitter.insertWidget(insert_idx, new_pane)
        else:
            # Wrap target_pane and new_pane in a nested QSplitter
            if isinstance(parent_splitter, QSplitter):
                idx = parent_splitter.indexOf(target_pane)
                sizes = parent_splitter.sizes()
                sub_splitter = QSplitter(orientation, parent_splitter)
                parent_splitter.insertWidget(idx, sub_splitter)
                if direction in ("left", "top"):
                    sub_splitter.addWidget(new_pane)
                    sub_splitter.addWidget(target_pane)
                else:
                    sub_splitter.addWidget(target_pane)
                    sub_splitter.addWidget(new_pane)
                sub_splitter.setSizes([300, 300])
                if len(sizes) == parent_splitter.count():
                    parent_splitter.setSizes(sizes)
            else:
                self.root_splitter.addWidget(new_pane)

        return new_pane

    def split_pane_from_tab(self, source_pane: PaneTabWidget, tab_index: int, direction: str):
        new_pane = self.split_pane(source_pane, direction)
        if source_pane.count() > 1 and tab_index >= 0:
            # Move this tab into the newly split pane
            widget = source_pane.widget(tab_index)
            inst = self.get_instance_by_widget(widget)
            if inst:
                source_pane.removeTab(tab_index)
                new_pane.add_panel_instance(inst)
                return
        # Otherwise spawn a new Parameters or matching panel in the new split
        default_type = "parameters"
        if tab_index >= 0:
            w = source_pane.widget(tab_index)
            inst = self.get_instance_by_widget(w)
            if inst:
                default_type = inst.panel_type
        self.create_panel_in_pane(default_type, new_pane)

    def dock_dragged_instance(self, inst_id: str, target_pane: PaneTabWidget, zone: str):
        inst = self.get_instance_by_id(inst_id)
        if not inst:
            return

        # Find current pane holding this instance
        source_pane = None
        for p in self.panes:
            if p.indexOf(inst.widget) >= 0:
                source_pane = p
                break
        if not source_pane:
            return

        if source_pane == target_pane and (zone == "center" or source_pane.count() <= 1):
            return

        idx = source_pane.indexOf(inst.widget)
        source_pane.removeTab(idx)

        if zone == "center":
            target_pane.add_panel_instance(inst)
        else:
            new_pane = self.split_pane(target_pane, zone)
            new_pane.add_panel_instance(inst)

        self._cleanup_empty_pane(source_pane)

    def get_active_pane(self) -> Optional[PaneTabWidget]:
        """Returns the PaneTabWidget currently under the mouse cursor or holding keyboard focus."""
        from PySide6.QtGui import QCursor
        global_pt = QCursor.pos()
        w_at_cursor = QApplication.widgetAt(global_pt)
        curr = w_at_cursor
        while curr:
            if isinstance(curr, PaneTabWidget):
                return curr
            curr = curr.parentWidget()

        focus_w = QApplication.focusWidget()
        curr = focus_w
        while curr:
            if isinstance(curr, PaneTabWidget):
                return curr
            curr = curr.parentWidget()

        return self.panes[0] if self.panes else None

    def cycle_active_pane_tab(self, step: int = 1):
        pane = self.get_active_pane()
        if pane and pane.count() > 1:
            next_idx = (pane.currentIndex() + step) % pane.count()
            pane.setCurrentIndex(next_idx)

    def select_active_pane_tab_index(self, index_0_based: int):
        pane = self.get_active_pane()
        if pane and 0 <= index_0_based < pane.count():
            pane.setCurrentIndex(index_0_based)
