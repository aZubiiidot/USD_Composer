"""
Houdini-style TAB search menu popup for adding nodes in the Node Editor.
"""

from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
)
from PySide6.QtCore import Qt, Signal, QPointF, QSize
from usd_composer.nodes.base import NodeRegistry
from usd_composer.ui.icon_manager import IconManager


class TabMenu(QWidget):
    node_chosen = Signal(str, QPointF)

    def __init__(self, parent=None):
        super().__init__(parent, Qt.Popup | Qt.FramelessWindowHint)
        self.target_scene_pos: QPointF = QPointF(0, 0)
        self.setFixedSize(240, 280)
        self._is_emitting = False

        self.setStyleSheet("""
            QWidget {
                background-color: #1e1e1e;
                border: 1px solid #3c3c3c;
                border-radius: 4px;
            }
            QLineEdit {
                background-color: #141414;
                border: 1px solid #363636;
                border-radius: 3px;
                padding: 2px 6px;
                color: #ffffff;
                font-size: 8.5pt;
                height: 20px;
            }
            QLineEdit:focus {
                border: 1px solid #e57e25;
            }
            QListWidget {
                background-color: #161616;
                border: 1px solid #282828;
                border-radius: 2px;
                outline: none;
                padding: 1px;
            }
            QListWidget::item {
                height: 19px;
                padding: 0px 5px;
                color: #cfcfcf;
                font-size: 8.5pt;
                border-bottom: 1px solid #1f1f1f;
            }
            QListWidget::item:hover {
                background-color: #2b3a4a;
                color: #ffffff;
            }
            QListWidget::item:selected {
                background-color: #e57e25;
                color: #ffffff;
                font-weight: bold;
            }
            QScrollBar:vertical {
                background: #141414;
                width: 6px;
                margin: 0px;
                border-radius: 3px;
            }
            QScrollBar::handle:vertical {
                background: #3e3e3e;
                min-height: 20px;
                border-radius: 3px;
            }
            QScrollBar::handle:vertical:hover {
                background: #e57e25;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
                background: none;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        self.search_edit = QLineEdit(self)
        self.search_edit.setPlaceholderText("Search node (TAB)...")
        self.search_edit.textChanged.connect(self._filter_nodes)
        self.search_edit.returnPressed.connect(self._on_enter_pressed)
        layout.addWidget(self.search_edit)

        self.list_widget = QListWidget(self)
        self.list_widget.setIconSize(QSize(16, 16))
        self.list_widget.itemClicked.connect(self._on_item_clicked)
        self.list_widget.itemDoubleClicked.connect(self._on_item_clicked)
        layout.addWidget(self.list_widget)

        self._populate()

    def _populate(self):
        self.list_widget.clear()
        nodes = NodeRegistry.get_all()
        sorted_nodes = sorted(nodes.values(), key=lambda n: (n.category, getattr(n, "nice_name", n.node_type)))
        for node_cls in sorted_nodes:
            label = getattr(node_cls, "nice_name", node_cls.node_type)
            item = QListWidgetItem(f"{label}  [{node_cls.category}]")
            item.setData(Qt.UserRole, node_cls.node_type)
            item.setIcon(
                IconManager.get_node_icon(
                    node_cls.node_type,
                    size=16,
                    icon_name=getattr(node_cls, "icon_name", None),
                    category=getattr(node_cls, "category", ""),
                )
            )
            item.setSizeHint(QSize(0, 20))
            self.list_widget.addItem(item)

        if self.list_widget.count() > 0:
            self.list_widget.setCurrentRow(0)

    def _filter_nodes(self, query: str):
        query = query.strip().lower()
        self.list_widget.setUpdatesEnabled(False)
        try:
            first_visible = -1
            for i in range(self.list_widget.count()):
                item = self.list_widget.item(i)
                hidden = query not in item.text().lower()
                item.setHidden(hidden)
                if not hidden and first_visible == -1:
                    first_visible = i

            if first_visible != -1:
                self.list_widget.setCurrentRow(first_visible)
        finally:
            self.list_widget.setUpdatesEnabled(True)

    def popup_at(self, global_pos, scene_pos: QPointF):
        self._is_emitting = False
        self.target_scene_pos = scene_pos
        self.search_edit.clear()
        self._filter_nodes("")
        self.move(global_pos)
        self.show()
        self.raise_()
        self.activateWindow()
        self.search_edit.setFocus()

    def _on_enter_pressed(self):
        if self._is_emitting:
            return
        item = self.list_widget.currentItem()
        if item and not item.isHidden():
            self._select_and_emit(item)

    def _on_item_clicked(self, item: QListWidgetItem):
        if self._is_emitting:
            return
        if item:
            self._select_and_emit(item)

    def _select_and_emit(self, item: QListWidgetItem):
        if self._is_emitting:
            return
        self._is_emitting = True
        node_type = item.data(Qt.UserRole)
        self.close()
        if node_type:
            self.node_chosen.emit(node_type, self.target_scene_pos)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.close()
            event.accept()
            return
        elif event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self._on_enter_pressed()
            event.accept()
            return
        elif event.key() in (Qt.Key_Up, Qt.Key_Down, Qt.Key_PageUp, Qt.Key_PageDown):
            self.list_widget.keyPressEvent(event)
            event.accept()
            return
        super().keyPressEvent(event)
