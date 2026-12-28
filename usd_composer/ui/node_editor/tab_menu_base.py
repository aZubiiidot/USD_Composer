"""
Shared base popup for categorized + type-to-filter TAB & right-click node creation menus.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QPoint, QSize, Qt
from PySide6.QtGui import QGuiApplication, QKeyEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QStackedLayout,
    QVBoxLayout,
    QWidget,
)


class CategorizedTabMenuBase(QFrame):
    """
    Reusable dark/orange two-mode popup:
    - Page 0 (empty search): two-column category -> items browser.
    - Page 1 (non-empty search): ranked flat list matching node names/categories/IDs.
    """

    def __init__(
        self,
        parent=None,
        *,
        placeholder: str = "Type to filter...",
        cat_width: int = 155,
        show_header: bool = True,
        header_text: str = "Create Node",
    ) -> None:
        super().__init__(parent, Qt.Popup | Qt.FramelessWindowHint)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(4)

        self.header_lbl: Optional[QLabel] = None
        if show_header:
            self.header_lbl = QLabel(header_text, self)
            self.header_lbl.setStyleSheet(
                "color: #9e9e9e; font-size: 7.5pt; font-weight: bold; border: none;"
            )
            layout.addWidget(self.header_lbl)

        self.search_edit = QLineEdit(self)
        self.search_edit.setPlaceholderText(placeholder)
        self.search_edit.textChanged.connect(self._on_search_changed)
        layout.addWidget(self.search_edit)

        self.mode_host = QWidget(self)
        self.mode_stack = QStackedLayout(self.mode_host)
        self.mode_stack.setContentsMargins(0, 0, 0, 0)

        # Page 0: Categorized 2-column browser
        cat_page = QWidget(self.mode_host)
        cat_row = QHBoxLayout(cat_page)
        cat_row.setContentsMargins(0, 0, 0, 0)
        cat_row.setSpacing(4)

        self.cat_list = QListWidget(cat_page)
        self.cat_list.setMouseTracking(True)
        self.cat_list.setFixedWidth(cat_width)
        self.cat_list.setIconSize(QSize(16, 16))
        self.cat_list.currentItemChanged.connect(self._on_category_changed)
        self.cat_list.itemEntered.connect(lambda it: self.cat_list.setCurrentItem(it))
        cat_row.addWidget(self.cat_list)

        self.cat_items_list = QListWidget(cat_page)
        self.cat_items_list.setIconSize(QSize(16, 16))
        self.cat_items_list.itemClicked.connect(self._on_item_activated)
        self.cat_items_list.itemActivated.connect(self._on_item_activated)
        cat_row.addWidget(self.cat_items_list, 1)

        self.mode_stack.addWidget(cat_page)

        # Page 1: Flat filtered search list
        self.list_widget = QListWidget(self.mode_host)
        self.list_widget.setIconSize(QSize(16, 16))
        self.list_widget.itemActivated.connect(self._on_item_activated)
        self.list_widget.itemClicked.connect(self._on_item_activated)
        self.mode_stack.addWidget(self.list_widget)

        layout.addWidget(self.mode_host, 1)

        self.search_edit.installEventFilter(self)
        self.cat_list.installEventFilter(self)
        self.cat_items_list.installEventFilter(self)
        self.list_widget.installEventFilter(self)

    def _clamp_to_screen(self, global_pos: QPoint) -> QPoint:
        screen = QGuiApplication.screenAt(global_pos) or QGuiApplication.primaryScreen()
        if screen is None:
            return global_pos
        avail = screen.availableGeometry()
        max_x = max(avail.left(), avail.right() - self.width() + 1)
        max_y = max(avail.top(), avail.bottom() - self.height() + 1)
        clamped_x = max(avail.left(), min(global_pos.x(), max_x))
        clamped_y = max(avail.top(), min(global_pos.y(), max_y))
        return QPoint(clamped_x, clamped_y)

    def _on_category_changed(self, current: Optional[QListWidgetItem], _prev) -> None:
        raise NotImplementedError

    def _on_search_changed(self, query: str) -> None:
        q = (query or "").strip()
        if not q:
            self.mode_stack.setCurrentIndex(0)
            self._populate_flat_list("")
            return
        self.mode_stack.setCurrentIndex(1)
        self._populate_flat_list(q)

    def _populate_flat_list(self, query: str) -> None:
        raise NotImplementedError

    def _on_item_activated(self, item: QListWidgetItem) -> None:
        raise NotImplementedError

    def eventFilter(self, watched, event) -> bool:
        if isinstance(event, QKeyEvent) and event.type() == QKeyEvent.KeyPress:
            key = event.key()
            in_search_mode = self.mode_stack.currentIndex() == 1
            search_txt = self.search_edit.text()

            if key == Qt.Key_Escape:
                self.close()
                return True

            if key in (Qt.Key_Down, Qt.Key_Up, Qt.Key_PageDown, Qt.Key_PageUp):
                target = self.list_widget if in_search_mode else self.cat_items_list
                cnt = target.count()
                if cnt > 0:
                    cur = max(0, target.currentRow())
                    if key == Qt.Key_Down:
                        target.setCurrentRow(min(cnt - 1, cur + 1))
                    elif key == Qt.Key_Up:
                        target.setCurrentRow(max(0, cur - 1))
                    elif key == Qt.Key_PageDown:
                        target.setCurrentRow(min(cnt - 1, cur + 5))
                    elif key == Qt.Key_PageUp:
                        target.setCurrentRow(max(0, cur - 5))
                return True

            if not in_search_mode and not search_txt and key in (Qt.Key_Right, Qt.Key_Left):
                delta = 1 if key == Qt.Key_Right else -1
                cnt = self.cat_list.count()
                if cnt > 0:
                    cur = max(0, self.cat_list.currentRow())
                    self.cat_list.setCurrentRow(max(0, min(cnt - 1, cur + delta)))
                return True

            if key in (Qt.Key_Return, Qt.Key_Enter):
                target = self.list_widget if in_search_mode else self.cat_items_list
                cur_item = target.currentItem()
                if cur_item is not None and not cur_item.isHidden():
                    self._on_item_activated(cur_item)
                return True

            if watched is not self.search_edit:
                if key == Qt.Key_Backspace:
                    self.search_edit.setFocus()
                    self.search_edit.backspace()
                    return True
                txt = event.text()
                if txt and txt.isprintable():
                    self.search_edit.setFocus()
                    self.search_edit.setText(search_txt + txt)
                    return True

        return super().eventFilter(watched, event)
