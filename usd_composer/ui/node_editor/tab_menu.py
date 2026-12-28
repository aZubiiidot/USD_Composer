"""
Unified Houdini-style TAB & right-click categorized search menu for Stage LOP nodes.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import QPointF, QSize, Qt, Signal
from PySide6.QtWidgets import QListWidgetItem

from usd_composer.nodes.base import NodeRegistry
from usd_composer.ui.icon_manager import IconManager
from usd_composer.ui.node_editor.tab_menu_base import CategorizedTabMenuBase


class TabMenu(CategorizedTabMenuBase):
    node_chosen = Signal(str, QPointF)

    def __init__(self, parent=None) -> None:
        super().__init__(
            parent,
            placeholder="Search node (TAB)...",
            cat_width=94,
            show_header=False,
        )
        self.target_scene_pos: QPointF = QPointF(0, 0)
        self._is_emitting: bool = False
        self.setFixedSize(260, 286)

        self.setStyleSheet("""
            QFrame {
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
                padding: 0px 4px;
                color: #cfcfcf;
                font-size: 8pt;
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
        self.cat_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.cat_items_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self._by_cat: Dict[str, List[object]] = {}
        self._populate()

    def _populate(self) -> None:
        self._by_cat.clear()
        nodes = NodeRegistry.get_all()
        for node_cls in nodes.values():
            cat = getattr(node_cls, "category", "") or "Other"
            self._by_cat.setdefault(cat, []).append(node_cls)

        self.cat_list.clear()
        for cat in sorted(self._by_cat.keys()):
            it = QListWidgetItem(cat)
            it.setData(Qt.UserRole, cat)
            it.setSizeHint(QSize(0, 20))
            self.cat_list.addItem(it)

        self._populate_flat_list("")
        self.mode_stack.setCurrentIndex(0)
        if self.cat_list.count() > 0:
            self.cat_list.setCurrentRow(0)

    def _on_category_changed(self, current: Optional[QListWidgetItem], _prev) -> None:
        self.cat_items_list.clear()
        if current is None:
            return
        cat = current.data(Qt.UserRole)
        node_list = sorted(
            self._by_cat.get(cat, ()),
            key=lambda n: getattr(n, "nice_name", n.node_type),
        )
        for node_cls in node_list:
            label = getattr(node_cls, "nice_name", node_cls.node_type)
            it = QListWidgetItem(label)
            it.setData(Qt.UserRole, node_cls.node_type)
            desc = getattr(node_cls, "description", "")
            if desc:
                it.setToolTip(f"{label}\n{desc}")
            it.setIcon(
                IconManager.get_node_icon(
                    node_cls.node_type,
                    size=16,
                    icon_name=getattr(node_cls, "icon_name", None),
                    category=getattr(node_cls, "category", ""),
                )
            )
            it.setSizeHint(QSize(0, 20))
            self.cat_items_list.addItem(it)
        if self.cat_items_list.count() > 0:
            self.cat_items_list.setCurrentRow(0)

    def _populate_flat_list(self, query: str) -> None:
        q = (query or "").strip().lower()
        self.list_widget.clear()

        scored: List[Tuple[int, str, str, object]] = []
        for node_cls in NodeRegistry.get_all().values():
            label = getattr(node_cls, "nice_name", node_cls.node_type)
            cat = getattr(node_cls, "category", "") or ""
            ntype = node_cls.node_type
            lbl_l = label.lower()
            cat_l = cat.lower()
            ntype_l = ntype.lower()

            if not q or lbl_l.startswith(q):
                scored.append((0, cat, label, node_cls))
            elif q in lbl_l:
                scored.append((1, cat, label, node_cls))
            elif q in cat_l or q in ntype_l:
                scored.append((2, cat, label, node_cls))

        scored.sort(key=lambda x: (x[0], x[2], x[1]) if q else (x[1], x[2]))
        for _, cat, label, node_cls in scored:
            item = QListWidgetItem(f"{label}  [{cat}]" if cat else label)
            item.setData(Qt.UserRole, node_cls.node_type)
            item.setIcon(
                IconManager.get_node_icon(
                    node_cls.node_type,
                    size=16,
                    icon_name=getattr(node_cls, "icon_name", None),
                    category=cat,
                )
            )
            item.setSizeHint(QSize(0, 20))
            self.list_widget.addItem(item)

        if self.list_widget.count() > 0:
            self.list_widget.setCurrentRow(0)

    def popup_at(self, global_pos, scene_pos: QPointF) -> None:
        self._is_emitting = False
        self.target_scene_pos = scene_pos
        self._populate()
        self.search_edit.blockSignals(True)
        self.search_edit.clear()
        self.search_edit.blockSignals(False)
        self.mode_stack.setCurrentIndex(0)
        if self.cat_list.count() > 0:
            self.cat_list.setCurrentRow(0)
        self.move(self._clamp_to_screen(global_pos))
        self.show()
        self.raise_()
        self.activateWindow()
        self.search_edit.setFocus()

    def _on_item_activated(self, item: QListWidgetItem) -> None:
        if self._is_emitting or item is None:
            return
        self._is_emitting = True
        node_type = item.data(Qt.UserRole)
        self.close()
        if node_type:
            self.node_chosen.emit(str(node_type), self.target_scene_pos)
