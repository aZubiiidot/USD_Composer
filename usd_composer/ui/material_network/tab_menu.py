"""
Houdini-style Categorized + Type-to-Filter Tab/Right-Click Menu and Wire-Drop Port Picker.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
)

from usd_composer.core.material_network import (
    BUILDER_TYPE_META,
    MaterialKitRegistry,
    ShaderPortDef,
)
from usd_composer.ui.icon_manager import IconManager
from usd_composer.ui.material_network.port_item import get_port_color
from usd_composer.ui.node_editor.tab_menu_base import CategorizedTabMenuBase


class MaterialTabMenu(CategorizedTabMenuBase):
    """
    Unified Tab & Right-Click creation menu:
    - Default view: Categorized Houdini-style 2-pane browser (Categories -> Nodes).
    - Typing any character automatically switches to live filtered search.
    - Works identically for top-level Builders and dive-in Shader kits.
    """

    item_chosen = Signal(str)  # builder_type OR spec_id

    def __init__(self, parent=None) -> None:
        super().__init__(
            parent,
            placeholder="Type to filter...",
            cat_width=155,
            show_header=True,
            header_text="Create Node",
        )
        self.setFixedSize(410, 320)
        self.setStyleSheet("""
            QFrame {
                background-color: #232323;
                border: 1px solid #4a4a4a;
                border-radius: 4px;
            }
            QLineEdit {
                background-color: #161616;
                color: #e6e6e6;
                border: 1px solid #3a3a3a;
                border-radius: 3px;
                padding: 3px 6px;
                font-size: 8.5pt;
            }
            QLineEdit:focus {
                border-color: #e57e25;
            }
            QListWidget {
                background-color: #1c1c1c;
                color: #d4d4d4;
                border: 1px solid #2e2e2e;
                border-radius: 2px;
                outline: none;
                font-size: 8.5pt;
            }
            QListWidget::item {
                padding: 4px 8px;
                border-radius: 2px;
            }
            QListWidget::item:hover {
                background-color: #2b3642;
                color: #ffffff;
            }
            QListWidget::item:selected {
                background-color: #e57e25;
                color: #ffffff;
            }
        """)
        self._entries: List[Tuple[str, str, str, str]] = []  # (id, label, category, color_hex)
        self._by_cat: Dict[str, List[Tuple[str, str, str]]] = {}

    def open_for_builders(self, global_pos) -> None:
        if self.header_lbl is not None:
            self.header_lbl.setText("Builders (Type to filter)")
        self._entries = [
            (btype, label, "Builders", color)
            for btype, (label, color) in BUILDER_TYPE_META.items()
        ]
        self._show_at(global_pos)

    def open_for_kit(self, kit: str, global_pos) -> None:
        nice_kit = BUILDER_TYPE_META.get(kit, (kit, "#e57e25"))[0]
        if self.header_lbl is not None:
            self.header_lbl.setText(f"{nice_kit} Nodes (Type to filter)")
        specs = MaterialKitRegistry.get_instance().get_specs_for_kit(kit)
        self._entries = sorted(
            [(s.spec_id, s.label, s.category, "") for s in specs],
            key=lambda item: (item[2], item[1]),
        )
        self._show_at(global_pos)

    def _show_at(self, global_pos) -> None:
        self._by_cat.clear()
        for eid, label, cat, col in self._entries:
            self._by_cat.setdefault(cat or "Other", []).append((eid, label, col))

        self.cat_list.clear()
        for cat in sorted(self._by_cat.keys()):
            it = QListWidgetItem(f"{cat}  ({len(self._by_cat[cat])})")
            it.setData(Qt.UserRole, cat)
            it.setIcon(IconManager.get_material_category_icon(cat, 16))
            self.cat_list.addItem(it)

        self.search_edit.blockSignals(True)
        self.search_edit.clear()
        self.search_edit.blockSignals(False)

        self._populate_flat_list("")
        self.mode_stack.setCurrentIndex(0)
        if self.cat_list.count() > 0:
            self.cat_list.setCurrentRow(0)

        self.move(self._clamp_to_screen(global_pos))
        self.show()
        self.raise_()
        self.activateWindow()
        self.search_edit.setFocus()

    def _on_category_changed(self, current: Optional[QListWidgetItem], _prev) -> None:
        self.cat_items_list.clear()
        if current is None:
            return
        cat = current.data(Qt.UserRole)
        for eid, label, col in self._by_cat.get(cat, []):
            it = QListWidgetItem(label)
            it.setData(Qt.UserRole, eid)
            if cat == "Builders" or eid in BUILDER_TYPE_META:
                it.setIcon(IconManager.get_material_builder_icon(eid, 16))
            else:
                it.setIcon(IconManager.get_material_category_icon(cat, 16))
            if col:
                it.setForeground(QColor(col))
            self.cat_items_list.addItem(it)
        if self.cat_items_list.count() > 0:
            self.cat_items_list.setCurrentRow(0)

    def _populate_flat_list(self, query: str) -> None:
        q = (query or "").strip().lower()
        self.list_widget.clear()

        scored: List[Tuple[int, str, str, str, str]] = []
        for eid, label, cat, col in self._entries:
            lbl_l = label.lower()
            cat_l = cat.lower()
            eid_l = eid.lower()
            if not q or lbl_l.startswith(q):
                scored.append((0, cat, label, eid, col))
            elif q in lbl_l:
                scored.append((1, cat, label, eid, col))
            elif q in cat_l or q in eid_l:
                scored.append((2, cat, label, eid, col))

        scored.sort(key=lambda x: (x[0], x[1], x[2]))
        for _, cat, label, eid, col in scored[:120]:
            text = f"{label}   [{cat}]" if cat else label
            it = QListWidgetItem(text)
            it.setData(Qt.UserRole, eid)
            if cat == "Builders" or eid in BUILDER_TYPE_META:
                it.setIcon(IconManager.get_material_builder_icon(eid, 16))
            else:
                it.setIcon(IconManager.get_material_category_icon(cat, 16))
            if col:
                it.setForeground(QColor(col))
            self.list_widget.addItem(it)

        if self.list_widget.count() > 0:
            self.list_widget.setCurrentRow(0)

    def _on_item_activated(self, item: QListWidgetItem) -> None:
        eid = item.data(Qt.UserRole)
        if eid:
            self.hide()
            self.item_chosen.emit(str(eid))


class PortPickerPopup(QFrame):
    """Searchable popup shown when dropping a wire onto a collapsed shader node body."""

    port_chosen = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent, Qt.Popup | Qt.FramelessWindowHint)
        self.setFixedSize(260, 280)
        self.setStyleSheet("""
            QFrame {
                background-color: #262626;
                border: 1px solid #e57e25;
                border-radius: 4px;
            }
            QLineEdit {
                background-color: #181818;
                color: #e6e6e6;
                border: 1px solid #3a3a3a;
                border-radius: 3px;
                padding: 3px 6px;
                font-size: 8.5pt;
            }
            QListWidget {
                background-color: #202020;
                color: #d4d4d4;
                border: none;
                outline: none;
                font-size: 8.5pt;
            }
            QListWidget::item {
                padding: 3px 8px;
            }
            QListWidget::item:selected {
                background-color: #e57e25;
                color: #ffffff;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        self.title_lbl = QLabel("Connect to Input Port", self)
        self.title_lbl.setStyleSheet("color: #e57e25; font-size: 7.5pt; font-weight: bold; border: none;")
        layout.addWidget(self.title_lbl)

        self.search_edit = QLineEdit(self)
        self.search_edit.setPlaceholderText("Filter input port...")
        self.search_edit.textChanged.connect(self._populate)
        layout.addWidget(self.search_edit)

        self.list_widget = QListWidget(self)
        self.list_widget.itemActivated.connect(self._on_activated)
        self.list_widget.itemClicked.connect(self._on_activated)
        layout.addWidget(self.list_widget, 1)

        self._ports: List[ShaderPortDef] = []
        self.search_edit.installEventFilter(self)

    def open_for_ports(self, ports: List[ShaderPortDef], global_pos) -> None:
        self._ports = list(ports)
        self.search_edit.clear()
        self._populate("")
        self.move(global_pos)
        self.show()
        self.search_edit.setFocus()

    def _populate(self, query: str) -> None:
        q = (query or "").strip().lower()
        self.list_widget.clear()
        for p in self._ports:
            if q and q not in p.name.lower() and q not in p.label.lower():
                continue
            it = QListWidgetItem(f"{p.label}  ({p.name} : {p.data_type})")
            it.setData(Qt.UserRole, p.name)
            it.setForeground(get_port_color(p.data_type))
            self.list_widget.addItem(it)
        if self.list_widget.count() > 0:
            self.list_widget.setCurrentRow(0)

    def _on_activated(self, item: QListWidgetItem) -> None:
        pname = item.data(Qt.UserRole)
        if pname:
            self.hide()
            self.port_chosen.emit(str(pname))

    def eventFilter(self, watched, event) -> bool:
        if watched is self.search_edit and isinstance(event, QKeyEvent) and event.type() == QKeyEvent.KeyPress:
            key = event.key()
            if key == Qt.Key_Down:
                self.list_widget.setCurrentRow(min(self.list_widget.count() - 1, self.list_widget.currentRow() + 1))
                return True
            if key == Qt.Key_Up:
                self.list_widget.setCurrentRow(max(0, self.list_widget.currentRow() - 1))
                return True
            if key in (Qt.Key_Return, Qt.Key_Enter):
                cur = self.list_widget.currentItem()
                if cur is not None:
                    self._on_activated(cur)
                return True
            if key == Qt.Key_Escape:
                self.hide()
                return True
        return super().eventFilter(watched, event)
