"""
Scene Graph Tree (Outliner) panel for USD Composer.
Features hierarchical prim navigation with structural branch connector lines,
Kind filter, compact row layout, and two-way selection.
"""

from typing import Optional, List
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QFrame,
    QTreeWidget,
    QTreeWidgetItem,
    QHeaderView,
    QComboBox,
    QLabel,
    QLineEdit,
    QToolButton,
    QSizePolicy,
    QAbstractItemView,
    QApplication,
    QSplitter,
    QStyledItemDelegate,
    QStyleOptionButton,
    QStyle,
)
from PySide6.QtCore import Qt, Signal, QRect, QRectF, QModelIndex, QSize, QMimeData, QItemSelectionModel, QPoint, QEvent
from PySide6.QtGui import QColor, QBrush, QFont, QPainter, QPen, QKeySequence, QKeyEvent, QDrag, QMouseEvent
from pxr import Usd, Sdf, UsdGeom, Kind
from usd_composer.ui.icon_manager import IconManager


_LARGE_CHILDREN_THRESHOLD = 1000
_CHILDREN_PAGE_SIZE = 500
_SENTINEL_ROLES = frozenset(("__lazy_placeholder__", "__show_more__"))


def _paint_act_toggle(
    painter: QPainter,
    rect: QRect,
    style: QStyle,
    widget: Optional[QWidget],
    check_state: Qt.CheckState,
    hovered: bool = False,
):
    """Paints a 2/3-scale centered Act toggle in Checked (blue check), Unchecked (empty), or PartiallyChecked (yellow fill, no check)."""
    cb_opt = QStyleOptionButton()
    cb_opt.state = QStyle.State_Enabled | (QStyle.State_MouseOver if hovered else QStyle.State_None)
    if check_state == Qt.Checked:
        cb_opt.state |= QStyle.State_On
    else:
        cb_opt.state |= QStyle.State_Off

    ind_w = style.pixelMetric(QStyle.PM_IndicatorWidth, cb_opt, widget)
    ind_h = style.pixelMetric(QStyle.PM_IndicatorHeight, cb_opt, widget)
    cx = rect.x() + rect.width() * 0.5
    cy = rect.y() + rect.height() * 0.5
    cb_opt.rect = QRect(0, 0, ind_w, ind_h)

    painter.save()
    painter.setRenderHint(painter.RenderHint.Antialiasing, True)
    painter.translate(cx, cy)
    painter.scale(2.0 / 3.0, 2.0 / 3.0)
    painter.translate(-ind_w * 0.5, -ind_h * 0.5)
    style.drawControl(QStyle.CE_CheckBox, cb_opt, painter, widget)
    if check_state == Qt.PartiallyChecked:
        painter.setBrush(QBrush(QColor("#e5b822")))
        painter.setPen(QPen(QColor("#b88d10"), 1.0))
        painter.drawRoundedRect(QRectF(0.5, 0.5, max(2.0, ind_w - 1.0), max(2.0, ind_h - 1.0)), 2.0, 2.0)
    painter.restore()


class SceneGraphHeaderView(QHeaderView):
    """Custom horizontal header replacing the 'Act' label with a clickable tri-state toggle."""

    act_toggled = Signal()

    def __init__(self, parent=None):
        super().__init__(Qt.Horizontal, parent)
        self._act_state: Qt.CheckState = Qt.Unchecked
        self._hover_act: bool = False
        self._pressed_act: bool = False
        self.setMouseTracking(True)

    def set_act_state(self, state: Qt.CheckState):
        if state != self._act_state:
            self._act_state = state
            self.viewport().update()

    def act_state(self) -> Qt.CheckState:
        return self._act_state

    def paintSection(self, painter: QPainter, rect: QRect, logicalIndex: int):
        if logicalIndex != 3:
            super().paintSection(painter, rect, logicalIndex)
            return
        painter.save()
        super().paintSection(painter, rect, logicalIndex)
        painter.restore()
        _paint_act_toggle(
            painter,
            rect,
            self.style() or QApplication.style(),
            self,
            self._act_state,
            hovered=self._hover_act,
        )

    def mouseMoveEvent(self, event: QMouseEvent):
        hovered = self.logicalIndexAt(event.pos()) == 3
        if hovered != self._hover_act:
            self._hover_act = hovered
            self.viewport().update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        if self._hover_act:
            self._hover_act = False
            self.viewport().update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.LeftButton and self.logicalIndexAt(event.pos()) == 3:
            self._pressed_act = True
            event.accept()
            return
        self._pressed_act = False
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent):
        if self._pressed_act and event.button() == Qt.LeftButton:
            self._pressed_act = False
            if self.logicalIndexAt(event.pos()) == 3:
                self.act_toggled.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class ActCheckboxDelegate(QStyledItemDelegate):
    """Centers the checkable Act column box cleanly without allocating QCheckBox widgets per row."""

    def paint(self, painter: QPainter, option, index: QModelIndex):
        self.initStyleOption(option, index)
        # Paint background/selection highlight without text or left-aligned indicator
        style = option.widget.style() if option.widget else QApplication.style()
        opt_bg = type(option)(option)
        opt_bg.text = ""
        feat_cls = getattr(type(option), "ViewItemFeature", None)
        has_check_feat = (
            getattr(feat_cls, "HasCheckIndicator", getattr(feat_cls, "HasCheckState", None))
            if feat_cls is not None
            else None
        )
        if has_check_feat is not None:
            opt_bg.features &= ~has_check_feat
        style.drawControl(QStyle.CE_ItemViewItem, opt_bg, painter, option.widget)

        check_val = index.data(Qt.CheckStateRole)
        if check_val is None:
            return
        is_checked = check_val == Qt.Checked or check_val == Qt.Checked.value
        _paint_act_toggle(
            painter,
            option.rect,
            style,
            option.widget,
            Qt.Checked if is_checked else Qt.Unchecked,
            hovered=bool(option.state & QStyle.State_MouseOver),
        )

    def editorEvent(self, event, model, option, index: QModelIndex) -> bool:
        if not (index.flags() & Qt.ItemIsUserCheckable):
            return False
        if event.type() == QEvent.KeyPress and event.key() in (Qt.Key_Space, Qt.Key_Select):
            tree = option.widget
            if isinstance(tree, HierarchyLinesTreeWidget) and hasattr(tree._owner_panel, "_toggle_act_at_index"):
                tree._owner_panel._toggle_act_at_index(index)
                return True
        if event.type() in (QEvent.MouseButtonRelease, QEvent.MouseButtonDblClick):
            return False
        return super().editorEvent(event, model, option, index)


class HierarchyLinesTreeWidget(QTreeWidget):
    """QTreeWidget subclass that renders crisp Houdini-style structural hierarchy connector lines."""

    def __init__(self, parent=None, owner_panel=None):
        super().__init__(parent)
        self._owner_panel = owner_panel or parent
        self.setIndentation(14)
        self.setUniformRowHeights(True)
        self.setExpandsOnDoubleClick(False)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setDragEnabled(False)  # MMB handles dragging without changing selection
        self._line_pen = QPen(QColor("#525252"), 1.0, Qt.SolidLine)
        self._toggle_pen = QPen(QColor("#9a9a9a"), 1.0, Qt.SolidLine)
        self._toggle_bg = QBrush(QColor("#262626"))
        self._mmb_drag_start_pos: Optional[QPoint] = None
        self._mmb_drag_item: Optional[QTreeWidgetItem] = None
        self._shift_recursing: bool = False
        self._last_vp_width: Optional[int] = None
        self._clamping_sections: bool = False
        self.itemExpanded.connect(self._on_shift_item_expanded)
        self.itemCollapsed.connect(self._on_shift_item_collapsed)

    def _fit_columns_to_viewport(self, vp_w: int):
        if vp_w <= 0 or self.columnCount() < 4 or self._clamping_sections:
            return
        self._clamping_sections = True
        try:
            col1 = self.columnWidth(1)
            col3 = self.columnWidth(3)
            kind_pref = 70
            if self._last_vp_width is None:
                avail_0 = max(70, vp_w - col1 - kind_pref - col3)
                self.setColumnWidth(0, avail_0)
            elif vp_w != self._last_vp_width:
                delta = vp_w - self._last_vp_width
                max_0 = max(70, vp_w - col1 - 40 - col3)
                new_0 = max(70, min(max_0, self.columnWidth(0) + delta))
                self.setColumnWidth(0, new_0)
            self._last_vp_width = vp_w
        finally:
            self._clamping_sections = False

    def _on_header_section_resized(self, logical_idx: int, _old_size: int, new_size: int):
        if self._clamping_sections or logical_idx not in (0, 1) or self.columnCount() < 4:
            return
        vp_w = self.viewport().width()
        if vp_w <= 0:
            return
        col3 = self.columnWidth(3)
        min_kind = 36
        other = self.columnWidth(1) if logical_idx == 0 else self.columnWidth(0)
        max_allowed = max(40, vp_w - other - min_kind - col3)
        if new_size > max_allowed:
            self._clamping_sections = True
            try:
                self.setColumnWidth(logical_idx, max_allowed)
            finally:
                self._clamping_sections = False

    def showEvent(self, event):
        super().showEvent(event)
        self._fit_columns_to_viewport(self.viewport().width())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_columns_to_viewport(self.viewport().width())

    def _set_subtree_expanded(self, item: QTreeWidgetItem, expand: bool):
        if expand:
            self.expandItem(item)
        else:
            self.collapseItem(item)
        for i in range(item.childCount()):
            self._set_subtree_expanded(item.child(i), expand)

    def _on_shift_item_expanded(self, item: QTreeWidgetItem):
        if self._shift_recursing:
            return
        if QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier:
            self._shift_recursing = True
            self.setUpdatesEnabled(False)
            try:
                self._set_subtree_expanded(item, True)
            finally:
                self.setUpdatesEnabled(True)
                self._shift_recursing = False

    def _on_shift_item_collapsed(self, item: QTreeWidgetItem):
        if self._shift_recursing:
            return
        if QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier:
            self._shift_recursing = True
            self.setUpdatesEnabled(False)
            try:
                self._set_subtree_expanded(item, False)
            finally:
                self.setUpdatesEnabled(True)
                self._shift_recursing = False

    def enterEvent(self, event):
        self.setFocus(Qt.MouseFocusReason)
        super().enterEvent(event)

    # Table-compatible helpers for legacy callers/tests inspecting summary_tree as summary_table
    def _flat_child_items(self) -> List[QTreeWidgetItem]:
        out: List[QTreeWidgetItem] = []
        for i in range(self.topLevelItemCount()):
            top = self.topLevelItem(i)
            for j in range(top.childCount()):
                out.append(top.child(j))
        return out

    def rowCount(self) -> int:
        return len(self._flat_child_items())

    def item(self, row: int, col: int = 0):
        children = self._flat_child_items()
        if 0 <= row < len(children):
            tree_it = children[row]
            class _CellProxy:
                def text(self_inner) -> str:
                    return tree_it.text(col)
            return _CellProxy()
        return None

    def selectRow(self, row: int):
        children = self._flat_child_items()
        if 0 <= row < len(children):
            self.setCurrentItem(children[row])

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.MiddleButton:
            self._mmb_drag_start_pos = event.pos()
            self._mmb_drag_item = self.itemAt(event.pos())
            event.accept()
            return
        if (
            event.button() == Qt.LeftButton
            and self.columnAt(event.pos().x()) == 3
            and isinstance(getattr(self, "_owner_panel", None), SceneGraphTree)
        ):
            item = self.itemAt(event.pos())
            if item and item.data(0, Qt.UserRole) not in (None, "/", "__lazy_placeholder__", "__show_more__"):
                idx = self.indexAt(event.pos())
                if idx.isValid():
                    if not item.isSelected() and not (event.modifiers() & (Qt.ControlModifier | Qt.ShiftModifier)):
                        self.clearSelection()
                        item.setSelected(True)
                        self.setCurrentItem(item, 3, QItemSelectionModel.NoUpdate)
                    self._owner_panel._toggle_act_at_index(idx)
                    event.accept()
                    return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent):
        if (event.buttons() & Qt.MiddleButton) and self._mmb_drag_start_pos is not None:
            if (event.pos() - self._mmb_drag_start_pos).manhattanLength() >= QApplication.startDragDistance():
                item = self._mmb_drag_item
                if item:
                    # If started over a selected item, drag all selected paths
                    if item.isSelected():
                        selected_items = self.selectedItems()
                        paths = [
                            it.data(0, Qt.UserRole)
                            for it in selected_items
                            if it.data(0, Qt.UserRole) and it.data(0, Qt.UserRole) not in ("/", "__lazy_placeholder__", "__show_more__")
                        ]
                    else:
                        # If started over an unselected item, drag only that item's path (without altering selection)
                        p = item.data(0, Qt.UserRole)
                        paths = [p] if p and p not in ("/", "__lazy_placeholder__", "__show_more__") else []

                    if paths:
                        drag = QDrag(self)
                        mime = QMimeData()
                        mime.setText(" ".join(paths))
                        drag.setMimeData(mime)
                        self._mmb_drag_start_pos = None
                        self._mmb_drag_item = None
                        drag.exec_(Qt.CopyAction)
                        event.accept()
                        return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent):
        if event.button() == Qt.MiddleButton:
            self._mmb_drag_start_pos = None
            self._mmb_drag_item = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    @staticmethod
    def _extract_item_copy_text(it: QTreeWidgetItem) -> str:
        val = it.data(0, Qt.UserRole)
        if isinstance(val, str):
            return val if (val and val not in ("/", "__lazy_placeholder__", "__show_more__")) else ""
        if hasattr(val, "identifier"):
            return str(getattr(val, "realPath", "") or val.identifier)
        c0 = str(it.text(0) or "").strip()
        c1 = str(it.text(1) or "").strip()
        if c0 and c1:
            return f"{c0}: {c1}"
        return c0

    def mimeData(self, items: List[QTreeWidgetItem]) -> QMimeData:
        paths = [t for t in (self._extract_item_copy_text(it) for it in items) if t]
        mime = QMimeData()
        mime.setText(" ".join(paths))
        return mime

    def copy_selection_to_clipboard(self) -> str:
        selected_items = self.selectedItems()
        parts = [t for t in (self._extract_item_copy_text(it) for it in selected_items) if t]
        text = " ".join(parts) if parts else ""
        if text:
            QApplication.clipboard().setText(text)
        return text

    def event(self, evt: QEvent) -> bool:
        if evt.type() == QEvent.ShortcutOverride and isinstance(evt, QKeyEvent):
            if evt.matches(QKeySequence.Copy) or (evt.key() == Qt.Key_C and evt.modifiers() == Qt.ControlModifier):
                evt.accept()
                return True
            if evt.key() == Qt.Key_F and not evt.modifiers():
                owner = self._owner_panel or self.parent()
                if hasattr(owner, "frame_selection"):
                    evt.accept()
                    return True
        return super().event(evt)

    def keyPressEvent(self, event: QKeyEvent):
        # Ctrl+C copies selected prim paths (space-separated)
        if event.matches(QKeySequence.Copy) or (event.key() == Qt.Key_C and event.modifiers() == Qt.ControlModifier):
            self.copy_selection_to_clipboard()
            event.accept()
            return

        # F key frames / reveals selection in tree by opening collapsed ancestors
        if event.key() == Qt.Key_F and not event.modifiers():
            owner = self._owner_panel or self.parent()
            if hasattr(owner, "frame_selection"):
                owner.frame_selection()
                event.accept()
                return

        super().keyPressEvent(event)

    def drawBranches(self, painter: QPainter, rect: QRect, index: QModelIndex):
        if not index.isValid():
            return

        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, False)

        indent = self.indentation()
        # Collect ancestor chain from index up to root
        ancestors = []
        curr = index
        while curr.isValid():
            ancestors.append(curr)
            curr = curr.parent()
        ancestors.reverse()  # [top_root, ..., current_index]

        depth = len(ancestors) - 1
        top_y = rect.top()
        bot_y = rect.bottom()
        mid_y = (top_y + bot_y) // 2

        painter.setPen(self._line_pen)

        # 1. Draw vertical continuation lines for ancestors that have next siblings
        for lvl in range(1, depth):
            anc_idx = ancestors[lvl]
            parent_idx = anc_idx.parent()
            row_count = self.model().rowCount(parent_idx)
            has_more_siblings = anc_idx.row() < (row_count - 1)
            if has_more_siblings:
                line_x = rect.left() + lvl * indent - indent // 2
                painter.drawLine(line_x, top_y, line_x, bot_y)

        # 2. Draw L-connector or T-connector for current item (if not top-level root)
        if depth > 0:
            parent_idx = index.parent()
            row_count = self.model().rowCount(parent_idx)
            has_more_siblings = index.row() < (row_count - 1)
            line_x = rect.left() + depth * indent - indent // 2
            end_x = rect.left() + depth * indent + 2

            # Vertical segment (full height if more siblings, else top to middle)
            painter.drawLine(line_x, top_y, line_x, bot_y if has_more_siblings else mid_y)
            # Horizontal segment into item
            painter.drawLine(line_x, mid_y, end_x, mid_y)

        # 3. Draw compact expand/collapse box if item has children
        has_children = self.model().rowCount(index) > 0
        if has_children:
            cx = rect.left() + (depth + 1) * indent - indent // 2
            box_r = 4
            box_rect = QRect(cx - box_r, mid_y - box_r, box_r * 2, box_r * 2)
            painter.setBrush(self._toggle_bg)
            painter.setPen(self._line_pen)
            painter.drawRect(box_rect)

            painter.setPen(self._toggle_pen)
            # Horizontal minus line
            painter.drawLine(cx - 2, mid_y, cx + 2, mid_y)
            # Vertical plus line if collapsed
            if not self.isExpanded(index):
                painter.drawLine(cx, mid_y - 2, cx, mid_y + 2)

        painter.restore()


class SceneGraphTree(QWidget):
    prim_selected = Signal(str)        # primary / active prim_path
    prims_selected = Signal(list)      # all selected prim paths: List[str]
    prim_double_clicked = Signal(str) # prim_path for auto-framing camera
    local_mute_changed = Signal(object)  # Set[str] of viewport-only muted prim paths
    layer_selected = Signal(object)    # forwarded from embedded SceneGraphDetails

    def __init__(self, parent=None):
        super().__init__(parent)
        self.stage: Optional[Usd.Stage] = None
        self._locally_muted_paths = set()

        outer_layout = QHBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.splitter.setChildrenCollapsible(False)

        left_pane = QWidget(self.splitter)
        layout = QVBoxLayout(left_pane)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)

        # Compact Filter toolbar
        filter_bar = QHBoxLayout()
        filter_bar.setContentsMargins(0, 0, 0, 0)
        filter_bar.setSpacing(4)

        lbl_kind = QLabel("Kind:", self)
        filter_bar.addWidget(lbl_kind)

        self.kind_filter_combo = QComboBox(self)
        self.kind_filter_combo.setFixedHeight(20)
        self.kind_filter_combo.addItems(["All", "component", "group", "assembly", "model", "subcomponent"])
        self.kind_filter_combo.currentTextChanged.connect(self._apply_filter)
        filter_bar.addWidget(self.kind_filter_combo)

        self.type_filter_combo = QComboBox(self)
        self.type_filter_combo.setFixedHeight(20)
        self.type_filter_combo.addItems(["All Types", "Mesh", "Light", "Camera", "Material", "Xform", "Scope", "Invalid Kind"])
        self.type_filter_combo.currentTextChanged.connect(self._apply_filter)
        filter_bar.addWidget(self.type_filter_combo)

        self.search_edit = QLineEdit(self)
        self.search_edit.setFixedHeight(20)
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setPlaceholderText("Filter prims...")
        self.search_edit.textChanged.connect(self._apply_filter)
        filter_bar.addWidget(self.search_edit)

        self.btn_reset_filter = QToolButton(left_pane)
        self.btn_reset_filter.setText("Reset")
        self.btn_reset_filter.setFixedHeight(20)
        self.btn_reset_filter.setToolTip("Clear active Kind, Type, and Search filters")
        self.btn_reset_filter.clicked.connect(self.reset_filters)
        filter_bar.addWidget(self.btn_reset_filter)

        layout.addLayout(filter_bar)

        # Active Filter Warning Strip (hidden unless filtering is active)
        self.filter_status_bar = QFrame(left_pane)
        self.filter_status_bar.setObjectName("OutlinerFilterStatusBar")
        self.filter_status_bar.setFixedHeight(23)
        self.filter_status_bar.setStyleSheet(
            "QFrame#OutlinerFilterStatusBar {"
            " background-color: rgba(245, 158, 11, 0.14);"
            " border: 1px solid rgba(245, 158, 11, 0.35);"
            " border-left: 3px solid #f59e0b;"
            " border-radius: 2px;"
            "}"
        )
        status_hl = QHBoxLayout(self.filter_status_bar)
        status_hl.setContentsMargins(6, 1, 4, 1)
        status_hl.setSpacing(6)

        self.filter_status_label = QLabel("", self.filter_status_bar)
        self.filter_status_label.setMinimumWidth(0)
        self.filter_status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.filter_status_label.setStyleSheet(
            "QLabel { color: #fcd34d; font-size: 8pt; background: transparent; border: none; }"
        )
        status_hl.addWidget(self.filter_status_label, 1)

        self.btn_status_reset_filter = QToolButton(self.filter_status_bar)
        self.btn_status_reset_filter.setText("Reset")
        self.btn_status_reset_filter.setFixedHeight(17)
        self.btn_status_reset_filter.setToolTip("Reset all Scene Graph Tree filters")
        self.btn_status_reset_filter.setStyleSheet(
            "QToolButton {"
            " background-color: #3a2614; color: #f59e0b; border: 1px solid #e57e25;"
            " border-radius: 2px; padding: 0px 6px; font-size: 8pt; font-weight: bold;"
            "}"
            "QToolButton:hover { background-color: #e57e25; color: #1a1a1a; }"
        )
        self.btn_status_reset_filter.clicked.connect(self.reset_filters)
        status_hl.addWidget(self.btn_status_reset_filter, 0)

        self.filter_status_bar.setVisible(False)
        layout.addWidget(self.filter_status_bar)

        # Tree view with structural hierarchy lines
        self.setMinimumWidth(0)
        self.tree = HierarchyLinesTreeWidget(left_pane, owner_panel=self)
        self.tree.setMinimumWidth(0)
        self.tree.setUniformRowHeights(True)
        self.tree.setAlternatingRowColors(True)
        self.tree.setIconSize(QSize(14, 14))
        self.tree.setStyleSheet(
            "QTreeWidget { background-color: #242424; alternate-background-color: #2b2b2b; }"
        )
        self.act_header = SceneGraphHeaderView(self.tree)
        self.act_header.act_toggled.connect(self._on_act_header_toggled)
        self.tree.setHeader(self.act_header)
        self.tree.setHeaderLabels(["Prim Path / Name", "Type", "Kind", ""])
        self.tree.headerItem().setToolTip(3, "Toggle All Active / Inactive (Viewport-only)")
        self.tree.setColumnWidth(0, 185)
        self.tree.setColumnWidth(1, 70)
        self.tree.setColumnWidth(2, 70)
        style = self.tree.style() or QApplication.style()
        ind_w = max(14, int(style.pixelMetric(QStyle.PM_IndicatorWidth, None, self.tree)))
        act_col_w = max(ind_w + 6, 22)
        self.tree.setItemDelegateForColumn(3, ActCheckboxDelegate(self.tree))
        hdr = self.act_header
        hdr.setMinimumSectionSize(act_col_w)
        hdr.setDefaultSectionSize(act_col_w)
        hdr.setFixedHeight(20)
        hdr.setStretchLastSection(False)
        hdr.setSectionResizeMode(0, QHeaderView.Interactive)
        hdr.setSectionResizeMode(1, QHeaderView.Interactive)
        hdr.setSectionResizeMode(2, QHeaderView.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.Fixed)
        hdr.sectionResized.connect(self.tree._on_header_section_resized)
        self.tree.setColumnWidth(3, act_col_w)
        hdr.resizeSection(3, act_col_w)
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.tree.itemSelectionChanged.connect(self._on_item_selection_changed)
        self.tree.itemClicked.connect(self._on_item_clicked)
        self.tree.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.tree.itemExpanded.connect(self._on_item_expanded)
        self.tree.itemCollapsed.connect(self._on_item_collapsed)
        self._expanded_paths = {"/"}
        self._prim_items_map = {}
        self._had_filter = False
        self._update_filter_ui_state(False, "All", "All Types", "", 0, 0)
        layout.addWidget(self.tree)

        from usd_composer.ui.scene_graph.details_panel import SceneGraphDetails
        self.details_panel = SceneGraphDetails(self.splitter)
        self.details_panel.layer_selected.connect(self.layer_selected.emit)

        self.splitter.addWidget(left_pane)
        self.splitter.addWidget(self.details_panel)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 2)
        outer_layout.addWidget(self.splitter)

    def _is_path_locally_muted(self, prim_path_str: str) -> bool:
        if not prim_path_str or not self._locally_muted_paths:
            return False
        if prim_path_str in self._locally_muted_paths or "/" in self._locally_muted_paths:
            return True
        return any(prim_path_str.startswith(m.rstrip("/") + "/") for m in self._locally_muted_paths if m != "/")

    def _compute_act_header_state(self) -> Qt.CheckState:
        """Returns Checked if all prims active, Unchecked if none active (or empty), PartiallyChecked if mixed."""
        if not self.stage:
            return Qt.Unchecked
        pred = Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)
        pseudo = self.stage.GetPseudoRoot()
        if next(iter(pseudo.GetFilteredChildren(pred)), None) is None:
            return Qt.Unchecked
        if not self._locally_muted_paths:
            return Qt.Checked
        any_active = False
        any_muted = False
        stack = list(pseudo.GetFilteredChildren(pred))
        while stack:
            prim = stack.pop()
            p_str = prim.GetPath().pathString
            if self._is_path_locally_muted(p_str):
                any_muted = True
            else:
                any_active = True
                stack.extend(prim.GetFilteredChildren(pred))
            if any_active and any_muted:
                return Qt.PartiallyChecked
        if any_muted and not any_active:
            return Qt.Unchecked
        return Qt.Checked

    def _update_act_header_state(self):
        if hasattr(self, "act_header") and self.act_header is not None:
            self.act_header.set_act_state(self._compute_act_header_state())

    def _unmute_path_with_ancestors(self, target_path: str):
        """Unmutes target_path; if an ancestor is muted, splits the mute onto sibling branches."""
        self._locally_muted_paths.discard(target_path)
        if not self.stage:
            return
        sdf_t = Sdf.Path(target_path)
        muted_anc = None
        curr = sdf_t.GetParentPath()
        while curr and curr != Sdf.Path.absoluteRootPath:
            c_str = curr.pathString
            if c_str in self._locally_muted_paths:
                muted_anc = c_str
            curr = curr.GetParentPath()
        if muted_anc is None:
            return

        pred = Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)
        self._locally_muted_paths.discard(muted_anc)
        # Walk from muted_anc down to parent(target_path), muting siblings at each step
        anc_parts = Sdf.Path(muted_anc)
        walk_path = anc_parts
        rel_segments = target_path[len(muted_anc):].strip("/").split("/")
        for seg in rel_segments:
            if not seg:
                continue
            prim = self.stage.GetPrimAtPath(walk_path)
            next_path = walk_path.AppendChild(seg)
            if prim.IsValid():
                for child in prim.GetFilteredChildren(pred):
                    cp = child.GetPath().pathString
                    if cp != next_path.pathString:
                        self._locally_muted_paths.add(cp)
            walk_path = next_path

    def _on_act_header_toggled(self):
        """Header toggle: Checked -> mute all; Unchecked or PartiallyChecked (yellow) -> activate all."""
        if not self.stage:
            return
        cur = self._compute_act_header_state()
        if cur == Qt.Checked:
            pred = Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)
            self._locally_muted_paths = {
                c.GetPath().pathString for c in self.stage.GetPseudoRoot().GetFilteredChildren(pred)
            }
        else:
            self._locally_muted_paths.clear()
        self._refresh_local_mute_styling()
        self.local_mute_changed.emit(set(self._locally_muted_paths))

    def _toggle_act_at_index(self, index: QModelIndex):
        item = self.tree.itemFromIndex(index)
        if not item:
            return
        prim_path = item.data(0, Qt.UserRole)
        if not prim_path or prim_path in ("/", "__lazy_placeholder__", "__show_more__"):
            return

        currently_muted = self._is_path_locally_muted(prim_path)
        new_muted = not currently_muted

        selected_items = self.tree.selectedItems()
        target_paths = []
        if item.isSelected() and len(selected_items) > 1:
            for si in selected_items:
                sp = si.data(0, Qt.UserRole)
                if sp and sp not in ("/", "__lazy_placeholder__", "__show_more__"):
                    target_paths.append(sp)
        else:
            target_paths = [prim_path]

        for tp in target_paths:
            if new_muted:
                self._locally_muted_paths.add(tp)
            else:
                self._unmute_path_with_ancestors(tp)

        self._refresh_local_mute_styling()
        self.local_mute_changed.emit(set(self._locally_muted_paths))

    def _on_item_clicked(self, item: QTreeWidgetItem, column: int):
        if not item:
            return
        if item.data(0, Qt.UserRole) == "__show_more__":
            self._load_next_children_chunk(item)
            return
        if column != 3:
            return
        idx = self.tree.indexFromItem(item, 3)
        if idx.isValid():
            self._toggle_act_at_index(idx)

    @staticmethod
    def _is_kind_invalid(prim: Usd.Prim, kind_str: str) -> bool:
        """Validates OpenUSD Model Hierarchy rules for the prim's authored kind."""
        if not kind_str:
            return False
        if kind_str == "model" or not Kind.Registry.HasKind(kind_str):
            return True

        anc_kinds: List[str] = []
        curr = prim.GetParent()
        while curr and curr.IsValid() and not curr.IsPseudoRoot():
            anc_kinds.append(Usd.ModelAPI(curr).GetKind() or "")
            curr = curr.GetParent()

        if Kind.Registry.IsA(kind_str, Kind.Tokens.model):
            for anc_k in anc_kinds:
                if not anc_k or not Kind.Registry.HasKind(anc_k) or not Kind.Registry.IsA(anc_k, Kind.Tokens.group):
                    return True
            return False

        if Kind.Registry.IsA(kind_str, Kind.Tokens.subcomponent):
            return not any(
                anc_k and Kind.Registry.HasKind(anc_k) and Kind.Registry.IsA(anc_k, Kind.Tokens.component)
                for anc_k in anc_kinds
            )

        return False

    @staticmethod
    def _get_prim_display_style(prim: Optional[Usd.Prim], is_muted: bool, prefix_color: Optional[str] = None):
        """Returns (color_hex, is_bold, is_italic) matching Solaris Scene Graph Tree color coding."""
        if is_muted or (prim and not prim.IsActive()):
            return "#777777", False, True
        if prim:
            if prim.IsInstanceProxy():
                return "#858ae3", False, False
            if prim.IsInstance():
                return "#7ec8e3", False, False
            if prim.HasPayload():
                if prim.IsLoaded():
                    return "#dcb135", True, False
                return "#d97724", True, True
            if (
                prim.HasAuthoredReferences()
                or prim.HasAuthoredInherits()
                or prim.HasAuthoredSpecializes()
                or prim.HasVariantSets()
            ):
                return "#33c433", False, False
        return prefix_color or "#cccccc", False, False

    def _refresh_local_mute_styling(self):
        was_blocked = self.tree.signalsBlocked()
        self.tree.blockSignals(True)
        try:
            for path_str, it in self._prim_items_map.items():
                if path_str == "/":
                    continue
                is_muted = self._is_path_locally_muted(path_str)
                it.setCheckState(3, Qt.Unchecked if is_muted else Qt.Checked)
                prim = self.stage.GetPrimAtPath(path_str) if self.stage else None
                col_hex, is_bold, is_italic = self._get_prim_display_style(prim, is_muted)
                it.setForeground(0, QBrush(QColor(col_hex)))
                it.setData(0, Qt.UserRole + 1, col_hex)
                f = it.font(0)
                f.setBold(is_bold)
                f.setItalic(is_italic)
                it.setFont(0, f)
        finally:
            self.tree.blockSignals(was_blocked)
        self._update_act_header_state()

    def _on_item_expanded(self, item: QTreeWidgetItem):
        self._populate_children_if_needed(item)
        path = item.data(0, Qt.UserRole)
        if path:
            self._expanded_paths.add(path)
        self._update_collapsed_ancestor_highlights()

    def _on_item_collapsed(self, item: QTreeWidgetItem):
        path = item.data(0, Qt.UserRole)
        if path:
            self._expanded_paths.discard(path)
        self._update_collapsed_ancestor_highlights()

    def frame_selection(self):
        """Expands all collapsed ancestors of the selected item(s) and scrolls to the active item."""
        selected_items = self.tree.selectedItems()
        if not selected_items:
            return

        self.tree.blockSignals(True)
        try:
            for it in selected_items:
                curr = it.parent()
                while curr:
                    self._populate_children_if_needed(curr)
                    curr.setExpanded(True)
                    path = curr.data(0, Qt.UserRole)
                    if path:
                        self._expanded_paths.add(path)
                    curr = curr.parent()
        finally:
            self.tree.blockSignals(False)

        curr_item = self.tree.currentItem()
        anchor_item = curr_item if (curr_item is not None and curr_item in selected_items) else selected_items[-1]
        self.tree.scrollToItem(anchor_item, QAbstractItemView.PositionAtCenter)
        self.tree.setCurrentItem(anchor_item, 0, QItemSelectionModel.NoUpdate)
        self._update_collapsed_ancestor_highlights()

    def enterEvent(self, event):
        self.tree.setFocus(Qt.MouseFocusReason)
        super().enterEvent(event)

    def _update_collapsed_ancestor_highlights(self):
        """Highlights collapsed ancestors whose hidden subtrees contain selected prim(s)."""
        selected_items = self.tree.selectedItems()
        ancestors_to_highlight = set()

        for it in selected_items:
            curr = it.parent()
            while curr:
                if not curr.isExpanded():
                    ancestors_to_highlight.add(curr)
                curr = curr.parent()

        num_cols = self.tree.columnCount()

        def update_item_highlight(item: QTreeWidgetItem):
            orig_col_str = item.data(0, Qt.UserRole + 1)
            orig_color = QColor(orig_col_str) if orig_col_str else QColor("#cccccc")

            if item in ancestors_to_highlight and not item.isSelected():
                # Subtle warm yellow row background tint across all columns and warm amber/orange text
                tint_brush = QBrush(QColor(245, 175, 25, 55))
                for col in range(num_cols):
                    item.setBackground(col, tint_brush)
                item.setForeground(0, QBrush(QColor("#f59e0b")))
            else:
                clear_brush = QBrush()
                for col in range(num_cols):
                    item.setBackground(col, clear_brush)
                item.setForeground(0, QBrush(orig_color))

            for i in range(item.childCount()):
                update_item_highlight(item.child(i))

        for i in range(self.tree.topLevelItemCount()):
            update_item_highlight(self.tree.topLevelItem(i))

    def _try_incremental_light_update(
        self,
        prev_stage: Optional[Usd.Stage],
        new_stage: Optional[Usd.Stage],
        prev_selected_paths: List[str],
    ) -> bool:
        if prev_stage is None or new_stage is None or "/" not in self._prim_items_map:
            return False
        from usd_composer.renderer.stage_diff import collect_light_diff_paths

        diff = collect_light_diff_paths(prev_stage, new_stage, 0.0, 0.0)
        if diff is None:
            return False
        removed_paths, added_paths, refresh_paths = diff

        self.stage = new_stage
        self.details_panel.stage = new_stage
        self.tree.setUpdatesEnabled(False)
        self.tree.blockSignals(True)
        try:
            # 1. Remove deleted or modified light subtrees (deepest first)
            for r_path in sorted(removed_paths, key=len, reverse=True):
                if r_path == "/":
                    continue
                prefix = r_path + "/"
                to_drop = sorted(
                    [k for k in self._prim_items_map.keys() if k == r_path or k.startswith(prefix)],
                    key=len,
                    reverse=True,
                )
                for k in to_drop:
                    it = self._prim_items_map.pop(k, None)
                    if it is not None:
                        par = it.parent()
                        if par is not None:
                            par.removeChild(it)
                            p_key = par.data(0, Qt.UserRole)
                            if par.childCount() == 0 and p_key:
                                par.setData(0, Qt.UserRole + 2, False)

            # 2. Insert added/updated light prims & containers (shallowest first)
            pred = Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)
            for a_path in sorted(added_paths, key=len):
                if a_path == "/" or a_path in self._prim_items_map:
                    continue
                prim = new_stage.GetPrimAtPath(Sdf.Path(a_path))
                if not prim.IsValid():
                    continue
                parent_path = prim.GetParent().GetPath().pathString
                parent_item = self._prim_items_map.get(parent_path)
                if parent_item is None:
                    # Ancestor is either lazy-collapsed or filtered away
                    continue
                if parent_item.data(0, Qt.UserRole + 2):
                    # Parent is collapsed and will lazily load children on expand
                    continue
                if parent_item.childCount() == 0 and parent_path not in self._expanded_paths and not parent_item.isExpanded():
                    parent_item.setData(0, Qt.UserRole + 2, True)
                    placeholder = QTreeWidgetItem(parent_item)
                    placeholder.setData(0, Qt.UserRole, "__lazy_placeholder__")
                    continue

                self._add_prim_item_hierarchical(prim, parent_item, self._prim_items_map)
                new_child = self._prim_items_map.get(a_path)
                if new_child is not None and parent_item.childCount() > 1:
                    target_key = prim.GetName().lower()
                    cur_idx = parent_item.indexOfChild(new_child)
                    ins_idx = cur_idx
                    for idx in range(parent_item.childCount()):
                        if idx == cur_idx:
                            continue
                        sib_path = parent_item.child(idx).data(0, Qt.UserRole) or ""
                        sib_name = sib_path.rsplit("/", 1)[-1].lower()
                        if sib_name > target_key:
                            ins_idx = idx
                            break
                    if ins_idx != cur_idx:
                        taken = parent_item.takeChild(cur_idx)
                        if taken is not None:
                            parent_item.insertChild(ins_idx if ins_idx < cur_idx else ins_idx - 1, taken)

            # 3. Refresh non-light ancestor presentation metadata if modified
            for ref_path in refresh_paths:
                it = self._prim_items_map.get(ref_path)
                if it is None or ref_path == "/":
                    continue
                prim = new_stage.GetPrimAtPath(Sdf.Path(ref_path))
                if prim.IsValid():
                    self._apply_prim_item_presentation(it, prim)
                    if (
                        not it.data(0, Qt.UserRole + 2)
                        and it.childCount() == 0
                        and next(iter(prim.GetFilteredChildren(pred)), None) is not None
                        and ref_path not in self._expanded_paths
                        and not it.isExpanded()
                    ):
                        it.setData(0, Qt.UserRole + 2, True)
                        placeholder = QTreeWidgetItem(it)
                        placeholder.setData(0, Qt.UserRole, "__lazy_placeholder__")

            self._apply_filter()
        finally:
            self.tree.blockSignals(False)
            self.tree.setUpdatesEnabled(True)

        valid_sel = [p for p in prev_selected_paths if new_stage.GetPrimAtPath(Sdf.Path(p)).IsValid()]
        if valid_sel:
            self.select_prims(valid_sel)
        else:
            self.details_panel.set_stage(new_stage)
            self._update_collapsed_ancestor_highlights()
        self._update_act_header_state()
        return True

    def set_stage(self, stage: Optional[Usd.Stage]):
        prev_selected_paths = [
            it.data(0, Qt.UserRole) for it in self.tree.selectedItems()
            if it.data(0, Qt.UserRole) and it.data(0, Qt.UserRole) != "/"
        ]

        if self._try_incremental_light_update(self.stage, stage, prev_selected_paths):
            return

        self.stage = stage
        self.details_panel.stage = stage
        self.tree.setUpdatesEnabled(False)
        self.tree.blockSignals(True)
        try:
            self.tree.clear()
            self._prim_items_map = {}
            if not stage:
                self._expanded_paths = {"/"}
                self.details_panel.inspect_prims([])
                self._apply_filter()
                return

            root_item = QTreeWidgetItem(self.tree)
            root_item.setText(0, "/")
            root_item.setData(0, Qt.UserRole, "/")
            root_item.setData(0, Qt.UserRole + 1, "#cccccc")
            root_item.setForeground(0, QBrush(QColor("#cccccc")))
            root_item.setSizeHint(0, QSize(0, 18))
            font_b = QFont("Segoe UI", 8, QFont.Bold)
            root_item.setFont(0, font_b)
            root_item.setExpanded("/" in self._expanded_paths)
            self._prim_items_map["/"] = root_item

            prim_items_map = self._prim_items_map
            # Traverse direct root children sorted alphabetically (A-Z)
            pred = Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)
            root_prims = sorted(
                [p for p in stage.GetPseudoRoot().GetFilteredChildren(pred)],
                key=lambda p: p.GetName().lower(),
            )
            for prim in root_prims:
                self._add_prim_item_hierarchical(prim, root_item, prim_items_map)

            self._apply_filter()
        finally:
            self.tree.blockSignals(False)
            self.tree.setUpdatesEnabled(True)

        if prev_selected_paths:
            self.select_prims(prev_selected_paths)
        else:
            self.details_panel.set_stage(stage)
            self._update_collapsed_ancestor_highlights()
        self._update_act_header_state()

    def _apply_prim_item_presentation(self, item: QTreeWidgetItem, prim: Usd.Prim):
        specifier = prim.GetSpecifier()

        prefix = ""
        prefix_color = None
        if specifier == Sdf.SpecifierClass:
            prefix = "[O] "
            prefix_color = "#e5c07b"
        elif specifier == Sdf.SpecifierOver:
            prefix = "[O] "
            prefix_color = "#e06c75"

        display_name = f"{prefix}{prim.GetName()}" if prefix else prim.GetName()
        item.setText(0, display_name)
        if prefix_color:
            item.setForeground(0, QBrush(QColor(prefix_color)))

        type_str = prim.GetTypeName()
        spec_name = ""
        if not type_str:
            if specifier == Sdf.SpecifierOver:
                type_str = "Over"
                spec_name = "Over"
            elif specifier == Sdf.SpecifierClass:
                type_str = "Class"
                spec_name = "Class"
            else:
                type_str = ""
        item.setText(1, type_str)

        is_subdiv = False
        if type_str == "Mesh":
            try:
                sc_val = UsdGeom.Mesh(prim).GetSubdivisionSchemeAttr().Get()
                is_subdiv = bool(sc_val and str(sc_val).lower() != "none")
            except Exception:
                is_subdiv = False

        model_api = Usd.ModelAPI(prim)
        kind_str = model_api.GetKind() or ""
        invalid_kind = self._is_kind_invalid(prim, kind_str)
        if invalid_kind:
            item.setText(2, f"! {kind_str}")
            item.setForeground(2, QBrush(QColor("#e05d36")))
            kf = item.font(2)
            kf.setBold(True)
            item.setFont(2, kf)
            item.setToolTip(2, f"Invalid Kind '{kind_str}': violates OpenUSD Model Hierarchy rules.")
        else:
            item.setText(2, kind_str)

        prim_icon = IconManager.get_prim_icon(
            kind=kind_str,
            type_name=type_str,
            is_subdiv=is_subdiv,
            specifier=spec_name,
        )
        if not prim_icon.isNull():
            item.setIcon(0, prim_icon)

        prim_path_str = prim.GetPath().pathString
        item.setData(0, Qt.UserRole, prim_path_str)
        is_muted = self._is_path_locally_muted(prim_path_str)
        item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
        item.setCheckState(3, Qt.Unchecked if is_muted else Qt.Checked)
        item.setToolTip(3, "Local viewport-only Active toggle (does not modify USD stage)")

        orig_color_str, is_bold, is_italic = self._get_prim_display_style(prim, is_muted, prefix_color)
        item.setForeground(0, QBrush(QColor(orig_color_str)))
        pf = item.font(0)
        pf.setBold(is_bold)
        pf.setItalic(is_italic)
        item.setFont(0, pf)
        item.setData(0, Qt.UserRole + 1, orig_color_str)

    def _create_or_update_show_more_item(
        self,
        parent_item: QTreeWidgetItem,
        parent_path_str: str,
        child_paths: List[str],
        next_offset: int,
        existing_item: Optional[QTreeWidgetItem] = None,
    ) -> QTreeWidgetItem:
        total = len(child_paths)
        next_end = min(next_offset + _CHILDREN_PAGE_SIZE, total)
        batch_cnt = max(0, next_end - next_offset)
        sm = existing_item if existing_item is not None else QTreeWidgetItem()
        sm.setSizeHint(0, QSize(0, 18))
        sm.setText(0, f"Show more ({next_offset + 1}-{next_end} of {total})")
        sm.setText(1, f"+{batch_cnt}")
        sm.setText(2, "")
        sm.setData(0, Qt.UserRole, "__show_more__")
        sm.setData(0, Qt.UserRole + 1, "#7cc4f0")
        sm.setData(0, Qt.UserRole + 3, (parent_path_str, child_paths, next_offset))
        sm.setData(0, Qt.UserRole + 4, False)
        sm.setForeground(0, QBrush(QColor("#7cc4f0")))
        sm.setForeground(1, QBrush(QColor("#8b94a3")))
        sf = sm.font(0)
        sf.setItalic(True)
        sm.setFont(0, sf)
        sm.setFlags(Qt.ItemIsEnabled)
        sm.setToolTip(
            0,
            f"Showing {next_offset} of {total} children. "
            f"Click or double-click to load next {batch_cnt} items.",
        )
        parent_item.addChild(sm)
        return sm

    @staticmethod
    def _find_show_more_item(parent_item: Optional[QTreeWidgetItem]) -> Optional[QTreeWidgetItem]:
        if parent_item is None:
            return None
        for idx in range(parent_item.childCount() - 1, -1, -1):
            ch = parent_item.child(idx)
            if ch is not None and ch.data(0, Qt.UserRole) == "__show_more__":
                return ch
        return None

    def _populate_prim_children_chunked(
        self,
        parent_prim: Usd.Prim,
        parent_item: QTreeWidgetItem,
        prim_items_map: dict,
    ):
        pred = Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)
        sorted_children = sorted(
            parent_prim.GetFilteredChildren(pred),
            key=lambda c: c.GetName().lower(),
        )
        total = len(sorted_children)
        if total > _LARGE_CHILDREN_THRESHOLD:
            child_paths = [c.GetPath().pathString for c in sorted_children]
            first_slice = sorted_children[:_CHILDREN_PAGE_SIZE]
            for child in first_slice:
                self._add_prim_item_hierarchical(child, parent_item, prim_items_map)
            self._create_or_update_show_more_item(
                parent_item,
                parent_prim.GetPath().pathString,
                child_paths,
                _CHILDREN_PAGE_SIZE,
            )
        else:
            for child in sorted_children:
                self._add_prim_item_hierarchical(child, parent_item, prim_items_map)

    def _load_next_children_chunk(self, show_more_item: Optional[QTreeWidgetItem], load_all: bool = False) -> int:
        if not show_more_item or not self.stage:
            return 0
        if show_more_item.data(0, Qt.UserRole) != "__show_more__":
            return 0
        parent_item = show_more_item.parent()
        if parent_item is None:
            return 0
        payload = show_more_item.data(0, Qt.UserRole + 3)
        if not payload or len(payload) != 3:
            return 0
        parent_path_str, child_paths, next_offset = payload
        total = len(child_paths)
        end_offset = total if load_all else min(next_offset + _CHILDREN_PAGE_SIZE, total)

        sm_idx = parent_item.indexOfChild(show_more_item)
        if sm_idx < 0:
            return 0

        was_updates = self.tree.updatesEnabled()
        was_blocked = self.tree.signalsBlocked()
        self.tree.setUpdatesEnabled(False)
        self.tree.blockSignals(True)
        added = 0
        try:
            parent_item.takeChild(sm_idx)
            for c_path in child_paths[next_offset:end_offset]:
                if c_path in self._prim_items_map:
                    continue
                c_prim = self.stage.GetPrimAtPath(Sdf.Path(c_path))
                if c_prim.IsValid():
                    self._add_prim_item_hierarchical(c_prim, parent_item, self._prim_items_map)
                    added += 1
            if end_offset < total:
                self._create_or_update_show_more_item(
                    parent_item,
                    parent_path_str,
                    child_paths,
                    end_offset,
                    existing_item=show_more_item,
                )
        finally:
            self.tree.blockSignals(was_blocked)
            self.tree.setUpdatesEnabled(was_updates)

        if added and getattr(self, "_had_filter", False):
            self._apply_filter()
        return added

    def load_more_children(self, target=None, load_all: bool = False) -> int:
        """Loads the next chunk of children for a paged parent prim item or '__show_more__' sentinel."""
        if target is None:
            for item in self._prim_items_map.values():
                sm = self._find_show_more_item(item)
                if sm is not None:
                    return self._load_next_children_chunk(sm, load_all=load_all)
            return 0
        if isinstance(target, str):
            parent_item = self._prim_items_map.get(target)
            if parent_item is not None:
                self._populate_children_if_needed(parent_item)
                sm = self._find_show_more_item(parent_item)
                return self._load_next_children_chunk(sm, load_all=load_all)
            return 0
        if isinstance(target, QTreeWidgetItem):
            if target.data(0, Qt.UserRole) == "__show_more__":
                return self._load_next_children_chunk(target, load_all=load_all)
            sm = self._find_show_more_item(target)
            return self._load_next_children_chunk(sm, load_all=load_all)
        return 0

    def _materialize_paged_child(self, parent_item: QTreeWidgetItem, child_path: str) -> Optional[QTreeWidgetItem]:
        if not self.stage or not parent_item or child_path in self._prim_items_map:
            return self._prim_items_map.get(child_path)
        sm_item = self._find_show_more_item(parent_item)
        if sm_item is None:
            return None
        c_prim = self.stage.GetPrimAtPath(Sdf.Path(child_path))
        if not c_prim.IsValid():
            return None
        sm_idx = parent_item.indexOfChild(sm_item)
        if sm_idx < 0:
            return None
        return self._add_prim_item_hierarchical(
            c_prim,
            parent_item,
            self._prim_items_map,
            insert_index=sm_idx,
        )

    def _add_prim_item_hierarchical(
        self,
        prim: Usd.Prim,
        parent_widget,
        prim_items_map: dict,
        insert_index: Optional[int] = None,
    ) -> QTreeWidgetItem:
        if insert_index is not None and isinstance(parent_widget, QTreeWidgetItem):
            item = QTreeWidgetItem()
            parent_widget.insertChild(insert_index, item)
        else:
            item = QTreeWidgetItem(parent_widget)
        item.setSizeHint(0, QSize(0, 18))
        self._apply_prim_item_presentation(item, prim)

        prim_path_str = prim.GetPath().pathString
        prim_items_map[prim_path_str] = item
        is_expanded = prim_path_str in self._expanded_paths

        pred = Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)
        has_children = next(iter(prim.GetFilteredChildren(pred)), None) is not None
        if has_children:
            if is_expanded:
                item.setExpanded(True)
                self._populate_prim_children_chunked(prim, item, prim_items_map)
            else:
                item.setData(0, Qt.UserRole + 2, True)
                placeholder = QTreeWidgetItem(item)
                placeholder.setData(0, Qt.UserRole, "__lazy_placeholder__")
        return item

    def _populate_children_if_needed(self, item: QTreeWidgetItem):
        if not item or not item.data(0, Qt.UserRole + 2) or not self.stage:
            return
        item.setData(0, Qt.UserRole + 2, False)
        # Remove dummy placeholder
        for i in range(item.childCount() - 1, -1, -1):
            ch = item.child(i)
            if ch.data(0, Qt.UserRole) == "__lazy_placeholder__":
                item.removeChild(ch)
        p_str = item.data(0, Qt.UserRole)
        if not p_str or p_str == "/":
            return
        prim = self.stage.GetPrimAtPath(Sdf.Path(p_str))
        if not prim.IsValid():
            return
        was_blocked = self.tree.signalsBlocked()
        self.tree.blockSignals(True)
        try:
            self._populate_prim_children_chunked(prim, item, self._prim_items_map)
        finally:
            self.tree.blockSignals(was_blocked)

    def _ensure_path_populated(self, prim_path_str: str) -> Optional[QTreeWidgetItem]:
        if not prim_path_str or prim_path_str == "/":
            return self._prim_items_map.get("/")
        if prim_path_str in self._prim_items_map:
            return self._prim_items_map[prim_path_str]
        parts = [p for p in prim_path_str.strip("/").split("/") if p]
        curr_path = ""
        for idx, part in enumerate(parts[:-1]):
            curr_path = f"{curr_path}/{part}"
            parent_item = self._prim_items_map.get(curr_path)
            if parent_item is not None:
                self._populate_children_if_needed(parent_item)
                next_path = f"{curr_path}/{parts[idx + 1]}"
                if next_path not in self._prim_items_map:
                    self._materialize_paged_child(parent_item, next_path)
        return self._prim_items_map.get(prim_path_str)

    def select_prim(self, prim_path_str: str):
        self.select_prims([prim_path_str] if prim_path_str else [])

    def select_prims(self, prim_path_strs: List[str]):
        if not prim_path_strs:
            self.tree.blockSignals(True)
            self.tree.clearSelection()
            self.tree.blockSignals(False)
            self.details_panel.inspect_prims([])
            self._update_collapsed_ancestor_highlights()
            return

        self.tree.blockSignals(True)
        self.tree.clearSelection()

        last_found_item = None
        all_ancestors_expanded = True
        valid_paths: List[str] = []

        for p_str in prim_path_strs:
            if not p_str or p_str.strip() in ("/", ""):
                continue
            clean_p = p_str.strip()
            valid_paths.append(clean_p)
            it = self._ensure_path_populated(clean_p)
            if it is not None:
                it.setSelected(True)
                last_found_item = it

                curr = it.parent()
                while curr:
                    if not curr.isExpanded():
                        all_ancestors_expanded = False
                        break
                    curr = curr.parent()

        if last_found_item and all_ancestors_expanded:
            self.tree.setCurrentItem(last_found_item, 0, QItemSelectionModel.NoUpdate)
            self.tree.scrollToItem(last_found_item)

        self.tree.blockSignals(False)
        self.details_panel.inspect_prims(valid_paths)
        self._update_collapsed_ancestor_highlights()

    def get_selected_prims(self) -> List[str]:
        """Returns list of all currently selected prim path strings."""
        items = self.tree.selectedItems()
        return [
            it.data(0, Qt.UserRole)
            for it in items
            if it.data(0, Qt.UserRole) and it.data(0, Qt.UserRole) not in ("/", "__lazy_placeholder__", "__show_more__")
        ]

    def copy_selection_to_clipboard(self) -> str:
        """Copies selected prim paths to clipboard (space-separated)."""
        return self.tree.copy_selection_to_clipboard()

    def _on_item_selection_changed(self):
        items = self.tree.selectedItems()
        paths = [
            it.data(0, Qt.UserRole)
            for it in items
            if it.data(0, Qt.UserRole) and it.data(0, Qt.UserRole) not in ("/", "__lazy_placeholder__", "__show_more__")
        ]
        self.prims_selected.emit(paths)
        if paths:
            curr = self.tree.currentItem()
            primary = curr.data(0, Qt.UserRole) if curr and curr in items else paths[-1]
            self.details_panel.inspect_prims(paths)
            self.prim_selected.emit(primary)
        else:
            self.details_panel.inspect_prims([])
            self.prim_selected.emit("")
        self._update_collapsed_ancestor_highlights()

    def _on_item_double_clicked(self, item: QTreeWidgetItem, column: int):
        prim_path = item.data(0, Qt.UserRole)
        if prim_path == "__show_more__":
            self._load_next_children_chunk(item)
            return
        if prim_path and prim_path not in ("/", "__lazy_placeholder__"):
            self.prim_double_clicked.emit(prim_path)

    def _prim_matches_filter_criteria(
        self,
        prim: Usd.Prim,
        search_query: str,
        kind_filter: str,
        type_filter: str,
    ) -> bool:
        name_match = (search_query in prim.GetName().lower()) if search_query else True
        if not name_match:
            return False
        kind_str = Usd.ModelAPI(prim).GetKind() or ""
        if kind_filter != "All" and kind_str.lower() != kind_filter.lower():
            return False
        if type_filter == "All Types":
            return True
        if type_filter == "Invalid Kind":
            return self._is_kind_invalid(prim, kind_str)
        type_str = (prim.GetTypeName() or "").lower()
        if type_filter == "Light":
            return "light" in type_str
        return type_str == type_filter.lower()

    def _materialize_matching_paged_children(
        self,
        parent_item: QTreeWidgetItem,
        show_more_item: QTreeWidgetItem,
        search_query: str,
        kind_filter: str,
        type_filter: str,
        max_materialize: int = _CHILDREN_PAGE_SIZE,
    ) -> bool:
        if not self.stage:
            return False
        payload = show_more_item.data(0, Qt.UserRole + 3)
        if not payload or len(payload) != 3:
            return False
        _, child_paths, next_offset = payload
        sm_idx = parent_item.indexOfChild(show_more_item)
        if sm_idx < 0:
            return False

        pred = Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)
        materialized = 0
        has_overflow_matches = False
        was_blocked = self.tree.signalsBlocked()
        self.tree.blockSignals(True)
        try:
            for c_path in child_paths[next_offset:]:
                if c_path in self._prim_items_map:
                    continue
                c_prim = self.stage.GetPrimAtPath(Sdf.Path(c_path))
                if not c_prim.IsValid():
                    continue
                matched = self._prim_matches_filter_criteria(
                    c_prim, search_query, kind_filter, type_filter
                )
                if not matched and search_query:
                    # Also check one level down (e.g. searching Shader name under /Looks/Mat)
                    for gc in c_prim.GetFilteredChildren(pred):
                        if self._prim_matches_filter_criteria(
                            gc, search_query, kind_filter, type_filter
                        ):
                            matched = True
                            break
                if matched:
                    if materialized >= max_materialize:
                        has_overflow_matches = True
                        break
                    self._add_prim_item_hierarchical(
                        c_prim,
                        parent_item,
                        self._prim_items_map,
                        insert_index=sm_idx + materialized,
                    )
                    materialized += 1
        finally:
            self.tree.blockSignals(was_blocked)
        show_more_item.setData(0, Qt.UserRole + 4, has_overflow_matches)
        return has_overflow_matches

    def reset_filters(self):
        """Reset all Scene Graph Tree filters to defaults in one atomic update."""
        self.kind_filter_combo.blockSignals(True)
        self.type_filter_combo.blockSignals(True)
        self.search_edit.blockSignals(True)
        try:
            self.kind_filter_combo.setCurrentText("All")
            self.type_filter_combo.setCurrentText("All Types")
            self.search_edit.clear()
        finally:
            self.kind_filter_combo.blockSignals(False)
            self.type_filter_combo.blockSignals(False)
            self.search_edit.blockSignals(False)
        self._apply_filter()

    def _update_filter_ui_state(
        self,
        is_filtering: bool,
        kind_filter: str,
        type_filter: str,
        search_raw: str,
        shown_count: int,
        hidden_count: int,
    ):
        kind_active = kind_filter != "All"
        type_active = hasattr(self, "type_filter_combo") and type_filter != "All Types"
        search_active = bool(search_raw)

        self.kind_filter_combo.setStyleSheet(
            "QComboBox { border: 1px solid #e57e25; }" if kind_active else ""
        )
        if hasattr(self, "type_filter_combo"):
            self.type_filter_combo.setStyleSheet(
                "QComboBox { border: 1px solid #e57e25; }" if type_active else ""
            )
        self.search_edit.setStyleSheet(
            "QLineEdit { border: 1px solid #e57e25; }" if search_active else ""
        )

        self.btn_reset_filter.setEnabled(is_filtering)
        if is_filtering:
            self.btn_reset_filter.setStyleSheet(
                "QToolButton {"
                " background-color: #3a2614; color: #f59e0b; border: 1px solid #e57e25;"
                " border-radius: 2px; padding: 0px 6px; font-weight: bold;"
                "}"
                "QToolButton:hover { background-color: #e57e25; color: #1a1a1a; }"
            )
            criteria: List[str] = []
            if kind_active:
                criteria.append(f"Kind: {kind_filter}")
            if type_active:
                criteria.append(f"Type: {type_filter}")
            if search_active:
                criteria.append(f"Search: '{search_raw}'")
            criteria_str = ", ".join(criteria)
            status_text = (
                f"Filter active: {shown_count} shown / {hidden_count} hidden  [{criteria_str}]"
            )
            self.filter_status_label.setText(status_text)
            self.filter_status_label.setToolTip(status_text)
            self.filter_status_bar.setVisible(True)
        else:
            self.btn_reset_filter.setStyleSheet(
                "QToolButton {"
                " background-color: #262626; color: #666666; border: 1px solid #383838;"
                " border-radius: 2px; padding: 0px 6px;"
                "}"
            )
            self.filter_status_label.setText("")
            self.filter_status_label.setToolTip("")
            self.filter_status_bar.setVisible(False)

    def _apply_filter(self):
        kind_filter = self.kind_filter_combo.currentText().strip()
        type_filter = self.type_filter_combo.currentText().strip() if hasattr(self, "type_filter_combo") else "All Types"
        search_raw = self.search_edit.text().strip()
        search_query = search_raw.lower()
        is_filtering = bool(search_query) or (kind_filter != "All") or (type_filter != "All Types")
        if not is_filtering and not getattr(self, "_had_filter", False):
            self._update_filter_ui_state(False, kind_filter, type_filter, search_raw, 0, 0)
            return
        self._had_filter = is_filtering

        shown_count = 0
        hidden_count = 0

        def _matches_type(item: QTreeWidgetItem) -> bool:
            if type_filter == "All Types":
                return True
            if type_filter == "Invalid Kind":
                return item.text(2).startswith("!")
            t_low = item.text(1).lower()
            if type_filter == "Light":
                return "light" in t_low
            return t_low == type_filter.lower()

        def filter_item(item: QTreeWidgetItem) -> bool:
            nonlocal shown_count, hidden_count
            role = item.data(0, Qt.UserRole)
            if role == "__lazy_placeholder__":
                return False
            if role == "__show_more__":
                show_sm = (not is_filtering) or bool(item.data(0, Qt.UserRole + 4))
                item.setHidden(not show_sm)
                if is_filtering:
                    payload = item.data(0, Qt.UserRole + 3)
                    parent_it = item.parent()
                    if payload and len(payload) == 3 and parent_it is not None:
                        _p_path, child_paths, _next_off = payload
                        materialized_siblings = max(0, parent_it.childCount() - 1)
                        hidden_count += max(0, len(child_paths) - materialized_siblings)
                return False
            if is_filtering:
                self._populate_children_if_needed(item)
                sm_item = self._find_show_more_item(item)
                if sm_item is not None:
                    self._materialize_matching_paged_children(
                        item, sm_item, search_query, kind_filter, type_filter
                    )
            name_match = (search_query in item.text(0).lower()) if search_query else True
            kind_match = (kind_filter == "All") or (item.text(2).lstrip("! ").lower() == kind_filter.lower())
            type_match = _matches_type(item)

            child_matches = False
            for i in range(item.childCount()):
                child = item.child(i)
                if filter_item(child):
                    child_matches = True

            visible = (name_match and kind_match and type_match) or child_matches
            item.setHidden(not visible)
            if role not in ("/", "__lazy_placeholder__", "__show_more__"):
                if visible:
                    shown_count += 1
                else:
                    hidden_count += 1
            if is_filtering:
                if visible and child_matches:
                    item.setExpanded(True)
            else:
                path = item.data(0, Qt.UserRole)
                item.setExpanded(path in self._expanded_paths)
            return visible

        for i in range(self.tree.topLevelItemCount()):
            filter_item(self.tree.topLevelItem(i))

        self._update_filter_ui_state(
            is_filtering,
            kind_filter,
            type_filter,
            search_raw,
            shown_count,
            hidden_count,
        )
