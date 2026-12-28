"""
Scene Graph Layers panel for USD Composer.
Visualizes the USD layer stack with Houdini Solaris columns: Save Control, Save Path, Up Axis, Meters Per Unit.
Supports complete hierarchical composition tracing (Root -> LOP Layers -> External References / Payloads -> Sub-references)
and syncs selection with ASCII Inspector.
"""

import os
from typing import Dict, Optional, Set, Tuple
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QTreeWidgetItem,
    QLabel,
    QHeaderView,
    QSizePolicy,
    QSplitter,
    QToolButton,
    QButtonGroup,
)
from PySide6.QtCore import Qt, QSize, Signal
from PySide6.QtGui import QColor, QBrush, QFont, QIcon
from pxr import Usd, Sdf, UsdGeom
from usd_composer.core.stage_cache import StageCache
from usd_composer.ui.icon_manager import IconManager
from usd_composer.ui.inspector.ascii_inspector import AsciiInspector
from usd_composer.ui.scene_graph.outliner_tree import HierarchyLinesTreeWidget


class SceneGraphLayers(QWidget):
    layer_selected = Signal(object)  # Emits Sdf.Layer when a layer is clicked

    def __init__(self, parent=None, stage_cache: Optional[StageCache] = None):
        super().__init__(parent)
        self.stage: Optional[Usd.Stage] = None
        self._stage_cache = stage_cache or StageCache()
        self._current_node_id: Optional[str] = None
        self._user_pinned_layer_selection: bool = False
        self.setMinimumWidth(0)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)

        # Top mode bar (Houdini-style: [⊘] [☰] + title)
        top_bar = QHBoxLayout()
        top_bar.setContentsMargins(2, 1, 2, 1)
        top_bar.setSpacing(3)

        btn_style = (
            "QToolButton { background: #262626; border: 1px solid #3c3c3c; border-radius: 3px; padding: 2px; }"
            "QToolButton:hover { background: #333333; }"
            "QToolButton:checked { background: #3a5473; border: 1px solid #5c8ec9; }"
        )
        self.btn_hide_ascii = QToolButton(self)
        self.btn_hide_ascii.setIcon(IconManager.get_icon("panels/layout_hide.svg", 16))
        self.btn_hide_ascii.setIconSize(QSize(16, 16))
        self.btn_hide_ascii.setFixedSize(24, 22)
        self.btn_hide_ascii.setCheckable(True)
        self.btn_hide_ascii.setChecked(True)
        self.btn_hide_ascii.setToolTip("Hide ASCII Inspector")
        self.btn_hide_ascii.setStyleSheet(btn_style)

        self.btn_show_ascii = QToolButton(self)
        self.btn_show_ascii.setIcon(IconManager.get_icon("panels/layout_right.svg", 16))
        self.btn_show_ascii.setIconSize(QSize(16, 16))
        self.btn_show_ascii.setFixedSize(24, 22)
        self.btn_show_ascii.setCheckable(True)
        self.btn_show_ascii.setToolTip("Show USDA ASCII Inspector")
        self.btn_show_ascii.setStyleSheet(btn_style)

        self._view_btn_group = QButtonGroup(self)
        self._view_btn_group.setExclusive(True)
        self._view_btn_group.addButton(self.btn_hide_ascii, 0)
        self._view_btn_group.addButton(self.btn_show_ascii, 1)
        self.btn_hide_ascii.toggled.connect(self._on_ascii_toggle)
        self.btn_show_ascii.toggled.connect(self._on_ascii_toggle)

        top_bar.addWidget(self.btn_hide_ascii)
        top_bar.addWidget(self.btn_show_ascii)

        header = QLabel("Scene Graph Layers (Layer Stack Hierarchy)", self)
        header.setFixedHeight(18)
        header.setFont(QFont("Segoe UI", 8, QFont.Bold))
        header.setStyleSheet("color: #e57e25; padding: 0px 4px;")
        header.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        header.setMinimumWidth(0)
        top_bar.addWidget(header, 1)
        layout.addLayout(top_bar)

        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.splitter.setChildrenCollapsible(False)

        self.tree = HierarchyLinesTreeWidget(self.splitter, owner_panel=self)
        self.tree.setMinimumWidth(0)
        self.tree.setIconSize(QSize(14, 14))
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.tree.setHeaderLabels(["Layer", "Save Control", "Save Path", "Up Axis", "Meters/Unit"])
        header_view = self.tree.header()
        header_view.setFixedHeight(20)
        header_view.setSectionsMovable(True)
        for col in range(5):
            header_view.setSectionResizeMode(col, QHeaderView.Interactive)
        self.tree.setColumnWidth(0, 220)
        self.tree.setColumnWidth(1, 85)
        self.tree.setColumnWidth(2, 160)
        self.tree.setColumnWidth(3, 60)
        self.tree.setColumnWidth(4, 75)
        self.tree.itemClicked.connect(self._on_item_clicked)

        self.ascii_inspector = AsciiInspector(self._stage_cache, self.splitter)
        self.ascii_inspector.setMinimumWidth(0)
        self.ascii_inspector.setVisible(False)

        self.splitter.addWidget(self.tree)
        self.splitter.addWidget(self.ascii_inspector)
        self.splitter.setStretchFactor(0, 55)
        self.splitter.setStretchFactor(1, 45)
        layout.addWidget(self.splitter, 1)

    def _on_ascii_toggle(self):
        show_ascii = self.btn_show_ascii.isChecked()
        self.ascii_inspector.setVisible(show_ascii)
        if show_ascii:
            w = max(self.width(), 600)
            self.splitter.setSizes([int(w * 0.55), int(w * 0.45)])

    def _on_item_clicked(self, item: QTreeWidgetItem, column: int):
        if not item:
            return
        layer = item.data(0, Qt.UserRole)
        if layer:
            self._user_pinned_layer_selection = True
            self.ascii_inspector.set_layer(layer)
            self.layer_selected.emit(layer)

    def set_selected_node(self, node):
        new_nid = node.id if node is not None else None
        if new_nid != self._current_node_id:
            self._current_node_id = new_nid
            self._user_pinned_layer_selection = False
            self.tree.blockSignals(True)
            try:
                self.tree.clearSelection()
            finally:
                self.tree.blockSignals(False)
        self.ascii_inspector.set_selected_node(node)

    def set_stage(self, stage: Optional[Usd.Stage]):
        self.stage = stage
        self.ascii_inspector.set_stage(stage)
        self.tree.setUpdatesEnabled(False)
        try:
            self._populate_stage(stage)
        finally:
            self.tree.setUpdatesEnabled(True)
            self.tree.viewport().update()

    def _collect_tree_state(self):
        selected_keys = set()
        expanded_keys = set()
        had_items = self.tree.topLevelItemCount() > 0

        def walk(it: QTreeWidgetItem):
            key = it.data(0, Qt.UserRole + 1)
            if not isinstance(key, str):
                key = f"|{it.text(0)}"
            if it.isSelected():
                selected_keys.add(key)
            if it.isExpanded():
                expanded_keys.add(key)
            for i in range(it.childCount()):
                walk(it.child(i))

        for i in range(self.tree.topLevelItemCount()):
            walk(self.tree.topLevelItem(i))
        return had_items, selected_keys, expanded_keys

    def _populate_stage(self, stage: Optional[Usd.Stage]):
        had_items, prev_selected_keys, prev_expanded_keys = self._collect_tree_state()
        self.tree.blockSignals(True)
        try:
            self._populate_stage_inner(stage, had_items, prev_selected_keys, prev_expanded_keys)
        finally:
            self.tree.blockSignals(False)

    def _populate_stage_inner(
        self,
        stage: Optional[Usd.Stage],
        had_items: bool,
        prev_selected_keys: set,
        prev_expanded_keys: set,
    ):
        self.tree.clear()
        if not stage:
            return

        up_axis_str = str(UsdGeom.GetStageUpAxis(stage) or "Y")
        mpu_str = str(UsdGeom.GetStageMetersPerUnit(stage) or "1.0")

        layer_stack = stage.GetLayerStack()
        muted_layers = set(stage.GetMutedLayers())
        visited_layers: Set[str] = set()

        root_layer = stage.GetRootLayer()
        root_item = QTreeWidgetItem(self.tree)
        root_item.setSizeHint(0, QSize(0, 18))
        root_item.setText(0, f"Root layer: {root_layer.GetDisplayName() or root_layer.identifier}")
        root_item.setData(0, Qt.UserRole, root_layer)
        root_item.setData(0, Qt.UserRole + 1, "__root__")
        root_icon = IconManager.get_layer_icon("root", is_muted=(root_layer.identifier in muted_layers))
        if not root_icon.isNull():
            root_item.setIcon(0, root_icon)
        root_item.setText(1, "Implicit" if root_layer.anonymous else "Explicit")
        root_item.setText(2, root_layer.realPath or "<in-memory>")
        root_item.setText(3, up_axis_str)
        root_item.setText(4, mpu_str)
        root_item.setForeground(0, QBrush(QColor("#ffffff")))
        root_item.setFont(0, QFont("Segoe UI", 8, QFont.Bold))
        visited_layers.add(root_layer.identifier)

        used_layers_list = list(stage.GetUsedLayers())
        resolved_ref_cache: Dict[Tuple[str, str], Optional[Sdf.Layer]] = {}

        def _resolve_ref_layer(parent_l: Sdf.Layer, ref_path: str) -> Optional[Sdf.Layer]:
            if not ref_path:
                return None
            parent_key = parent_l.realPath if parent_l and parent_l.realPath else ""
            cache_key = (parent_key, ref_path)
            if cache_key in resolved_ref_cache:
                return resolved_ref_cache[cache_key]

            found = Sdf.Layer.Find(ref_path) or Sdf.Layer.FindOrOpen(ref_path)
            if not found and parent_key:
                cand = os.path.normpath(os.path.join(os.path.dirname(parent_key), ref_path))
                found = Sdf.Layer.Find(cand) or Sdf.Layer.FindOrOpen(cand)
            if not found:
                for ul in used_layers_list:
                    if ul.identifier.endswith(ref_path) or (ul.realPath and ul.realPath.endswith(ref_path)):
                        found = ul
                        break
            resolved_ref_cache[cache_key] = found
            return found

        def _add_layer_hierarchy(parent_item: QTreeWidgetItem, layer: Sdf.Layer, is_lop: bool = False):
            if layer.identifier in visited_layers:
                return
            visited_layers.add(layer.identifier)

            disp_name = layer.GetDisplayName() or layer.identifier
            is_anon = layer.anonymous
            if is_anon and "session" in disp_name.lower():
                return
            if is_anon and disp_name == "Root_layer":
                for ref_str in layer.externalReferences:
                    child_l = _resolve_ref_layer(layer, ref_str)
                    if child_l and child_l.identifier not in visited_layers:
                        _add_layer_hierarchy(parent_item, child_l, is_lop=True)
                return

            item = QTreeWidgetItem(parent_item)
            item.setSizeHint(0, QSize(0, 18))
            item.setData(0, Qt.UserRole, layer)
            item.setData(0, Qt.UserRole + 1, f"{layer.realPath or ''}|{disp_name}")

            custom_ld = layer.customLayerData or {}
            custom_ctrl = custom_ld.get("saveControl") or custom_ld.get("HoudiniSaveControl")
            custom_save_path = custom_ld.get("savePath") or custom_ld.get("HoudiniSavePath")

            if is_lop:
                prefix = "LOP Layer:"
                layer_role = "lop"
                save_ctrl = custom_ctrl or ("Implicit" if is_anon else "Explicit")
                col = QColor("#e5a93b") if (is_anon and save_ctrl != "Explicit") else QColor("#4ea8de")
            else:
                if "payload" in disp_name.lower():
                    prefix = "Payload:"
                    layer_role = "payload"
                elif any(disp_name.lower().endswith(ext) for ext in (".usd", ".usda", ".usdc")):
                    prefix = "Reference:"
                    layer_role = "reference"
                else:
                    prefix = "Sublayer:"
                    layer_role = "sublayer"
                save_ctrl = custom_ctrl or ("Referenced" if not is_anon else "Implicit")
                col = QColor("#4ea8de") if (not is_anon or save_ctrl == "Explicit") else QColor("#e5a93b")

            is_muted_lyr = layer.identifier in muted_layers
            lyr_icon = IconManager.get_layer_icon(layer_role, is_muted=is_muted_lyr, is_anonymous=is_anon)
            if not lyr_icon.isNull():
                item.setIcon(0, lyr_icon)
            item.setText(0, f"{prefix} {disp_name}")
            item.setToolTip(0, layer.identifier)
            item.setText(1, save_ctrl)
            item.setText(2, custom_save_path or layer.realPath or "<in-memory>")

            # Metadata on layer
            l_up = "Not Set"
            l_mpu = "Not Set"
            try:
                if layer.pseudoRoot.HasInfo(UsdGeom.Tokens.upAxis):
                    l_up = str(layer.pseudoRoot.GetInfo(UsdGeom.Tokens.upAxis))
                if layer.pseudoRoot.HasInfo(UsdGeom.Tokens.metersPerUnit):
                    l_mpu = str(layer.pseudoRoot.GetInfo(UsdGeom.Tokens.metersPerUnit))
            except Exception:
                pass

            item.setText(3, l_up)
            item.setText(4, l_mpu)

            if layer.identifier in muted_layers:
                item.setForeground(0, QBrush(QColor("#777777")))
            else:
                item.setForeground(0, QBrush(col))

            # Recursively trace external references authored by this layer
            for ref_str in layer.externalReferences:
                child_l = _resolve_ref_layer(layer, ref_str)
                if child_l and child_l.identifier not in visited_layers:
                    _add_layer_hierarchy(item, child_l, is_lop=False)

        # 1. Process LOP Sublayers from Stage LayerStack
        for layer in layer_stack:
            if layer == root_layer:
                continue
            disp_name = layer.GetDisplayName() or layer.identifier
            if layer.anonymous and ("session" in disp_name.lower() or disp_name == "Root_layer"):
                continue
            _add_layer_hierarchy(root_item, layer, is_lop=True)

        # 2. Check for any external referenced/payload layers in stage.GetUsedLayers() not yet attached
        used_layers = stage.GetUsedLayers()
        for ul in used_layers:
            if ul != root_layer and ul.identifier not in visited_layers:
                ul_disp = ul.GetDisplayName() or ul.identifier
                if ul.anonymous and ("session" in ul_disp.lower() or ul_disp == "Root_layer"):
                    continue
                _add_layer_hierarchy(root_item, ul, is_lop=False)

        # 3. Session layer
        session_layer = stage.GetSessionLayer()
        if session_layer:
            session_item = QTreeWidgetItem(self.tree)
            session_item.setSizeHint(0, QSize(0, 18))
            session_item.setText(0, "Session layer")
            session_item.setData(0, Qt.UserRole, session_layer)
            session_item.setData(0, Qt.UserRole + 1, "__session__")
            sess_icon = IconManager.get_layer_icon("session", is_muted=(session_layer.identifier in muted_layers))
            if not sess_icon.isNull():
                session_item.setIcon(0, sess_icon)
            session_item.setText(1, "Implicit")
            session_item.setText(2, "Not Set")
            session_item.setText(3, "Not Set")
            session_item.setText(4, "Not Set")
            session_item.setForeground(0, QBrush(QColor("#999999")))

        self.tree.collapseAll()
        if had_items and prev_expanded_keys:
            def restore_expand(it: QTreeWidgetItem):
                key = it.data(0, Qt.UserRole + 1)
                if key in prev_expanded_keys:
                    it.setExpanded(True)
                for i in range(it.childCount()):
                    restore_expand(it.child(i))

            for i in range(self.tree.topLevelItemCount()):
                restore_expand(self.tree.topLevelItem(i))
        else:
            root_item.setExpanded(True)

        if prev_selected_keys and self._user_pinned_layer_selection:
            restored_layer = None

            def restore_select(it: QTreeWidgetItem):
                nonlocal restored_layer
                layer_obj = it.data(0, Qt.UserRole)
                key = it.data(0, Qt.UserRole + 1)
                if key in prev_selected_keys:
                    it.setSelected(True)
                    if restored_layer is None and layer_obj:
                        restored_layer = layer_obj
                for i in range(it.childCount()):
                    restore_select(it.child(i))

            for i in range(self.tree.topLevelItemCount()):
                restore_select(self.tree.topLevelItem(i))

            if restored_layer is not None:
                self.ascii_inspector.set_layer(restored_layer)
