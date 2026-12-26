"""
Scene Graph Details (Inspector) panel for USD Composer.
Matches Houdini Solaris layout with performance optimizations for high-poly meshes:
- Upper table: Full row selection of computed & authored attributes, bound materials, API schemas, and topology.
- Lower tabs populated lazily upon selection:
  1. Value: shows the formatted/preview value of the selected upper row (truncated if > 100 items).
  2. Metadata: metadata attributes (allowedTokens, custom, default, documentation, typeName, variability, etc.)
  3. Layer Stack: Prim Opinions (LIVRPS) + All Stage Used Layers (references, payloads, sublayers).
  4. Composition: Hierarchical Pcp.NodeRef tree (Root -> Reference -> Payload -> Variant -> Sub-reference).
  5. Material Binding: Bound material, relationships, targets, and surface shader inputs.
  6. Primvars & Geometry: Primvars table (type, interpolation, count) and mesh topology breakdown.
"""

from typing import Optional, Dict, Any, List
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidgetItem,
    QTextEdit,
    QLabel,
    QHeaderView,
    QTabWidget,
    QSplitter,
    QAbstractItemView,
    QSizePolicy,
    QToolButton,
    QButtonGroup,
)
from PySide6.QtCore import Qt, QSize, Signal
from PySide6.QtGui import QColor, QBrush, QFont
from pxr import Usd, Sdf, UsdGeom, UsdShade, Gf
from usd_composer.ui.icon_manager import IconManager
from usd_composer.ui.scene_graph.outliner_tree import HierarchyLinesTreeWidget


def _format_matrix_trs(mat: Gf.Matrix4d, prim: Optional[Usd.Prim] = None, time: Optional[Usd.TimeCode] = None) -> str:
    tc = time if time is not None else Usd.TimeCode.Default()
    if prim and prim.IsValid() and prim.IsA(UsdGeom.Xformable):
        try:
            xform_api = UsdGeom.XformCommonAPI(prim)
            t, r, s, _pivot, _rot_order = xform_api.GetXformVectors(tc)
            if t is not None and r is not None and s is not None:
                return f"T:({t[0]:.2f}, {t[1]:.2f}, {t[2]:.2f}) R:({r[0]:.1f}, {r[1]:.1f}, {r[2]:.1f}) S:({s[0]:.2f}, {s[1]:.2f}, {s[2]:.2f})"
        except Exception:
            pass
    try:
        t = mat.ExtractTranslation()
        sx = mat.GetRow3(0).GetLength()
        sy = mat.GetRow3(1).GetLength()
        sz = mat.GetRow3(2).GetLength()
        factor_res = mat.Factor()
        rot_m4 = factor_res[3]
        rot = rot_m4.ExtractRotation()
        r = rot.Decompose(Gf.Vec3d.XAxis(), Gf.Vec3d.YAxis(), Gf.Vec3d.ZAxis())
        return f"T:({t[0]:.2f}, {t[1]:.2f}, {t[2]:.2f}) R:({r[0]:.1f}, {r[1]:.1f}, {r[2]:.1f}) S:({sx:.2f}, {sy:.2f}, {sz:.2f})"
    except Exception:
        t = mat.ExtractTranslation()
        return f"T:({t[0]:.2f}, {t[1]:.2f}, {t[2]:.2f})"


from usd_composer.ui.scene_graph.details_tabs import DetailsTabsMixin


class SceneGraphDetails(DetailsTabsMixin, QWidget):
    layer_selected = Signal(object)  # Emits Sdf.Layer when a layer is clicked in Layer Stack or Composition tree

    def __init__(self, parent=None):
        super().__init__(parent)
        self.stage: Optional[Usd.Stage] = None
        self.current_prim_path: Optional[str] = None
        self._current_prim: Optional[Usd.Prim] = None
        self._current_time_code: Usd.TimeCode = Usd.TimeCode.Default()
        self._current_rows_data: List[Dict[str, Any]] = []
        self._last_selected_attr_name: Optional[str] = None
        self._tabs_dirty: Dict[str, bool] = {
            "value": False,
            "metadata": False,
            "layer_stack": False,
            "composition": False,
            "material": False,
            "primvars": False,
        }

        self.setMinimumWidth(0)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)

        # Top mode bar: [⊘] [☰] + primitive path title
        top_bar = QHBoxLayout()
        top_bar.setContentsMargins(2, 1, 2, 1)
        top_bar.setSpacing(3)

        btn_style = (
            "QToolButton { background: #262626; border: 1px solid #3c3c3c; border-radius: 3px; padding: 2px; }"
            "QToolButton:hover { background: #333333; }"
            "QToolButton:checked { background: #3a5473; border: 1px solid #5c8ec9; }"
        )
        self.btn_hide_bottom = QToolButton(self)
        self.btn_hide_bottom.setIcon(IconManager.get_icon("panels/layout_hide.svg", 16))
        self.btn_hide_bottom.setIconSize(QSize(16, 16))
        self.btn_hide_bottom.setFixedSize(24, 22)
        self.btn_hide_bottom.setCheckable(True)
        self.btn_hide_bottom.setChecked(True)
        self.btn_hide_bottom.setToolTip("Hide Value / Metadata tabs")
        self.btn_hide_bottom.setStyleSheet(btn_style)

        self.btn_show_bottom = QToolButton(self)
        self.btn_show_bottom.setIcon(IconManager.get_icon("panels/layout_bottom.svg", 16))
        self.btn_show_bottom.setIconSize(QSize(16, 16))
        self.btn_show_bottom.setFixedSize(24, 22)
        self.btn_show_bottom.setCheckable(True)
        self.btn_show_bottom.setToolTip("Show Value / Metadata tabs below")
        self.btn_show_bottom.setStyleSheet(btn_style)

        self.btn_show_right = QToolButton(self)
        self.btn_show_right.setIcon(IconManager.get_icon("panels/layout_right.svg", 16))
        self.btn_show_right.setIconSize(QSize(16, 16))
        self.btn_show_right.setFixedSize(24, 22)
        self.btn_show_right.setCheckable(True)
        self.btn_show_right.setToolTip("Show Value / Metadata tabs on the right")
        self.btn_show_right.setStyleSheet(btn_style)

        self._bottom_btn_group = QButtonGroup(self)
        self._bottom_btn_group.setExclusive(True)
        self._bottom_btn_group.addButton(self.btn_hide_bottom, 0)
        self._bottom_btn_group.addButton(self.btn_show_bottom, 1)
        self._bottom_btn_group.addButton(self.btn_show_right, 2)
        self.btn_hide_bottom.toggled.connect(self._on_bottom_toggle)
        self.btn_show_bottom.toggled.connect(self._on_bottom_toggle)
        self.btn_show_right.toggled.connect(self._on_bottom_toggle)

        top_bar.addWidget(self.btn_hide_bottom)
        top_bar.addWidget(self.btn_show_bottom)
        top_bar.addWidget(self.btn_show_right)

        self.title_label = QLabel("No primitive selected", self)
        self.title_label.setFixedHeight(18)
        self.title_label.setFont(QFont("Segoe UI", 8, QFont.Bold))
        self.title_label.setStyleSheet("color: #e57e25; padding: 0px 4px;")
        self.title_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.title_label.setMinimumWidth(0)
        top_bar.addWidget(self.title_label, 1)
        layout.addLayout(top_bar)

        # Splitter between upper summary and lower tabs (Solaris layout)
        self.splitter = QSplitter(Qt.Vertical, self)
        splitter = self.splitter

        # Upper Summary Tree: Collapsible prims with 18px uniform rows & edge-to-edge columns
        self.summary_tree = HierarchyLinesTreeWidget(self)
        self.summary_table = self.summary_tree
        self.summary_tree.setColumnCount(2)
        self.summary_tree.setHeaderLabels(["Name", "Value"])
        self.summary_tree.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.summary_tree.setSelectionMode(QAbstractItemView.SingleSelection)
        self.summary_tree.setAlternatingRowColors(True)
        self.summary_tree.setUniformRowHeights(True)
        self.summary_tree.setStyleSheet(
            "QTreeWidget { background-color: #242424; alternate-background-color: #2b2b2b; }"
        )
        header = self.summary_tree.header()
        header.setFixedHeight(20)
        header.setSectionsMovable(True)
        header.setSectionResizeMode(0, QHeaderView.Interactive)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setStretchLastSection(True)
        self.summary_tree.setColumnWidth(0, 210)

        self.summary_tree.itemSelectionChanged.connect(self._on_summary_row_selected)
        splitter.addWidget(self.summary_tree)

        # Lower Tabs (Solaris: Value, Metadata, Layer Stack, Composition, Material, Primvars)
        self.tabs = QTabWidget(self)
        self.tabs.setVisible(False)

        # 1. Value Tab (supports lazy scroll-loading for huge arrays)
        self._value_raw_array = None
        self._value_loaded_count: int = 0
        self._value_chunk_size: int = 200
        self.value_text = QTextEdit(self)
        self.value_text.setReadOnly(True)
        self.value_text.setStyleSheet("background-color: #1b1b1b; color: #dcdcdc; font-family: Consolas, monospace; font-size: 8pt;")
        self.value_text.verticalScrollBar().valueChanged.connect(self._on_value_scrolled)
        self.tabs.addTab(self.value_text, "Value")

        # 2. Metadata Tab (horizontally split: top Metadata tree, bottom full-text value box)
        self.meta_splitter = QSplitter(Qt.Orientation.Vertical, self)
        self.meta_tree = HierarchyLinesTreeWidget(self.meta_splitter)
        self.meta_tree.setHeaderLabels(["Name", "Value"])
        self.meta_tree.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.meta_tree.setSelectionMode(QAbstractItemView.SingleSelection)
        self.meta_tree.setUniformRowHeights(True)
        self.meta_tree.setAlternatingRowColors(True)
        self.meta_tree.setStyleSheet(
            "QTreeWidget { background-color: #242424; alternate-background-color: #2b2b2b; }"
        )
        self.meta_tree.header().setFixedHeight(20)
        meta_hdr = self.meta_tree.header()
        meta_hdr.setSectionsMovable(True)
        meta_hdr.setSectionResizeMode(0, QHeaderView.Interactive)
        meta_hdr.setSectionResizeMode(1, QHeaderView.Stretch)
        meta_hdr.setStretchLastSection(True)
        self.meta_tree.setColumnWidth(0, 160)
        self.meta_tree.itemSelectionChanged.connect(self._on_meta_row_selected)

        self.meta_value_text = QTextEdit(self.meta_splitter)
        self.meta_value_text.setReadOnly(True)
        self.meta_value_text.setStyleSheet(
            "background-color: #1b1b1b; color: #dcdcdc; font-family: Consolas, monospace; font-size: 8.5pt;"
        )
        self.meta_splitter.addWidget(self.meta_tree)
        self.meta_splitter.addWidget(self.meta_value_text)
        self.meta_splitter.setStretchFactor(0, 1)
        self.meta_splitter.setStretchFactor(1, 1)
        self.tabs.addTab(self.meta_splitter, "Metadata")

        # 3. Layer Stack Tab
        self.layer_stack_table = QTableWidget(self)
        self.layer_stack_table.setColumnCount(3)
        self.layer_stack_table.setHorizontalHeaderLabels(["Layer", "Path", "Opinion / Kind"])
        self.layer_stack_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.layer_stack_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.layer_stack_table.verticalHeader().setVisible(False)
        self.layer_stack_table.verticalHeader().setDefaultSectionSize(18)
        self.layer_stack_table.horizontalHeader().setFixedHeight(20)
        ls_hdr = self.layer_stack_table.horizontalHeader()
        ls_hdr.setSectionsMovable(True)
        ls_hdr.setSectionResizeMode(0, QHeaderView.Interactive)
        ls_hdr.setSectionResizeMode(1, QHeaderView.Interactive)
        ls_hdr.setSectionResizeMode(2, QHeaderView.Interactive)
        self.layer_stack_table.setColumnWidth(0, 180)
        self.layer_stack_table.setColumnWidth(1, 150)
        self.layer_stack_table.setColumnWidth(2, 200)
        self.layer_stack_table.itemClicked.connect(self._on_layer_table_item_clicked)
        self.tabs.addTab(self.layer_stack_table, "Layer Stack")

        # 4. Composition Tab (Hierarchical Pcp tree)
        self.comp_tree = HierarchyLinesTreeWidget(self)
        self.comp_tree.setHeaderLabels(["Layer", "Arc Type", "Arc Path", "Has Spec"])
        self.comp_tree.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.comp_tree.setSelectionMode(QAbstractItemView.SingleSelection)
        self.comp_tree.header().setFixedHeight(20)
        comp_hdr = self.comp_tree.header()
        comp_hdr.setSectionsMovable(True)
        comp_hdr.setSectionResizeMode(0, QHeaderView.Interactive)
        comp_hdr.setSectionResizeMode(1, QHeaderView.Interactive)
        comp_hdr.setSectionResizeMode(2, QHeaderView.Interactive)
        comp_hdr.setSectionResizeMode(3, QHeaderView.Interactive)
        self.comp_tree.setColumnWidth(0, 180)
        self.comp_tree.setColumnWidth(1, 90)
        self.comp_tree.setColumnWidth(2, 140)
        self.comp_tree.setColumnWidth(3, 60)
        self.comp_tree.itemClicked.connect(self._on_comp_tree_item_clicked)
        self.tabs.addTab(self.comp_tree, "Composition")

        # 5. Material Binding Tab
        mat_widget = QWidget(self)
        mat_layout = QVBoxLayout(mat_widget)
        mat_layout.setContentsMargins(0, 0, 0, 0)
        mat_layout.setSpacing(2)
        self.material_table = QTableWidget(mat_widget)
        self.material_table.setColumnCount(4)
        self.material_table.setHorizontalHeaderLabels(["Binding Relationship", "Target Prim Path", "Purpose", "Strength"])
        self.material_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.material_table.verticalHeader().setVisible(False)
        self.material_table.verticalHeader().setDefaultSectionSize(18)
        self.material_table.horizontalHeader().setFixedHeight(20)
        m_hdr = self.material_table.horizontalHeader()
        m_hdr.setSectionResizeMode(0, QHeaderView.Interactive)
        m_hdr.setSectionResizeMode(1, QHeaderView.Interactive)
        m_hdr.setSectionResizeMode(2, QHeaderView.Interactive)
        m_hdr.setSectionResizeMode(3, QHeaderView.Interactive)
        self.material_table.setColumnWidth(0, 160)
        self.material_table.setColumnWidth(1, 160)
        self.material_table.setColumnWidth(2, 80)
        self.material_table.setColumnWidth(3, 100)
        mat_layout.addWidget(self.material_table)

        self.material_text = QTextEdit(mat_widget)
        self.material_text.setReadOnly(True)
        self.material_text.setFixedHeight(80)
        self.material_text.setStyleSheet("background-color: #1b1b1b; color: #dcdcdc; font-family: Consolas, monospace; font-size: 8pt;")
        mat_layout.addWidget(self.material_text)
        self.tabs.addTab(mat_widget, "Material Binding")

        # 6. Primvars & Geometry Tab
        geom_widget = QWidget(self)
        geom_layout = QVBoxLayout(geom_widget)
        geom_layout.setContentsMargins(0, 0, 0, 0)
        geom_layout.setSpacing(2)
        geom_splitter = QSplitter(Qt.Horizontal, geom_widget)

        self.primvars_table = QTableWidget(geom_widget)
        self.primvars_table.setColumnCount(4)
        self.primvars_table.setHorizontalHeaderLabels(["Primvar", "Type", "Interpolation", "Count"])
        self.primvars_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.primvars_table.verticalHeader().setVisible(False)
        self.primvars_table.verticalHeader().setDefaultSectionSize(18)
        self.primvars_table.horizontalHeader().setFixedHeight(20)
        pv_hdr = self.primvars_table.horizontalHeader()
        pv_hdr.setSectionResizeMode(0, QHeaderView.Interactive)
        pv_hdr.setSectionResizeMode(1, QHeaderView.Interactive)
        pv_hdr.setSectionResizeMode(2, QHeaderView.Interactive)
        pv_hdr.setSectionResizeMode(3, QHeaderView.Interactive)
        self.primvars_table.setColumnWidth(0, 100)
        self.primvars_table.setColumnWidth(1, 80)
        self.primvars_table.setColumnWidth(2, 90)
        self.primvars_table.setColumnWidth(3, 60)
        geom_splitter.addWidget(self.primvars_table)

        self.geom_table = QTableWidget(geom_widget)
        self.geom_table.setColumnCount(2)
        self.geom_table.setHorizontalHeaderLabels(["Topology Property", "Value"])
        self.geom_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.geom_table.verticalHeader().setVisible(False)
        self.geom_table.verticalHeader().setDefaultSectionSize(18)
        self.geom_table.horizontalHeader().setFixedHeight(20)
        g_hdr = self.geom_table.horizontalHeader()
        g_hdr.setSectionResizeMode(0, QHeaderView.Interactive)
        g_hdr.setSectionResizeMode(1, QHeaderView.Interactive)
        self.geom_table.setColumnWidth(0, 130)
        self.geom_table.setColumnWidth(1, 160)
        geom_splitter.addWidget(self.geom_table)

        geom_layout.addWidget(geom_splitter)
        self.tabs.addTab(geom_widget, "Primvars & Geometry")

        self.tabs.currentChanged.connect(self._on_tab_changed)

        splitter.addWidget(self.tabs)
        layout.addWidget(splitter)

    def set_time_code(self, time_code) -> None:
        tc = time_code if isinstance(time_code, Usd.TimeCode) else Usd.TimeCode(float(time_code))
        if tc != self._current_time_code:
            self._current_time_code = tc
            if self.current_prim_path and self.stage is not None:
                self.inspect_prim(self.current_prim_path)

    def enterEvent(self, event):
        self.summary_tree.setFocus(Qt.MouseFocusReason)
        super().enterEvent(event)

    def _on_layer_table_item_clicked(self, item: QTableWidgetItem):
        if not item:
            return
        layer = item.data(Qt.UserRole)
        if layer:
            self.layer_selected.emit(layer)

    def _on_comp_tree_item_clicked(self, item: QTreeWidgetItem, column: int):
        if not item:
            return
        layer = item.data(0, Qt.UserRole)
        if layer:
            self.layer_selected.emit(layer)

    @staticmethod
    def _format_summary_value(val: Any) -> str:
        """Formats attribute value compactly to prevent UI freezes on high-poly arrays."""
        if val is None:
            return ""
        if hasattr(val, "__len__") and not isinstance(val, (str, bytes, dict)):
            length = len(val)
            type_name = type(val).__name__
            if length > 8:
                preview = ", ".join(str(val[i]) for i in range(min(3, length)))
                return f"{type_name}(count={length:,}) [{preview}, ...]"
            return str(val)
        return str(val)

    @staticmethod
    def _format_detail_value(val: Any) -> str:
        """Formats detailed view with truncation for large arrays."""
        if val is None:
            return ""
        if hasattr(val, "__len__") and not isinstance(val, (str, bytes, dict)):
            length = len(val)
            type_name = type(val).__name__
            if length > 100:
                lines = [f"  [{i}] {val[i]}" for i in range(100)]
                preview_text = "\n".join(lines)
                return f"{type_name} (Total elements: {length:,}):\n{preview_text}\n\n... [{length - 100:,} more elements truncated for UI performance]"
            elif length > 8:
                lines = [f"  [{i}] {val[i]}" for i in range(length)]
                return f"{type_name} ({length} elements):\n" + "\n".join(lines)
        return str(val)

    def set_stage(self, stage: Optional[Usd.Stage]):
        self.stage = stage
        paths = getattr(self, "_current_prim_paths", None)
        if paths:
            self.inspect_prims(paths)
        else:
            self.inspect_prim(self.current_prim_path)

    def inspect_prim(self, prim_path_str: Optional[str]):
        self.inspect_prims([prim_path_str] if prim_path_str else [])

    def inspect_prims(self, prim_paths: List[str]):
        clean_paths = [p for p in (prim_paths or []) if p and p.strip() not in ("/", "")]
        self._current_prim_paths = clean_paths
        self.current_prim_path = clean_paths[-1] if clean_paths else None
        self._current_prim = None
        self.summary_tree.clear()
        self.value_text.clear()
        self.meta_tree.clear()
        self.layer_stack_table.setRowCount(0)
        self.comp_tree.clear()
        self.material_table.setRowCount(0)
        self.material_text.clear()
        self.primvars_table.setRowCount(0)
        self.geom_table.setRowCount(0)
        self._current_rows_data.clear()

        # Mark all lower tabs as dirty for lazy loading
        for k in self._tabs_dirty:
            self._tabs_dirty[k] = True

        if not self.stage or not clean_paths:
            self.title_label.setText("No primitive selected")
            return

        valid_prims: List[Usd.Prim] = []
        for p_str in clean_paths:
            try:
                if not Sdf.Path.IsValidPathString(p_str):
                    continue
                sdf_p = Sdf.Path(p_str)
                if not sdf_p or sdf_p == Sdf.Path.absoluteRootPath or sdf_p.isEmpty:
                    continue
                p = self.stage.GetPrimAtPath(sdf_p)
                if p and p.IsValid():
                    valid_prims.append(p)
            except Exception:
                continue

        if not valid_prims:
            self.title_label.setText(f"Invalid prim: {clean_paths[0]}")
            return

        self._current_prim = valid_prims[-1]
        if len(valid_prims) == 1:
            prim = valid_prims[0]
            full_title = f"{prim.GetName()}  [{prim.GetTypeName() or 'Def'}] — {prim.GetPath().pathString}"
        else:
            full_title = f"{len(valid_prims)} primitives selected"
        self.title_label.setText(full_title)
        self.title_label.setToolTip(full_title)

        all_rows: List[Dict[str, Any]] = []
        first_child_item: Optional[QTreeWidgetItem] = None
        target_item: Optional[QTreeWidgetItem] = None

        self.summary_tree.setUpdatesEnabled(False)
        self.summary_tree.blockSignals(True)
        try:
            for prim in valid_prims:
                prim_rows = self._collect_prim_rows(prim)
                prim_item = QTreeWidgetItem(self.summary_tree)
                prim_item.setSizeHint(0, QSize(0, 18))
                prim_item.setText(0, prim.GetPath().pathString)
                prim_item.setText(1, prim.GetTypeName() or "")
                prim_item.setForeground(0, QBrush(QColor("#e5c07b")))
                prim_item.setForeground(1, QBrush(QColor("#888888")))
                prim_item.setData(0, Qt.UserRole, None)
                prim_item.setData(0, Qt.UserRole + 1, prim.GetPath().pathString)
                prim_item.setExpanded(True)

                for r_data in prim_rows:
                    global_idx = len(all_rows)
                    all_rows.append(r_data)
                    child = QTreeWidgetItem(prim_item)
                    child.setSizeHint(0, QSize(0, 18))
                    child.setText(0, r_data["name"])
                    child.setText(1, r_data["value"])
                    child.setForeground(0, QBrush(QColor(r_data["color"])))
                    child.setForeground(1, QBrush(QColor(r_data["color"])))
                    child.setData(0, Qt.UserRole, global_idx)
                    if first_child_item is None:
                        first_child_item = child
                    if self._last_selected_attr_name and r_data.get("name") == self._last_selected_attr_name and target_item is None:
                        target_item = child
        finally:
            self.summary_tree.blockSignals(False)
            self.summary_tree.setUpdatesEnabled(True)

        self._current_rows_data = all_rows
        sel_item = target_item or first_child_item
        if sel_item is not None:
            self.summary_tree.setCurrentItem(sel_item)
        self._lazy_populate_current_tab()

    def _collect_prim_rows(self, prim: Usd.Prim) -> List[Dict[str, Any]]:
        # 1. Populate Upper Summary (computed + authored attributes + metadata highlights)
        rows: List[Dict[str, Any]] = []

        # Purpose & Visibility (Computed)
        if prim.IsA(UsdGeom.Imageable):
            img = UsdGeom.Imageable(prim)
            rows.append({
                "name": "Computed Purpose",
                "value": str(img.ComputePurpose() or "default"),
                "raw_val": img.ComputePurpose() or "default",
                "color": "#6495ed",
                "attr": img.GetPurposeAttr()
            })
            rows.append({
                "name": "Computed Visibility",
                "value": str(img.ComputeVisibility() or "inherited"),
                "raw_val": img.ComputeVisibility() or "inherited",
                "color": "#6495ed",
                "attr": img.GetVisibilityAttr()
            })

        # Bound Material
        try:
            mat_api = UsdShade.MaterialBindingAPI(prim)
            mat, _ = mat_api.ComputeBoundMaterial()
            if mat:
                rows.append({
                    "name": "Bound Material",
                    "value": mat.GetPath().pathString,
                    "raw_val": mat.GetPath().pathString,
                    "color": "#e57e25",
                    "attr": None
                })
                surf = (
                    mat.GetSurfaceOutput("mtlx")
                    or mat.GetSurfaceOutput()
                    or mat.GetOutput("mtlx:surface")
                    or mat.GetOutput("surface")
                )
                if surf:
                    conns = surf.GetConnectedSources()
                    if conns and conns[0]:
                        sh_prim = conns[0][0].source.GetPrim()
                        rows.append({
                            "name": "Material Shader",
                            "value": f"{sh_prim.GetTypeName()} ({sh_prim.GetName()})",
                            "raw_val": sh_prim.GetPath().pathString,
                            "color": "#e57e25",
                            "attr": None
                        })
        except Exception:
            pass

        # Applied API Schemas
        applied = prim.GetAppliedSchemas()
        if applied:
            rows.append({
                "name": "Applied API Schemas",
                "value": ", ".join(applied),
                "raw_val": applied,
                "color": "#2aa198",
                "attr": None
            })

        # Mesh Topology Overview
        tc = getattr(self, "_current_time_code", Usd.TimeCode.Default())
        if prim.IsA(UsdGeom.Mesh):
            import numpy as np
            mesh = UsdGeom.Mesh(prim)
            pts = mesh.GetPointsAttr().Get(tc)
            counts = mesh.GetFaceVertexCountsAttr().Get(tc)
            v_len = len(pts) if pts else 0
            f_len = len(counts) if counts else 0
            if counts and f_len > 0:
                c_np = np.asarray(counts, dtype=np.int32)
                quads = int(np.count_nonzero(c_np == 4))
                tris = int(np.count_nonzero(c_np == 3))
            else:
                quads = 0
                tris = 0
            ngons = f_len - quads - tris
            breakdown = f"{quads} Quads"
            if tris > 0:
                breakdown += f", {tris} Tris"
            if ngons > 0:
                breakdown += f", {ngons} N-gons"
            subdiv = str(mesh.GetSubdivisionSchemeAttr().Get() or "none")
            topo_str = f"Points: {v_len:,} | Faces: {f_len:,} ({breakdown}) | Subdiv: {subdiv}"
            rows.append({
                "name": "Mesh Topology",
                "value": topo_str,
                "raw_val": topo_str,
                "color": "#859900",
                "attr": None
            })

        # Primvars Summary
        try:
            primvars = UsdGeom.PrimvarsAPI(prim).GetPrimvars()
            if primvars:
                pv_summary = ", ".join(f"{pv.GetPrimvarName()} ({pv.GetInterpolation()})" for pv in primvars)
                rows.append({
                    "name": "Primvars Summary",
                    "value": pv_summary,
                    "raw_val": pv_summary,
                    "color": "#859900",
                    "attr": None
                })
        except Exception:
            pass

        # Transforms & Bounds (Computed)
        if prim.IsA(UsdGeom.Xformable):
            try:
                xformable = UsdGeom.Xformable(prim)
                time = getattr(self, "_current_time_code", Usd.TimeCode.Default())

                # 1. Local Transform
                local_trans = xformable.GetLocalTransformation(time) if hasattr(xformable, "GetLocalTransformation") else None
                if local_trans is None:
                    world_t = xformable.ComputeLocalToWorldTransform(time)
                    p_prim = prim.GetParent()
                    if p_prim and p_prim.IsValid() and p_prim.IsA(UsdGeom.Xformable):
                        p_world = UsdGeom.Xformable(p_prim).ComputeLocalToWorldTransform(time)
                        local_trans = world_t * p_world.GetInverse()
                    else:
                        local_trans = world_t
                t_str = _format_matrix_trs(local_trans, prim=prim, time=time)
                rows.append({
                    "name": "Local Transform",
                    "value": t_str,
                    "raw_val": t_str,
                    "color": "#6495ed",
                    "attr": None
                })

                # 2. Local to World Transform
                world_trans = xformable.ComputeLocalToWorldTransform(time)
                wt_str = _format_matrix_trs(world_trans, time=time)
                rows.append({
                    "name": "Local to World Transform",
                    "value": wt_str,
                    "raw_val": wt_str,
                    "color": "#6495ed",
                    "attr": None
                })

                # 3. Parent to World Transform (if prim has parent and not pseudo-root)
                parent_prim = prim.GetParent()
                if parent_prim and parent_prim.IsValid() and parent_prim.GetPath() != Sdf.Path.absoluteRootPath and parent_prim.IsA(UsdGeom.Xformable):
                    parent_world = UsdGeom.Xformable(parent_prim).ComputeLocalToWorldTransform(time)
                    pt_str = _format_matrix_trs(parent_world, prim=parent_prim, time=time)
                    rows.append({
                        "name": "Parent to World Transform",
                        "value": pt_str,
                        "raw_val": pt_str,
                        "color": "#6495ed",
                        "attr": None
                    })

                purposes = [
                    UsdGeom.Tokens.default_,
                    UsdGeom.Tokens.render,
                    UsdGeom.Tokens.proxy,
                    UsdGeom.Tokens.guide,
                ]
                bbox = UsdGeom.BBoxCache(time, purposes).ComputeWorldBound(prim)
                rng = bbox.ComputeAlignedRange()
                if not rng.IsEmpty():
                    mn, mx = rng.GetMin(), rng.GetMax()
                    bbox_str = f"Min[{mn[0]:.6g}, {mn[1]:.6g}, {mn[2]:.6g}] Max[{mx[0]:.6g}, {mx[1]:.6g}, {mx[2]:.6g}]"
                else:
                    bbox_str = "Empty"
                rows.append({
                    "name": "World Bounding Box",
                    "value": bbox_str,
                    "raw_val": bbox_str,
                    "color": "#6495ed",
                    "attr": None
                })
            except Exception:
                pass

        # Authored Attributes (compactly formatted summary)
        for attr in sorted(prim.GetAttributes(), key=lambda a: a.GetName()):
            val = attr.Get(tc)
            summary_str = self._format_summary_value(val)
            color = "#e5a93b" if attr.HasAuthoredValue() else "#a0a0a0"

            rows.append({
                "name": attr.GetName(),
                "value": summary_str,
                "raw_val": val,
                "color": color,
                "attr": attr
            })

        return rows

    def _on_bottom_toggle(self):
        show_right = self.btn_show_right.isChecked()
        show_bottom = self.btn_show_bottom.isChecked()
        show_tabs = show_right or show_bottom
        self.tabs.setVisible(show_tabs)
        if show_right:
            self.splitter.setOrientation(Qt.Orientation.Horizontal)
            w = max(self.width(), 600)
            self.splitter.setSizes([int(w * 0.55), int(w * 0.45)])
            if hasattr(self, "_on_tab_changed"):
                self._on_tab_changed(self.tabs.currentIndex())
        elif show_bottom:
            self.splitter.setOrientation(Qt.Orientation.Vertical)
            h = max(self.height(), 400)
            self.splitter.setSizes([int(h * 0.6), int(h * 0.4)])
            if hasattr(self, "_on_tab_changed"):
                self._on_tab_changed(self.tabs.currentIndex())

    def _on_meta_row_selected(self):
        item = self.meta_tree.currentItem()
        if not item:
            self.meta_value_text.clear()
            return
        full_val = item.data(0, Qt.UserRole)
        if full_val is None:
            full_val = item.text(1) or item.text(0)
        self.meta_value_text.setPlainText(str(full_val))

    def _on_summary_row_selected(self):
        item = self.summary_tree.currentItem()
        if not item:
            self.value_text.clear()
            self.meta_tree.clear()
            return
        row_idx = item.data(0, Qt.UserRole)
        if row_idx is None:
            # Prim header row selected (e.g. collapsed group/reference root)
            p_path = item.data(0, Qt.UserRole + 1)
            if p_path and self.stage:
                p = self.stage.GetPrimAtPath(Sdf.Path(p_path))
                if p and p.IsValid():
                    self._current_prim = p
                    self.current_prim_path = p_path
                    for k in self._tabs_dirty:
                        self._tabs_dirty[k] = True
                    lines = [
                        f"Prim: {p.GetPath().pathString}",
                        f"Type: {p.GetTypeName() or '<untyped>'}",
                        f"Kind: {Usd.ModelAPI(p).GetKind() or '<none>'}",
                        f"Specifier: {p.GetSpecifier()}",
                        f"Active: {p.IsActive()}",
                    ]
                    self.value_text.setPlainText("\n".join(lines))
                    if self.tabs.isVisible():
                        self._lazy_populate_current_tab()
                    return
            self.value_text.clear()
            self.meta_tree.clear()
            return
        if not self._current_rows_data or int(row_idx) >= len(self._current_rows_data):
            self.value_text.clear()
            self.meta_tree.clear()
            return

        row_data = self._current_rows_data[int(row_idx)]
        self._last_selected_attr_name = row_data.get("name")
        val = row_data["raw_val"]
        self._set_lazy_detail_value(val)

        # Refresh metadata tab if active
        if self.tabs.currentIndex() == 1:
            self._populate_metadata_tab()
            self._tabs_dirty["metadata"] = False
        else:
            self._tabs_dirty["metadata"] = True

    def _set_lazy_detail_value(self, val):
        self._value_raw_array = None
        self._value_loaded_count = 0
        if val is not None and hasattr(val, "__len__") and not isinstance(val, (str, bytes)) and len(val) > self._value_chunk_size:
            self._value_raw_array = val
            self.value_text.setPlainText(f"Array(count={len(val):,}) — scroll down to load more:\n")
            self._append_next_value_chunk()
        else:
            self.value_text.setPlainText(self._format_detail_value(val))

    def _append_next_value_chunk(self):
        arr = self._value_raw_array
        if arr is None:
            return
        total = len(arr)
        start = self._value_loaded_count
        if start >= total:
            return
        end = min(total, start + self._value_chunk_size)
        lines = [f"  [{i}]  {arr[i]}" for i in range(start, end)]
        sb = self.value_text.verticalScrollBar()
        prev_pos = sb.value()
        cursor = self.value_text.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        cursor.insertText("\n".join(lines) + ("\n" if end < total else ""))
        sb.setValue(prev_pos)
        self._value_loaded_count = end

    def _on_value_scrolled(self, val: int):
        if self._value_raw_array is None or self._value_loaded_count >= len(self._value_raw_array):
            return
        sb = self.value_text.verticalScrollBar()
        if val >= max(0, sb.maximum() - 40):
            self._append_next_value_chunk()

    def _on_tab_changed(self, index: int):
        self._lazy_populate_current_tab()

