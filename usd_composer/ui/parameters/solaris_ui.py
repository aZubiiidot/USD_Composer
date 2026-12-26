"""
Centralized declarative Solaris-style parameter UI layout builder & widget hint implementations.
All individual field editors and hint widgets are constructed through `widget_factory.py`.
"""

import copy
from typing import Any, Callable, Dict, List, Optional
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QFormLayout,
    QLabel,
    QCheckBox,
    QComboBox,
    QFrame,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QAbstractItemView,
)
from PySide6.QtCore import Qt, Signal, QTimer
from usd_composer.core.parameters import ParamType, get_param_containers
from usd_composer.ui.parameters.widget_factory import (
    BaseMultiparmWidget,
    ClickableParamLabel,
    CollapsibleSectionCard,
    ParameterWidgetSpec,
    PlainSectionCard,
    SolarisToggleGrid,
    TabFolderWidget,
    apply_row_dimmed,
    create_clickable_label,
    create_field_editor,
    create_folder_widget,
    create_parameter_widget,
    eval_param_enabled,
    is_full_width_param,
    register_widget_hint,
    sync_widget_value,
)


TYPED_VALUE_OPTIONS = [
    "String",
    "String Array",
    "Token",
    "Token Array",
    "Asset Path",
    "Asset Path Array",
    "Path Expression",
    "Path Expression Array",
    "Float",
    "Integer",
    "Boolean",
]


class TypedKeyValueMultiparm(BaseMultiparmWidget):
    """
    Reusable multiparm widget for Name / Type / typed Value lists
    (Custom Data, Stage Variables, Asset Info).
    """

    def __init__(
        self,
        node,
        param_name: str,
        count_label: str,
        item_prefix: str,
        set_param_fn: Callable[[str, Any], None],
        interactive_fn: Optional[Callable[[str, Any], None]] = None,
        parent=None,
    ):
        super().__init__(
            count_label=count_label,
            item_prefix=item_prefix,
            node=node,
            param_name=param_name,
            set_param_fn=set_param_fn,
            interactive_fn=interactive_fn,
            parent=parent,
        )

    def _default_entry(self, next_index: int) -> Dict[str, Any]:
        return {"name": "", "type": "String", "value": ""}

    def _build_card_body(self, idx: int, entry: Dict[str, Any], card: CollapsibleSectionCard) -> None:
        body = card.body
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(2)
        form.setRowWrapPolicy(QFormLayout.DontWrapRows)
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        card.body_layout.addLayout(form)

        def _upd(k: str, v: Any):
            self._update_entry_field(idx, k, v)

        p_ref = self.node.parameters.get(self.param_name)
        e_name = create_field_editor(
            ParamType.STRING,
            str(entry.get("name", "")),
            node=self.node,
            param=p_ref,
            on_commit=lambda v: _upd("name", v),
            parent=body,
        )
        lbl_name = ClickableParamLabel(f"{self.item_prefix} Name:", parent=body)
        lbl_name.set_resolved_toggle_enabled(True)
        lbl_name.clicked.connect(e_name.toggle_resolved_view)
        form.addRow(lbl_name, e_name)

        cmb_type = create_field_editor(
            ParamType.CHOICE,
            str(entry.get("type", "String")),
            options=TYPED_VALUE_OPTIONS,
            parent=body,
        )
        form.addRow(ClickableParamLabel(f"{self.item_prefix} Type:", parent=body), cmb_type)

        val_lbl = ClickableParamLabel(f"{self.item_prefix} Value:", parent=body)
        val_holder = QWidget(body)
        val_layout = QHBoxLayout(val_holder)
        val_layout.setContentsMargins(0, 0, 0, 0)
        val_layout.setSpacing(6)
        form.addRow(val_lbl, val_holder)

        active_click_slot = [None]

        def _set_val_click_target(target_widget):
            if active_click_slot[0] is not None:
                try:
                    val_lbl.clicked.disconnect(active_click_slot[0])
                except (RuntimeError, TypeError):
                    pass
                active_click_slot[0] = None
            if target_widget is not None and hasattr(target_widget, "toggle_resolved_view"):
                val_lbl.set_resolved_toggle_enabled(True)
                slot = target_widget.toggle_resolved_view
                val_lbl.clicked.connect(slot)
                active_click_slot[0] = slot
            else:
                val_lbl.set_resolved_toggle_enabled(False)

        def _rebuild_val_editor(t_name: str, cur_val: Any):
            val_holder.setUpdatesEnabled(False)
            try:
                while val_layout.count():
                    it = val_layout.takeAt(0)
                    w = it.widget()
                    if w:
                        w.hide()
                        w.setParent(None)
                        w.deleteLater()

                if t_name == "Boolean":
                    val_lbl.setText("")
                    _set_val_click_target(None)
                    is_true = str(cur_val).strip().lower() in ("1", "true", "yes", "on")
                    chk = create_field_editor(
                        ParamType.BOOL,
                        is_true,
                        label=f"{self.item_prefix} Value is True",
                        on_commit=lambda v: _upd("value", "true" if v else "false"),
                        parent=val_holder,
                    )
                    val_layout.addWidget(chk)
                elif t_name in ("Float", "Integer"):
                    val_lbl.setText(f"{self.item_prefix} Value:")
                    is_int = (t_name == "Integer")
                    try:
                        num = int(float(cur_val or 0)) if is_int else float(cur_val or 0.0)
                    except ValueError:
                        num = 0 if is_int else 0.0
                    num_w = create_field_editor(
                        ParamType.INT if is_int else ParamType.FLOAT,
                        num,
                        node=self.node,
                        param=p_ref,
                        step=1.0 if is_int else 0.01,
                        min_value=0.0,
                        max_value=100.0 if is_int else 10.0,
                        on_commit=lambda _v: _upd("value", num_w.get_raw_value()),
                        on_interactive=lambda _v: self._interactive_entry_field(idx, "value", num_w.get_raw_value()),
                        parent=val_holder,
                    )
                    _set_val_click_target(num_w)
                    val_layout.addWidget(num_w, 1)
                else:
                    val_lbl.setText(f"{self.item_prefix} Value:")
                    e_val = create_field_editor(
                        ParamType.STRING,
                        str(cur_val or ""),
                        node=self.node,
                        param=p_ref,
                        on_commit=lambda v: _upd("value", v),
                        parent=val_holder,
                    )
                    _set_val_click_target(e_val)
                    val_layout.addWidget(e_val, 1)
            finally:
                val_holder.setUpdatesEnabled(True)

        def _on_type_changed(txt: str):
            _upd("type", txt)
            cur = self._get_live_entries()
            cv = cur[idx].get("value", "") if 0 <= idx < len(cur) else ""
            _rebuild_val_editor(txt, cv)

        cmb_type.currentTextChanged.connect(_on_type_changed)
        _rebuild_val_editor(str(entry.get("type", "String")), entry.get("value", ""))


class SublayerMultiparmWidget(BaseMultiparmWidget):
    """Multiparm editor for SublayerNode (`sublayers` list) using centralized BaseMultiparmWidget."""

    def __init__(
        self,
        node,
        param_name: str,
        count_label: str,
        set_param_fn: Callable[[str, Any], None],
        parent=None,
    ):
        super().__init__(
            count_label=count_label,
            item_prefix="Sublayer",
            node=node,
            param_name=param_name,
            set_param_fn=set_param_fn,
            parent=parent,
        )

    def _default_entry(self, next_index: int) -> Dict[str, Any]:
        return {"enable": True, "file_path": "", "position": "Top (Strongest)", "mute": False}

    def _build_card_body(self, idx: int, entry: Dict[str, Any], card: CollapsibleSectionCard) -> None:
        body = card.body
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(2)
        form.setRowWrapPolicy(QFormLayout.DontWrapRows)
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        card.body_layout.addLayout(form)

        def _upd(k: str, v: Any):
            self._update_entry_field(idx, k, v)

        p_ref = self.node.parameters.get(self.param_name)

        chk_en = create_field_editor(ParamType.BOOL, bool(entry.get("enable", True)), label="Enable", parent=body)
        form.addRow("", chk_en)

        file_w = create_field_editor(
            ParamType.FILE_LOAD,
            str(entry.get("file_path", "") or ""),
            node=self.node,
            param=p_ref,
            file_filter="USD Files (*.usd *.usda *.usdc);;All Files (*.*)",
            on_commit=lambda v: _upd("file_path", v),
            parent=body,
        )
        lbl_fp = ClickableParamLabel("USD File:", parent=body)
        lbl_fp.set_resolved_toggle_enabled(True)
        lbl_fp.clicked.connect(file_w.toggle_resolved_view)
        form.addRow(lbl_fp, file_w)

        cmb_pos = create_field_editor(
            ParamType.CHOICE,
            str(entry.get("position", "Top (Strongest)") or "Top (Strongest)"),
            options=["Top (Strongest)", "Bottom (Weakest)"],
            on_commit=lambda v: _upd("position", v),
            parent=body,
        )
        lbl_pos = ClickableParamLabel("Position:", parent=body)
        form.addRow(lbl_pos, cmb_pos)

        chk_mute = create_field_editor(
            ParamType.BOOL,
            bool(entry.get("mute", False)),
            label="Mute Layer",
            on_commit=lambda v: _upd("mute", v),
            parent=body,
        )
        form.addRow("", chk_mute)

        def _sync_en(checked: bool):
            apply_row_dimmed(file_w, lbl_fp, checked)
            apply_row_dimmed(cmb_pos, lbl_pos, checked)
            apply_row_dimmed(chk_mute, None, checked)

        chk_en.toggled.connect(lambda v: (_upd("enable", v), _sync_en(v)))
        _sync_en(chk_en.isChecked())


class SolarisDeclarativeNodeWidget(QWidget):
    """
    Centralized declarative Solaris LOP parameter editor.
    Automatically builds tabs, collapsible/titled section boxes, toggle grids,
    action buttons, API schema pickers, multiparms, and widget_hint editors directly
    from `node.parameters` metadata — eliminating per-node UI widget classes.
    """

    def __init__(
        self,
        node,
        update_param_fn: Callable[[Any, Any], None],
        action_fn=None,
        parent=None,
        interactive_fn: Optional[Callable[[Any, Any], None]] = None,
    ):
        super().__init__(parent)
        self.node = node
        self._update_param = update_param_fn
        self._interactive_param = interactive_fn
        self._widget_by_param: Dict[str, QWidget] = {}
        self._label_by_param: Dict[str, QLabel] = {}
        self._chk_by_enable_param: Dict[str, QCheckBox] = {}
        self.tabs: Optional[QTabWidget] = None

        root = QVBoxLayout(self)
        root.setContentsMargins(2, 2, 2, 2)
        root.setSpacing(4)

        def _set_p(name: str, val: Any):
            p = self.node.parameters.get(name)
            if p is not None:
                self.node._ui_updating = True
                try:
                    self._update_param(p, val)
                finally:
                    self.node._ui_updating = False

        def _interactive_p(name: str, val: Any):
            if self._interactive_param is None:
                return
            p = self.node.parameters.get(name)
            if p is not None:
                self._interactive_param(p, val)

        visible_params = [p for p in node.parameters.values() if not getattr(p, "hidden", False)]
        first_tab_widget: Optional[QTabWidget] = None

        def _populate_group(
            container_w: QWidget,
            container_layout: QVBoxLayout,
            params_list: List[Any],
            grid_acc: List[tuple],
            in_box: bool,
        ):
            active_grid: Optional[SolarisToggleGrid] = None

            def _ensure_grid() -> SolarisToggleGrid:
                nonlocal active_grid
                if active_grid is None:
                    active_grid = SolarisToggleGrid(
                        node,
                        _set_p,
                        interactive_fn=_interactive_p if self._interactive_param is not None else None,
                        parent=container_w,
                    )
                    active_grid._action_fn = action_fn
                    container_layout.addLayout(active_grid)
                    grid_acc.append((active_grid, in_box))
                return active_grid

            def _flush_grid():
                nonlocal active_grid
                if active_grid is not None:
                    self._label_by_param.update(active_grid.label_by_param)
                    active_grid = None

            idx_p = 0
            while idx_p < len(params_list):
                p = params_list[idx_p]
                en_name = getattr(p, "enable_param", None)
                ptype = p.param_type
                show_lbl = bool(getattr(p, "show_label", True))
                joined = bool(getattr(p, "join_next", False))

                if is_full_width_param(p) or (
                    ptype in (ParamType.BUTTON, ParamType.LABEL) and not en_name and not joined and not (ptype == ParamType.BUTTON and show_lbl)
                ):
                    _flush_grid()
                    w = create_parameter_widget(
                        param=p,
                        node=node,
                        update_param_fn=lambda prm, v: _set_p(prm.name, v),
                        interactive_fn=(
                            (lambda prm, v: _interactive_p(prm.name, v))
                            if self._interactive_param is not None
                            else None
                        ),
                        action_fn=action_fn,
                        parent=container_w,
                    )
                    container_layout.addWidget(w)
                    self._widget_by_param[p.name] = w
                    idx_p += 1
                    continue

                run = [p]
                while getattr(run[-1], "join_next", False) and (idx_p + len(run)) < len(params_list):
                    nxt = params_list[idx_p + len(run)]
                    if is_full_width_param(nxt):
                        break
                    run.append(nxt)

                grid = _ensure_grid()
                if len(run) == 1:
                    chk_w, val_w = grid.add_param_row(en_name, p.name, p.label)
                    if en_name and isinstance(chk_w, QCheckBox):
                        self._chk_by_enable_param[en_name] = chk_w
                    self._widget_by_param[p.name] = val_w
                else:
                    chks_map, w_map = grid.add_joined_row(run)
                    self._chk_by_enable_param.update(chks_map)
                    self._widget_by_param.update(w_map)

                if getattr(run[-1], "separator_after", False):
                    grid.add_separator()
                idx_p += len(run)

            _flush_grid()

        def _align_grids(grid_acc: List[tuple]):
            if not grid_acc:
                return
            has_unboxed = any(not ib for _, ib in grid_acc)
            col0_w = max((g._max_col0_w for g, _ in grid_acc), default=0)
            max_lbl_w = max(
                (lbl.sizeHint().width() for g, _ in grid_acc for lbl in g.label_by_param.values() if lbl.text()),
                default=0,
            )
            for g, in_box in grid_acc:
                if col0_w:
                    extra = g.horizontalSpacing() if g._max_col0_w == 0 else 0
                    g.setColumnMinimumWidth(0, col0_w + extra)
                if max_lbl_w:
                    inset = 5 if (in_box and has_unboxed) else 0
                    g.setColumnMinimumWidth(1, max(0, max_lbl_w - inset))

        def _populate_container_level(
            container_w: QWidget,
            container_layout: QVBoxLayout,
            params_list: List[Any],
            depth: int,
            grid_acc: List[tuple],
        ):
            nonlocal first_tab_widget
            paths = [get_param_containers(p) for p in params_list]
            i = 0
            n = len(params_list)
            while i < n:
                p_path = paths[i]
                if len(p_path) <= depth:
                    leaf_batch: List[Any] = []
                    while i < n and len(paths[i]) <= depth:
                        leaf_batch.append(params_list[i])
                        i += 1
                    _populate_group(container_w, container_layout, leaf_batch, grid_acc, depth > 0)
                    continue

                title, ftype = p_path[depth]
                if ftype == "tab":
                    tabs_w = TabFolderWidget(parent=container_w)
                    if first_tab_widget is None:
                        first_tab_widget = tabs_w
                    tab_groups: List[tuple] = []
                    tab_map: Dict[str, List[Any]] = {}
                    while i < n and len(paths[i]) > depth and paths[i][depth][1] == "tab":
                        tname = paths[i][depth][0] or "General"
                        if tname not in tab_map:
                            tab_map[tname] = []
                            tab_groups.append((tname, tab_map[tname]))
                        tab_map[tname].append(params_list[i])
                        i += 1
                    for tname, tparams in tab_groups:
                        tab_page, tab_lay = tabs_w.add_folder_tab(tname, margin=2, spacing=4)
                        local_acc: List[tuple] = []
                        _populate_container_level(tab_page, tab_lay, tparams, depth + 1, local_acc)
                        _align_grids(local_acc)
                        tab_lay.addStretch(1)
                    container_layout.addWidget(tabs_w)
                else:
                    sec_params: List[Any] = []
                    while i < n and len(paths[i]) > depth and paths[i][depth] == (title, ftype):
                        sec_params.append(params_list[i])
                        i += 1
                    box = create_folder_widget(ftype, title, collapsed=False, parent=container_w)
                    container_layout.addWidget(box)
                    _populate_container_level(box.body, box.body_layout, sec_params, depth + 1, grid_acc)

        root_acc: List[tuple] = []
        _populate_container_level(self, root, visible_params, 0, root_acc)
        _align_grids(root_acc)
        root.addStretch(1)
        self.tabs = first_tab_widget

        self._dep_params = [
            p for p in visible_params
            if getattr(p, "enabled_when_param", None) or getattr(p, "enabled_when_equals", None)
        ]
        self._apply_all_dependencies()

        wired_sources = set()
        for p in self._dep_params:
            for dep_key in (
                getattr(p, "enabled_when_param", None),
                (getattr(p, "enabled_when_equals", None) or (None, None))[0],
            ):
                if not dep_key or dep_key in wired_sources:
                    continue
                src_w = self._widget_by_param.get(dep_key)
                if isinstance(src_w, QCheckBox):
                    src_w.toggled.connect(lambda _=None: self._apply_all_dependencies())
                    wired_sources.add(dep_key)
                elif isinstance(src_w, QComboBox):
                    src_w.currentTextChanged.connect(lambda _=None: self._apply_all_dependencies())
                    wired_sources.add(dep_key)

    def _eval_dep_enabled(self, param) -> bool:
        return eval_param_enabled(self.node, param, self._widget_by_param)

    def _apply_all_dependencies(self):
        for p in getattr(self, "_dep_params", []):
            tw = self._widget_by_param.get(p.name)
            if tw is not None:
                apply_row_dimmed(tw, self._label_by_param.get(p.name), self._eval_dep_enabled(p))

    def sync_from_node(self):
        """Synchronize declarative Solaris widgets and enable checkboxes from node parameters."""
        for en_name, chk in self._chk_by_enable_param.items():
            p = self.node.parameters.get(en_name)
            if p is not None:
                val = bool(p.value)
                chk.blockSignals(True)
                chk.setChecked(val)
                chk.blockSignals(False)
        for p_name, w in self._widget_by_param.items():
            p = self.node.parameters.get(p_name)
            if p is None or w is None:
                continue
            en_name = getattr(p, "enable_param", None)
            if en_name and en_name in self.node.parameters:
                apply_row_dimmed(w, self._label_by_param.get(p_name), bool(self.node.parameters[en_name].value))
            sync_widget_value(w, p.value)
        self._apply_all_dependencies()

    def refresh_from_node(self):
        """Synchronize parameter widgets and refresh any dynamic graph-driven widgets (e.g. override tables)."""
        self.sync_from_node()
        for w in self._widget_by_param.values():
            if hasattr(w, "refresh_from_node"):
                w.refresh_from_node()


class ReferenceEntriesMultiparmWidget(BaseMultiparmWidget):
    """Multiparm editor for ReferenceNode's `references` list via BaseMultiparmWidget + widget_factory."""

    def __init__(
        self,
        node,
        set_param_fn: Callable[[str, Any], None],
        interactive_fn: Optional[Callable[[str, Any], None]] = None,
        parent=None,
    ):
        super().__init__(
            count_label="Number of References",
            item_prefix="Reference",
            node=node,
            param_name="references",
            set_param_fn=set_param_fn,
            interactive_fn=interactive_fn,
            parent=parent,
        )

    def _default_entry(self, next_index: int) -> Dict[str, Any]:
        from usd_composer.nodes.composition.reference import default_reference_entry
        return default_reference_entry()

    def _build_card_body(self, idx: int, entry: Dict[str, Any], sec_card: CollapsibleSectionCard) -> None:
        card = sec_card.body
        form = QFormLayout()
        form.setContentsMargins(2, 2, 2, 2)
        form.setSpacing(2)
        form.setVerticalSpacing(2)
        form.setRowWrapPolicy(QFormLayout.DontWrapRows)
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        sec_card.body_layout.addLayout(form)

        def _add_entry_row(lbl_text: str, widget: QWidget) -> ClickableParamLabel:
            lbl = ClickableParamLabel(lbl_text, parent=card)
            has_t = hasattr(widget, "toggle_resolved_view")
            lbl.set_resolved_toggle_enabled(has_t)
            if has_t:
                lbl.clicked.connect(widget.toggle_resolved_view)
            form.addRow(lbl, widget)
            return lbl

        def _update_entry(key: str, val: Any):
            self._update_entry_field(idx, key, val)

        def _interactive_entry(key: str, val: Any):
            self._interactive_entry_field(idx, key, val)

        refs_param = self.node.parameters.get("references") if self.node is not None else None

        chk_en = create_field_editor(
            ParamType.BOOL,
            bool(entry.get("enable", True)),
            label="Enable",
            on_commit=lambda v: _update_entry("enable", v),
            parent=card,
        )
        form.addRow("", chk_en)

        cmb_order = create_field_editor(
            ParamType.CHOICE,
            str(entry.get("paramorder", "File Pattern Evaluated Before Primitive Path")),
            options=[
                "File Pattern Evaluated Before Primitive Path",
                "Primitive Path Evaluated Before File Pattern",
            ],
            on_commit=lambda v: _update_entry("paramorder", v),
            parent=card,
        )
        _add_entry_row("Parameter Order:", cmb_order)

        cmb_act = create_field_editor(
            ParamType.CHOICE,
            str(entry.get("action", "Create New Primitives")),
            options=["Edit Existing Primitives", "Create New Primitives"],
            on_commit=lambda v: _update_entry("action", v),
            parent=card,
        )
        _add_entry_row("Action:", cmb_act)

        edit_pp = create_field_editor(
            ParamType.PRIM_PATH,
            str(entry.get("primpath", "/$OS")),
            node=self.node,
            param=refs_param,
            on_commit=lambda v: _update_entry("primpath", v),
            parent=card,
        )
        _add_entry_row("Primitive Path:", edit_pp)

        spin_cnt = create_field_editor(
            ParamType.INT,
            int(entry.get("primcount", 1) or 1),
            node=self.node,
            param=refs_param,
            step=1.0,
            min_value=1.0,
            max_value=16.0,
            on_commit=lambda v: _update_entry("primcount", max(1, int(v)) if isinstance(v, (int, float)) else 1),
            on_interactive=lambda v: _interactive_entry("primcount", max(1, int(v)) if isinstance(v, (int, float)) else 1),
            parent=card,
        )
        _add_entry_row("Primitive Count:", spin_cnt)

        cmb_rt = create_field_editor(
            ParamType.CHOICE,
            str(entry.get("reftype", "Reference File")),
            options=[
                "Reference File",
                "Payload File",
                "Reference From First Input",
                "Inherit From First Input",
                "Specialize From First Input",
            ],
            parent=card,
        )
        _add_entry_row("Reference Type:", cmb_rt)

        chk_inst = create_field_editor(
            ParamType.BOOL,
            bool(entry.get("instanceable", False)),
            label="Make Instanceable",
            on_commit=lambda v: _update_entry("instanceable", v),
            parent=card,
        )
        form.addRow("", chk_inst)

        file_w = create_field_editor(
            ParamType.FILE_LOAD,
            str(entry.get("filepath", "")),
            node=self.node,
            param=refs_param,
            file_filter="USD Files (*.usd *.usda *.usdc);;All Files (*.*)",
            on_commit=lambda v: _update_entry("filepath", v),
            parent=card,
        )
        edit_rp = create_field_editor(
            ParamType.STRING,
            str(entry.get("refprimpath", "")),
            node=self.node,
            param=refs_param,
            on_commit=lambda v: _update_entry("refprimpath", v),
            parent=card,
        )
        cmb_refprim = create_field_editor(
            ParamType.CHOICE,
            str(entry.get("refprim", "Reference Automatically Chosen Primitive")),
            options=[
                "Reference Automatically Chosen Primitive",
                "Reference Default Primitive",
                "Reference Specific Primitive",
            ],
            parent=card,
        )
        lbl_fp = _add_entry_row("File Pattern:", file_w)
        _add_entry_row("Reference Primitive:", cmb_refprim)
        lbl_rp = _add_entry_row("Reference Primitive Path:", edit_rp)

        def _sync_entry_enable(rt_text=None, rp_text=None):
            rt = rt_text if rt_text is not None else cmb_rt.currentText()
            rp = rp_text if rp_text is not None else cmb_refprim.currentText()
            apply_row_dimmed(file_w, lbl_fp, rt in ("Reference File", "Payload File"))
            apply_row_dimmed(edit_rp, lbl_rp, rp == "Reference Specific Primitive")

        cmb_rt.currentTextChanged.connect(lambda v: (_update_entry("reftype", v), _sync_entry_enable(rt_text=v)))
        cmb_refprim.currentTextChanged.connect(lambda v: (_update_entry("refprim", v), _sync_entry_enable(rp_text=v)))
        _sync_entry_enable()

        spin_to = create_field_editor(
            ParamType.FLOAT,
            float(entry.get("timeoffset", 0.0) or 0.0),
            node=self.node,
            param=refs_param,
            step=1.0,
            min_value=-100.0,
            max_value=100.0,
            on_commit=lambda v: _update_entry("timeoffset", float(v)) if isinstance(v, (int, float)) else None,
            on_interactive=lambda v: _interactive_entry("timeoffset", float(v)) if isinstance(v, (int, float)) else None,
            parent=card,
        )
        _add_entry_row("Time Offset (in Frames):", spin_to)

        spin_ts = create_field_editor(
            ParamType.FLOAT,
            float(entry.get("timescale", 1.0) or 1.0),
            node=self.node,
            param=refs_param,
            step=0.1,
            min_value=0.01,
            max_value=10.0,
            on_commit=lambda v: _update_entry("timescale", float(v)) if isinstance(v, (int, float)) else None,
            on_interactive=lambda v: _interactive_entry("timescale", float(v)) if isinstance(v, (int, float)) else None,
            parent=card,
        )
        _add_entry_row("Time Scale:", spin_ts)


class MultiInputOverridesWidget(QWidget):
    """Generic reorderable per-input overrides table for nodes with `multi_inputs` + override dicts."""

    def __init__(self, node, param_name: str, set_param_fn: Callable[[str, Any], None], parent=None):
        super().__init__(parent)
        self.node = node
        self.param_name = param_name
        self._set_p = set_param_fn
        self._building = False

        vbox = QVBoxLayout(self)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.setSpacing(2)

        class _ReorderableOverrideTable(QTableWidget):
            rowsReordered = Signal(list)

            def dropEvent(self, event):
                if event.source() is not self:
                    super().dropEvent(event)
                    return
                src_row = self.currentRow()
                drop_idx = self.indexAt(event.position().toPoint())
                dst_row = drop_idx.row() if drop_idx.isValid() else (self.rowCount() - 1)
                if src_row < 0 or dst_row < 0 or src_row == dst_row:
                    event.ignore()
                    return
                row_data = []
                for c in range(self.columnCount()):
                    it = self.item(src_row, c)
                    row_data.append((
                        it.text() if it else "",
                        it.data(Qt.UserRole) if it else None,
                        it.toolTip() if it else "",
                        it.flags() if it else (Qt.ItemIsEnabled | Qt.ItemIsSelectable),
                    ))
                self.blockSignals(True)
                self.removeRow(src_row)
                if dst_row > src_row:
                    dst_row = min(dst_row, self.rowCount())
                self.insertRow(dst_row)
                for c, (txt, udata, tip, flg) in enumerate(row_data):
                    nit = QTableWidgetItem(txt)
                    if udata is not None:
                        nit.setData(Qt.UserRole, udata)
                    if tip:
                        nit.setToolTip(tip)
                    nit.setFlags(flg)
                    self.setItem(dst_row, c, nit)
                self.selectRow(dst_row)
                self.blockSignals(False)
                event.setDropAction(Qt.IgnoreAction)
                event.accept()
                ordered_ids = [
                    self.item(r, 0).data(Qt.UserRole)
                    for r in range(self.rowCount())
                    if self.item(r, 0) and self.item(r, 0).data(Qt.UserRole)
                ]
                self.rowsReordered.emit(ordered_ids)

        lbl = QLabel("Multi-Input Overrides:", self)
        lbl.setStyleSheet("color: #bbb; font-weight: bold; font-size: 7.5pt;")
        vbox.addWidget(lbl)

        self.override_table = _ReorderableOverrideTable(0, 4, self)
        self.override_table.setHorizontalHeaderLabels(
            ["Input", "Primitive Path", "Primitive Count", "Reference Primitive Path"]
        )
        self.override_table.verticalHeader().setVisible(False)
        self.override_table.verticalHeader().setMinimumSectionSize(12)
        self.override_table.verticalHeader().setDefaultSectionSize(15)
        self.override_table.horizontalHeader().setFixedHeight(17)
        self.override_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.override_table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.override_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.override_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.override_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.override_table.setDragEnabled(True)
        self.override_table.setAcceptDrops(True)
        self.override_table.setDragDropOverwriteMode(False)
        self.override_table.setDropIndicatorShown(True)
        self.override_table.setDragDropMode(QAbstractItemView.InternalMove)
        self.override_table.setStyleSheet(
            "QTableWidget { background: #1e1e1e; color: #ccc; gridline-color: #333; font-size: 7pt; }"
            "QTableWidget::item { padding: 0px 4px; }"
            "QHeaderView::section { background: #2b2b2b; color: #bbb; border: 1px solid #3c3c3c; padding: 1px 4px; font-size: 7pt; }"
        )
        self._populate_override_table()
        self.override_table.itemChanged.connect(self._on_override_cell_changed)
        self.override_table.rowsReordered.connect(self._on_override_rows_reordered)
        vbox.addWidget(self.override_table)

    def _overrides_dict(self) -> Dict[str, Any]:
        p = self.node.parameters.get(self.param_name) if self.node is not None else None
        val = p.value if p is not None else {}
        return val if isinstance(val, dict) else {}

    def _on_override_rows_reordered(self, ordered_src_ids: List[str]):
        main_win = self.window()
        graph = getattr(main_win, "graph", None)
        if not graph or not ordered_src_ids:
            return
        mi_conns = [
            c for c in graph.connections
            if c.target_node_id == self.node.id and c.target_input == "multi_inputs"
        ]
        if len(mi_conns) <= 1:
            return
        old_ordered_sources = [c.source_node_id for c in mi_conns]
        if old_ordered_sources == list(ordered_src_ids):
            return
        ust = getattr(main_win, "undo_stack", None)
        if ust is not None:
            from usd_composer.core.undo import ReorderMultiInputCommand
            ust.push(
                ReorderMultiInputCommand(
                    graph,
                    self.node,
                    "multi_inputs",
                    old_ordered_sources,
                    list(ordered_src_ids),
                    main_window=main_win,
                )
            )
            self._populate_override_table()
            QTimer.singleShot(0, self._populate_override_table)
            return
        rank = {sid: idx for idx, sid in enumerate(ordered_src_ids)}
        mi_conns_sorted = sorted(mi_conns, key=lambda c: rank.get(c.source_node_id, 9999))
        it = iter(mi_conns_sorted)
        graph.connections = [
            next(it) if (c.target_node_id == self.node.id and c.target_input == "multi_inputs") else c
            for c in graph.connections
        ]
        self.node.mark_dirty()
        graph._mark_node_and_downstream_dirty(self.node.id)
        if hasattr(main_win, "shared_node_scene"):
            for ci in getattr(main_win.shared_node_scene, "connection_items", []):
                if ci.connection and ci.connection.target_node_id == self.node.id:
                    ci.update_path()
        if hasattr(main_win, "_cook_graph"):
            main_win._cook_graph()
        self._populate_override_table()
        QTimer.singleShot(0, self._populate_override_table)

    def _populate_override_table(self):
        self._building = True
        try:
            meta = getattr(self.node, "_multi_input_meta", {}).get("multi_inputs", [])
            overrides = self._overrides_dict()
            self.override_table.setRowCount(len(meta))
            self.override_table.setFixedHeight(19 + max(1, len(meta)) * 15)
            for r, (src_id, src_name) in enumerate(meta):
                ov = overrides.get(src_id, {}) if isinstance(overrides.get(src_id), dict) else {}
                it_name = QTableWidgetItem(src_name)
                it_name.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsDragEnabled)
                it_name.setData(Qt.UserRole, src_id)
                self.override_table.setItem(r, 0, it_name)

                it_pp = QTableWidgetItem(str(ov.get("primpath", "") or ""))
                it_pp.setToolTip("<Using Primitive Path Default>")
                self.override_table.setItem(r, 1, it_pp)

                it_cnt = QTableWidgetItem(str(ov.get("primcount", "") or ""))
                it_cnt.setToolTip("<Using Primitive Count Default>")
                self.override_table.setItem(r, 2, it_cnt)

                it_rp = QTableWidgetItem(str(ov.get("refprimpath", "") or ""))
                it_rp.setToolTip("<Using Reference Primitive Path Default>")
                self.override_table.setItem(r, 3, it_rp)
        finally:
            self._building = False

    def _on_override_cell_changed(self, item: QTableWidgetItem):
        if self._building:
            return
        row = item.row()
        name_item = self.override_table.item(row, 0)
        if not name_item:
            return
        src_id = name_item.data(Qt.UserRole)
        overrides = copy.deepcopy(self._overrides_dict())
        ov = overrides.setdefault(src_id, {})
        col = item.column()
        txt = item.text().strip()
        if col == 1:
            if txt:
                ov["primpath"] = txt
            else:
                ov.pop("primpath", None)
        elif col == 2:
            if txt.isdigit() and int(txt) >= 1:
                ov["primcount"] = int(txt)
            else:
                ov.pop("primcount", None)
        elif col == 3:
            if txt:
                ov["refprimpath"] = txt
            else:
                ov.pop("refprimpath", None)
        if not ov:
            overrides.pop(src_id, None)
        self._set_p(self.param_name, overrides)

    def refresh_from_node(self):
        self._populate_override_table()

    def set_value(self, _val: Any):
        self._populate_override_table()

    def set_raw_value(self, _val: Any):
        self._populate_override_table()


def _wrap_set_param(node, update_param_fn):
    return lambda k, v: update_param_fn(node.parameters[k], v) if (node and k in node.parameters) else None


def _wrap_interactive_param(node, interactive_fn):
    if interactive_fn is None:
        return None
    return lambda k, v: interactive_fn(node.parameters[k], v) if (node and k in node.parameters) else None


register_widget_hint(
    "typed_kv",
    lambda *, param, node, update_param_fn, interactive_fn=None, parent=None, **_kw: TypedKeyValueMultiparm(
        node=node,
        param_name=param.name,
        count_label=param.label,
        item_prefix=getattr(param, "multiparm_item_label", None) or param.label.replace(" Count", ""),
        set_param_fn=_wrap_set_param(node, update_param_fn),
        interactive_fn=_wrap_interactive_param(node, interactive_fn),
        parent=parent,
    ),
    full_width=True,
)
register_widget_hint(
    "sublayers",
    lambda *, param, node, update_param_fn, parent=None, **_kw: SublayerMultiparmWidget(
        node=node,
        param_name=param.name,
        count_label=param.label,
        set_param_fn=_wrap_set_param(node, update_param_fn),
        parent=parent,
    ),
    full_width=True,
)
register_widget_hint(
    "reference_entries",
    lambda *, param, node, update_param_fn, interactive_fn=None, parent=None, **_kw: ReferenceEntriesMultiparmWidget(
        node=node,
        set_param_fn=_wrap_set_param(node, update_param_fn),
        interactive_fn=_wrap_interactive_param(node, interactive_fn),
        parent=parent,
    ),
    full_width=True,
)
register_widget_hint(
    "multi_input_overrides",
    lambda *, param, node, update_param_fn, parent=None, **_kw: MultiInputOverridesWidget(
        node=node,
        param_name=param.name,
        set_param_fn=_wrap_set_param(node, update_param_fn),
        parent=parent,
    ),
    full_width=True,
    palette_spec=ParameterWidgetSpec(
        id="multi_input_overrides",
        label="Multi-Input Overrides Table",
        category="Special Hints",
        param_type="string",
        base_name="input_overrides",
        base_label="Multi-Input Overrides",
        default={},
        widget_hint="multi_input_overrides",
        supports_default=False,
        supports_hint=True,
    ),
)


def has_declarative_solaris_ui(node) -> bool:
    """Returns True if any parameter on `node` uses declarative Solaris/Folder layout metadata."""
    return any(
        getattr(p, "enable_param", None)
        or getattr(p, "section", None)
        or getattr(p, "section_style", "collapsible") == "plain"
        or getattr(p, "tab", None)
        or getattr(p, "containers", None)
        or getattr(p, "inline", False)
        or getattr(p, "widget_hint", None)
        or getattr(p, "multiparm_schema", None) is not None
        for p in getattr(node, "parameters", {}).values()
    )


def create_node_editor_widget(
    node,
    update_param_fn: Callable[[Any, Any], None],
    action_fn: Callable[[str], None],
    parent=None,
    interactive_fn: Optional[Callable[[Any, Any], None]] = None,
) -> Optional[QWidget]:
    if has_declarative_solaris_ui(node):
        return SolarisDeclarativeNodeWidget(
            node=node,
            update_param_fn=update_param_fn,
            action_fn=action_fn,
            interactive_fn=interactive_fn,
            parent=parent,
        )
    return None
