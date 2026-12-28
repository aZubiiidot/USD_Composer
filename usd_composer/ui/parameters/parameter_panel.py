"""
Dynamic Parameter Panel inspector for USD Composer.
"""

from typing import Optional, Dict, List, Any, Tuple
import shiboken6
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QCheckBox,
    QComboBox,
    QPushButton,
    QScrollArea,
    QFormLayout,
    QMessageBox,
)
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QFont, QKeyEvent, QKeySequence, QUndoStack
from usd_composer.core.parameters import Parameter, ParamType
from usd_composer.nodes.base import BaseNode
from usd_composer.ui.parameters.widget_factory import (
    ClickableParamLabel,
    apply_row_dimmed,
    create_clickable_label,
    create_parameter_widget,
    eval_param_enabled,
    is_full_width_param,
    sync_widget_value,
)


class ParameterPanel(QWidget):
    node_renamed = Signal(str, str)  # old_name, new_name
    parameter_changed = Signal(str, str, object)  # node_id, param_name, value
    parameter_interactive_changed = Signal(str, str, object)  # node_id, param_name, value

    def __init__(self, parent=None):
        super().__init__(parent)
        self.undo_stack: Optional[QUndoStack] = None
        self.current_node: Optional[BaseNode] = None
        self.selected_nodes: List[BaseNode] = []
        self.param_widgets: Dict[str, QWidget] = {}
        self._param_labels: Dict[str, ClickableParamLabel] = {}
        self._rebound_node_type: Optional[str] = None
        self._interactive_initial_values: Dict[str, Any] = {}
        self._interactive_initial_values_batch: Dict[Tuple[str, str], Any] = {}

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(3, 3, 3, 3)
        main_layout.setSpacing(2)
        self.setStyleSheet(
            "ParameterPanel QLabel { font-size: 8pt; }"
            "ParameterPanel QLineEdit, ParameterPanel QComboBox { "
            "  font-size: 8pt; min-height: 16px; max-height: 16px; padding: 1px 5px; "
            "}"
            "ParameterPanel QComboBox { padding: 1px 20px 1px 5px; }"
            "ParameterPanel QCheckBox { font-size: 8pt; spacing: 4px; }"
            "ParameterPanel QPushButton { font-size: 8pt; padding: 1px 6px; min-height: 18px; }"
            "ParameterPanel QFrame#UcCollapsibleCard { background-color: #242424; border: 1px solid #353535; border-radius: 3px; }"
            "ParameterPanel QPushButton#UcSectionHeader { "
            "  text-align: left; background-color: #2d2d2d; color: #d6d6d6; border: none; "
            "  border-bottom: 1px solid #383838; border-top-left-radius: 2px; border-top-right-radius: 2px; "
            "  padding: 0px 6px; min-height: 16px; max-height: 16px; font-weight: bold; font-size: 8pt; "
            "}"
            "ParameterPanel QLabel#UcPlainSectionHeader { "
            "  background-color: #2d2d2d; color: #d6d6d6; border: none; "
            "  border-bottom: 1px solid #383838; border-top-left-radius: 2px; border-top-right-radius: 2px; "
            "  padding: 0px 4px; font-weight: bold; font-size: 8pt; "
            "}"
            "ParameterPanel QPushButton#UcSectionHeader:hover { background-color: #383838; color: #ffffff; border-bottom: 1px solid #e57e25; }"
            "ParameterPanel QWidget#UcSectionHeaderBar { background-color: #2d2d2d; border-bottom: 1px solid #383838; border-top-left-radius: 2px; border-top-right-radius: 2px; }"
            "ParameterPanel QWidget#UcSectionHeaderBar QPushButton#UcSectionHeader { border-bottom: none; background: transparent; }"
            "ParameterPanel QWidget#UcSectionHeaderBar QPushButton#UcSectionHeader:hover { background-color: #383838; }"
            "ParameterPanel QLabel#UcDragHandle { color: #8c8c8c; font-weight: bold; font-size: 8pt; padding: 0px 4px; background: transparent; border: none; }"
            "ParameterPanel QLabel#UcDragHandle:hover { color: #e57e25; }"
            "ParameterPanel QPushButton#UcCardDeleteBtn { background: transparent; color: #999999; border: none; padding: 0px; min-width: 18px; max-width: 18px; min-height: 16px; max-height: 16px; font-weight: bold; font-size: 9pt; }"
            "ParameterPanel QPushButton#UcCardDeleteBtn:hover { background-color: #7f2929; color: #ffffff; border-radius: 2px; }"
        )

        # Header section (Node name & type)
        self.header_widget = QWidget(self)
        header_layout = QHBoxLayout(self.header_widget)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(4)

        self.name_edit = QLineEdit(self)
        self.name_edit.setFixedHeight(20)
        self.name_edit.setFont(QFont("Segoe UI", 9, QFont.Bold))
        self.name_edit.returnPressed.connect(self._on_name_edited)
        header_layout.addWidget(self.name_edit)

        self.type_badge = QLabel(self)
        self.type_badge.setStyleSheet("color: #e57e25; font-weight: bold; padding: 1px 5px; background: #1f1f1f; border-radius: 2px;")
        header_layout.addWidget(self.type_badge)

        self.multi_badge = QLabel(self)
        self.multi_badge.setStyleSheet("color: #38bdf8; font-weight: bold; padding: 1px 6px; background: #0f2744; border: 1px solid #0284c7; border-radius: 3px;")
        self.multi_badge.hide()
        header_layout.addWidget(self.multi_badge)

        main_layout.addWidget(self.header_widget)

        # Polymorphic shader signature selector (shown only for multi-signature MaterialX / PrimvarReader nodes)
        self.signature_widget = QWidget(self)
        sig_layout = QHBoxLayout(self.signature_widget)
        sig_layout.setContentsMargins(0, 2, 0, 2)
        sig_layout.setSpacing(6)
        sig_lbl = QLabel("Signature:", self.signature_widget)
        sig_lbl.setStyleSheet("color: #bbbbbb; font-size: 8pt;")
        sig_layout.addWidget(sig_lbl)
        self.signature_combo = QComboBox(self.signature_widget)
        self.signature_combo.setFixedHeight(20)
        self.signature_combo.currentTextChanged.connect(self._on_signature_changed)
        sig_layout.addWidget(self.signature_combo, 1)
        self.signature_widget.hide()
        main_layout.addWidget(self.signature_widget)

        # Scroll area for dynamic parameter form
        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QScrollArea.NoFrame)

        self.form_container = QWidget()
        container_vbox = QVBoxLayout(self.form_container)
        container_vbox.setContentsMargins(2, 2, 2, 2)
        container_vbox.setSpacing(0)

        self.form_layout = QFormLayout()
        self.form_layout.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.form_layout.setContentsMargins(0, 0, 0, 0)
        self.form_layout.setSpacing(2)
        self.form_layout.setVerticalSpacing(2)
        self.form_layout.setRowWrapPolicy(QFormLayout.DontWrapRows)
        self.form_layout.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)

        container_vbox.addLayout(self.form_layout)
        container_vbox.addStretch(1)

        self.scroll_area.setWidget(self.form_container)
        self.scroll_area.installEventFilter(self)
        self.scroll_area.viewport().installEventFilter(self)
        main_layout.addWidget(self.scroll_area)

        # Bottom actions (e.g. ROP export button)
        self.bottom_action_widget = QWidget(self)
        self.bottom_layout = QVBoxLayout(self.bottom_action_widget)
        self.bottom_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(self.bottom_action_widget)

        self.no_selection_label = QLabel("No node selected", self)
        self.no_selection_label.setAlignment(Qt.AlignCenter)
        self.no_selection_label.setStyleSheet("color: #777777; font-style: italic;")
        main_layout.addWidget(self.no_selection_label)

        self.set_node(None)

    def _clear_focused_child_safely(self):
        from PySide6.QtWidgets import QApplication
        fw = QApplication.focusWidget()
        if fw and self.isAncestorOf(fw) and fw is not self.name_edit:
            fw.blockSignals(True)
            try:
                fw.clearFocus()
            finally:
                fw.blockSignals(False)

    def _update_header_badges(self, node: BaseNode):
        self.name_edit.blockSignals(True)
        self.name_edit.setText(node.name)
        self.name_edit.blockSignals(False)
        self.type_badge.setText(getattr(node, "nice_name", node.node_type))

        if len(self.selected_nodes) > 1:
            same_type_nodes = [n for n in self.selected_nodes if n.node_type == node.node_type]
            self.multi_badge.setText(f"[{len(same_type_nodes)} {getattr(node, 'nice_name', node.node_type)} / {len(self.selected_nodes)} total]")
            self.multi_badge.show()
        else:
            self.multi_badge.hide()

    def set_node(self, node: Optional[BaseNode], selected_nodes: Optional[List[BaseNode]] = None):
        # Flush/defocus old children BEFORE updating self.current_node / self.selected_nodes
        self._clear_focused_child_safely()
        self._interactive_initial_values.clear()
        self._interactive_initial_values_batch.clear()

        if (
            node is not None
            and self._rebound_node_type == (node.node_type, getattr(node, "signature", ""))
            and "__custom_node_widget__" not in self.param_widgets
            and self.param_widgets
            and list(self.param_widgets.keys()) == list(node.parameters.keys())
        ):
            self.current_node = node
            self.selected_nodes = selected_nodes if selected_nodes is not None else [node]
            self.no_selection_label.hide()
            self.header_widget.show()
            self.scroll_area.show()
            self.bottom_action_widget.show()
            self._update_header_badges(node)
            for p_name, param in node.parameters.items():
                w = self.param_widgets.get(p_name)
                if w is not None:
                    if hasattr(w, "set_node_context"):
                        w.set_node_context(node, param)
                    elif hasattr(w, "node"):
                        w.node = node
                        if hasattr(w, "param"):
                            w.param = param
            self.sync_from_node()
            return

        self.current_node = node
        self.selected_nodes = selected_nodes if selected_nodes is not None else ([node] if node else [])
        self.param_widgets.clear()
        self._param_labels.clear()
        self._rebound_node_type = None

        self.scroll_area.setUpdatesEnabled(False)
        try:
            # Clear existing form widgets properly by rows so QFormLayout resets row count
            while self.form_layout.rowCount() > 0:
                self.form_layout.removeRow(0)

            while self.bottom_layout.count():
                item = self.bottom_layout.takeAt(0)
                if item.widget():
                    item.widget().hide()
                    item.widget().deleteLater()

            if not node:
                self.header_widget.hide()
                self.signature_widget.hide()
                self.scroll_area.hide()
                self.bottom_action_widget.hide()
                self.multi_badge.hide()
                self.no_selection_label.setText("No node selected")
                self.no_selection_label.show()
                return

            self.no_selection_label.hide()
            self.header_widget.show()
            self._update_signature_bar(node)
            self.scroll_area.show()
            self.bottom_action_widget.show()

            self._update_header_badges(node)

            from usd_composer.ui.parameters.solaris_ui import create_node_editor_widget

            custom_w = create_node_editor_widget(
                node=node,
                update_param_fn=self._update_param,
                interactive_fn=self._on_interactive_param,
                action_fn=self._on_node_action_clicked,
                parent=self,
            )
            if custom_w is not None:
                self.param_widgets["__custom_node_widget__"] = custom_w
                if hasattr(custom_w, "_widget_by_param") and isinstance(custom_w._widget_by_param, dict):
                    for k, w in custom_w._widget_by_param.items():
                        self.param_widgets.setdefault(k, w)
                if hasattr(custom_w, "_label_by_param") and isinstance(custom_w._label_by_param, dict):
                    for k, lbl in custom_w._label_by_param.items():
                        self._param_labels.setdefault(k, lbl)
                self.form_layout.addRow(custom_w)
                self.refresh_driven_inputs()
                return

            self._rebound_node_type = (node.node_type, getattr(node, "signature", ""))

            # Build dynamic widgets for each parameter via central factory (supporting join_next horizontal rows & show_label)
            params_seq = list(node.parameters.values())
            idx_p = 0
            while idx_p < len(params_seq):
                param = params_seq[idx_p]
                if getattr(param, "hidden", False):
                    idx_p += 1
                    continue
                show_lbl = bool(getattr(param, "show_label", True))
                if is_full_width_param(param) or (
                    param.param_type in (ParamType.BUTTON, ParamType.LABEL)
                    and not show_lbl
                    and not getattr(param, "join_next", False)
                ):
                    widget = self._create_widget_for_param(param)
                    self.param_widgets[param.name] = widget
                    self._param_labels[param.name] = create_clickable_label(
                        param=param, target_widget=widget, node=self.current_node,
                        update_param_fn=self._update_param, parent=self,
                    )
                    self.form_layout.addRow(widget)
                    idx_p += 1
                    continue

                run = [param]
                while getattr(run[-1], "join_next", False) and (idx_p + len(run)) < len(params_seq):
                    nxt = params_seq[idx_p + len(run)]
                    if getattr(nxt, "hidden", False) or is_full_width_param(nxt):
                        break
                    run.append(nxt)

                if len(run) == 1:
                    widget = self._create_widget_for_param(param)
                    self.param_widgets[param.name] = widget
                    label = create_clickable_label(
                        param=param, target_widget=widget, node=self.current_node,
                        update_param_fn=self._update_param, parent=self,
                    )
                    self._param_labels[param.name] = label
                    if show_lbl and param.param_type != ParamType.LABEL:
                        self.form_layout.addRow(label, widget)
                    else:
                        self.form_layout.addRow(widget)
                else:
                    row_w = QWidget(self)
                    hl = QHBoxLayout(row_w)
                    hl.setContentsMargins(0, 0, 0, 0)
                    hl.setSpacing(6)
                    first_lbl = None
                    for r_i, rp in enumerate(run):
                        rw = self._create_widget_for_param(rp)
                        r_show = bool(getattr(rp, "show_label", True))
                        is_r_inline = bool(getattr(rp, "inline", False) or getattr(rp, "widget_hint", None) == "inline_checkbox")
                        if rp.param_type == ParamType.BOOL and isinstance(rw, QCheckBox) and (is_r_inline or r_i > 0 and r_show):
                            rw.setText(rp.label)
                        self.param_widgets[rp.name] = rw
                        rlbl = create_clickable_label(
                            param=rp, target_widget=rw, node=self.current_node,
                            update_param_fn=self._update_param, parent=self if r_i == 0 else row_w,
                        )
                        self._param_labels[rp.name] = rlbl
                        if r_i == 0:
                            if r_show and rp.param_type != ParamType.LABEL and not (rp.param_type == ParamType.BOOL and is_r_inline):
                                first_lbl = rlbl
                        elif (
                            r_show
                            and rp.param_type not in (ParamType.BOOL, ParamType.BUTTON, ParamType.LABEL)
                            and rp.label
                        ):
                            hl.addWidget(rlbl)
                        stretch = 1 if rp.param_type not in (ParamType.BOOL, ParamType.BUTTON) else 0
                        hl.addWidget(rw, stretch)
                    if first_lbl is not None:
                        self.form_layout.addRow(first_lbl, row_w)
                    else:
                        self.form_layout.addRow(row_w)
                idx_p += len(run)

            # Wire enable/enabled_when_param/enabled_when_equals dimming on generic nodes
            for p_name, param in node.parameters.items():
                has_dep = (
                    getattr(param, "enable_param", None)
                    or getattr(param, "enabled_when_param", None)
                    or getattr(param, "enabled_when_equals", None)
                )
                if has_dep and p_name in self.param_widgets:
                    target_w = self.param_widgets[p_name]
                    target_lbl = self._param_labels.get(p_name)
                    apply_row_dimmed(target_w, target_lbl, eval_param_enabled(node, param, self.param_widgets))
                    for dep_key in (
                        getattr(param, "enable_param", None),
                        getattr(param, "enabled_when_param", None),
                        (getattr(param, "enabled_when_equals", None) or (None, None))[0],
                    ):
                        src_w = self.param_widgets.get(dep_key) if dep_key else None
                        if isinstance(src_w, QCheckBox):
                            src_w.toggled.connect(
                                lambda _v, n=node, prm=param, tw=target_w, tl=target_lbl: apply_row_dimmed(
                                    tw, tl, eval_param_enabled(n, prm, self.param_widgets)
                                )
                            )
                        elif isinstance(src_w, QComboBox):
                            src_w.currentTextChanged.connect(
                                lambda _v, n=node, prm=param, tw=target_w, tl=target_lbl: apply_row_dimmed(
                                    tw, tl, eval_param_enabled(n, prm, self.param_widgets)
                                )
                            )

            # Declarative node action buttons (e.g. ROP USD Export), skipping buttons already in parameters
            for action in node.get_actions():
                if action.name in node.parameters or action.name in self.param_widgets:
                    continue
                btn = QPushButton(action.label, self)
                if action.style:
                    btn.setStyleSheet(action.style)
                btn.clicked.connect(lambda _=False, a_name=action.name: self._on_node_action_clicked(a_name))
                self.bottom_layout.addWidget(btn)
            self.refresh_driven_inputs()
        finally:
            self.scroll_area.setUpdatesEnabled(True)

    def refresh_driven_inputs(self) -> None:
        """Disables and visually badges shader parameters driven by incoming node connections."""
        node = self.current_node
        if node is None:
            return
        if hasattr(self, "name_edit") and shiboken6.isValid(self.name_edit) and not self.name_edit.hasFocus():
            cur_n = str(getattr(node, "name", "") or "")
            if cur_n and self.name_edit.text() != cur_n:
                self.name_edit.blockSignals(True)
                self.name_edit.setText(cur_n)
                self.name_edit.blockSignals(False)
        if not hasattr(node, "get_driven_inputs"):
            return
        try:
            driven = node.get_driven_inputs() or {}
        except Exception:
            driven = {}

        for p_name, w in list(self.param_widgets.items()):
            if p_name == "__custom_node_widget__" or w is None or not shiboken6.isValid(w):
                continue
            lbl = self._param_labels.get(p_name)
            if lbl is not None and not shiboken6.isValid(lbl):
                lbl = None
            param = node.parameters.get(p_name) if hasattr(node, "parameters") else None
            base_lbl = str(getattr(param, "label", "") or p_name)
            base_tip = str(getattr(param, "help_text", "") or "")
            is_driven = p_name in driven

            if is_driven:
                src_desc = driven[p_name]
                tip = f"Driven by {src_desc} (disconnect wire to edit)"
                w.setEnabled(False)
                w.setToolTip(tip)
                w.setProperty("_driven_by_wire", True)
                if lbl is not None:
                    if lbl.property("_orig_driven_style") is None:
                        lbl.setProperty("_orig_driven_style", lbl.styleSheet() or "")
                    lbl.setText(f"\u2190 {base_lbl}")
                    lbl.setStyleSheet("color: #56d4e8; font-style: italic;")
                    lbl.setToolTip(tip)
            elif w.property("_driven_by_wire"):
                w.setProperty("_driven_by_wire", False)
                w.setEnabled(True)
                w.setToolTip(base_tip)
                if lbl is not None:
                    lbl.setText(base_lbl)
                    orig_ss = lbl.property("_orig_driven_style")
                    lbl.setStyleSheet(orig_ss if isinstance(orig_ss, str) else "")
                    lbl.setToolTip(base_tip)

    def _get_live_param(self, pname: str, fallback: Parameter) -> Parameter:
        if self.current_node and pname in self.current_node.parameters:
            return self.current_node.parameters[pname]
        return fallback

    def _create_widget_for_param(self, param: Parameter) -> QWidget:
        return create_parameter_widget(
            param=param,
            node=self.current_node,
            update_param_fn=self._update_param,
            interactive_fn=self._on_interactive_param,
            action_fn=self._on_node_action_clicked,
            resolve_param_fn=self._get_live_param,
            parent=self,
        )

    def _update_param(self, param: Parameter, new_val):
        if self.current_node and param.name in self.current_node.parameters:
            param = self.current_node.parameters[param.name]
        old_val = self._interactive_initial_values.pop(param.name, param.value)
        if old_val == new_val:
            return

        matching_nodes = [
            n for n in self.selected_nodes
            if n.node_type == self.current_node.node_type and param.name in n.parameters
        ] if self.current_node and self.selected_nodes else ([self.current_node] if self.current_node else [])

        if not matching_nodes and self.current_node:
            matching_nodes = [self.current_node]

        if self.current_node and hasattr(self.current_node, "sync_coupled_parameters"):
            coupled = self.current_node.sync_coupled_parameters(param.name, new_val)
            for c_name, c_val in coupled.items():
                cw = self.param_widgets.get(c_name)
                if cw:
                    sync_widget_value(cw, c_val)

        if len(matching_nodes) > 1 and self.undo_stack:
            from usd_composer.core.undo import SetParameterCommand
            main_win = self.window()
            self.undo_stack.beginMacro(f"Batch change {param.name}")
            for mn in matching_nodes:
                key = (mn.id, param.name)
                m_old = self._interactive_initial_values_batch.pop(key, mn.parameters[param.name].value)
                self.undo_stack.push(SetParameterCommand(mn, param.name, m_old, new_val, main_window=main_win))
            self.undo_stack.endMacro()
            self._interactive_initial_values.pop(param.name, None)
        elif self.undo_stack and self.current_node and hasattr(self.current_node, "graph"):
            from usd_composer.core.undo import SetParameterCommand
            main_win = self.window()
            self._interactive_initial_values_batch.pop((self.current_node.id, param.name), None)
            self.undo_stack.push(SetParameterCommand(self.current_node, param.name, old_val, new_val, main_window=main_win))
        elif self.undo_stack and self.current_node and not hasattr(self.current_node, "graph"):
            from usd_composer.core.undo import SetMaterialParameterCommand
            main_win = self.window()
            lib, _owner_b, _mnet_panel, mtlx_scene = self._resolve_material_network_owner(self.current_node)
            self._interactive_initial_values_batch.pop((self.current_node.id, param.name), None)
            self.undo_stack.push(
                SetMaterialParameterCommand(
                    self.current_node,
                    param.name,
                    old_val,
                    new_val,
                    library_node=lib,
                    mtlx_scene=mtlx_scene,
                    main_window=main_win,
                )
            )
            self.parameter_changed.emit(self.current_node.id, param.name, new_val)
            if (
                getattr(self.current_node, "spec_id", "") == "mdl:CustomMDL"
                and param.name in ("mdl_file", "mdl_subidentifier")
            ):
                self.set_node(self.current_node)
        else:
            for mn in matching_nodes:
                self._interactive_initial_values_batch.pop((mn.id, param.name), None)
                mn.set_param_value(param.name, new_val, mark_dirty=True)
                self.parameter_changed.emit(mn.id, param.name, new_val)
            self._interactive_initial_values.pop(param.name, None)
            if (
                self.current_node is not None
                and getattr(self.current_node, "spec_id", "") == "mdl:CustomMDL"
                and param.name in ("mdl_file", "mdl_subidentifier")
            ):
                self.set_node(self.current_node)

    def _on_interactive_param(self, param: Parameter, new_val):
        if param.name not in self._interactive_initial_values and self.current_node:
            self._interactive_initial_values[param.name] = param.value

        matching_nodes = [
            n for n in self.selected_nodes
            if n.node_type == self.current_node.node_type and param.name in n.parameters
        ] if self.current_node and self.selected_nodes else ([self.current_node] if self.current_node else [])

        for mn in matching_nodes:
            key = (mn.id, param.name)
            if key not in self._interactive_initial_values_batch:
                self._interactive_initial_values_batch[key] = mn.parameters[param.name].value
            mn.parameters[param.name].set_value_silent(new_val)
            self.parameter_interactive_changed.emit(mn.id, param.name, new_val)

    def sync_from_node(self):
        """Refreshes all parameter widgets to display current node parameter values."""
        if not self.current_node:
            return
        if hasattr(self, "name_edit") and shiboken6.isValid(self.name_edit) and not self.name_edit.hasFocus():
            cur_n = str(getattr(self.current_node, "name", "") or "")
            if cur_n and self.name_edit.text() != cur_n:
                self.name_edit.blockSignals(True)
                self.name_edit.setText(cur_n)
                self.name_edit.blockSignals(False)
        custom_w = self.param_widgets.get("__custom_node_widget__")
        if custom_w is not None:
            if hasattr(custom_w, "sync_from_node"):
                custom_w.sync_from_node()
            elif hasattr(custom_w, "refresh_from_node"):
                custom_w.refresh_from_node()
            return
        for name, param in self.current_node.parameters.items():
            w = self.param_widgets.get(name)
            if w:
                sync_widget_value(w, param.value)
                apply_row_dimmed(w, self._param_labels.get(name), eval_param_enabled(self.current_node, param, self.param_widgets))

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Wheel and (
            watched is self.scroll_area or watched is self.scroll_area.viewport()
        ):
            from usd_composer.ui.parameters.widget_factory import HoudiniNumericEdit
            if HoudiniNumericEdit._active_mmb_editor is not None:
                event.accept()
                return True
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event: QKeyEvent):
        # Undo: Ctrl+Z
        if event.matches(QKeySequence.Undo) or (event.key() == Qt.Key_Z and event.modifiers() == Qt.ControlModifier):
            if self.undo_stack:
                self.undo_stack.undo()
                event.accept()
                return

        # Redo: Ctrl+Y or Ctrl+Shift+Z
        if (
            event.matches(QKeySequence.Redo)
            or (event.key() == Qt.Key_Y and event.modifiers() == Qt.ControlModifier)
            or (event.key() == Qt.Key_Z and event.modifiers() == (Qt.ControlModifier | Qt.ShiftModifier))
        ):
            if self.undo_stack:
                self.undo_stack.redo()
                event.accept()
                return
        super().keyPressEvent(event)

    def refresh_resolved_displays(self):
        """Refreshes any parameter widgets currently displaying resolved expressions."""
        custom_w = self.param_widgets.get("__custom_node_widget__")
        if custom_w is not None and hasattr(custom_w, "refresh_from_node"):
            custom_w.refresh_from_node()
        for w in self.form_container.findChildren(QWidget):
            if hasattr(w, "is_resolved_view") and w.is_resolved_view() and hasattr(w, "_update_resolved_display"):
                w._update_resolved_display()

    def _update_signature_bar(self, node):
        sigs = node.get_available_signatures() if hasattr(node, "get_available_signatures") else []
        if sigs:
            self.signature_combo.blockSignals(True)
            self.signature_combo.clear()
            self.signature_combo.addItems(sigs)
            cur = getattr(node, "signature", "")
            if cur in sigs:
                self.signature_combo.setCurrentText(cur)
            self.signature_combo.blockSignals(False)
            self.signature_widget.show()
        else:
            self.signature_widget.hide()

    def _on_signature_changed(self, new_sig: str):
        node = self.current_node
        if node is None or not new_sig or not hasattr(node, "set_signature"):
            return
        lib, _owner_b, _mnet_panel, mtlx_scene = self._resolve_material_network_owner(node)
        if self.undo_stack is not None and lib is not None and mtlx_scene is not None:
            import copy
            from usd_composer.ui.material_network.scene import MaterialNetworkSnapshotCommand
            before = copy.deepcopy(lib.material_network.to_dict())
            if not node.set_signature(new_sig):
                return
            if hasattr(mtlx_scene, "refresh_node_ports"):
                mtlx_scene.refresh_node_ports(node.id)
            after = copy.deepcopy(lib.material_network.to_dict())
            main_win = self.window()
            if main_win is not None:
                main_win._undo_cmd_handled_cook = True
            self.undo_stack.push(
                MaterialNetworkSnapshotCommand(
                    mtlx_scene, lib, before, after, f"Change Signature: {node.name}"
                )
            )
            lib.mark_dirty()
            if main_win is not None and hasattr(main_win, "graph"):
                main_win.graph._mark_node_and_downstream_dirty(lib.id)
            self._rebound_node_type = None
            self.set_node(node)
            self.parameter_changed.emit(node.id, "__signature__", new_sig)
            return
        if node.set_signature(new_sig):
            self._rebound_node_type = None
            self.set_node(node)
            self.parameter_changed.emit(node.id, "__signature__", new_sig)

    def _resolve_material_network_owner(self, target_obj: Any):
        """Returns (lib_node, owner_builder, mtlx_panel, mtlx_scene) for a MaterialBuilder/ShaderNodeInstance."""
        from usd_composer.core.material_network import MaterialBuilder, ShaderNodeInstance

        main_win = self.window()
        ws = getattr(main_win, "workspace", None) if main_win is not None else None
        if ws is not None and hasattr(ws, "get_instances_by_type"):
            for m_inst in ws.get_instances_by_type("node_editor"):
                ne = getattr(m_inst, "widget", None)
                mnet = getattr(ne, "material_panel", None) if ne is not None else None
                lib = getattr(mnet, "current_library_node", None) if mnet is not None else None
                sc = getattr(mnet, "scene", None) if mnet is not None else None
                if lib is None:
                    continue
                if isinstance(target_obj, MaterialBuilder) and target_obj.id in lib.material_network.builders:
                    return lib, None, mnet, sc
                if isinstance(target_obj, ShaderNodeInstance):
                    b = sc.get_active_builder() if sc is not None else None
                    if b is not None and target_obj.id in b.nodes:
                        return lib, b, mnet, sc
                    for b_cand in lib.material_network.builders.values():
                        if target_obj.id in b_cand.nodes:
                            return lib, b_cand, mnet, sc

        # Fallback: scan graph nodes even without workspace
        graph = getattr(main_win, "graph", None) if main_win is not None else None
        if graph is not None:
            for gnode in graph.nodes.values():
                mnet_g = getattr(gnode, "material_network", None)
                if mnet_g is None:
                    continue
                if isinstance(target_obj, MaterialBuilder) and target_obj.id in mnet_g.builders:
                    return gnode, None, None, None
                if isinstance(target_obj, ShaderNodeInstance):
                    for b_cand in mnet_g.builders.values():
                        if target_obj.id in b_cand.nodes:
                            return gnode, b_cand, None, None

        return None, getattr(target_obj, "_builder", None), None, None

    def _on_name_edited(self):
        if not self.current_node:
            return
        raw_name = self.name_edit.text().strip()
        old_name = self.current_node.name
        if not raw_name:
            self.name_edit.blockSignals(True)
            self.name_edit.setText(old_name)
            self.name_edit.blockSignals(False)
            return

        main_win = self.window()
        undo_stack = getattr(main_win, "undo_stack", None)

        if not hasattr(self.current_node, "graph"):
            from usd_composer.core.material_network import (
                MaterialBuilder,
                ShaderNodeInstance,
                _unique_name_in,
                sanitize_usd_identifier,
            )

            lib, owner_b, mnet_panel, mtlx_scene = self._resolve_material_network_owner(self.current_node)
            if isinstance(self.current_node, MaterialBuilder) and lib is not None:
                others = {
                    b.name for bid, b in lib.material_network.builders.items()
                    if bid != self.current_node.id
                }
                final_name = _unique_name_in(others, raw_name)
            elif isinstance(self.current_node, ShaderNodeInstance) and owner_b is not None:
                others = {
                    n.name for nid, n in owner_b.nodes.items()
                    if nid != self.current_node.id
                }
                final_name = _unique_name_in(others, raw_name)
            else:
                final_name = sanitize_usd_identifier(raw_name, old_name)

            if self.name_edit.text() != final_name:
                self.name_edit.blockSignals(True)
                self.name_edit.setText(final_name)
                self.name_edit.blockSignals(False)

            if final_name == old_name:
                return

            if undo_stack is not None and isinstance(self.current_node, (MaterialBuilder, ShaderNodeInstance)):
                from usd_composer.core.undo import RenameNodeCommand
                undo_stack.push(
                    RenameNodeCommand(
                        self.current_node,
                        old_name,
                        final_name,
                        panel=self,
                        library_node=lib,
                        mtlx_scene=mtlx_scene,
                        mtlx_panel=mnet_panel,
                    )
                )
            else:
                self.current_node.name = final_name
                if mtlx_scene is not None and shiboken6.isValid(mtlx_scene):
                    nid = getattr(self.current_node, "id", None)
                    it = mtlx_scene.builder_items.get(nid) or mtlx_scene.shader_items.get(nid)
                    if it is not None and shiboken6.isValid(it) and shiboken6.isValid(it.title_item):
                        it.title_item.setPlainText(final_name)
                        it.update()
                if mnet_panel is not None and shiboken6.isValid(mnet_panel):
                    mnet_panel._update_header()
                self.node_renamed.emit(old_name, final_name)
            return

        new_name = raw_name
        if new_name != old_name:
            graph = getattr(main_win, "graph", None)
            if graph is not None and any(
                n is not self.current_node and n.name == new_name
                for n in graph.nodes.values()
            ):
                self.name_edit.blockSignals(True)
                self.name_edit.setText(old_name)
                self.name_edit.blockSignals(False)
                return
            scene = getattr(getattr(main_win, "node_view", None), "node_scene", None)
            if undo_stack is not None:
                from usd_composer.core.undo import RenameNodeCommand
                undo_stack.push(
                    RenameNodeCommand(
                        self.current_node,
                        old_name,
                        new_name,
                        graph=graph,
                        panel=self,
                        scene=scene,
                    )
                )
            else:
                self.current_node.name = new_name
                self.node_renamed.emit(old_name, new_name)

    def _on_node_action_clicked(self, action_name: str):
        if not self.current_node:
            return
        from PySide6.QtCore import QCoreApplication
        from usd_composer.core.busy_progress import busy_scope

        main_win = self.window()
        title = getattr(self.current_node, "nice_name", self.current_node.name)
        busy_label = f"{title}: {action_name.replace('_', ' ').title()}..."
        ev = getattr(main_win, "evaluator", None)
        cur_frame = float(
            getattr(getattr(main_win, "transport_bar", None), "current_frame", 0.0) or 0.0
        )
        proj_path = getattr(getattr(main_win, "project", None), "file_path", None)

        with busy_scope(busy_label):
            stage = None
            if ev is not None:
                stage = ev.evaluate_to_node(self.current_node.id, time_code=cur_frame)
            success, msg = self.current_node.execute_action(
                action_name,
                {
                    "stage": stage,
                    "main_window": main_win,
                    "panel": self,
                    "evaluator": ev,
                    "current_frame": cur_frame,
                    "project_file_path": proj_path,
                    "event_pump": QCoreApplication.processEvents,
                },
            )

        self._update_header_badges(self.current_node)
        node_scene = getattr(getattr(main_win, "node_view", None), "node_scene", None) or getattr(
            main_win, "shared_node_scene", None
        )
        if node_scene is not None and hasattr(node_scene, "sync_node_error_states"):
            node_scene.sync_node_error_states()
        sb = getattr(main_win, "status_bar", None)
        if sb is not None:
            first_line = str(msg or "").splitlines()[0] if msg else ("Done" if success else "Error")
            sb.showMessage(f"{title}: {first_line}", 5000)

        if success:
            if action_name in ("reload_files", "trust_script"):
                if action_name == "trust_script":
                    g = getattr(main_win, "graph", None)
                    if g is not None and hasattr(g, "_mark_node_and_downstream_dirty"):
                        g._mark_node_and_downstream_dirty(self.current_node.id)
                if hasattr(main_win, "_cook_graph"):
                    main_win._cook_graph()
                if action_name == "reload_files":
                    return
            QMessageBox.information(self, title, msg)
        else:
            QMessageBox.critical(self, f"{title} Error", msg)
