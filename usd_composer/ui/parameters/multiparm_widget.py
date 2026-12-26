"""Multiparm widget for Set Variant node (Primitive Path + dynamic Variant Set & Variant Name dropdowns)."""

from __future__ import annotations
from typing import Any, Dict, List, Optional
from pxr import Sdf, Usd
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from usd_composer.core.parameters import Parameter, ParamType
from usd_composer.nodes.base import BaseNode
from usd_composer.ui.parameters.expression_completer import resolve_stage_for_widget
from usd_composer.ui.parameters.widget_factory import (
    BaseMultiparmWidget,
    ClickableParamLabel,
    CollapsibleSectionCard,
    create_field_editor,
    register_widget_hint,
)


def _make_prim_picker_button(tooltip: str, on_click, parent: Optional[QWidget] = None) -> QPushButton:
    btn = QPushButton("▼", parent)
    btn.setFixedSize(20, 20)
    btn.setStyleSheet("padding: 0px;")
    btn.setToolTip(tooltip)
    btn.clicked.connect(on_click)
    return btn


class _VariantRowWidget(QWidget):
    changed = Signal()

    def __init__(
        self,
        entry: Dict[str, Any],
        node: Optional[BaseNode],
        param: Optional[Parameter],
        parent=None,
    ):
        super().__init__(parent)
        self.node = node
        self.param = param

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(3)

        # Row 1: Primitive Path + Picker
        r1 = QHBoxLayout()
        r1.setSpacing(4)
        self.prim_edit = create_field_editor(
            ParamType.PRIM_PATH,
            str(entry.get("prim_path", "") or ""),
            node=node,
            param=param,
            parent=self,
        )
        prim_lbl = ClickableParamLabel("Prim:", parent=self)
        prim_lbl.set_resolved_toggle_enabled(True)
        prim_lbl.clicked.connect(self.prim_edit.toggle_resolved_view)
        r1.addWidget(prim_lbl)
        r1.addWidget(self.prim_edit, 1)

        self.btn_pick = _make_prim_picker_button("Select primitive from incoming stage", self._show_prim_menu, self)
        r1.addWidget(self.btn_pick)
        root.addLayout(r1)

        # Row 2: Variant Set + Variant Name
        r2 = QHBoxLayout()
        r2.setSpacing(4)
        r2.addWidget(QLabel("Set:"))
        self.vset_combo = create_field_editor(ParamType.CHOICE, None, options=[], parent=self)
        r2.addWidget(self.vset_combo, 1)

        r2.addWidget(QLabel("Variant:"))
        self.vname_combo = create_field_editor(ParamType.CHOICE, None, options=[], parent=self)
        r2.addWidget(self.vname_combo, 1)
        root.addLayout(r2)

        self._populating = False
        self._populate_vsets(
            preferred_set=str(entry.get("variant_set", "") or ""),
            preferred_name=str(entry.get("variant_name", "") or ""),
        )

        self.prim_edit.editingFinished.connect(self._on_prim_changed)
        self.prim_edit.returnPressed.connect(self._on_prim_changed)
        self.vset_combo.currentTextChanged.connect(self._on_vset_changed)
        self.vname_combo.currentTextChanged.connect(self._on_vname_changed)

    def _get_prim(self) -> Optional[Usd.Prim]:
        stage = resolve_stage_for_widget(self, self.node)
        raw = self.prim_edit.get_raw_value().strip()
        if not stage or not raw:
            return None
        try:
            cand = raw if raw.startswith("/") else "/" + raw
            if not Sdf.Path.IsValidPathString(cand):
                return None
            sdf_p = Sdf.Path(cand)
            if sdf_p.IsPrimPath():
                p = stage.GetPrimAtPath(sdf_p)
                if p and p.IsValid():
                    return p
        except Exception:
            pass
        return None

    def _show_prim_menu(self):
        stage = resolve_stage_for_widget(self, self.node)
        menu = QMenu(self)
        if not stage:
            act = menu.addAction("(No incoming stage)")
            act.setEnabled(False)
        else:
            with_variants = []
            others = []
            for prim in stage.TraverseAll():
                if not prim.IsValid() or prim.IsPseudoRoot():
                    continue
                p_str = prim.GetPath().pathString
                if prim.HasVariantSets():
                    with_variants.append(p_str)
                else:
                    others.append(p_str)
            for p_str in with_variants:
                act = menu.addAction(f"{p_str}  [variants]")
                act.triggered.connect(lambda _=False, path=p_str: self._pick_prim(path))
            if with_variants and others:
                menu.addSeparator()
            for p_str in others[:50]:
                act = menu.addAction(p_str)
                act.triggered.connect(lambda _=False, path=p_str: self._pick_prim(path))
            if not with_variants and not others:
                act = menu.addAction("(Empty stage)")
                act.setEnabled(False)
        menu.exec(self.btn_pick.mapToGlobal(self.btn_pick.rect().bottomLeft()))

    def _pick_prim(self, path: str):
        self.prim_edit.setText(path)
        if hasattr(self.prim_edit, "_raw_value"):
            self.prim_edit._raw_value = path
        self._on_prim_changed()

    def _populate_vsets(self, preferred_set: str = "", preferred_name: str = ""):
        self._populating = True
        try:
            self.vset_combo.clear()
            prim = self._get_prim()
            if prim and prim.HasVariantSets():
                names = list(prim.GetVariantSets().GetNames())
                self.vset_combo.addItems(names)
                if preferred_set in names:
                    self.vset_combo.setCurrentText(preferred_set)
                elif names:
                    self.vset_combo.setCurrentIndex(0)
            self._populate_vnames(preferred_name=preferred_name)
        finally:
            self._populating = False

    def _populate_vnames(self, preferred_name: str = ""):
        was_pop = self._populating
        self._populating = True
        try:
            self.vname_combo.clear()
            prim = self._get_prim()
            vset_name = self.vset_combo.currentText().strip()
            if prim and vset_name and prim.GetVariantSets().HasVariantSet(vset_name):
                vset = prim.GetVariantSets().GetVariantSet(vset_name)
                variants = list(vset.GetVariantNames())
                self.vname_combo.addItems(variants)
                if preferred_name in variants:
                    self.vname_combo.setCurrentText(preferred_name)
                else:
                    cur_sel = vset.GetVariantSelection()
                    if cur_sel in variants:
                        self.vname_combo.setCurrentText(cur_sel)
                    elif variants:
                        self.vname_combo.setCurrentIndex(0)
        finally:
            self._populating = was_pop

    def _on_prim_changed(self):
        if self._populating:
            return
        self._populate_vsets(
            preferred_set=self.vset_combo.currentText(),
            preferred_name=self.vname_combo.currentText(),
        )
        self.changed.emit()

    def _on_vset_changed(self, _text: str):
        if self._populating:
            return
        self._populate_vnames(preferred_name="")
        self.changed.emit()

    def _on_vname_changed(self, _text: str):
        if self._populating:
            return
        self.changed.emit()

    def to_dict(self) -> Dict[str, str]:
        return {
            "prim_path": self.prim_edit.get_raw_value().strip(),
            "variant_set": self.vset_combo.currentText().strip(),
            "variant_name": self.vname_combo.currentText().strip(),
        }


class _RowWidgetMultiparmBase(BaseMultiparmWidget):
    """Shared row-widget list plumbing for multiparms backed by per-card QWidget subclasses."""

    _count_label: str = ""
    _item_prefix: str = ""

    def __init__(self, entries: Optional[List[Dict[str, Any]]], node: Optional[BaseNode], param: Optional[Parameter], parent=None):
        self._rows: List[QWidget] = []
        super().__init__(
            count_label=self._count_label,
            item_prefix=self._item_prefix,
            node=node,
            param=param,
            entries=entries,
            set_param_fn=None,
            parent=parent,
        )

    def _create_row_widget(self, entry: Dict[str, Any], parent: QWidget) -> QWidget:
        raise NotImplementedError

    def _before_rebuild(self) -> None:
        self._rows.clear()

    def _build_card_body(self, idx: int, entry: Dict[str, Any], card: CollapsibleSectionCard) -> None:
        row = self._create_row_widget(entry, card.body)
        row.changed.connect(self._on_row_changed)
        card.body_layout.addWidget(row)
        self._rows.append(row)

    def _on_row_changed(self) -> None:
        self._entries = [r.to_dict() for r in self._rows]
        self.valueChanged.emit([dict(e) for e in self._entries])

    def get_value(self) -> List[Dict[str, Any]]:
        return [r.to_dict() for r in self._rows]


class SetVariantMultiparmWidget(_RowWidgetMultiparmBase):
    """Multiparm container widget for managing multiple Set Variant rows via BaseMultiparmWidget."""

    _count_label = "Number of Variants"
    _item_prefix = "Variant"

    def _default_entry(self, next_index: int) -> Dict[str, Any]:
        return {"prim_path": "", "variant_set": "", "variant_name": ""}

    def _create_row_widget(self, entry: Dict[str, Any], parent: QWidget) -> QWidget:
        return _VariantRowWidget(entry, self.node, self.param, parent)


class _CollectionRowWidget(QWidget):
    changed = Signal()

    def __init__(
        self,
        entry: Dict[str, Any],
        node: Optional[BaseNode],
        param: Optional[Parameter] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.node = node
        self.param = param

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(3)

        # Row 1: Enabled checkbox + Collection Name
        r1 = QHBoxLayout()
        r1.setSpacing(4)
        self.chk_enabled = create_field_editor(
            ParamType.BOOL,
            bool(entry.get("enabled", True)),
            on_commit=lambda _v: self.changed.emit(),
            parent=self,
        )
        r1.addWidget(self.chk_enabled)

        self.name_edit = create_field_editor(
            ParamType.STRING,
            str(entry.get("collection_name", "Hello") or ""),
            node=node,
            param=param,
            on_commit=lambda _v: self.changed.emit(),
            parent=self,
        )
        name_lbl = ClickableParamLabel("Collection Name:", parent=self)
        name_lbl.set_resolved_toggle_enabled(True)
        name_lbl.clicked.connect(self.name_edit.toggle_resolved_view)
        r1.addWidget(name_lbl)
        r1.addWidget(self.name_edit, 1)
        root.addLayout(r1)

        # Row 2: Primitives label + picker + CodeEditorWidget via widget_factory
        r2_hdr = QHBoxLayout()
        r2_hdr.addWidget(QLabel("Primitives:"))
        r2_hdr.addStretch()
        self.btn_pick = _make_prim_picker_button(
            "Append primitive from stage",
            lambda: self._show_prim_menu(self.prims_edit, self.btn_pick),
            self,
        )
        r2_hdr.addWidget(self.btn_pick)
        root.addLayout(r2_hdr)

        self.prims_edit = create_field_editor(
            ParamType.TEXT,
            str(entry.get("primitives", "") or ""),
            node=node,
            param=param,
            on_commit=lambda _v: self.changed.emit(),
            parent=self,
        )
        root.addWidget(self.prims_edit)

        # Row 3: Pattern Is USD Path Expression & Add Exclusions
        self.chk_expr = create_field_editor(
            ParamType.BOOL,
            bool(entry.get("use_path_expression", False)),
            label="Pattern Is USD Path Expression",
            on_commit=lambda _v: self.changed.emit(),
            parent=self,
        )
        root.addWidget(self.chk_expr)

        self.chk_excl = create_field_editor(
            ParamType.BOOL,
            bool(entry.get("add_exclusions", False)),
            label="Add Exclusions",
            on_commit=self._on_excl_toggled,
            parent=self,
        )
        root.addWidget(self.chk_excl)

        # Row 4: Exclude Primitives (shown only when Add Exclusions is checked)
        self.excl_container = QWidget(self)
        excl_lay = QVBoxLayout(self.excl_container)
        excl_lay.setContentsMargins(0, 2, 0, 0)
        excl_lay.setSpacing(2)
        ehdr = QHBoxLayout()
        ehdr.addWidget(QLabel("Exclude Primitives:"))
        ehdr.addStretch()
        self.btn_pick_excl = _make_prim_picker_button(
            "Append excluded primitive from stage",
            lambda: self._show_prim_menu(self.excl_edit, self.btn_pick_excl),
            self.excl_container,
        )
        ehdr.addWidget(self.btn_pick_excl)
        excl_lay.addLayout(ehdr)
        self.excl_edit = create_field_editor(
            ParamType.TEXT,
            str(entry.get("exclude_primitives", "") or ""),
            node=node,
            param=param,
            on_commit=lambda _v: self.changed.emit(),
            parent=self.excl_container,
        )
        excl_lay.addWidget(self.excl_edit)
        self.excl_container.setVisible(self.chk_excl.isChecked())
        root.addWidget(self.excl_container)

    def _on_excl_toggled(self, checked: bool):
        self.excl_container.setVisible(checked)
        self.changed.emit()

    def _show_prim_menu(self, target_edit: QPlainTextEdit, btn: QPushButton):
        stage = resolve_stage_for_widget(self, self.node)
        menu = QMenu(self)
        if not stage:
            act = menu.addAction("(No stage)")
            act.setEnabled(False)
        else:
            count = 0
            for prim in stage.TraverseAll():
                if not prim.IsValid() or prim.IsPseudoRoot():
                    continue
                p_str = prim.GetPath().pathString
                act = menu.addAction(p_str)
                act.triggered.connect(lambda _=False, p=p_str, ed=target_edit: self._append_prim(ed, p))
                count += 1
                if count >= 60:
                    break
        menu.exec(btn.mapToGlobal(btn.rect().bottomLeft()))

    def _append_prim(self, target_edit: QPlainTextEdit, path: str):
        cur = target_edit.toPlainText().strip()
        target_edit.setPlainText(f"{cur}\n{path}" if cur else path)
        self.changed.emit()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.chk_enabled.isChecked(),
            "collection_name": self.name_edit.text().strip(),
            "primitives": self.prims_edit.toPlainText(),
            "expansion_rule": "explicitOnly",
            "use_path_expression": self.chk_expr.isChecked(),
            "add_exclusions": self.chk_excl.isChecked(),
            "exclude_primitives": self.excl_edit.toPlainText(),
        }


class CollectionMultiparmWidget(_RowWidgetMultiparmBase):
    """Multiparm container widget matching Houdini Solaris Collection LOP via BaseMultiparmWidget."""

    _count_label = "Number of Collections"
    _item_prefix = "Collection"

    def _default_entry(self, next_index: int) -> Dict[str, Any]:
        return {
            "enabled": True,
            "collection_name": f"collection{next_index + 1}",
            "primitives": "",
            "expansion_rule": "explicitOnly",
            "use_path_expression": False,
            "add_exclusions": False,
            "exclude_primitives": "",
        }

    def _create_row_widget(self, entry: Dict[str, Any], parent: QWidget) -> QWidget:
        return _CollectionRowWidget(entry, self.node, self.param, parent)


def _create_variants_multiparm(*, param, node, update_param_fn, parent=None, **_kw):
    entries = param.value if isinstance(param.value, list) else []
    mp = SetVariantMultiparmWidget(entries=entries, node=node, param=param, parent=parent)
    mp.valueChanged.connect(lambda val: update_param_fn(node.parameters.get(param.name, param) if node else param, val))
    return mp


def _create_collections_multiparm(*, param, node, update_param_fn, parent=None, **_kw):
    entries = param.value if isinstance(param.value, list) else []
    mp = CollectionMultiparmWidget(entries=entries, node=node, param=param, parent=parent)
    mp.valueChanged.connect(lambda val: update_param_fn(node.parameters.get(param.name, param) if node else param, val))
    return mp


register_widget_hint("variants", _create_variants_multiparm, full_width=True)
register_widget_hint("collections", _create_collections_multiparm, full_width=True)
