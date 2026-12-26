"""
Unified Houdini Solaris-matching Expression, Pattern, Attribute & Prim Path Autocomplete.

All `$`, `@`, `%`, and `/prim` token catalogs, completion popup UI (`ExpressionPopup`),
stage path/pattern resolution helpers, and `ExpressionLineEdit` live in this module.
"""

from __future__ import annotations

import re
from typing import Any, List, Optional, Set, Tuple, TYPE_CHECKING

from pxr import Sdf, Usd
from PySide6.QtCore import QModelIndex, QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import (
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
)

from usd_composer.core.expressions import ExpressionEngine

if TYPE_CHECKING:
    from usd_composer.core.parameters import Parameter
    from usd_composer.nodes.base import BaseNode


# =====================================================================
# CENTRALIZED EXPRESSION & PATTERN TOKEN CATALOGS ($, @, %, /prim)
# Note: `$` variables are pulled dynamically from
# `ExpressionEngine.get_registered_variables()`.
# =====================================================================

AT_TOKEN_CATALOG: List[Tuple[str, str]] = [
    ("@sourcename", "@sourcename — Source input node name"),
    ("@filename", "@filename — Referenced file stem"),
    ("@primname", "@primname — Current primitive name"),
    ("@primpath", "@primpath — Current primitive path"),
]

PERCENT_PATTERN_CATALOG: List[Tuple[str, str]] = [
    ("%type:", "%type:<UsdType>  - match by prim type"),
    ("%kind:", "%kind:<component|group|assembly|...>  - match by Kind"),
    ("%purpose:", "%purpose:<default|render|proxy|guide>  - match by Purpose"),
    ("%collection:", "%collection:<name>  - match stage collection"),
    ("%variant(", "%variant(set=val)  - match active variant selection"),
    ("%applies(", "%applies(SchemaAPI)  - match applied API schema"),
    ("%descendants(", "%descendants(pattern)  - all descendants"),
    ("%ancestors(", "%ancestors(pattern)  - all ancestors"),
    ("%children(", "%children(pattern)  - direct children"),
    ("%visible", "%visible  - visible prims"),
    ("%hidden", "%hidden  - invisible prims"),
    ("%active", "%active  - active prims"),
    ("%inactive", "%inactive  - inactive prims"),
    ("%instance", "%instance  - native USD instances"),
]

AUTOCOMPLETE_TRIGGER_CHARS: Tuple[str, ...] = ("$", "@", "%", "/", "(", ".")

_DEFAULT_TYPES: List[str] = [
    "Mesh", "Xform", "Cube", "Sphere", "Cone", "Cylinder", "Capsule",
    "Light", "DistantLight", "RectLight", "SphereLight", "DiskLight",
    "CylinderLight", "DomeLight", "Camera", "Curves", "Points",
    "PointInstancer", "Skeleton", "Material", "Scope",
]
_DEFAULT_KINDS: List[str] = ["component", "group", "assembly", "subcomponent", "model"]
_DEFAULT_PURPOSES: List[str] = ["default", "render", "proxy", "guide"]
_DEFAULT_SCHEMAS: List[str] = ["SkelBindingAPI", "MaterialBindingAPI", "LightAPI", "CollectionAPI"]


# =====================================================================
# STAGE RESOLUTION & COMPLETION HELPERS
# =====================================================================

def resolve_stage_for_widget(widget, node=None) -> Optional[Usd.Stage]:
    """Resolve the active USD Stage from the main window/viewport inspector or node cache."""
    if node is not None and hasattr(node, "get_incoming_stage"):
        st = node.get_incoming_stage()
        if st is not None:
            return st
    if widget is not None:
        try:
            win = widget.window()
            if hasattr(win, "_get_current_inspection_stage"):
                st = win._get_current_inspection_stage()
                if st is not None:
                    return st
            if hasattr(win, "workspace"):
                for inst in win.workspace.get_instances_by_type("viewport"):
                    if inst.widget and getattr(inst.widget, "stage", None):
                        return inst.widget.stage
        except Exception:
            pass
    if node is not None:
        st = getattr(node, "_last_stage", None)
        if st is not None:
            return st
        if hasattr(node, "get_stage"):
            return node.get_stage()
    return None


def get_stage_prim_paths(stage: Optional[Usd.Stage]) -> List[str]:
    """Return sorted non-root prim paths present on `stage`."""
    paths: List[str] = []
    if stage:
        try:
            for prim in stage.TraverseAll():
                if prim.IsValid() and not prim.IsPseudoRoot():
                    p_str = str(prim.GetPath())
                    if p_str and p_str != "/":
                        paths.append(p_str)
        except Exception:
            pass
    return sorted(list(set(paths)))


def compute_token_replacement(text_before: str, token: str) -> Optional[Tuple[int, str]]:
    """Return (replace_len, replacement_text) for a selected `/prim` path or `$VAR` token."""
    if token.startswith("/"):
        match = re.search(r"(/[A-Za-z0-9_/\-]*)$", text_before)
        if match:
            return len(match.group(1)), token
        return None
    match = re.search(r"(\$[A-Za-z0-9_]*)$", text_before)
    if match:
        return len(match.group(1)), f"${token}"
    return None


def _stage_collections(stage: Optional[Usd.Stage], prim: Optional[Usd.Prim] = None) -> List[str]:
    names: List[str] = []
    seen = set()
    if not stage and not prim:
        return names
    prims = [prim] if prim is not None else list(stage.TraverseAll())
    for p in prims:
        if not p or not p.IsValid() or p.IsPseudoRoot():
            continue
        for schema in p.GetAppliedSchemas():
            if schema.startswith("CollectionAPI:"):
                cname = schema[len("CollectionAPI:"):]
                if cname and cname not in seen:
                    seen.add(cname)
                    names.append(cname)
    return sorted(names)


def compute_pattern_completions(
    text_before: str,
    stage: Optional[Usd.Stage],
) -> Optional[Tuple[int, List[Tuple[str, str]]]]:
    """
    Returns (replace_len, [(insert_text, display_label), ...]) for the token before cursor,
    or None if no pattern completion applies.
    """
    if not text_before:
        return None

    # 1. Prim path followed by '.' (e.g. /collections. or /collections.collection:He)
    m_dot = re.search(r"(/[A-Za-z0-9_/\-]+)\.([A-Za-z0-9_:]*)$", text_before)
    if m_dot:
        prim_path, after_dot = m_dot.group(1), m_dot.group(2)
        prim = None
        if stage and Sdf.Path.IsValidPathString(prim_path):
            p = stage.GetPrimAtPath(Sdf.Path(prim_path))
            if p and p.IsValid():
                prim = p
        cols = _stage_collections(stage, prim=prim)
        if after_dot.startswith("collection:"):
            c_pref = after_dot[len("collection:"):].lower()
            items = [(c, c) for c in cols if c.lower().startswith(c_pref)]
            return (len(after_dot) - len("collection:"), items) if items else None
        all_opts: List[Tuple[str, str]] = [(".collection:", ".collection:<name>")]
        for c in cols:
            all_opts.append((f".collection:{c}", f".collection:{c}"))
        low = after_dot.lower()
        items = [(ins, lbl) for ins, lbl in all_opts if ins[1:].lower().startswith(low) or low in ins.lower()]
        return (len(after_dot) + 1, items) if items else None

    # 2. %kind:<prefix>
    m_kind = re.search(r"(%kind:)([A-Za-z0-9_]*)$", text_before)
    if m_kind:
        pref = m_kind.group(2).lower()
        items = [(k, k) for k in _DEFAULT_KINDS if k.startswith(pref)]
        return (len(m_kind.group(2)), items) if items else None

    # 3. %type:<prefix>
    m_type = re.search(r"(%type:)([A-Za-z0-9_]*)$", text_before)
    if m_type:
        pref = m_type.group(2).lower()
        types_set = list(_DEFAULT_TYPES)
        if stage:
            for p in stage.TraverseAll():
                if p.IsValid() and not p.IsPseudoRoot():
                    tn = p.GetTypeName()
                    if tn and tn not in types_set:
                        types_set.append(tn)
        items = [(t, t) for t in types_set if t.lower().startswith(pref)]
        return (len(m_type.group(2)), items) if items else None

    # 4. %purpose:<prefix>
    m_purp = re.search(r"(%purpose:)([A-Za-z0-9_]*)$", text_before)
    if m_purp:
        pref = m_purp.group(2).lower()
        items = [(p, p) for p in _DEFAULT_PURPOSES if p.startswith(pref)]
        return (len(m_purp.group(2)), items) if items else None

    # 5. %collection:<prefix>
    m_col = re.search(r"(%collection:)([A-Za-z0-9_]*)$", text_before)
    if m_col:
        pref = m_col.group(2).lower()
        cols = _stage_collections(stage, prim=None)
        items = [(c, c) for c in cols if c.lower().startswith(pref)]
        return (len(m_col.group(2)), items) if items else None

    # 6. %applies(<prefix>
    m_app = re.search(r"(%applies\()([A-Za-z0-9_]*)$", text_before)
    if m_app:
        pref = m_app.group(2).lower()
        schemas = list(_DEFAULT_SCHEMAS)
        if stage:
            for p in stage.TraverseAll():
                if p.IsValid():
                    for s in p.GetAppliedSchemas():
                        base = s.split(":", 1)[0]
                        if base and base not in schemas:
                            schemas.append(base)
        items = [(f"{s})", s) for s in schemas if s.lower().startswith(pref)]
        return (len(m_app.group(2)), items) if items else None

    # 7. %variant(<prefix> -> suggest available variantSet=variant pairs from stage
    m_var = re.search(r"(%variant\()([^()]*)$", text_before)
    if m_var:
        pref = m_var.group(2).lower()
        pairs: List[Tuple[str, str]] = []
        seen_pairs = set()
        if stage:
            for p in stage.TraverseAll():
                if p.IsValid() and p.HasVariantSets():
                    vsets = p.GetVariantSets()
                    for vs_name in vsets.GetNames():
                        for v_name in vsets.GetVariantSet(vs_name).GetVariantNames():
                            key = f"{vs_name}={v_name}"
                            if key not in seen_pairs:
                                seen_pairs.add(key)
                                pairs.append((f"{key})", key))
        if not pairs:
            pairs = [("set=val)", "set=val  (variantSet=variantName)")]
        items = [(ins, lbl) for ins, lbl in pairs if pref in lbl.lower()]
        return (len(m_var.group(2)), items) if items else None

    # 8. %descendants( / %ancestors( / %children( without '/' yet -> show hint + stage roots
    m_hier = re.search(r"(%(?:descendants|ancestors|children)\()([^()/]*)$", text_before)
    if m_hier:
        pref = m_hier.group(2).lower()
        items_hier: List[Tuple[str, str]] = []
        if stage:
            for p in stage.TraverseAll():
                if p.IsValid() and not p.IsPseudoRoot():
                    ps = p.GetPath().pathString
                    if pref in ps.lower():
                        items_hier.append((f"{ps})", f"{ps}  (close with ')')"))
                        if len(items_hier) >= 30:
                            break
        if not items_hier:
            items_hier = [("/World)", "/World)  - enter prim pattern")]
        return (len(m_hier.group(2)), items_hier)

    # 9. Bare % or %<prefix>
    m_pct = re.search(r"(%[A-Za-z0-9_]*)$", text_before)
    if m_pct:
        pref = m_pct.group(1).lower()
        items = [
            (ins, lbl)
            for ins, lbl in PERCENT_PATTERN_CATALOG
            if ins.lower().startswith(pref) or pref[1:] in ins.lower()
        ]
        return (len(m_pct.group(1)), items) if items else None

    return None


def populate_autocomplete_popup(popup, text_before: str, stage: Optional[Usd.Stage]) -> bool:
    """Populate `popup` for $, @, % patterns, or /prim paths. Returns True if popup should show."""
    m_var = re.search(r"(\$[A-Za-z0-9_]*)$", text_before)
    if m_var and popup.filter_token(m_var.group(1)):
        return True

    m_at = re.search(r"(@[A-Za-z0-9_]*)$", text_before)
    if m_at:
        prefix = m_at.group(1).lower()
        filtered = [(ins, lbl) for ins, lbl in AT_TOKEN_CATALOG if ins.startswith(prefix)]
        if filtered and popup.filter_patterns(len(m_at.group(1)), filtered):
            return True

    pat_res = compute_pattern_completions(text_before, stage)
    if pat_res is not None:
        rep_len, pat_items = pat_res
        if popup.filter_patterns(rep_len, pat_items):
            return True

    m_path = re.search(r"(/[A-Za-z0-9_/\-]*)$", text_before)
    if m_path:
        prim_paths = get_stage_prim_paths(stage)
        if prim_paths and popup.filter_prim_paths(m_path.group(1), prim_paths):
            return True

    return False


def handle_autocomplete_keypress(popup: Optional["ExpressionPopup"], event) -> bool:
    """Shared Up/Down/Enter/Tab/Escape handler for autocomplete popups. Returns True if handled."""
    if popup is None or not popup.isVisible():
        return False
    key = event.key()
    if key == Qt.Key_Down:
        popup.select_next()
        event.accept()
        return True
    if key == Qt.Key_Up:
        popup.select_prev()
        event.accept()
        return True
    if key in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Tab):
        popup.confirm_current()
        event.accept()
        return True
    if key == Qt.Key_Escape:
        popup.hide()
        event.accept()
        return True
    return False


# =====================================================================
# AUTOCOMPLETE POPUP WIDGET
# =====================================================================

class ExpressionItemDelegate(QStyledItemDelegate):
    """
    Renders list items matching Houdini's expression completion style:
    - Normal text in light grey #cccccc
    - Matching characters highlighted in orange #e57e25
    - Selected item outlined with an orange rectangle (border: 1px solid #e57e25)
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.search_filter = ""

    def set_search_filter(self, filter_text: str):
        self.search_filter = filter_text.strip().lower()

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex):
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, False)

        rect = option.rect
        is_selected = bool(option.state & QStyle.State_Selected)

        if is_selected:
            painter.fillRect(rect, QColor("#3a3a3a"))
            pen = QPen(QColor("#e57e25"), 1.0)
            painter.setPen(pen)
            border_rect = QRect(rect.x() + 1, rect.y() + 1, rect.width() - 2, rect.height() - 2)
            painter.drawRect(border_rect)
        elif option.state & QStyle.State_MouseOver:
            painter.fillRect(rect, QColor("#383838"))

        text = index.data(Qt.DisplayRole) or ""
        font = option.font
        font.setFamily("Segoe UI")
        font.setPointSize(9)
        painter.setFont(font)
        fm = QFontMetrics(font)

        x = rect.x() + 8
        y = rect.y() + int((rect.height() + fm.ascent() - fm.descent()) / 2)

        match_indices: Set[int] = set()
        if self.search_filter:
            sub = self.search_filter
            text_lower = text.lower()
            pos = text_lower.find(sub)
            if pos != -1:
                match_indices.update(range(pos, pos + len(sub)))
            else:
                cur_pos = 0
                for char in sub:
                    idx = text_lower.find(char, cur_pos)
                    if idx != -1:
                        match_indices.add(idx)
                        cur_pos = idx + 1

        for i, char in enumerate(text):
            char_w = fm.horizontalAdvance(char)
            if i in match_indices:
                painter.setPen(QColor("#e57e25"))
            else:
                painter.setPen(QColor("#cccccc"))
            painter.drawText(x, y, char)
            x += char_w

        painter.restore()

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        return QSize(220, 20)


class ExpressionPopup(QListWidget):
    """
    Floating autocomplete popup matching Houdini Solaris:
    - Dark #323232 background with 1px #555555 border
    - Compact 20px rows
    - No horizontal scrollbar
    - Resize grip stripes in bottom-right corner
    """

    expression_selected = Signal(str)
    pattern_selected = Signal(str, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlags(Qt.Popup | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.NoFocus)
        self.setMouseTracking(True)
        self.setUniformItemSizes(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        self.setStyleSheet("""
            QListWidget {
                background-color: #323232;
                color: #cccccc;
                border: 1px solid #555555;
                outline: none;
                padding: 1px;
            }
            QScrollBar:vertical {
                width: 12px;
                background: #282828;
                border: none;
                margin: 0px;
            }
            QScrollBar::handle:vertical {
                background: #4a4a4a;
                min-height: 20px;
                border: 1px solid #333333;
            }
            QScrollBar::handle:vertical:hover {
                background: #5a5a5a;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
                background: none;
            }
        """)

        self.delegate = ExpressionItemDelegate(self)
        self.setItemDelegate(self.delegate)
        self.itemClicked.connect(self._on_item_clicked)

        self._all_tokens: List[str] = [
            tok.lstrip("$") for tok, _ in ExpressionEngine.get_registered_variables()
        ]

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.Antialiasing, False)
        painter.setPen(QPen(QColor("#4f4f4f"), 1.0))
        w = self.viewport().width()
        h = self.viewport().height()
        for offset in (4, 7, 10):
            painter.drawLine(w - offset, h - 1, w - 1, h - offset)

    def _on_item_clicked(self, item: QListWidgetItem):
        token = item.data(Qt.UserRole)
        rep_len = item.data(Qt.UserRole + 1)
        if rep_len is not None:
            self.pattern_selected.emit(str(token), int(rep_len))
        else:
            self.expression_selected.emit(str(token))
        self.hide()

    def filter_patterns(self, replace_len: int, items: List[tuple]) -> bool:
        self.delegate.set_search_filter("")
        self.clear()
        if not items:
            self.hide()
            return False
        for insert_text, display_label in items[:40]:
            item = QListWidgetItem(str(display_label))
            item.setData(Qt.UserRole, str(insert_text))
            item.setData(Qt.UserRole + 1, int(replace_len))
            self.addItem(item)
        self.setCurrentRow(0)
        visible_rows = min(len(items), 8)
        self.setFixedSize(330, visible_rows * 20 + 4)
        return True

    def filter_token(self, prefix: str) -> bool:
        clean = prefix.lstrip("$").lower()
        self.delegate.set_search_filter(clean)

        self.clear()
        if not clean:
            matches = list(self._all_tokens)
        else:
            starts = [t for t in self._all_tokens if t.lower().startswith(clean)]
            contains = [t for t in self._all_tokens if clean in t.lower() and t not in starts]

            def is_subseq(sub: str, text: str) -> bool:
                sub_i = 0
                for c in text:
                    if c == sub[sub_i]:
                        sub_i += 1
                        if sub_i == len(sub):
                            return True
                return False

            subseq = [
                t for t in self._all_tokens
                if is_subseq(clean, t.lower()) and t not in starts and t not in contains
            ]
            matches = starts + contains + subseq

        if not matches:
            self.hide()
            return False

        for token in matches:
            item = QListWidgetItem(token)
            item.setData(Qt.UserRole, token)
            self.addItem(item)

        self.setCurrentRow(0)

        visible_rows = min(len(matches), 8)
        self.setFixedSize(220, visible_rows * 20 + 4)
        return True

    def filter_prim_paths(self, prefix: str, paths: List[str]) -> bool:
        clean = prefix.lower()
        self.delegate.set_search_filter(clean)
        self.clear()

        if not paths:
            self.hide()
            return False

        starts = [p for p in paths if p.lower().startswith(clean)]
        contains = [p for p in paths if clean in p.lower() and p not in starts]
        matches = starts + contains
        if not matches and prefix == "/":
            matches = list(paths)

        if not matches:
            self.hide()
            return False

        for path in matches[:50]:
            item = QListWidgetItem(path)
            item.setData(Qt.UserRole, path)
            self.addItem(item)

        self.setCurrentRow(0)
        visible_rows = min(len(matches), 8)
        self.setFixedSize(280, visible_rows * 20 + 4)
        return True

    def select_next(self):
        cur = self.currentRow()
        if cur < self.count() - 1:
            self.setCurrentRow(cur + 1)

    def select_prev(self):
        cur = self.currentRow()
        if cur > 0:
            self.setCurrentRow(cur - 1)

    def confirm_current(self):
        cur_item = self.currentItem()
        if cur_item:
            self._on_item_clicked(cur_item)


# =====================================================================
# SINGLE-LINE EXPRESSION INPUT WIDGET
# =====================================================================

class ExpressionLineEdit(QLineEdit):
    """
    QLineEdit with Houdini-style expression autocomplete and resolved view toggle.
    """

    expressionChanged = Signal(object)

    STYLE_RAW = """
        QLineEdit {
            background-color: #1a1a1a;
            color: #e0e0e0;
            border: 1px solid #333333;
            border-radius: 2px;
            min-height: 16px;
            max-height: 16px;
            padding: 1px 5px;
            font-size: 8pt;
            font-style: normal;
        }
        QLineEdit:focus {
            border: 1px solid #e57e25;
            background-color: #161616;
        }
    """

    STYLE_RESOLVED = """
        QLineEdit {
            background-color: #141b22;
            color: #7ec7f8;
            border: 1px solid #1f3a52;
            border-radius: 2px;
            min-height: 16px;
            max-height: 16px;
            padding: 1px 5px;
            font-size: 8pt;
            font-style: italic;
        }
        QLineEdit:focus {
            border: 1px solid #e57e25;
            background-color: #161616;
            color: #e0e0e0;
            font-style: normal;
        }
    """

    def __init__(
        self,
        default_val="",
        node: Optional["BaseNode"] = None,
        param: Optional["Parameter"] = None,
        is_numeric: bool = False,
        parent=None,
    ):
        super().__init__(str(default_val if default_val is not None else ""), parent)
        self.node = node
        self.param = param
        self.is_numeric = is_numeric

        self._raw_value = str(default_val if default_val is not None else "")
        self._is_resolved_view = False

        self.setStyleSheet(self.STYLE_RAW)
        self._popup: Optional[ExpressionPopup] = None
        self.textEdited.connect(self._on_text_edited)

    @property
    def popup(self) -> ExpressionPopup:
        if self._popup is None:
            self._popup = ExpressionPopup(self)
            self._popup.expression_selected.connect(self._insert_completion)
            self._popup.pattern_selected.connect(self._insert_pattern_completion)
        return self._popup

    def set_node_context(self, node: Optional["BaseNode"], param: Optional["Parameter"]):
        self.node = node
        self.param = param

    def get_raw_value(self) -> str:
        return self._raw_value

    def set_raw_value(self, val: Any):
        self._raw_value = str(val if val is not None else "")
        if not self._is_resolved_view:
            self.blockSignals(True)
            self.setText(self._raw_value)
            self.blockSignals(False)
        else:
            self._update_resolved_display()

    def set_value(self, val: Any):
        self.set_raw_value(val)

    def is_resolved_view(self) -> bool:
        return self._is_resolved_view

    def toggle_resolved_view(self):
        self.set_resolved_view(not self._is_resolved_view)

    def set_resolved_view(self, resolved: bool):
        self._is_resolved_view = resolved
        if self._is_resolved_view:
            self._update_resolved_display()
            self.setStyleSheet(self.STYLE_RESOLVED)
            self.setReadOnly(True)
        else:
            self.blockSignals(True)
            self.setText(self._raw_value)
            self.blockSignals(False)
            self.setStyleSheet(self.STYLE_RAW)
            self.setReadOnly(False)

    def _update_resolved_display(self):
        graph = getattr(self.node, "graph", None) if self.node else None
        resolved = ExpressionEngine.resolve(self._raw_value, self.node, graph)
        self.blockSignals(True)
        self.setText(resolved)
        self.blockSignals(False)

    def mousePressEvent(self, event):
        if self._is_resolved_view:
            self.set_resolved_view(False)
        super().mousePressEvent(event)

    def focusInEvent(self, event):
        if self._is_resolved_view:
            self.set_resolved_view(False)
        super().focusInEvent(event)

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        if self._popup and self._popup.isVisible():
            self._popup.hide()

    def dropEvent(self, event):
        if self._is_resolved_view:
            self.set_resolved_view(False)
        if event.mimeData() and event.mimeData().hasText():
            new_text = event.mimeData().text().strip()
            self.setText(new_text)
            self._raw_value = new_text
            self.expressionChanged.emit(self._raw_value)
            event.acceptProposedAction()
        else:
            super().dropEvent(event)
            self._raw_value = self.text()
            self.expressionChanged.emit(self._raw_value)

    def _get_stage(self):
        return resolve_stage_for_widget(self, self.node)

    def _on_text_edited(self, text: str):
        self._raw_value = text
        self._check_autocomplete()

    def _check_autocomplete(self):
        cursor_pos = self.cursorPosition()
        text_before = self.text()[:cursor_pos]
        if populate_autocomplete_popup(self.popup, text_before, self._get_stage()):
            self.popup.move(self.mapToGlobal(QPoint(0, self.height())))
            self.popup.show()
            return
        if self._popup and self._popup.isVisible():
            self._popup.hide()

    def _insert_pattern_completion(self, insert_text: str, replace_len: int):
        cursor_pos = self.cursorPosition()
        text = self.text()
        start_idx = max(0, cursor_pos - replace_len)
        new_text = text[:start_idx] + insert_text + text[cursor_pos:]
        self._raw_value = new_text
        self.setText(new_text)
        self.setCursorPosition(start_idx + len(insert_text))
        self.expressionChanged.emit(new_text)
        if insert_text.endswith((":", "(")):
            self._check_autocomplete()

    def _insert_completion(self, token: str):
        cursor_pos = self.cursorPosition()
        text = self.text()
        rep = compute_token_replacement(text[:cursor_pos], token)
        if rep is None:
            return
        rep_len, insert_text = rep
        start_idx = max(0, cursor_pos - rep_len)
        new_text = text[:start_idx] + insert_text + text[cursor_pos:]
        self._raw_value = new_text
        self.setText(new_text)
        self.setCursorPosition(start_idx + len(insert_text))
        self.expressionChanged.emit(new_text)

    def keyPressEvent(self, event):
        if handle_autocomplete_keypress(self._popup, event):
            return
        super().keyPressEvent(event)
        self._check_autocomplete()
