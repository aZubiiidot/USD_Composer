"""
USDA / SdfLayer ASCII Inspector panel for USD Composer.
Allows inspecting live USDA text and layer diffs in real time.
"""

import re
from typing import Optional
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPlainTextEdit,
    QPushButton,
    QCheckBox,
    QLabel,
    QApplication,
    QMenu,
)
from PySide6.QtCore import Qt, QEvent
from PySide6.QtGui import QColor, QFont, QKeyEvent, QKeySequence, QShortcut, QSyntaxHighlighter, QTextCharFormat
from pxr import Usd, Sdf
from usd_composer.core.stage_cache import StageCache
from usd_composer.nodes.base import BaseNode


class UsdaSyntaxHighlighter(QSyntaxHighlighter):
    """Syntax highlighter for USDA / SdfLayer ASCII text."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rules = []

        def _fmt(color_hex: str, bold: bool = False) -> QTextCharFormat:
            f = QTextCharFormat()
            f.setForeground(QColor(color_hex))
            if bold:
                f.setFontWeight(QFont.Weight.Bold)
            return f

        # 1. Numbers
        self._rules.append((re.compile(r"\b-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b"), _fmt("#d19a66")))

        # 2. Attribute / property identifier before '='
        self._rules.append((re.compile(r"\b([A-Za-z_][A-Za-z0-9_:]*)(?=\s*=)"), _fmt("#c678dd")))

        # 3. Specifiers & composition keywords
        kw = (
            r"\b(?:def|over|class|prepend|append|delete|add|reorder|variantSet|"
            r"uniform|custom|rel|timeSamples|connect)\b"
        )
        self._rules.append((re.compile(kw), _fmt("#56b6c2")))

        # 4. Metadata / composition arc names
        meta = (
            r"\b(?:apiSchemas|payload|references|inherits|specializes|subLayers|"
            r"variants|assetInfo|customData|kind|defaultPrim|framesPerSecond|"
            r"metersPerUnit|timeCodesPerSecond|upAxis|interpolation)\b"
        )
        self._rules.append((re.compile(meta), _fmt("#c678dd")))

        # 5. USD prim & attribute types (including array [])
        types = (
            r"\b(?:Xform|Scope|Mesh|Cube|Sphere|Cone|Cylinder|Capsule|Camera|"
            r"DistantLight|RectLight|SphereLight|DiskLight|CylinderLight|DomeLight|"
            r"PointInstancer|BasisCurves|NurbsCurves|Points|SkelRoot|Skeleton|"
            r"SkelAnimation|Material|Shader|"
            r"string|asset|token|bool|uchar|int|uint|int64|uint64|half|float|double|"
            r"float2|float3|float4|double2|double3|double4|half2|half3|half4|"
            r"int2|int3|int4|color3f|color3d|color4f|point3f|point3d|vector3f|"
            r"vector3d|normal3f|normal3d|texCoord2f|matrix4d|quatf|quath|quatd|dictionary)"
            r"(?:\[\])?"
        )
        self._rules.append((re.compile(types), _fmt("#4ec9b0")))

        # 6. Double-quoted strings (overrides keywords/numbers inside quotes)
        self._rules.append((re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"'), _fmt("#98c379")))

        # 7. Asset paths @...@
        self._rules.append((re.compile(r"@[^@]*@"), _fmt("#c8c884")))

        # 8. Comments & #usda / #sdf headers
        self._rules.append((re.compile(r"#[^\n]*"), _fmt("#9b72a8")))

    def highlightBlock(self, text: str) -> None:
        for pattern, fmt in self._rules:
            for m in pattern.finditer(text):
                start = m.start(1) if m.lastindex else m.start()
                length = (m.end(1) if m.lastindex else m.end()) - start
                if length > 0:
                    self.setFormat(start, length, fmt)


class AsciiInspector(QWidget):
    MAX_CHAR_COUNT = 500_000

    def __init__(self, stage_cache: StageCache, parent=None):
        super().__init__(parent)
        self.stage_cache = stage_cache
        self.current_node: Optional[BaseNode] = None
        self.current_stage: Optional[Usd.Stage] = None
        self.selected_external_layer: Optional[Sdf.Layer] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(0, 0, 0, 0)
        toolbar.setSpacing(6)

        self.layer_label = QLabel("Sdf.Layer", self)
        self.layer_label.setStyleSheet("color: #c8c8c8; font-weight: bold;")
        toolbar.addWidget(self.layer_label, 1)

        self.live_update_chk = QCheckBox("Live Update", self)
        self.live_update_chk.setChecked(True)
        self.live_update_chk.setToolTip("Toggle automatic USDA export on selection/cook changes")
        self.live_update_chk.toggled.connect(self._on_live_toggled)
        toolbar.addWidget(self.live_update_chk)

        self.refresh_btn = QPushButton("Refresh (F5)", self)
        self.refresh_btn.setToolTip("Force refresh USDA text")
        self.refresh_btn.clicked.connect(self._refresh)
        toolbar.addWidget(self.refresh_btn)

        copy_btn = QPushButton("Copy USDA", self)
        copy_btn.clicked.connect(self._copy_to_clipboard)
        toolbar.addWidget(copy_btn)

        layout.addLayout(toolbar)

        class _AsciiPlainTextEdit(QPlainTextEdit):
            def __init__(self, owner_inspector, parent=None):
                super().__init__(parent)
                self._owner_inspector = owner_inspector

            def event(self, evt):
                if evt.type() == QEvent.ShortcutOverride and isinstance(evt, QKeyEvent):
                    if evt.matches(QKeySequence.Copy) or (
                        evt.key() == Qt.Key_C and evt.modifiers() == Qt.ControlModifier
                    ):
                        evt.accept()
                        return True
                return super().event(evt)

            def keyPressEvent(self, evt):
                if evt.matches(QKeySequence.Copy) or (
                    evt.key() == Qt.Key_C and evt.modifiers() == Qt.ControlModifier
                ):
                    self._owner_inspector.copy_smart()
                    evt.accept()
                    return
                super().keyPressEvent(evt)

            def contextMenuEvent(self, evt):
                menu = QMenu(self)
                act_sel = menu.addAction("Copy")
                act_sel.setEnabled(self.textCursor().hasSelection())
                act_sel.triggered.connect(self.copy)
                act_all = menu.addAction("Copy All USDA")
                act_all.triggered.connect(self._owner_inspector._copy_to_clipboard)
                menu.addSeparator()
                act_select_all = menu.addAction("Select All")
                act_select_all.triggered.connect(self.selectAll)
                menu.exec(evt.globalPos())

        self.text_edit = _AsciiPlainTextEdit(self, self)
        self.text_edit.setReadOnly(True)
        mono_font = QFont("Cascadia Mono", 8)
        mono_font.setStyleHint(QFont.StyleHint.Monospace)
        mono_font.setFixedPitch(True)
        self.text_edit.setFont(mono_font)
        self.text_edit.setStyleSheet(
            "QPlainTextEdit { background-color: #1a1a1a; color: #d4d4d4; "
            "selection-background-color: #457b9d; "
            "font-family: 'Cascadia Mono', 'Consolas', 'Courier New', monospace; font-size: 8pt; }"
        )
        self._highlighter = UsdaSyntaxHighlighter(self.text_edit.document())
        layout.addWidget(self.text_edit)

        # F5 shortcut for refresh
        self.f5_shortcut = QShortcut(QKeySequence("F5"), self)
        self.f5_shortcut.activated.connect(self._refresh)

    def showEvent(self, event):
        super().showEvent(event)
        if getattr(self, "_needs_refresh", False) and self.live_update_chk.isChecked():
            self._needs_refresh = False
            self._refresh()

    def _on_live_toggled(self, checked: bool):
        if checked:
            self._refresh()

    def set_selected_node(self, node: Optional[BaseNode]):
        self.current_node = node
        if self.live_update_chk.isChecked():
            if self.isVisible():
                self._refresh()
            else:
                self._needs_refresh = True

    def set_stage(self, stage: Optional[Usd.Stage]):
        self.current_stage = stage
        if self.current_node:
            cached_layer = self.stage_cache.get_layer(self.current_node.id)
            if cached_layer and self.selected_external_layer:
                # If external layer was inspecting this node's LOP layer, keep it synced
                ident = self.selected_external_layer.identifier
                if ident.startswith("/stage/") or ident == cached_layer.identifier:
                    self.selected_external_layer = cached_layer
        if self.live_update_chk.isChecked():
            if self.isVisible():
                self._refresh()
            else:
                self._needs_refresh = True

    def set_layer(self, layer: Optional[Sdf.Layer]):
        self.selected_external_layer = layer
        if self.isVisible():
            self._refresh()
        else:
            self._needs_refresh = True

    def set_selected_external_layer(self, layer: Optional[Sdf.Layer]):
        self.set_layer(layer)

    def _truncate_if_needed(self, text: str) -> str:
        if len(text) > self.MAX_CHAR_COUNT:
            truncated = text[: self.MAX_CHAR_COUNT]
            banner = f"\n\n# ... [TRUNCATED: Output exceeded 500,000 characters ({len(text):,} total) to preserve UI responsiveness] ...\n"
            return truncated + banner
        return text

    def _refresh(self):
        layer: Optional[Sdf.Layer] = self.selected_external_layer
        if not layer and self.current_node:
            layer = self.stage_cache.get_layer(self.current_node.id)
        if not layer and self.current_stage:
            layer = self.current_stage.GetRootLayer()

        if not layer:
            if getattr(self, "_last_rendered_key", None) != ("__none__", ""):
                self._last_rendered_key = ("__none__", "")
                self.layer_label.setText("Sdf.Layer (none)")
                self.text_edit.setPlainText("# No layer selected")
            return

        name = layer.GetDisplayName() or layer.identifier
        self.layer_label.setText(name)
        try:
            usda_text = layer.ExportToString()
            truncated = self._truncate_if_needed(usda_text)
            key = (name, truncated)
            if getattr(self, "_last_rendered_key", None) != key:
                self._last_rendered_key = key
                self.text_edit.setPlainText(truncated)
        except Exception as e:
            self._last_rendered_key = None
            self.text_edit.setPlainText(f"# Error exporting layer: {e}")

    def copy_smart(self):
        if self.text_edit.textCursor().hasSelection():
            self.text_edit.copy()
        else:
            self._copy_to_clipboard()

    def _copy_to_clipboard(self):
        QApplication.clipboard().setText(self.text_edit.toPlainText())
