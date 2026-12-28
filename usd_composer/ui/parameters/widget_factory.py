"""
Centralized Parameter Widget Factory, Primitive Editors, CodeEditorWidget,
Folder Containers (Simple, Collapsible, Tab, Multiparm), and Declarative WIDGET_CATALOG.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, TYPE_CHECKING

from PySide6.QtCore import QEvent, QMimeData, QPoint, QRect, QSize, Qt, Signal, QTimer
from PySide6.QtGui import QColor, QCursor, QDrag, QFont, QPainter, QPaintEvent, QResizeEvent, QTextCursor, QTextFormat
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QFileDialog,
    QFrame,
    QGraphicsOpacityEffect,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSlider,
    QTabWidget,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from usd_composer.core.expressions import ExpressionEngine
from usd_composer.core.parameters import VECTOR_PARAM_SPECS, Parameter, ParamType, get_param_containers
from usd_composer.ui.parameters.expression_completer import (
    AUTOCOMPLETE_TRIGGER_CHARS,
    ExpressionLineEdit,
    ExpressionPopup,
    compute_token_replacement,
    handle_autocomplete_keypress,
    populate_autocomplete_popup,
    resolve_stage_and_version,
    resolve_stage_for_widget,
)

if TYPE_CHECKING:
    from usd_composer.nodes.base import BaseNode


# =====================================================================
# PRIMITIVE & COMPOSITE FIELD EDITORS
# =====================================================================

def format_float(val: float, precision: int = 3) -> str:
    """Formats float values ensuring decimals are preserved (e.g. 0.0, 1.0) and never stripped to empty."""
    s = f"{float(val):.{precision}f}".rstrip("0")
    if s.endswith("."):
        s += "0"
    if s in ("-0.0", "-0"):
        s = "0.0"
    return s


class HoudiniNumericEdit(ExpressionLineEdit):
    """
    Houdini-style numeric input field:
    - Single click (LMB): enters text edit mode (in-place typing/editing).
    - Middle click (MMB) + drag left/right: scrubs the numeric value in real-time (Houdini ladder style).
    - Shift + drag: fine precision (0.1x).
    - Ctrl + drag: coarse precision (10x).
    """
    interactiveValueChanged = Signal(float)

    _active_mmb_editor: Optional["HoudiniNumericEdit"] = None

    def __init__(self, default_val="0.0", is_int: bool = False, step: float = 0.1, node=None, param=None, parent=None):
        super().__init__(default_val=str(default_val), node=node, param=param, is_numeric=True, parent=parent)
        self.is_int = is_int
        self.step = step
        self._is_dragging = False
        self._drag_button = None
        self._drag_start_pos = None
        self._drag_start_val = 0.0
        self._in_text_edit_mode = False
        self._wheel_timer = QTimer(self)
        self._wheel_timer.setSingleShot(True)
        self._wheel_timer.timeout.connect(self._on_wheel_commit)
        self.setReadOnly(True)
        self.setCursor(Qt.ArrowCursor)

    def _on_wheel_commit(self):
        self.editingFinished.emit()

    def _end_drag(self, emit_finish: bool = False) -> None:
        was_dragging = self._is_dragging
        self._is_dragging = False
        self._drag_start_pos = None
        self._drag_button = None
        if HoudiniNumericEdit._active_mmb_editor is self:
            HoudiniNumericEdit._active_mmb_editor = None
        if self.mouseGrabber() == self:
            self.releaseMouse()
        self.setCursor(Qt.IBeamCursor if self._in_text_edit_mode else Qt.ArrowCursor)
        if emit_finish and was_dragging:
            self.editingFinished.emit()

    def _begin_drag(self, event, button) -> None:
        self._drag_start_pos = event.position().toPoint()
        self._drag_start_global_x = QCursor.pos().x()
        try:
            self._drag_start_val = float(self.get_raw_value() or 0.0)
        except ValueError:
            self._drag_start_val = 0.0
        self._is_dragging = False
        self._drag_button = button

    def _step_for_modifiers(self, modifiers) -> float:
        mult = 1.0
        if modifiers & Qt.ShiftModifier:
            mult = 0.1
        elif modifiers & Qt.ControlModifier:
            mult = 10.0
        return (1.0 if self.is_int else self.step) * mult

    def _apply_scrubbed_value(self, raw_num: float) -> None:
        if self.is_int:
            val = int(round(raw_num))
            self.set_raw_value(str(val))
        else:
            val = round(raw_num, 4)
            self.set_raw_value(format_float(val))
        self.interactiveValueChanged.emit(float(val))

    def mousePressEvent(self, event):
        if event.button() == Qt.MiddleButton:
            self._begin_drag(event, Qt.MiddleButton)
            HoudiniNumericEdit._active_mmb_editor = self
            try:
                if self.mouseGrabber() != self:
                    self.grabMouse(Qt.SizeHorCursor)
            except Exception:
                pass
            event.accept()
            return

        if self._in_text_edit_mode:
            super().mousePressEvent(event)
            return

        if event.button() == Qt.LeftButton:
            self._begin_drag(event, Qt.LeftButton)
            event.accept()

    def mouseMoveEvent(self, event):
        if (
            self._drag_start_pos is not None
            and self._drag_button is not None
            and bool(event.buttons() & self._drag_button)
            and (self._drag_button != Qt.MiddleButton or HoudiniNumericEdit._active_mmb_editor in (None, self))
        ):
            cur_global_x = QCursor.pos().x()
            delta_global = cur_global_x - getattr(self, "_drag_start_global_x", cur_global_x)
            delta_local = event.position().toPoint().x() - self._drag_start_pos.x()
            delta_x = delta_global if abs(delta_global) >= abs(delta_local) else delta_local
            if not self._is_dragging and abs(delta_x) >= 3:
                self._is_dragging = True
                try:
                    if self.mouseGrabber() != self:
                        self.grabMouse(Qt.SizeHorCursor)
                except Exception:
                    self.setCursor(Qt.SizeHorCursor)

            if self._is_dragging:
                eff_step = self._step_for_modifiers(event.modifiers())
                self._apply_scrubbed_value(self._drag_start_val + delta_x * eff_step)
                event.accept()
                return

        super().mouseMoveEvent(event)

    def get_raw_value(self) -> str:
        if not getattr(self, "_is_resolved_view", False):
            return self.text().strip()
        return self._raw_value

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MiddleButton:
            self._end_drag(emit_finish=True)
            event.accept()
            return

        if self._is_dragging:
            self._end_drag(emit_finish=True)
            event.accept()
            return

        if self._in_text_edit_mode:
            super().mouseReleaseEvent(event)
            return

        self._end_drag(emit_finish=False)
        if event.button() == Qt.LeftButton:
            self._in_text_edit_mode = True
            self.setReadOnly(False)
            self.setCursor(Qt.IBeamCursor)
            super().mouseReleaseEvent(event)
            self.setFocus()
            QTimer.singleShot(0, lambda: self.selectAll())
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        if HoudiniNumericEdit._active_mmb_editor is not None:
            event.accept()
            return
        if self._in_text_edit_mode:
            super().wheelEvent(event)
            return

        delta = event.angleDelta().y()
        if delta == 0:
            delta = event.angleDelta().x()
        if delta == 0:
            return

        direction = 1.0 if delta > 0 else -1.0
        eff_step = self._step_for_modifiers(event.modifiers())
        try:
            curr_val = float(self.get_raw_value() or 0.0)
        except ValueError:
            curr_val = 0.0

        self._apply_scrubbed_value(curr_val + direction * eff_step)
        self._wheel_timer.start(250)
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self.setFocus()
        self.selectAll()
        event.accept()

    def focusInEvent(self, event):
        super().focusInEvent(event)
        self._in_text_edit_mode = True
        self._focus_initial_raw = self.get_raw_value()
        self.setReadOnly(False)
        self.setCursor(Qt.IBeamCursor)
        self.selectAll()

    def _emit_finished_if_dirty(self):
        init_raw = getattr(self, "_focus_initial_raw", None)
        if init_raw is None or self.get_raw_value() != init_raw:
            self._focus_initial_raw = self.get_raw_value()
            self.editingFinished.emit()

    def focusOutEvent(self, event):
        if (
            self._drag_button == Qt.MiddleButton
            and HoudiniNumericEdit._active_mmb_editor is self
            and self.mouseGrabber() == self
            and bool(QApplication.mouseButtons() & Qt.MiddleButton)
        ):
            event.accept()
            return
        self._end_drag(emit_finish=False)
        if hasattr(self, "_wheel_timer") and self._wheel_timer.isActive():
            self._wheel_timer.stop()
        self._emit_finished_if_dirty()
        self._in_text_edit_mode = False
        self.setReadOnly(True)
        self.setCursor(Qt.ArrowCursor)
        super().focusOutEvent(event)

    def hideEvent(self, event):
        self._end_drag(emit_finish=False)
        super().hideEvent(event)

    def _handle_nav_key(self, event) -> bool:
        key = event.key()
        if key in (Qt.Key_Return, Qt.Key_Enter):
            self._emit_finished_if_dirty()
        elif key == Qt.Key_Escape:
            init_raw = getattr(self, "_focus_initial_raw", None)
            if init_raw is not None:
                self.set_raw_value(str(init_raw))
        elif key == Qt.Key_Tab:
            self._emit_finished_if_dirty()
            self._exit_text_edit_mode()
            self.focusNextChild()
            event.accept()
            return True
        elif key == Qt.Key_Backtab:
            self._emit_finished_if_dirty()
            self._exit_text_edit_mode()
            self.focusPreviousChild()
            event.accept()
            return True
        else:
            return False

        self._exit_text_edit_mode()
        self.clearFocus()
        event.accept()
        return True

    def _exit_text_edit_mode(self):
        self._end_drag(emit_finish=False)
        self._in_text_edit_mode = False
        self.setReadOnly(True)
        self.setCursor(Qt.ArrowCursor)

    def event(self, event):
        if event.type() == QEvent.KeyPress:
            if handle_autocomplete_keypress(self._popup, event):
                return True
            if self._handle_nav_key(event):
                return True
        return super().event(event)

    def keyPressEvent(self, event):
        if handle_autocomplete_keypress(self._popup, event):
            return
        if not self._handle_nav_key(event):
            super().keyPressEvent(event)


class VectorWidget(QWidget):
    """Unified multi-component float/int vector editor (2D, 3D, 4D) backed by HoudiniNumericEdit."""

    valueChanged = Signal(list)
    interactiveValueChanged = Signal(list)

    def __init__(
        self,
        default_val=None,
        step: float = 0.1,
        dimensions: int = 3,
        is_int: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self.dimensions = max(2, min(4, int(dimensions)))
        self.is_int = bool(is_int)
        eff_step = float(step if step is not None else (1.0 if self.is_int else 0.1))

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self.edits: List[HoudiniNumericEdit] = []
        axis_labels = ("X", "Y", "Z", "W")[: self.dimensions]
        raw_vals = list(default_val) if isinstance(default_val, (list, tuple)) else []
        norm_vals = [
            raw_vals[i] if i < len(raw_vals) else (0 if self.is_int else 0.0)
            for i in range(self.dimensions)
        ]

        for i, lbl_text in enumerate(axis_labels):
            lbl = QLabel(lbl_text, self)
            lbl.setStyleSheet("color: #888888; font-weight: bold;")
            layout.addWidget(lbl)

            init_txt = str(int(round(float(norm_vals[i])))) if self.is_int else format_float(float(norm_vals[i]))
            edit = HoudiniNumericEdit(
                default_val=init_txt,
                is_int=self.is_int,
                step=eff_step,
                parent=self,
            )
            edit.editingFinished.connect(self._on_edit_committed)
            edit.returnPressed.connect(self._on_edit_committed)
            edit.interactiveValueChanged.connect(self._on_edit_interactive)
            layout.addWidget(edit)
            self.edits.append(edit)

    def _collect_values(self) -> list:
        vals = []
        for e in self.edits:
            try:
                num = float(e.get_raw_value() or 0.0)
                vals.append(int(round(num)) if self.is_int else num)
            except ValueError:
                vals.append(0 if self.is_int else 0.0)
        return vals

    def _on_edit_committed(self):
        self.valueChanged.emit(self._collect_values())

    def _on_edit_interactive(self, _):
        self.interactiveValueChanged.emit(self._collect_values())

    def set_value(self, vals: list):
        if not isinstance(vals, (list, tuple)):
            return
        for i, e in enumerate(self.edits):
            if i < len(vals):
                e.blockSignals(True)
                try:
                    num = float(vals[i])
                    txt = str(int(round(num))) if self.is_int else format_float(num)
                except (TypeError, ValueError):
                    txt = "0" if self.is_int else "0.0"
                e.set_raw_value(txt)
                e.blockSignals(False)

    def set_node_context(self, node, param):
        for e in self.edits:
            e.set_node_context(node, param)

    def toggle_resolved_view(self):
        for e in self.edits:
            e.toggle_resolved_view()

    def is_resolved_view(self) -> bool:
        return any(e.is_resolved_view() for e in self.edits)

    def _update_resolved_display(self):
        for e in self.edits:
            if e.is_resolved_view():
                e._update_resolved_display()


class Vec3Widget(VectorWidget):
    """3-component float vector editor (preserved subclass for existing consumers/tests)."""

    def __init__(self, default_val=None, step: float = 0.1, parent=None):
        super().__init__(default_val=default_val, step=step, dimensions=3, is_int=False, parent=parent)


class ColorPickerWidget(QWidget):
    valueChanged = Signal(list)
    interactiveValueChanged = Signal(list)

    def __init__(self, default_val=None, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        c = default_val or [0.8, 0.8, 0.8]
        self.current_color = QColor.fromRgbF(float(c[0]), float(c[1]), float(c[2]))

        self.color_btn = QPushButton(self)
        self.color_btn.setFixedSize(48, 20)
        self.color_btn.clicked.connect(self._pick_color)
        layout.addWidget(self.color_btn)

        self.label = QLabel(self)
        layout.addWidget(self.label)

        self._update_appearance()

    def _update_appearance(self):
        rgb_str = f"rgb({int(self.current_color.red())}, {int(self.current_color.green())}, {int(self.current_color.blue())})"
        self.color_btn.setStyleSheet(f"background-color: {rgb_str}; border: 1px solid #555555; border-radius: 3px;")
        self.label.setText(f"({self.current_color.redF():.2f}, {self.current_color.greenF():.2f}, {self.current_color.blueF():.2f})")

    def _pick_color(self):
        orig = QColor(self.current_color)
        dlg = QColorDialog(orig, self)

        def _on_live_color(col: QColor):
            if col.isValid():
                self.current_color = col
                self._update_appearance()
                self.interactiveValueChanged.emit([col.redF(), col.greenF(), col.blueF()])

        dlg.currentColorChanged.connect(_on_live_color)
        if dlg.exec():
            self.current_color = dlg.currentColor()
            self._update_appearance()
            self.valueChanged.emit([self.current_color.redF(), self.current_color.greenF(), self.current_color.blueF()])
        elif self.current_color != orig:
            self.current_color = orig
            self._update_appearance()
            self.interactiveValueChanged.emit([orig.redF(), orig.greenF(), orig.blueF()])

    def set_value(self, c: list):
        self.current_color = QColor.fromRgbF(float(c[0]), float(c[1]), float(c[2]))
        self._update_appearance()


class FilePickerWidget(QWidget):
    valueChanged = Signal(str)

    def __init__(
        self,
        default_val: str = "",
        is_save: bool = False,
        file_filter: str = "USD Files (*.usd *.usda *.usdc);;All Files (*.*)",
        allow_prim_paths: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self.is_save = is_save
        self.file_filter = file_filter

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self.line_edit = ExpressionLineEdit(
            default_val,
            allow_prim_paths=allow_prim_paths,
            allow_patterns=False,
            parent=self,
        )

        def _commit():
            self.valueChanged.emit(self.line_edit.get_raw_value())

        self.line_edit.editingFinished.connect(_commit)
        self.line_edit.returnPressed.connect(_commit)
        self.line_edit.expressionChanged.connect(lambda _=None: _commit())
        layout.addWidget(self.line_edit)

        self.browse_btn = QPushButton("...", self)
        self.browse_btn.setFixedSize(28, 20)
        self.browse_btn.clicked.connect(self._browse)
        layout.addWidget(self.browse_btn)

    def set_node_context(self, node, param):
        self.line_edit.set_node_context(node, param)

    def toggle_resolved_view(self):
        self.line_edit.toggle_resolved_view()

    def set_resolved_view(self, resolved: bool):
        self.line_edit.set_resolved_view(resolved)

    def is_resolved_view(self) -> bool:
        return self.line_edit.is_resolved_view()

    def _update_resolved_display(self):
        self.line_edit._update_resolved_display()

    def _browse(self):
        cur_raw = self.line_edit.get_raw_value()
        if self.is_save:
            path, _ = QFileDialog.getSaveFileName(self, "Save USD File", cur_raw, self.file_filter)
        else:
            path, _ = QFileDialog.getOpenFileName(self, "Open File", cur_raw, self.file_filter)
        if path:
            self.line_edit.set_raw_value(path)
            self.valueChanged.emit(path)

    def set_value(self, val: str):
        self.line_edit.set_raw_value(val)


def infer_slider_bounds(
    param=None,
    is_int: bool = False,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
) -> tuple[float, float]:
    """Resolve explicit or name-based sensible slider bounds without clamping typed/MMB values."""
    p_min = min_val if min_val is not None else getattr(param, "min_value", None)
    p_max = max_val if max_val is not None else getattr(param, "max_value", None)
    if p_min is not None and p_max is not None and float(p_max) > float(p_min):
        return float(p_min), float(p_max)

    name = str(getattr(param, "name", "") or "").lower()
    if "temp" in name:
        d_min, d_max = 1000.0, 15000.0
    elif "ior" in name:
        d_min, d_max = 1.0, 3.0
    elif "luminance" in name:
        d_min, d_max = 0.0, 100.0
    elif any(
        k in name
        for k in (
            "weight", "rough", "metal", "opacity", "blend", "clearcoat",
            "sheen", "anisotropy", "transmission", "subsurface", "influence",
            "desaturation", "diminish", "jitter", "fuzz",
        )
    ):
        d_min, d_max = 0.0, 1.0
    elif "exposure" in name or "offset" in name:
        d_min, d_max = -10.0, 10.0
    elif "timescale" in name or "scale" in name:
        d_min, d_max = 0.01, 10.0
    elif "frame" in name or name in ("start", "end", "f1", "f2"):
        d_min, d_max = 1.0, 240.0
    elif "count" in name and is_int:
        d_min, d_max = 1.0, 16.0
    elif is_int:
        d_min, d_max = 0.0, 100.0
    else:
        d_min, d_max = 0.0, 10.0

    s_min = float(p_min) if p_min is not None else d_min
    s_max = float(p_max) if p_max is not None else max(d_max, s_min + (10.0 if is_int else 1.0))
    return s_min, s_max


class NumericSliderWidget(QWidget):
    """Centralized Single Float / Single Integer parameter widget: compact HoudiniNumericEdit + QSlider."""

    editingFinished = Signal()
    returnPressed = Signal()
    expressionChanged = Signal(object)
    interactiveValueChanged = Signal(object)
    valueChanged = Signal(object)

    _SLIDER_STEPS = 1000

    def __init__(
        self,
        default_val: str = "0.0",
        is_int: bool = False,
        step: float = 0.1,
        min_val: Optional[float] = None,
        max_val: Optional[float] = None,
        node=None,
        param=None,
        parent=None,
    ):
        super().__init__(parent)
        self.is_int = bool(is_int)
        self._syncing = False
        self._slider_min, self._slider_max = infer_slider_bounds(
            param=param, is_int=self.is_int, min_val=min_val, max_val=max_val
        )

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.edit = HoudiniNumericEdit(
            default_val=str(default_val),
            is_int=self.is_int,
            step=float(step),
            node=node,
            param=param,
            parent=self,
        )
        self.edit.setFixedWidth(74)
        self.edit.setFixedHeight(20)
        layout.addWidget(self.edit)

        self.slider = QSlider(Qt.Horizontal, self)
        self.slider.setFixedHeight(20)
        self.slider.setFocusPolicy(Qt.NoFocus)
        if self.is_int:
            self.slider.setRange(int(round(self._slider_min)), int(round(self._slider_max)))
        else:
            self.slider.setRange(0, self._SLIDER_STEPS)
        layout.addWidget(self.slider, 1)

        self._sync_slider_from_edit()

        self.edit.editingFinished.connect(self._on_edit_finished)
        self.edit.returnPressed.connect(self._on_return_pressed)
        self.edit.expressionChanged.connect(self._on_edit_expr_changed)
        self.edit.interactiveValueChanged.connect(self._on_edit_interactive)
        self.slider.valueChanged.connect(self._on_slider_value_changed)
        self.slider.sliderReleased.connect(self._on_slider_released)
        self.slider.installEventFilter(self)

    def eventFilter(self, watched, event):
        if watched is self.slider and event.type() == QEvent.Wheel:
            if HoudiniNumericEdit._active_mmb_editor is not None:
                event.accept()
                return True
            self.edit.wheelEvent(event)
            event.accept()
            return True
        return super().eventFilter(watched, event)

    def _sync_slider_from_edit(self):
        if self._syncing:
            return
        raw = self.edit.get_raw_value().strip()
        if not raw or "$" in raw:
            return
        try:
            fval = float(raw)
        except ValueError:
            return
        self._syncing = True
        try:
            self.slider.blockSignals(True)
            if self.is_int:
                ival = int(round(fval))
                clamped = max(self.slider.minimum(), min(self.slider.maximum(), ival))
                self.slider.setValue(clamped)
            else:
                span = self._slider_max - self._slider_min
                ratio = (fval - self._slider_min) / span if span > 0 else 0.0
                pos = int(round(max(0.0, min(1.0, ratio)) * self._SLIDER_STEPS))
                self.slider.setValue(pos)
            self.slider.blockSignals(False)
        finally:
            self._syncing = False

    def _slider_pos_to_value(self, pos: int):
        if self.is_int:
            return int(pos)
        span = self._slider_max - self._slider_min
        return self._slider_min + (float(pos) / float(self._SLIDER_STEPS)) * span

    def _on_slider_value_changed(self, pos: int):
        if self._syncing:
            return
        val = self._slider_pos_to_value(pos)
        txt = str(int(val)) if self.is_int else format_float(float(val))
        self._syncing = True
        try:
            self.edit.set_raw_value(txt)
        finally:
            self._syncing = False
        self.interactiveValueChanged.emit(val)
        self.valueChanged.emit(val)
        if not self.slider.isSliderDown():
            self.editingFinished.emit()

    def _on_slider_released(self):
        self.editingFinished.emit()

    def _on_edit_finished(self):
        self._sync_slider_from_edit()
        self.editingFinished.emit()
        self.valueChanged.emit(self.get_numeric_value())

    def _on_return_pressed(self):
        self._sync_slider_from_edit()
        self.returnPressed.emit()
        self.valueChanged.emit(self.get_numeric_value())

    def _on_edit_expr_changed(self, raw):
        self._sync_slider_from_edit()
        self.expressionChanged.emit(raw)

    def _on_edit_interactive(self, val):
        self._sync_slider_from_edit()
        self.interactiveValueChanged.emit(val)

    def get_numeric_value(self):
        raw = self.edit.get_raw_value()
        if "$" in raw:
            return raw
        try:
            return int(float(raw)) if self.is_int else float(raw)
        except ValueError:
            return raw

    def get_raw_value(self) -> str:
        return self.edit.get_raw_value()

    def set_raw_value(self, val):
        self.edit.set_raw_value(str(val))
        self._sync_slider_from_edit()

    def set_value(self, val):
        self.set_raw_value(val)

    def text(self) -> str:
        return self.edit.text()

    def setText(self, txt: str):
        self.edit.setText(str(txt))
        self._sync_slider_from_edit()

    def set_node_context(self, node, param):
        self.edit.set_node_context(node, param)

    def toggle_resolved_view(self):
        self.edit.toggle_resolved_view()

    def is_resolved_view(self) -> bool:
        return self.edit.is_resolved_view()

    def _update_resolved_display(self):
        self.edit._update_resolved_display()


# =====================================================================
# MULTILINE CODE / TEXT EDITOR WIDGET
# =====================================================================

class LineNumberArea(QWidget):
    def __init__(self, editor: "CodeEditorWidget"):
        super().__init__(editor)
        self.code_editor = editor

    def sizeHint(self) -> QSize:
        return QSize(self.code_editor.line_number_area_width(), 0)

    def paintEvent(self, event: QPaintEvent):
        self.code_editor.line_number_area_paint_event(event)


class CodeEditorWidget(QPlainTextEdit):
    """Multiline code/text editor with line numbers, dynamic height, and unified $, @, %, / autocomplete."""

    valueChanged = Signal(str)

    MIN_LINES = 2
    MAX_LINES = 10

    STYLE_RAW = """
        QPlainTextEdit {
            background-color: #161616;
            color: #e0e0e0;
            border: 1px solid #3a3a3a;
            border-radius: 3px;
            selection-background-color: #e57e25;
            selection-color: #ffffff;
            font-style: normal;
        }
        QPlainTextEdit:focus {
            border: 1px solid #e57e25;
        }
    """

    STYLE_RESOLVED = """
        QPlainTextEdit {
            background-color: #141b22;
            color: #7ec7f8;
            border: 1px solid #1f3a52;
            border-radius: 3px;
            selection-background-color: #2d4f7c;
            selection-color: #ffffff;
            font-style: italic;
        }
        QPlainTextEdit:focus {
            border: 1px solid #e57e25;
            color: #e0e0e0;
            font-style: normal;
        }
    """

    def __init__(self, default_text: str = "", node: Optional["BaseNode"] = None, param: Optional["Parameter"] = None, parent=None):
        super().__init__(parent)
        self.node = node
        self.param = param
        self._raw_value = str(default_text or "")
        self._is_resolved_view = False

        self.line_number_area = LineNumberArea(self)

        font = QFont("Consolas", 10)
        font.setStyleHint(QFont.Monospace)
        self.setFont(font)
        self.setStyleSheet(self.STYLE_RAW)

        self._popup: Optional[ExpressionPopup] = None

        self.blockCountChanged.connect(self._update_geometry_and_height)
        self.updateRequest.connect(self._update_line_number_area)
        self.cursorPositionChanged.connect(self._highlight_current_line)
        self.textChanged.connect(self._on_text_changed)

        if default_text:
            self.setPlainText(default_text)

        self._update_line_number_area_width(0)
        self._highlight_current_line()
        self._update_dynamic_height()

    def set_node_context(self, node: Optional["BaseNode"], param: Optional["Parameter"]):
        self.node = node
        self.param = param

    def get_raw_value(self) -> str:
        return self._raw_value

    def set_raw_value(self, val: str):
        self._raw_value = str(val or "")
        if not self._is_resolved_view:
            self.blockSignals(True)
            self.setPlainText(self._raw_value)
            self.blockSignals(False)
        else:
            self._update_resolved_display()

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
            self.setPlainText(self._raw_value)
            self.blockSignals(False)
            self.setStyleSheet(self.STYLE_RAW)
            self.setReadOnly(False)

    def _update_resolved_display(self):
        graph = getattr(self.node, "graph", None) if self.node else None
        resolved = ExpressionEngine.resolve(self._raw_value, self.node, graph)
        self.blockSignals(True)
        self.setPlainText(resolved)
        self.blockSignals(False)

    def mousePressEvent(self, event):
        if self._is_resolved_view:
            self.set_resolved_view(False)
        super().mousePressEvent(event)

    def focusInEvent(self, event):
        if self._is_resolved_view:
            self.set_resolved_view(False)
        self._focus_initial_raw = self._raw_value
        super().focusInEvent(event)

    @property
    def popup(self) -> ExpressionPopup:
        if self._popup is None:
            self._popup = ExpressionPopup(self)
            self._popup.expression_selected.connect(self._insert_completion)
            self._popup.pattern_selected.connect(self._insert_pattern_completion)
        return self._popup

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        if self._popup is not None and self._popup.isVisible():
            if not self._popup.is_pointer_inside():
                self._popup.hide()
        if not self._is_resolved_view and self._raw_value != getattr(self, "_focus_initial_raw", self._raw_value):
            self._focus_initial_raw = self._raw_value
            self.valueChanged.emit(self._raw_value)

    def hideEvent(self, event):
        if self._popup is not None and self._popup.isVisible():
            self._popup.hide()
        super().hideEvent(event)

    def _on_text_changed(self):
        if not self._is_resolved_view:
            self._raw_value = self.toPlainText()
            self._update_dynamic_height()

    def _get_stage(self):
        return resolve_stage_for_widget(self, self.node)

    def _check_autocomplete(self):
        cursor = self.textCursor()
        block_text = cursor.block().text()
        col = cursor.positionInBlock()
        text_before = block_text[:col]

        if self._popup is None and not any(ch in text_before for ch in AUTOCOMPLETE_TRIGGER_CHARS):
            return

        stage, eval_ver = resolve_stage_and_version(self, self.node)
        if populate_autocomplete_popup(
            self.popup,
            text_before,
            stage,
            node=self.node,
            eval_version=eval_ver,
        ):
            global_pos = self.mapToGlobal(self.cursorRect().bottomRight() + QPoint(0, 4))
            self.popup.show_near_rect(self, anchor_global=global_pos)
            return

        if self._popup is not None and self._popup.isVisible():
            self._popup.hide()

    def _insert_pattern_completion(self, insert_text: str, replace_len: int):
        cursor = self.textCursor()
        if replace_len > 0:
            cursor.movePosition(QTextCursor.Left, QTextCursor.KeepAnchor, replace_len)
        cursor.insertText(insert_text)
        self._raw_value = self.toPlainText()
        self.valueChanged.emit(self._raw_value)
        if insert_text.endswith((":", "(", "/")):
            self._check_autocomplete()

    def _insert_completion(self, token: str):
        cursor = self.textCursor()
        text_before = cursor.block().text()[: cursor.positionInBlock()]
        rep = compute_token_replacement(text_before, token)
        if rep is None:
            return
        rep_len, insert_text = rep
        if rep_len > 0:
            cursor.movePosition(QTextCursor.Left, QTextCursor.KeepAnchor, rep_len)
        cursor.insertText(insert_text)
        self._raw_value = self.toPlainText()
        self.valueChanged.emit(self._raw_value)

    def event(self, event):
        if (
            event.type() == QEvent.KeyPress
            and event.key() == Qt.Key_Tab
            and not (event.modifiers() & Qt.ShiftModifier)
            and self._popup is not None
            and self._popup.isVisible()
        ):
            if handle_autocomplete_keypress(self._popup, event):
                return True
        return super().event(event)

    def keyPressEvent(self, event):
        if handle_autocomplete_keypress(self._popup, event):
            return

        if event.modifiers() & (Qt.ControlModifier | Qt.ShiftModifier) and event.key() in (Qt.Key_Return, Qt.Key_Enter):
            if not self._is_resolved_view:
                self.valueChanged.emit(self._raw_value)
            event.accept()
            return

        super().keyPressEvent(event)
        self._check_autocomplete()

    def line_number_area_width(self) -> int:
        digits = 1
        max_num = max(1, self.blockCount())
        while max_num >= 10:
            max_num //= 10
            digits += 1
        return 14 + self.fontMetrics().horizontalAdvance("9") * max(2, digits)

    def _update_line_number_area_width(self, _):
        self.setViewportMargins(self.line_number_area_width(), 0, 0, 0)

    def _update_line_number_area(self, rect: QRect, dy: int):
        if dy:
            self.line_number_area.scroll(0, dy)
        else:
            self.line_number_area.update(0, rect.y(), self.line_number_area.width(), rect.height())

        if rect.contains(self.viewport().rect()):
            self._update_line_number_area_width(0)

    def resizeEvent(self, event: QResizeEvent):
        super().resizeEvent(event)
        cr = self.contentsRect()
        self.line_number_area.setGeometry(QRect(cr.left(), cr.top(), self.line_number_area_width(), cr.height()))

    def _update_geometry_and_height(self, _):
        self._update_line_number_area_width(0)
        self._update_dynamic_height()

    def _update_dynamic_height(self):
        line_count = max(1, self.blockCount())
        clamped_lines = max(self.MIN_LINES, min(line_count, self.MAX_LINES))
        line_height = self.fontMetrics().lineSpacing()
        doc_margin = int(self.document().documentMargin() * 2)
        target_h = (clamped_lines * line_height) + doc_margin + 12
        self.setFixedHeight(target_h)

    def _highlight_current_line(self):
        extra_selections = []
        if not self.isReadOnly():
            selection = QTextEdit.ExtraSelection()
            selection.format.setBackground(QColor("#222222"))
            selection.format.setProperty(QTextFormat.FullWidthSelection, True)
            selection.cursor = self.textCursor()
            selection.cursor.clearSelection()
            extra_selections.append(selection)
        self.setExtraSelections(extra_selections)

    def line_number_area_paint_event(self, event: QPaintEvent):
        painter = QPainter(self.line_number_area)
        painter.fillRect(event.rect(), QColor("#1e1e1e"))

        block = self.firstVisibleBlock()
        block_number = block.blockNumber()
        top = int(self.blockBoundingGeometry(block).translated(self.contentOffset()).top())
        bottom = top + int(self.blockBoundingRect(block).height())

        painter.setPen(QColor("#666666"))
        painter.setFont(self.font())

        while block.isValid() and top <= event.rect().bottom():
            if block.isVisible() and bottom >= event.rect().top():
                number = str(block_number + 1)
                painter.drawText(
                    0,
                    top,
                    self.line_number_area.width() - 6,
                    self.fontMetrics().height(),
                    Qt.AlignRight,
                    number,
                )
            block = block.next()
            top = bottom
            bottom = top + int(self.blockBoundingRect(block).height())
            block_number += 1


# =====================================================================
# LABELS & ROW DIMMING
# =====================================================================

class ClickableParamLabel(QLabel):
    """Parameter label supporting left-click expression toggle and right-click Revert to Default."""

    clicked = Signal()
    revert_requested = Signal()

    _ACTIVE_STYLE = "ClickableParamLabel { color: #cccccc; } ClickableParamLabel:hover { color: #7ec7f8; text-decoration: underline; }"
    _PLAIN_STYLE = "ClickableParamLabel { color: #cccccc; }"
    _DIMMED_STYLE = "ClickableParamLabel { color: #606060; }"

    def __init__(self, text: str = "", parent: Optional[QWidget] = None):
        super().__init__(text, parent)
        self._has_resolved_toggle = False
        self._dimmed = False
        self.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

    def set_resolved_toggle_enabled(self, enabled: bool) -> None:
        self._has_resolved_toggle = bool(enabled)
        self.setCursor(Qt.PointingHandCursor if enabled and not self._dimmed else Qt.ArrowCursor)
        self._apply_style()

    def set_dimmed(self, dimmed: bool) -> None:
        self._dimmed = bool(dimmed)
        self.setCursor(Qt.PointingHandCursor if self._has_resolved_toggle and not self._dimmed else Qt.ArrowCursor)
        self._apply_style()

    def _apply_style(self) -> None:
        if self._dimmed:
            self.setStyleSheet(self._DIMMED_STYLE)
        elif self._has_resolved_toggle:
            self.setStyleSheet(self._ACTIVE_STYLE)
        else:
            self.setStyleSheet(self._PLAIN_STYLE)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and not self._dimmed:
            self.clicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)

    def contextMenuEvent(self, event):
        if self._dimmed:
            event.accept()
            return
        menu = QMenu(self)
        revert_act = menu.addAction("Revert to Default")
        action = menu.exec(event.globalPos())
        if action == revert_act:
            self.revert_requested.emit()
        event.accept()


def apply_row_dimmed(widget: QWidget, label: Optional[QLabel], active: bool) -> None:
    """Applies unified enabled/disabled + visual opacity fade on a parameter row."""
    widget.setEnabled(bool(active))
    if active:
        widget.setGraphicsEffect(None)
    else:
        eff = QGraphicsOpacityEffect(widget)
        eff.setOpacity(0.34)
        widget.setGraphicsEffect(eff)

    if isinstance(label, ClickableParamLabel):
        label.set_dimmed(not active)
    elif label is not None:
        label.setStyleSheet("" if active else "color: #606060;")


# =====================================================================
# FOLDER CONTAINERS (SIMPLE, COLLAPSIBLE, TAB, MULTIPARM)
# =====================================================================

_MULTIPARM_MIME = "application/x-uc-multiparm-index"


class _DragHandleLabel(QLabel):
    """Grab-handle ('|||') for reordering multiparm CollapsibleSectionCards via drag & drop."""

    def __init__(self, text: str = "|||", parent: Optional[QWidget] = None, card: Optional["CollapsibleSectionCard"] = None):
        super().__init__(text, parent)
        self._card = card
        self._drag_start_pos = None
        self.setObjectName("UcDragHandle")
        self.setCursor(Qt.OpenHandCursor)
        self.setToolTip("Drag to reorder")
        self.setFixedWidth(18)
        self.setAlignment(Qt.AlignCenter)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._drag_start_pos = event.position().toPoint()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if (event.buttons() & Qt.LeftButton) and self._drag_start_pos is not None and self._card is not None:
            dist = (event.position().toPoint() - self._drag_start_pos).manhattanLength()
            if dist >= max(4, QApplication.startDragDistance()):
                drag = QDrag(self._card)
                mime = QMimeData()
                mime.setData(_MULTIPARM_MIME, str(self._card.card_index).encode("utf-8"))
                drag.setMimeData(mime)
                self._drag_start_pos = None
                drag.exec(Qt.MoveAction)
                self.setCursor(Qt.OpenHandCursor)
                return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._drag_start_pos = None
        self.setCursor(Qt.OpenHandCursor)
        super().mouseReleaseEvent(event)


class CollapsibleSectionCard(QFrame):
    """Compact 18px clickable block-header collapsible section card (optionally reorderable & deletable)."""

    removeRequested = Signal(int)

    def __init__(
        self,
        title: str,
        collapsed: bool = False,
        parent: Optional[QWidget] = None,
        *,
        reorderable: bool = False,
        deletable: bool = False,
        index: int = 0,
    ):
        super().__init__(parent)
        self.setObjectName("UcCollapsibleCard")
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        self._title = title
        self._expanded = not collapsed
        self._index = int(index)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.header_btn = QPushButton(f"{'▾' if self._expanded else '▸'}  {title}", self)
        self.header_btn.setObjectName("UcSectionHeader")
        self.header_btn.setCursor(Qt.PointingHandCursor)
        self.header_btn.clicked.connect(self.toggle)

        self.drag_handle: Optional[_DragHandleLabel] = None
        self.delete_btn: Optional[QPushButton] = None

        if reorderable or deletable:
            header_bar = QWidget(self)
            header_bar.setObjectName("UcSectionHeaderBar")
            header_bar.setFixedHeight(18)
            hbar = QHBoxLayout(header_bar)
            hbar.setContentsMargins(2, 0, 2, 0)
            hbar.setSpacing(2)
            if reorderable:
                self.drag_handle = _DragHandleLabel("|||", header_bar, card=self)
                hbar.addWidget(self.drag_handle)
            hbar.addWidget(self.header_btn, 1)
            if deletable:
                self.delete_btn = QPushButton("×", header_bar)
                self.delete_btn.setObjectName("UcCardDeleteBtn")
                self.delete_btn.setFixedSize(18, 16)
                self.delete_btn.setCursor(Qt.PointingHandCursor)
                self.delete_btn.setToolTip("Remove this entry")
                self.delete_btn.clicked.connect(lambda: self.removeRequested.emit(self._index))
                hbar.addWidget(self.delete_btn)
            root.addWidget(header_bar)
        else:
            root.addWidget(self.header_btn)

        self.body = QWidget(self)
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(4, 3, 4, 4)
        self.body_layout.setSpacing(2)
        self.body.setVisible(self._expanded)
        root.addWidget(self.body)

    @property
    def card_index(self) -> int:
        return self._index

    @card_index.setter
    def card_index(self, val: int) -> None:
        self._index = int(val)

    def toggle(self) -> None:
        self.set_expanded(not self._expanded)

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = bool(expanded)
        self.body.setVisible(self._expanded)
        self.header_btn.setText(f"{'▾' if self._expanded else '▸'}  {self._title}")
        self.updateGeometry()


class PlainSectionCard(QFrame):
    """Simple non-collapsible dark framed block container with an optional static title bar."""

    def __init__(self, title: str = "", parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("UcCollapsibleCard")
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        self._title = title

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        if title:
            hdr = QLabel(f"  {title}", self)
            hdr.setObjectName("UcPlainSectionHeader")
            hdr.setFixedHeight(17)
            root.addWidget(hdr)

        self.body = QWidget(self)
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(4, 3, 4, 4)
        self.body_layout.setSpacing(2)
        root.addWidget(self.body)


class TabFolderWidget(QTabWidget):
    """Tab container folder widget with helper to create uniformly padded tab pages."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

    def add_folder_tab(self, title: str, margin: int = 2, spacing: int = 4) -> Tuple[QWidget, QVBoxLayout]:
        tab_page = QWidget(self)
        tab_lay = QVBoxLayout(tab_page)
        tab_lay.setContentsMargins(margin, margin, margin, margin)
        tab_lay.setSpacing(spacing)
        self.addTab(tab_page, title or "General")
        return tab_page, tab_lay


def create_folder_widget(
    folder_type: str,
    title: str = "",
    *,
    collapsed: bool = False,
    parent: Optional[QWidget] = None,
) -> QWidget:
    """Centralized factory for non-multiparm Folder container widgets ('simple', 'collapsible', 'tab')."""
    ftype = str(folder_type or "collapsible").lower()
    if ftype == "tab":
        return TabFolderWidget(parent=parent)
    if ftype == "simple":
        return PlainSectionCard(title, parent=parent)
    return CollapsibleSectionCard(title or "Settings", collapsed=collapsed, parent=parent)


class _MultiparmDropOverlay(QWidget):
    """Transparent overlay above child cards so the top/middle/bottom drop line is never occluded."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.line_y: Optional[int] = None

    def paintEvent(self, event):
        if self.line_y is not None:
            painter = QPainter(self)
            painter.fillRect(2, int(self.line_y), max(0, self.width() - 4), 2, QColor("#e57e25"))
            painter.end()


class MultiparmListContainer(QWidget):
    """Drag-and-drop reorderable container for multiparm CollapsibleSectionCard blocks."""

    reordered = Signal(int, int)
    removeRequested = Signal(int)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.vbox = QVBoxLayout(self)
        self.vbox.setContentsMargins(0, 3, 0, 3)
        self.vbox.setSpacing(4)
        self._pending_expanded: Optional[list[bool]] = None
        self._overlay = _MultiparmDropOverlay(self)
        self._overlay.setGeometry(self.rect())
        self._overlay.raise_()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._overlay.setGeometry(self.rect())
        self._overlay.raise_()

    def clear_cards(self) -> None:
        while self.vbox.count():
            it = self.vbox.takeAt(0)
            w = it.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self._set_drop_line(None)

    def add_card(self, card: QWidget) -> None:
        idx = self.vbox.count()
        if self._pending_expanded is not None and idx < len(self._pending_expanded):
            if hasattr(card, "set_expanded"):
                card.set_expanded(bool(self._pending_expanded[idx]))
            if idx == len(self._pending_expanded) - 1:
                self._pending_expanded = None
        if hasattr(card, "removeRequested"):
            card.removeRequested.connect(self._on_card_remove_requested)
        self.vbox.addWidget(card)
        self._overlay.raise_()

    def capture_expanded_states(self) -> list[bool]:
        return [bool(getattr(c, "_expanded", True)) for c in self._cards()]

    def prepare_reorder(self, src_idx: int, dst_idx: int) -> None:
        states = self.capture_expanded_states()
        if 0 <= src_idx < len(states) and 0 <= dst_idx < len(states):
            item = states.pop(src_idx)
            states.insert(dst_idx, item)
            self._pending_expanded = states

    def _on_card_remove_requested(self, idx: int) -> None:
        states = self.capture_expanded_states()
        if 0 <= idx < len(states):
            states.pop(idx)
            self._pending_expanded = states
        self.removeRequested.emit(idx)

    def _cards(self) -> list[QWidget]:
        return [self.vbox.itemAt(i).widget() for i in range(self.vbox.count()) if self.vbox.itemAt(i).widget() is not None]

    def _set_drop_line(self, y: Optional[int]) -> None:
        if self._overlay.line_y != y:
            self._overlay.line_y = y
            self._overlay.raise_()
            self._overlay.update()

    def _compute_drop_slot(self, y: float) -> tuple[int, Optional[int]]:
        cards = self._cards()
        if not cards:
            return 0, None
        for idx, c in enumerate(cards):
            geo = c.geometry()
            if y < geo.center().y():
                line_y = 0 if idx == 0 else max(0, geo.top() - 3)
                return idx, line_y
        last_geo = cards[-1].geometry()
        return len(cards), min(max(0, self.height() - 2), last_geo.bottom() + 1)

    def dragEnterEvent(self, event):
        if event.mimeData().hasFormat(_MULTIPARM_MIME):
            event.acceptProposedAction()
            _, y_line = self._compute_drop_slot(event.position().y())
            self._set_drop_line(y_line)
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if event.mimeData().hasFormat(_MULTIPARM_MIME):
            event.acceptProposedAction()
            _, y_line = self._compute_drop_slot(event.position().y())
            self._set_drop_line(y_line)
        else:
            super().dragMoveEvent(event)

    def dragLeaveEvent(self, event):
        self._set_drop_line(None)
        super().dragLeaveEvent(event)

    def dropEvent(self, event):
        self._set_drop_line(None)
        if not event.mimeData().hasFormat(_MULTIPARM_MIME):
            super().dropEvent(event)
            return
        try:
            src_idx = int(bytes(event.mimeData().data(_MULTIPARM_MIME)).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return
        cards = self._cards()
        if not (0 <= src_idx < len(cards)):
            return
        slot, _ = self._compute_drop_slot(event.position().y())
        dst_idx = slot - 1 if slot > src_idx else slot
        dst_idx = max(0, min(len(cards) - 1, dst_idx))
        event.acceptProposedAction()
        if dst_idx != src_idx:
            self.prepare_reorder(src_idx, dst_idx)
            self.reordered.emit(src_idx, dst_idx)


class BaseMultiparmWidget(QWidget):
    """
    Single centralized multiparm widget base used across all nodes:
    - Unified header: `<count_label>: [<count>] [+] [-] [Clear]`
    - Unified reorderable, deletable, collapsible card list (`MultiparmListContainer` + `CollapsibleSectionCard`)
    - Supports both node-bound (`set_param_fn`) and signal-bound (`valueChanged(list)`) modes.
    """

    valueChanged = Signal(list)
    interactiveValueChanged = Signal(list)

    def __init__(
        self,
        count_label: str,
        item_prefix: str,
        node: Optional["BaseNode"] = None,
        param: Optional[Parameter] = None,
        param_name: str = "",
        entries: Optional[list[Dict[str, Any]]] = None,
        set_param_fn: Optional[Callable[[str, Any], None]] = None,
        interactive_fn: Optional[Callable[[str, Any], None]] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.node = node
        self.param = param
        self.param_name = param_name or (param.name if param is not None else "")
        self.item_prefix = item_prefix
        self._set_p = set_param_fn
        self._interactive_p = interactive_fn
        self._entries: list[Dict[str, Any]] = [copy.deepcopy(e) for e in (entries or []) if isinstance(e, dict)]

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(3)

        hdr = QHBoxLayout()
        hdr.setSpacing(4)
        lbl_txt = count_label if str(count_label).endswith(":") else f"{count_label}:"
        hdr.addWidget(QLabel(lbl_txt, self))
        self.lbl_cnt = QLabel("0", self)
        self.lbl_cnt.setStyleSheet("background: #1b1b1b; padding: 1px 8px; border: 1px solid #3c3c3c;")
        hdr.addWidget(self.lbl_cnt)

        self.btn_add = QPushButton("+", self)
        self.btn_add.setFixedWidth(24)
        self.btn_rem = QPushButton("-", self)
        self.btn_rem.setFixedWidth(24)
        self.btn_clr = QPushButton("Clear", self)
        hdr.addWidget(self.btn_add)
        hdr.addWidget(self.btn_rem)
        hdr.addWidget(self.btn_clr)
        hdr.addStretch(1)
        root.addLayout(hdr)

        self.cards_box = MultiparmListContainer(self)
        self.cards_box.reordered.connect(self._move)
        self.cards_box.removeRequested.connect(self._remove_at)
        root.addWidget(self.cards_box)

        self.btn_add.clicked.connect(self.add_entry)
        self.btn_rem.clicked.connect(self.remove_last_entry)
        self.btn_clr.clicked.connect(self.clear_entries)

        self.rebuild()

    def _default_entry(self, next_index: int) -> Dict[str, Any]:
        return {}

    def _build_card_body(self, idx: int, entry: Dict[str, Any], card: CollapsibleSectionCard) -> None:
        pass

    def _before_rebuild(self) -> None:
        pass

    def _after_rebuild(self, entries: list[Dict[str, Any]]) -> None:
        pass

    def _get_live_entries(self) -> list[Dict[str, Any]]:
        if self._set_p is not None and self.node is not None and self.param_name:
            p = self.node.parameters.get(self.param_name)
            val = p.value if p is not None else []
            return copy.deepcopy(val) if isinstance(val, list) else []
        return copy.deepcopy(self._entries)

    def _commit_entries(self, entries: list[Dict[str, Any]], emit: bool = True) -> None:
        self._entries = copy.deepcopy(entries)
        if self._set_p is not None and self.param_name:
            self._set_p(self.param_name, copy.deepcopy(entries))
        if emit:
            self.valueChanged.emit(copy.deepcopy(entries))

    def _update_entry_field(self, idx: int, key: str, val: Any) -> None:
        cur = self._get_live_entries()
        if 0 <= idx < len(cur):
            cur[idx][key] = val
            self._commit_entries(cur, emit=True)

    def _interactive_entry_field(self, idx: int, key: str, val: Any) -> None:
        cur = self._get_live_entries()
        if 0 <= idx < len(cur):
            cur[idx][key] = val
            self._entries = copy.deepcopy(cur)
            if self._interactive_p is not None and self.param_name:
                self._interactive_p(self.param_name, copy.deepcopy(cur))
            self.interactiveValueChanged.emit(copy.deepcopy(cur))

    def add_entry(self) -> None:
        cur = self._get_live_entries()
        self.cards_box._pending_expanded = self.cards_box.capture_expanded_states() + [True]
        cur.append(self._default_entry(len(cur)))
        self._commit_entries(cur, emit=True)
        self.rebuild()

    def remove_last_entry(self) -> None:
        cur = self._get_live_entries()
        if cur:
            self.cards_box._on_card_remove_requested(len(cur) - 1)

    def clear_entries(self) -> None:
        self.cards_box._pending_expanded = None
        self._commit_entries([], emit=True)
        self.rebuild()

    def _remove_at(self, idx: int) -> None:
        cur = self._get_live_entries()
        if 0 <= idx < len(cur):
            cur.pop(idx)
            self._commit_entries(cur, emit=True)
            self.rebuild()

    def _move(self, src_idx: int, dst_idx: int) -> None:
        cur = self._get_live_entries()
        if 0 <= src_idx < len(cur) and 0 <= dst_idx < len(cur) and src_idx != dst_idx:
            item = cur.pop(src_idx)
            cur.insert(dst_idx, item)
            self._commit_entries(cur, emit=True)
            self.rebuild()

    def rebuild(self) -> None:
        self._before_rebuild()
        entries = self._get_live_entries()
        self._entries = copy.deepcopy(entries)
        self.lbl_cnt.setText(str(len(entries)))
        self.cards_box.setUpdatesEnabled(False)
        try:
            self.cards_box.clear_cards()
            for idx, entry in enumerate(entries):
                card = CollapsibleSectionCard(
                    f"{self.item_prefix} #{idx + 1}",
                    collapsed=False,
                    parent=self.cards_box,
                    reorderable=True,
                    deletable=True,
                    index=idx,
                )
                self._build_card_body(idx, entry, card)
                self.cards_box.add_card(card)
        finally:
            self.cards_box.setUpdatesEnabled(True)
        self._after_rebuild(entries)

    def get_value(self) -> list[Dict[str, Any]]:
        return self._get_live_entries()

    def set_node_context(self, node: Optional["BaseNode"], param: Optional[Parameter] = None) -> None:
        self.node = node
        if param is not None:
            self.param = param
            self.param_name = param.name

    def set_raw_value(self, entries: Optional[list[Dict[str, Any]]]) -> None:
        self.set_value(entries)

    def set_value(self, entries: Optional[list[Dict[str, Any]]]) -> None:
        normalized = [copy.deepcopy(e) for e in (entries or []) if isinstance(e, dict)]
        if normalized == self._entries and len(self.cards_box._cards()) == len(normalized):
            return
        self.cards_box._pending_expanded = self.cards_box.capture_expanded_states()
        self._entries = normalized
        self.rebuild()


class SolarisToggleGrid(QGridLayout):
    """
    Reusable 3-column grid ([Checkbox] [ClickableLabel:] [Control]) matching Houdini Solaris
    parameter enable toggles, backed exclusively by `widget_factory.py`.
    """

    def __init__(
        self,
        node,
        set_param_fn: Callable[[str, Any], None],
        interactive_fn: Optional[Callable[[str, Any], None]] = None,
        parent=None,
    ):
        super().__init__()
        self.node = node
        self._set_p = set_param_fn
        self._interactive_p = interactive_fn
        self._parent_w = parent
        self._row = 0
        self._max_col0_w = 0
        self.label_by_param: Dict[str, ClickableParamLabel] = {}
        self.setContentsMargins(2, 2, 2, 2)
        self.setHorizontalSpacing(5)
        self.setVerticalSpacing(2)
        self.setColumnStretch(2, 1)

    def _p(self, name: str):
        return self.node.parameters.get(name)

    def _val(self, name: str, default=None):
        p = self._p(name)
        return p.value if p is not None else default

    def _factory_update(self, param, val: Any):
        self._set_p(param.name, val)

    def _factory_interactive(self, param, val: Any):
        if self._interactive_p is not None:
            self._interactive_p(param.name, val)

    def add_separator(self):
        line = QFrame(self._parent_w)
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet("color: #363636;")
        self.addWidget(line, self._row, 0, 1, 3)
        self._row += 1

    def _make_row_label(
        self,
        param: Any,
        label: str,
        widget: QWidget,
        val_name: Optional[str],
    ) -> Optional[ClickableParamLabel]:
        if not label:
            return None
        if param is not None:
            lbl = create_clickable_label(
                param=param,
                target_widget=widget,
                node=self.node,
                update_param_fn=self._factory_update,
                parent=self._parent_w,
            )
            lbl.setText(f"{label}:")
            self.label_by_param[param.name] = lbl
            return lbl
        lbl = ClickableParamLabel(f"{label}:", self._parent_w)
        if val_name:
            self.label_by_param[val_name] = lbl
        return lbl

    def bind_row(self, en_name: str, label: str, widget: QWidget, val_name: Optional[str] = None):
        chk = create_field_editor(
            ParamType.BOOL,
            bool(self._val(en_name, False)),
            on_commit=lambda _v: None,
            parent=self._parent_w,
        )
        self._max_col0_w = max(self._max_col0_w, chk.sizeHint().width())
        en = chk.isChecked()

        p = self._p(val_name) if val_name else None
        lbl = self._make_row_label(p, label, widget, val_name)

        apply_row_dimmed(widget, lbl, en)
        chk.toggled.connect(
            lambda v, w=widget, l=lbl, k=en_name: (
                apply_row_dimmed(w, l, bool(v)),
                self._set_p(k, v),
            )
        )
        self.addWidget(chk, self._row, 0)
        if lbl is not None:
            self.addWidget(lbl, self._row, 1)
        self.addWidget(widget, self._row, 2)
        self._row += 1
        return chk, widget

    def add_param_row(self, en_name: Optional[str], val_name: str, label: str):
        p = self._p(val_name)
        show_lbl = bool(getattr(p, "show_label", True)) if p is not None else True
        if p is not None and p.param_type == ParamType.BOOL:
            is_inline = bool(getattr(p, "inline", False) or getattr(p, "widget_hint", None) == "inline_checkbox")
            chk_val = create_field_editor(
                ParamType.BOOL,
                bool(p.value),
                node=self.node,
                param=p,
                label=label if is_inline else "",
                on_commit=lambda v, k=val_name: self._set_p(k, v),
                parent=self._parent_w,
            )
            if en_name:
                row_lbl = "" if (is_inline or not show_lbl) else label
                return self.bind_row(en_name, row_lbl, chk_val, val_name=val_name)
            if is_inline:
                self.addWidget(chk_val, self._row, 2)
            elif show_lbl:
                lbl = self._make_row_label(p, label, chk_val, val_name)
                if lbl is not None:
                    self.addWidget(lbl, self._row, 1)
                self.addWidget(chk_val, self._row, 2)
            else:
                self.addWidget(chk_val, self._row, 1, 1, 2)
            self._row += 1
            return None, chk_val

        widget = create_parameter_widget(
            param=p,
            node=self.node,
            update_param_fn=self._factory_update,
            interactive_fn=self._factory_interactive if self._interactive_p is not None else None,
            action_fn=getattr(self, "_action_fn", None),
            parent=self._parent_w,
        )
        is_lbl_widget = p is not None and p.param_type == ParamType.LABEL
        eff_lbl = "" if (is_lbl_widget or not show_lbl) else label
        if en_name:
            return self.bind_row(en_name, eff_lbl, widget, val_name=val_name)
        lbl = self._make_row_label(p, eff_lbl, widget, val_name)
        if lbl is not None:
            self.addWidget(lbl, self._row, 1)
            self.addWidget(widget, self._row, 2)
        else:
            self.addWidget(widget, self._row, 1, 1, 2)
        self._row += 1
        return None, widget

    def add_joined_row(self, params_run: List[Any]):
        """Render a horizontal group of parameters (`join_next=True`) aligned in column 2 (or 1..2 if unlabeled)."""
        p0 = params_run[0]
        en0 = getattr(p0, "enable_param", None)
        chk0 = None
        lbl0 = None

        row_w = QWidget(self._parent_w)
        hl = QHBoxLayout(row_w)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(6)

        created_chks: Dict[str, QCheckBox] = {}
        created_widgets: Dict[str, QWidget] = {}

        for idx_r, rp in enumerate(params_run):
            ren = getattr(rp, "enable_param", None)
            r_show = bool(getattr(rp, "show_label", True))
            is_r_inline = bool(getattr(rp, "inline", False) or getattr(rp, "widget_hint", None) == "inline_checkbox")
            if rp.param_type == ParamType.BOOL:
                chk_txt = rp.label if (is_r_inline or (idx_r > 0 and r_show)) else ""
                rw = create_field_editor(
                    ParamType.BOOL,
                    bool(rp.value),
                    node=self.node,
                    param=rp,
                    label=chk_txt,
                    on_commit=lambda v, k=rp.name: self._set_p(k, v),
                    parent=row_w if idx_r > 0 or not ren else self._parent_w,
                )
            else:
                rw = create_parameter_widget(
                    param=rp,
                    node=self.node,
                    update_param_fn=self._factory_update,
                    interactive_fn=self._factory_interactive if self._interactive_p is not None else None,
                    action_fn=getattr(self, "_action_fn", None),
                    parent=row_w,
                )
            created_widgets[rp.name] = rw

            if idx_r == 0:
                want_lbl0 = r_show and rp.param_type != ParamType.LABEL and not (rp.param_type == ParamType.BOOL and is_r_inline)
                if en0:
                    chk0 = create_field_editor(
                        ParamType.BOOL,
                        bool(self._val(en0, False)),
                        on_commit=lambda _v: None,
                        parent=self._parent_w,
                    )
                    self._max_col0_w = max(self._max_col0_w, chk0.sizeHint().width())
                    created_chks[en0] = chk0
                    lbl0 = self._make_row_label(rp, rp.label if want_lbl0 else "", rw, rp.name)
                    en_state = chk0.isChecked()
                    apply_row_dimmed(rw, lbl0, en_state)
                    chk0.toggled.connect(
                        lambda v, w=rw, l=lbl0, k=en0: (
                            apply_row_dimmed(w, l, bool(v)),
                            self._set_p(k, v),
                        )
                    )
                elif want_lbl0:
                    lbl0 = self._make_row_label(rp, rp.label, rw, rp.name)
            else:
                rlbl = None
                if (
                    r_show
                    and rp.param_type not in (ParamType.BOOL, ParamType.BUTTON, ParamType.LABEL)
                    and rp.label
                ):
                    rlbl = self._make_row_label(rp, rp.label, rw, rp.name)
                if ren:
                    rchk = create_field_editor(
                        ParamType.BOOL,
                        bool(self._val(ren, False)),
                        on_commit=lambda _v: None,
                        parent=row_w,
                    )
                    created_chks[ren] = rchk
                    apply_row_dimmed(rw, rlbl, rchk.isChecked())
                    rchk.toggled.connect(
                        lambda v, w=rw, l=rlbl, k=ren: (
                            apply_row_dimmed(w, l, bool(v)),
                            self._set_p(k, v),
                        )
                    )
                    hl.addWidget(rchk)
                if rlbl is not None:
                    hl.addWidget(rlbl)
            stretch = 0 if rp.param_type in (ParamType.BOOL, ParamType.BUTTON) else 1
            hl.addWidget(rw, stretch)

        if chk0 is not None:
            self.addWidget(chk0, self._row, 0)
        if lbl0 is not None:
            self.addWidget(lbl0, self._row, 1)
            self.addWidget(row_w, self._row, 2)
        elif chk0 is not None:
            self.addWidget(row_w, self._row, 2)
        else:
            self.addWidget(row_w, self._row, 1, 1, 2)
        self._row += 1
        return created_chks, created_widgets


class GenericMultiparmWidget(BaseMultiparmWidget):
    """
    Universal declarative Multiparm Folder driven by `param.multiparm_schema`
    (`List[Parameter]`), supporting all field types, Solaris `[ ]` toggles,
    horizontal joins (`join_next`), nested folders, dependencies, and live interactive scrubbing.
    """

    def __init__(
        self,
        node,
        param,
        set_param_fn: Callable[[str, Any], None],
        interactive_fn: Optional[Callable[[str, Any], None]] = None,
        parent=None,
    ):
        self._schema = list(getattr(param, "multiparm_schema", None) or [])
        item_lbl = getattr(param, "multiparm_item_label", None) or param.label.replace(" Count", "") or "Entry"
        super().__init__(
            count_label=param.label,
            item_prefix=item_lbl,
            node=node,
            param=param,
            param_name=param.name,
            set_param_fn=set_param_fn,
            interactive_fn=interactive_fn,
            parent=parent,
        )

    def _default_entry(self, next_index: int) -> Dict[str, Any]:
        entry: Dict[str, Any] = {}
        for cp in self._schema:
            entry[cp.name] = copy.deepcopy(cp.default)
        return entry

    def _build_card_body(self, idx: int, entry: Dict[str, Any], card: CollapsibleSectionCard) -> None:
        if not self._schema:
            lbl = QLabel("(Empty Multiparm schema — add child parameters)", card.body)
            lbl.setStyleSheet("color: #777777; font-style: italic;")
            card.body_layout.addWidget(lbl)
            return

        class _RecordProxy:
            def __init__(self, params_dict, parent_node):
                self.parameters = params_dict
                self.name = getattr(parent_node, "name", "node") if parent_node is not None else "node"
                self.graph = getattr(parent_node, "graph", None) if parent_node is not None else None

        rec_params = {}
        for cp in self._schema:
            cp_clone = copy.deepcopy(cp)
            if cp.name in entry:
                cp_clone.set_value_silent(copy.deepcopy(entry[cp.name]))
            rec_params[cp.name] = cp_clone
        proxy = _RecordProxy(rec_params, self.node)

        def _commit_rec(k: str, v: Any):
            if k in rec_params:
                rec_params[k].set_value_silent(v)
            self._update_entry_field(idx, k, v)

        def _inter_rec(k: str, v: Any):
            if k in rec_params:
                rec_params[k].set_value_silent(v)
            self._interactive_entry_field(idx, k, v)

        w_by_param: Dict[str, QWidget] = {}
        lbl_by_param: Dict[str, QLabel] = {}
        visible = [p for p in rec_params.values() if not getattr(p, "hidden", False)]

        def _populate_mp_group(parent_w: QWidget, parent_lay: QVBoxLayout, p_slice: List[Any]):
            grid = SolarisToggleGrid(proxy, _commit_rec, interactive_fn=_inter_rec, parent=parent_w)
            parent_lay.addLayout(grid)
            i = 0
            while i < len(p_slice):
                p = p_slice[i]
                run = [p]
                while getattr(run[-1], "join_next", False) and (i + len(run)) < len(p_slice):
                    nxt = p_slice[i + len(run)]
                    if is_full_width_param(nxt):
                        break
                    run.append(nxt)
                if len(run) == 1:
                    _, w = grid.add_param_row(getattr(p, "enable_param", None), p.name, p.label)
                    w_by_param[p.name] = w
                else:
                    _, wmap = grid.add_joined_row(run)
                    w_by_param.update(wmap)
                if getattr(run[-1], "separator_after", False):
                    grid.add_separator()
                i += len(run)
            lbl_by_param.update(grid.label_by_param)

        def _populate_mp_level(parent_w: QWidget, parent_lay: QVBoxLayout, p_slice: List[Any], depth: int):
            paths = [get_param_containers(p) for p in p_slice]
            i = 0
            n = len(p_slice)
            while i < n:
                p_path = paths[i]
                if len(p_path) <= depth:
                    leaf_batch: List[Any] = []
                    while i < n and len(paths[i]) <= depth:
                        leaf_batch.append(p_slice[i])
                        i += 1
                    _populate_mp_group(parent_w, parent_lay, leaf_batch)
                    continue
                title, ftype = p_path[depth]
                if ftype == "tab":
                    tabs_w = TabFolderWidget(parent=parent_w)
                    tab_groups: List[tuple] = []
                    tab_map: Dict[str, List[Any]] = {}
                    while i < n and len(paths[i]) > depth and paths[i][depth][1] == "tab":
                        tname = paths[i][depth][0] or "General"
                        if tname not in tab_map:
                            tab_map[tname] = []
                            tab_groups.append((tname, tab_map[tname]))
                        tab_map[tname].append(p_slice[i])
                        i += 1
                    for tname, tparams in tab_groups:
                        tp, tl = tabs_w.add_folder_tab(tname, margin=2, spacing=3)
                        _populate_mp_level(tp, tl, tparams, depth + 1)
                        tl.addStretch(1)
                    parent_lay.addWidget(tabs_w)
                else:
                    sec_params: List[Any] = []
                    while i < n and len(paths[i]) > depth and paths[i][depth] == (title, ftype):
                        sec_params.append(p_slice[i])
                        i += 1
                    box = create_folder_widget(ftype, title, collapsed=False, parent=parent_w)
                    parent_lay.addWidget(box)
                    _populate_mp_level(box.body, box.body_layout, sec_params, depth + 1)

        _populate_mp_level(card.body, card.body_layout, visible, 0)

        dep_params = [p for p in visible if getattr(p, "enabled_when_param", None) or getattr(p, "enabled_when_equals", None)]

        def _sync_deps():
            for dp in dep_params:
                tw = w_by_param.get(dp.name)
                if tw is not None:
                    apply_row_dimmed(tw, lbl_by_param.get(dp.name), eval_param_enabled(proxy, dp, w_by_param))

        _sync_deps()
        for dp in dep_params:
            for dep_k in (getattr(dp, "enabled_when_param", None), (getattr(dp, "enabled_when_equals", None) or (None, None))[0]):
                src_w = w_by_param.get(dep_k) if dep_k else None
                if isinstance(src_w, QCheckBox):
                    src_w.toggled.connect(lambda _=None: _sync_deps())
                elif isinstance(src_w, QComboBox):
                    src_w.currentTextChanged.connect(lambda _=None: _sync_deps())


# =====================================================================
# DECLARATIVE PLACEABLE WIDGET CATALOG (SINGLE SOURCE OF TRUTH)
# =====================================================================

@dataclass(frozen=True)
class ParameterWidgetSpec:
    """Declarative specification for any widget or container placeable on a node parameter interface."""

    id: str
    label: str
    category: str
    kind: str = "param"  # "folder" | "separator" | "param"
    param_type: str = "string"
    base_name: str = "param"
    base_label: str = "Param"
    default: Any = ""
    options: Tuple[str, ...] = ()
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    step: Optional[float] = None
    widget_hint: Optional[str] = None
    folder_type: str = "collapsible"
    show_label: Optional[bool] = None
    label_align: str = "left"
    inline: bool = False
    # Declarative Inspector capabilities (used dynamically by Node Builder)
    supports_default: bool = True
    supports_bounds: bool = False
    supports_options: bool = False
    supports_placeholder: bool = False
    supports_file_filter: bool = False
    supports_inline: bool = False
    supports_align: bool = False
    supports_hint: bool = False
    supports_enable_toggle: bool = True


WIDGET_CATALOG: Dict[str, ParameterWidgetSpec] = {}
WIDGET_HINT_REGISTRY: Dict[str, Callable[..., QWidget]] = {}
FULL_WIDTH_WIDGET_HINTS = frozenset(
    {"sublayers", "reference_entries", "multi_input_overrides", "typed_kv", "collections", "variants"}
)
_BUILTIN_HINTS_LOADED = False


def register_palette_widget(spec: ParameterWidgetSpec) -> None:
    """Register or update a placeable parameter widget in `WIDGET_CATALOG`."""
    WIDGET_CATALOG[spec.id] = spec


def unregister_palette_widget(widget_id: str) -> None:
    """Remove a placeable widget from `WIDGET_CATALOG` (primarily for tests)."""
    WIDGET_CATALOG.pop(widget_id, None)


def get_palette_widget_specs() -> List[ParameterWidgetSpec]:
    """Return all registered placeable widget specs in registration order (ensuring builtin hints are loaded)."""
    _ensure_builtin_hints()
    return list(WIDGET_CATALOG.values())


def get_widget_spec(widget_id: str) -> Optional[ParameterWidgetSpec]:
    """Look up a `ParameterWidgetSpec` by its palette id."""
    _ensure_builtin_hints()
    return WIDGET_CATALOG.get(widget_id)


def get_widget_spec_for_param(param_type: str, widget_hint: Optional[str] = None) -> Optional[ParameterWidgetSpec]:
    """Resolve the matching `ParameterWidgetSpec` for a parameter's `param_type` and `widget_hint`."""
    _ensure_builtin_hints()
    if widget_hint:
        for spec in WIDGET_CATALOG.values():
            if spec.kind == "param" and spec.widget_hint == widget_hint:
                return spec
    pt = str(param_type or "").lower()
    for spec in WIDGET_CATALOG.values():
        if spec.kind == "param" and spec.param_type == pt and not spec.widget_hint:
            return spec
    return None


def register_widget_hint(
    hint_name: str,
    factory_fn: Callable[..., QWidget],
    *,
    full_width: bool = False,
    palette_spec: Optional[ParameterWidgetSpec] = None,
) -> None:
    """Register a custom `widget_hint` factory and optionally expose it in `WIDGET_CATALOG`."""
    WIDGET_HINT_REGISTRY[hint_name] = factory_fn
    if full_width:
        global FULL_WIDTH_WIDGET_HINTS
        FULL_WIDTH_WIDGET_HINTS = FULL_WIDTH_WIDGET_HINTS | {hint_name}
    if palette_spec is not None:
        register_palette_widget(palette_spec)


def _ensure_builtin_hints() -> None:
    global _BUILTIN_HINTS_LOADED
    if _BUILTIN_HINTS_LOADED:
        return
    _BUILTIN_HINTS_LOADED = True
    import usd_composer.ui.parameters.multiparm_widget  # noqa: F401
    import usd_composer.ui.parameters.solaris_ui  # noqa: F401


def is_full_width_param(param: Parameter) -> bool:
    """Returns True if a parameter renders as a full-row block/multiparm/table without a left row label."""
    hint = getattr(param, "widget_hint", None)
    return param.param_type == ParamType.MULTIPARM or (hint in FULL_WIDTH_WIDGET_HINTS)


def _register_builtin_catalog() -> None:
    builtins: List[ParameterWidgetSpec] = [
        # Structure & Layout
        ParameterWidgetSpec(
            id="folder",
            label="Folder",
            category="Structure & Layout",
            kind="folder",
            base_name="folder",
            base_label="Folder",
            folder_type="collapsible",
            supports_default=False,
            supports_enable_toggle=False,
        ),
        ParameterWidgetSpec(
            id="separator",
            label="Separator Line",
            category="Structure & Layout",
            kind="separator",
            base_name="separator",
            base_label="Separator",
            supports_default=False,
            supports_enable_toggle=False,
        ),
        ParameterWidgetSpec(
            id="label",
            label="Label",
            category="Structure & Layout",
            kind="param",
            param_type="label",
            base_name="label",
            base_label="Information Text",
            default="Information Text",
            show_label=False,
            label_align="left",
            supports_default=True,
            supports_align=True,
        ),
        # Numeric & Vectors
        ParameterWidgetSpec(
            id="float",
            label="Float",
            category="Numeric & Vectors",
            param_type="float",
            base_name="amount",
            base_label="Amount",
            default=1.0,
            min_value=0.0,
            max_value=10.0,
            step=0.1,
            supports_bounds=True,
        ),
        ParameterWidgetSpec(
            id="vec2",
            label="Float Vector 2",
            category="Numeric & Vectors",
            param_type="vec2",
            base_name="vec2",
            base_label="Vector 2",
            default=(0.0, 0.0),
            step=0.1,
        ),
        ParameterWidgetSpec(
            id="vec3",
            label="Float Vector 3",
            category="Numeric & Vectors",
            param_type="vec3",
            base_name="vec3",
            base_label="Vector 3",
            default=(0.0, 0.0, 0.0),
            step=0.1,
        ),
        ParameterWidgetSpec(
            id="vec4",
            label="Float Vector 4",
            category="Numeric & Vectors",
            param_type="vec4",
            base_name="vec4",
            base_label="Vector 4",
            default=(0.0, 0.0, 0.0, 0.0),
            step=0.1,
        ),
        ParameterWidgetSpec(
            id="int",
            label="Integer",
            category="Numeric & Vectors",
            param_type="int",
            base_name="count",
            base_label="Count",
            default=1,
            min_value=1,
            max_value=100,
            step=1,
            supports_bounds=True,
        ),
        ParameterWidgetSpec(
            id="int2",
            label="Integer Vector 2",
            category="Numeric & Vectors",
            param_type="int2",
            base_name="ivec2",
            base_label="Int Vector 2",
            default=(0, 0),
            step=1,
        ),
        ParameterWidgetSpec(
            id="int3",
            label="Integer Vector 3",
            category="Numeric & Vectors",
            param_type="int3",
            base_name="ivec3",
            base_label="Int Vector 3",
            default=(0, 0, 0),
            step=1,
        ),
        ParameterWidgetSpec(
            id="int4",
            label="Integer Vector 4",
            category="Numeric & Vectors",
            param_type="int4",
            base_name="ivec4",
            base_label="Int Vector 4",
            default=(0, 0, 0, 0),
            step=1,
        ),
        ParameterWidgetSpec(
            id="color3",
            label="Color RGB",
            category="Numeric & Vectors",
            param_type="color3",
            base_name="color",
            base_label="Color",
            default=(1.0, 1.0, 1.0),
        ),
        ParameterWidgetSpec(
            id="color4",
            label="Color RGBA",
            category="Numeric & Vectors",
            param_type="color4",
            base_name="rgba_color",
            base_label="RGBA Color",
            default=(1.0, 1.0, 1.0, 1.0),
        ),
        # Text, Choices & Actions
        ParameterWidgetSpec(
            id="bool",
            label="Checkbox",
            category="Text, Choices & Actions",
            param_type="bool",
            base_name="enabled",
            base_label="Enabled",
            default=False,
            inline=False,
            supports_inline=True,
        ),
        ParameterWidgetSpec(
            id="string",
            label="String",
            category="Text, Choices & Actions",
            param_type="string",
            base_name="tag",
            base_label="Tag",
            default="",
            supports_placeholder=True,
            supports_hint=True,
        ),
        ParameterWidgetSpec(
            id="prim_path",
            label="Prim Path",
            category="Text, Choices & Actions",
            param_type="prim_path",
            base_name="prim_path",
            base_label="Primitive Path",
            default="/$OS",
            supports_placeholder=True,
        ),
        ParameterWidgetSpec(
            id="choice",
            label="Choice Dropdown",
            category="Text, Choices & Actions",
            param_type="choice",
            base_name="mode",
            base_label="Mode",
            default="Option A",
            options=("Option A", "Option B", "Option C"),
            supports_options=True,
        ),
        ParameterWidgetSpec(
            id="file_load",
            label="File Load",
            category="Text, Choices & Actions",
            param_type="file_load",
            base_name="asset_file",
            base_label="File Path",
            default="",
            supports_file_filter=True,
        ),
        ParameterWidgetSpec(
            id="file_save",
            label="File Save",
            category="Text, Choices & Actions",
            param_type="file_save",
            base_name="output_file",
            base_label="Output File",
            default="",
            supports_file_filter=True,
        ),
        ParameterWidgetSpec(
            id="text",
            label="Multiline Code / Text",
            category="Text, Choices & Actions",
            param_type="text",
            base_name="script",
            base_label="Text / Code",
            default="",
            supports_placeholder=True,
            supports_hint=True,
        ),
        ParameterWidgetSpec(
            id="button",
            label="Action Button",
            category="Text, Choices & Actions",
            param_type="button",
            base_name="execute_btn",
            base_label="Run Action",
            default="",
            show_label=False,
            supports_default=False,
        ),
    ]
    for spec in builtins:
        register_palette_widget(spec)


_register_builtin_catalog()


# =====================================================================
# CENTRALIZED FIELD & PARAMETER WIDGET CREATION
# =====================================================================

def create_field_editor(
    param_type: ParamType,
    value: Any,
    *,
    node: Optional["BaseNode"] = None,
    param: Optional[Parameter] = None,
    param_name: str = "",
    label: str = "",
    options: Optional[list[str]] = None,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    step: Optional[float] = None,
    file_filter: Optional[str] = None,
    placeholder: Optional[str] = None,
    on_commit: Optional[Callable[[Any], None]] = None,
    on_interactive: Optional[Callable[[Any], None]] = None,
    on_action: Optional[Callable[[], None]] = None,
    parent: Optional[QWidget] = None,
) -> QWidget:
    """
    Single centralized factory for individual field editors across both top-level
    node parameters and embedded multiparm sub-fields.
    """
    if param_type in (ParamType.FLOAT, ParamType.INT):
        is_int = param_type == ParamType.INT
        eff_step = float(step if step is not None else (getattr(param, "step", None) or (1.0 if is_int else 0.1)))
        widget = NumericSliderWidget(
            default_val=str(value if value is not None else (0 if is_int else 0.0)),
            is_int=is_int,
            step=eff_step,
            min_val=min_value if min_value is not None else getattr(param, "min_value", None),
            max_val=max_value if max_value is not None else getattr(param, "max_value", None),
            node=node,
            param=param,
            parent=parent,
        )
        if on_commit is not None:
            def _commit_num(w=widget, ii=is_int):
                text_str = w.get_raw_value().strip()
                if not text_str:
                    on_commit(0 if ii else 0.0)
                    return
                if "$" in text_str:
                    on_commit(text_str)
                    return
                try:
                    on_commit(int(float(text_str)) if ii else float(text_str))
                except ValueError:
                    on_commit(text_str)

            widget.editingFinished.connect(_commit_num)
            widget.returnPressed.connect(_commit_num)
            widget.expressionChanged.connect(lambda _=None: _commit_num())
        if on_interactive is not None:
            widget.interactiveValueChanged.connect(
                lambda v, ii=is_int: on_interactive(int(v) if ii else v)
            )
        return widget

    if param_type == ParamType.BOOL:
        chk = QCheckBox(label, parent) if label else QCheckBox(parent)
        chk.setChecked(bool(value))
        if on_commit is not None:
            chk.toggled.connect(lambda val: on_commit(bool(val)))
        return chk

    if param_type == ParamType.CHOICE:
        combo = QComboBox(parent)
        combo.setFixedHeight(20)
        combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(6)
        opts = list(options if options is not None else (getattr(param, "options", None) or []))
        combo.addItems(opts)
        if value is not None and str(value) in opts:
            combo.setCurrentText(str(value))
        if on_commit is not None:
            combo.currentTextChanged.connect(lambda val: on_commit(val))
        return combo

    if param_type in VECTOR_PARAM_SPECS:
        dims, is_int = VECTOR_PARAM_SPECS[param_type]
        if step is not None:
            eff_step = float(step)
        elif is_int:
            eff_step = 1.0
        else:
            eff_step = 1.0 if "rot" in param_name.lower() else 0.1
        vec_w = (
            Vec3Widget(default_val=value, step=eff_step, parent=parent)
            if (dims == 3 and not is_int)
            else VectorWidget(default_val=value, step=eff_step, dimensions=dims, is_int=is_int, parent=parent)
        )
        vec_w.set_node_context(node, param)
        if on_commit is not None:
            vec_w.valueChanged.connect(lambda val: on_commit(val))
        if on_interactive is not None:
            vec_w.interactiveValueChanged.connect(lambda val: on_interactive(val))
        return vec_w

    if param_type in (ParamType.COLOR3, ParamType.COLOR4):
        col_w = ColorPickerWidget(default_val=value, parent=parent)
        if on_commit is not None:
            col_w.valueChanged.connect(lambda val: on_commit(val))
        if on_interactive is not None:
            col_w.interactiveValueChanged.connect(lambda val: on_interactive(val))
        return col_w

    if param_type in (ParamType.FILE_LOAD, ParamType.FILE_SAVE):
        is_save = param_type == ParamType.FILE_SAVE
        custom_filter = file_filter or getattr(param, "file_filter", None)
        if custom_filter:
            f_filter = custom_filter
        else:
            is_texture = (
                any(k in param_name.lower() for k in ("texture", "image", "hdri", "map", "file"))
                and not param_name.lower().endswith("usd")
            )
            if is_texture and not is_save:
                f_filter = (
                    "HDRI & Image Files (*.exr *.hdr *.hdri *.tx *.rat *.jpg *.jpeg *.png *.tif *.tiff *.tga);;"
                    "USD Files (*.usd *.usda *.usdc);;All Files (*.*)"
                )
            else:
                f_filter = "USD Files (*.usd *.usda *.usdc);;All Files (*.*)"
        file_w = FilePickerWidget(
            default_val=str(value or ""),
            is_save=is_save,
            file_filter=f_filter,
            parent=parent,
        )
        file_w.set_node_context(node, param)
        if on_commit is not None:
            file_w.valueChanged.connect(lambda val: on_commit(val))
        return file_w

    if param_type == ParamType.TEXT:
        code_edit = CodeEditorWidget(
            default_text=str(value or ""),
            node=node,
            param=param,
            parent=parent,
        )
        if on_commit is not None:
            code_edit.valueChanged.connect(lambda val: on_commit(val))
        return code_edit

    if param_type == ParamType.BUTTON:
        btn = QPushButton(label or (param.label if param else param_name), parent)
        btn.setFixedHeight(20)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        if on_action is not None:
            btn.clicked.connect(lambda _checked=False: on_action())
        return btn

    if param_type == ParamType.LABEL:
        txt = str(value) if value not in (None, "") else (label or (param.label if param else ""))
        lbl_w = QLabel(txt, parent)
        align_name = str(getattr(param, "label_align", "left") if param is not None else "left").lower()
        align_map = {
            "left": Qt.AlignLeft | Qt.AlignVCenter,
            "center": Qt.AlignHCenter | Qt.AlignVCenter,
            "right": Qt.AlignRight | Qt.AlignVCenter,
        }
        lbl_w.setAlignment(align_map.get(align_name, Qt.AlignLeft | Qt.AlignVCenter))
        lbl_w.setStyleSheet("color: #d0d0d0; padding: 1px 2px;")
        if param is not None and param.help_text:
            lbl_w.setToolTip(param.help_text)
        return lbl_w

    edit = ExpressionLineEdit(
        default_val=str(value if value is not None else ""),
        node=node,
        param=param,
        is_numeric=False,
        parent=parent,
    )
    ph = placeholder if placeholder is not None else getattr(param, "placeholder", None)
    if ph:
        edit.setPlaceholderText(str(ph))
    if on_commit is not None:
        edit.editingFinished.connect(lambda w=edit: on_commit(w.get_raw_value()))
        edit.returnPressed.connect(lambda w=edit: on_commit(w.get_raw_value()))
        edit.expressionChanged.connect(lambda _=None, w=edit: on_commit(w.get_raw_value()))
    return edit


class ApiSchemasWidget(QWidget):
    """Centralized Applied API Schemas token input + multi-select schema dropdown."""

    valueChanged = Signal(str)

    def __init__(self, default_val: str = "", node=None, param=None, parent=None):
        super().__init__(parent)
        hl = QHBoxLayout(self)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(2)

        self.edit = create_field_editor(
            ParamType.STRING,
            default_val,
            node=node,
            param=param,
            on_commit=self.valueChanged.emit,
            parent=self,
        )
        hl.addWidget(self.edit, 1)

        btn = QToolButton(self)
        btn.setText("▼")
        btn.setFixedWidth(20)
        btn.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(btn)

        def _tokens():
            return [t.strip() for t in self.edit.text().replace(",", " ").split() if t.strip()]

        def _populate_menu():
            from usd_composer.schemas import get_applied_api_schemas
            menu.clear()
            cur_tokens = _tokens()
            for sname in get_applied_api_schemas():
                act = menu.addAction(sname)
                act.setCheckable(True)
                act.setChecked(sname in cur_tokens)
                act.triggered.connect(lambda _=False, s=sname: _toggle_schema(s))

        def _toggle_schema(sname: str):
            tokens = _tokens()
            tokens = [t for t in tokens if t != sname] if sname in tokens else tokens + [sname]
            new_txt = " ".join(tokens)
            self.edit.set_raw_value(new_txt)
            self.valueChanged.emit(new_txt)

        menu.aboutToShow.connect(_populate_menu)
        btn.setMenu(menu)
        hl.addWidget(btn)

    def set_raw_value(self, val):
        self.edit.set_raw_value(val)

    def set_value(self, val):
        self.edit.set_raw_value(val)

    def get_raw_value(self) -> str:
        return self.edit.get_raw_value()

    def set_node_context(self, node, param=None):
        self.edit.set_node_context(node, param)

    def toggle_resolved_view(self):
        self.edit.toggle_resolved_view()

    def is_resolved_view(self) -> bool:
        return self.edit.is_resolved_view()

    def _update_resolved_display(self):
        self.edit._update_resolved_display()


def _create_api_schemas_widget(*, param, node, update_param_fn, parent=None, **_kwargs):
    w = ApiSchemasWidget(default_val=str(param.value or ""), node=node, param=param, parent=parent)
    w.valueChanged.connect(lambda val: update_param_fn(node.parameters.get(param.name, param) if node else param, val))
    return w


register_widget_hint(
    "api_schemas",
    _create_api_schemas_widget,
    palette_spec=ParameterWidgetSpec(
        id="api_schemas",
        label="API Schemas Picker",
        category="Special Hints",
        param_type="string",
        base_name="api_schemas",
        base_label="Apply API Schemas",
        default="",
        widget_hint="api_schemas",
        supports_hint=True,
    ),
)

register_widget_hint(
    "generic_multiparm",
    lambda *, param, node, update_param_fn, interactive_fn=None, parent=None, **_kw: GenericMultiparmWidget(
        node=node,
        param=param,
        set_param_fn=lambda k, v: update_param_fn(node.parameters[k], v) if (node and k in node.parameters) else None,
        interactive_fn=(
            (lambda k, v: interactive_fn(node.parameters[k], v) if (node and k in node.parameters) else None)
            if interactive_fn is not None
            else None
        ),
        parent=parent,
    ),
    full_width=True,
)


def eval_param_enabled(
    node: Optional["BaseNode"],
    param: Parameter,
    widget_map: Optional[Dict[str, QWidget]] = None,
) -> bool:
    """Evaluate declarative enable_param, enabled_when_param, and enabled_when_equals conditions."""
    if node is None:
        return True
    wmap = widget_map or {}
    for attr in ("enable_param", "enabled_when_param"):
        dep_bool = getattr(param, attr, None)
        if dep_bool and dep_bool in node.parameters:
            src_w = wmap.get(dep_bool)
            val = src_w.isChecked() if isinstance(src_w, QCheckBox) else bool(node.parameters[dep_bool].value)
            if not val:
                return False
    dep_eq = getattr(param, "enabled_when_equals", None)
    if dep_eq and isinstance(dep_eq, (tuple, list)) and len(dep_eq) == 2:
        k, expected = dep_eq
        if k in node.parameters:
            src_w = wmap.get(k)
            cur = src_w.currentText() if isinstance(src_w, QComboBox) else node.parameters[k].value
            if cur != expected:
                return False
    return True


def sync_widget_value(widget: QWidget, value: Any) -> None:
    """Safely synchronizes any parameter widget from a parameter value without triggering signals."""
    if isinstance(widget, (QPushButton, QLabel)):
        if isinstance(widget, QLabel) and value not in (None, ""):
            widget.setText(str(value))
        return
    widget.blockSignals(True)
    try:
        if isinstance(widget, QCheckBox):
            widget.setChecked(bool(value))
        elif isinstance(widget, QComboBox):
            widget.setCurrentText(str(value if value is not None else ""))
        elif hasattr(widget, "set_raw_value"):
            widget.set_raw_value(value)
        elif hasattr(widget, "set_value"):
            widget.set_value(value)
        elif hasattr(widget, "setText"):
            widget.setText(str(value if value is not None else ""))
        elif hasattr(widget, "setCurrentText"):
            widget.setCurrentText(str(value if value is not None else ""))
        elif hasattr(widget, "setChecked"):
            widget.setChecked(bool(value))
    finally:
        widget.blockSignals(False)


def create_clickable_label(
    param: Parameter,
    target_widget: QWidget,
    node: Optional["BaseNode"] = None,
    update_param_fn: Optional[Callable[[Parameter, Any], None]] = None,
    parent: Optional[QWidget] = None,
) -> ClickableParamLabel:
    """Builds a unified ClickableParamLabel wired to resolved toggle + Revert to Default."""
    lbl = ClickableParamLabel(f"{param.label}:", parent=parent)
    has_toggle = hasattr(target_widget, "toggle_resolved_view")
    lbl.set_resolved_toggle_enabled(has_toggle)
    if has_toggle:
        lbl.clicked.connect(target_widget.toggle_resolved_view)
    if param.help_text:
        lbl.setToolTip(param.help_text)

    def _revert():
        if node is None:
            return
        p = node.parameters.get(param.name, param)
        default_val = copy.deepcopy(p.default)
        sync_widget_value(target_widget, default_val)
        if update_param_fn is not None:
            update_param_fn(p, default_val)

    lbl.revert_requested.connect(_revert)
    return lbl


def create_parameter_widget(
    param: Parameter,
    node: Optional["BaseNode"],
    update_param_fn: Callable[[Parameter, Any], None],
    interactive_fn: Optional[Callable[[Parameter, Any], None]] = None,
    action_fn: Optional[Callable[[str], None]] = None,
    resolve_param_fn: Optional[Callable[[str, Parameter], Parameter]] = None,
    parent: Optional[QWidget] = None,
) -> QWidget:
    """Centralized widget factory for all USD Composer ParamType and widget_hint parameters."""
    _ensure_builtin_hints()
    p_type = param.param_type
    p_name = param.name
    hint = getattr(param, "widget_hint", None)

    def _live(name: str, fallback: Parameter) -> Parameter:
        if resolve_param_fn is not None:
            return resolve_param_fn(name, fallback)
        if node is not None and name in node.parameters:
            return node.parameters[name]
        return fallback

    if hint and hint in WIDGET_HINT_REGISTRY:
        return WIDGET_HINT_REGISTRY[hint](
            param=param,
            node=node,
            update_param_fn=update_param_fn,
            interactive_fn=interactive_fn,
            action_fn=action_fn,
            parent=parent,
        )

    if p_type == ParamType.MULTIPARM:
        if getattr(param, "multiparm_schema", None) is not None and "generic_multiparm" in WIDGET_HINT_REGISTRY:
            fallback_hint = "generic_multiparm"
        else:
            fallback_hint = "typed_kv" if getattr(param, "multiparm_item_label", None) else "variants"
        return WIDGET_HINT_REGISTRY[fallback_hint](
            param=param,
            node=node,
            update_param_fn=update_param_fn,
            interactive_fn=interactive_fn,
            action_fn=action_fn,
            parent=parent,
        )

    return create_field_editor(
        p_type,
        param.value,
        node=node,
        param=param,
        param_name=p_name,
        label=param.label if p_type == ParamType.BUTTON else "",
        options=param.options,
        min_value=getattr(param, "min_value", None),
        max_value=getattr(param, "max_value", None),
        step=getattr(param, "step", None),
        file_filter=getattr(param, "file_filter", None),
        placeholder=getattr(param, "placeholder", None),
        on_commit=lambda val, pname=p_name, fallback=param: update_param_fn(_live(pname, fallback), val),
        on_interactive=(
            (lambda val, pname=p_name, fallback=param: interactive_fn(_live(pname, fallback), val))
            if interactive_fn is not None
            else None
        ),
        on_action=(lambda pname=p_name: action_fn(pname)) if action_fn is not None else None,
        parent=parent,
    )
