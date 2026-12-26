"""
Houdini-style OpenColorIO (OCIO) Editor dialog for USD Composer.
Allows editing Render Working Space, View Transform, and File Ingestion Rules.
"""

from typing import List, Dict
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QFormLayout,
    QGroupBox,
    QLabel,
    QComboBox,
    QTableWidget,
    QTableWidgetItem,
    QPushButton,
    QHeaderView,
    QMessageBox,
)

from usd_composer.core.color_manager import ColorManager


class OCIOEditorDialog(QDialog):
    """
    OCIO Editor dialog matching Houdini Solaris exact layout and file rules behaviour.
    """

    rules_applied = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("OCIO Editor")
        self.resize(780, 540)
        self.setMinimumSize(640, 420)
        self.color_mgr = ColorManager.get_instance()

        self._setup_ui()
        self._load_current_settings()

    def _setup_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(12)

        # 1. Color Transform Group
        ct_group = QGroupBox("Color Transform", self)
        ct_group.setStyleSheet(
            "QGroupBox { font-weight: bold; border: 1px solid #3d3d3d; border-radius: 4px; margin-top: 10px; padding-top: 10px; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #ddd; }"
        )
        ct_layout = QFormLayout(ct_group)
        ct_layout.setContentsMargins(12, 12, 12, 12)
        ct_layout.setSpacing(8)

        self.working_space_combo = QComboBox(ct_group)
        self.working_space_combo.setMinimumHeight(24)
        for ws in self.color_mgr.get_available_working_spaces():
            self.working_space_combo.addItem(ws)
        ct_layout.addRow("Render Working Space", self.working_space_combo)

        self.view_transform_combo = QComboBox(ct_group)
        self.view_transform_combo.setMinimumHeight(24)
        for vt in self.color_mgr.get_views():
            self.view_transform_combo.addItem(vt)
        ct_layout.addRow("View Transform", self.view_transform_combo)

        main_layout.addWidget(ct_group)

        # 2. File Rules Group
        fr_group = QGroupBox("File Rules", self)
        fr_group.setStyleSheet(
            "QGroupBox { font-weight: bold; border: 1px solid #3d3d3d; border-radius: 4px; margin-top: 10px; padding-top: 10px; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #ddd; }"
        )
        fr_layout = QVBoxLayout(fr_group)
        fr_layout.setContentsMargins(12, 12, 12, 12)
        fr_layout.setSpacing(6)

        desc_label = QLabel(
            "Maps file extensions/patterns to color spaces. Drag rules up ordown to set priority. "
            "Click the an extension, pattern, or regex to edit it. Setting a regex clears the extension and pattern fields. "
            "You cannot edit a rule's name or color space once created.",
            fr_group,
        )
        desc_label.setStyleSheet("color: #8e8e8e; font-size: 8pt; font-weight: normal;")
        desc_label.setWordWrap(True)
        fr_layout.addWidget(desc_label)

        # Table & Action buttons layout
        tbl_container = QHBoxLayout()
        tbl_container.setSpacing(8)

        self.rules_table = QTableWidget(fr_group)
        self.rules_table.setColumnCount(5)
        self.rules_table.setHorizontalHeaderLabels(["Name", "Pattern", "Extension", "Regex", "Color Space"])
        self.rules_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.rules_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Interactive)
        self.rules_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.rules_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Interactive)
        self.rules_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.rules_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.rules_table.setSelectionMode(QTableWidget.SingleSelection)
        self.rules_table.verticalHeader().setDefaultSectionSize(24)
        self.rules_table.setStyleSheet(
            """
            QTableWidget {
                background: #1e1e1e;
                alternate-background-color: #242424;
                border: 1px solid #383838;
                gridline-color: #2d2d2d;
                color: #e0e0e0;
                font-size: 8pt;
            }
            QHeaderView::section {
                background: #2a2a2a;
                color: #aaa;
                border: 1px solid #383838;
                padding: 3px 6px;
                font-weight: bold;
                font-size: 7.5pt;
            }
            QTableWidget::item:selected {
                background: #e57e25;
                color: #ffffff;
            }
            """
        )
        self.rules_table.setAlternatingRowColors(True)
        self.rules_table.cellChanged.connect(self._on_cell_changed)
        tbl_container.addWidget(self.rules_table)

        # Side button strip for reordering & editing
        side_strip = QVBoxLayout()
        side_strip.setSpacing(4)

        btn_style = """
            QPushButton {
                background: #2a2a2a;
                border: 1px solid #444;
                color: #ccc;
                font-size: 8pt;
                padding: 4px 8px;
                border-radius: 3px;
                min-width: 75px;
            }
            QPushButton:hover {
                background: #383838;
                color: #fff;
                border-color: #666;
            }
        """

        self.btn_move_up = QPushButton("▲ Up", fr_group)
        self.btn_move_up.setStyleSheet(btn_style)
        self.btn_move_up.clicked.connect(self._move_rule_up)
        side_strip.addWidget(self.btn_move_up)

        self.btn_move_down = QPushButton("▼ Down", fr_group)
        self.btn_move_down.setStyleSheet(btn_style)
        self.btn_move_down.clicked.connect(self._move_rule_down)
        side_strip.addWidget(self.btn_move_down)

        side_strip.addSpacing(8)

        self.btn_add_rule = QPushButton("+ Add Rule", fr_group)
        self.btn_add_rule.setStyleSheet(btn_style)
        self.btn_add_rule.clicked.connect(self._add_rule)
        side_strip.addWidget(self.btn_add_rule)

        self.btn_remove_rule = QPushButton("- Remove", fr_group)
        self.btn_remove_rule.setStyleSheet(btn_style)
        self.btn_remove_rule.clicked.connect(self._remove_rule)
        side_strip.addWidget(self.btn_remove_rule)

        side_strip.addStretch()

        self.btn_reset_defaults = QPushButton("Reset Rules", fr_group)
        self.btn_reset_defaults.setStyleSheet(btn_style)
        self.btn_reset_defaults.clicked.connect(self._reset_default_rules)
        side_strip.addWidget(self.btn_reset_defaults)

        tbl_container.addLayout(side_strip)
        fr_layout.addLayout(tbl_container)
        main_layout.addWidget(fr_group, 1)

        # 3. Bottom Action Buttons
        bot_bar = QHBoxLayout()
        bot_bar.addStretch()

        self.btn_apply = QPushButton("Apply", self)
        self.btn_apply.setStyleSheet(btn_style)
        self.btn_apply.clicked.connect(self._apply)
        bot_bar.addWidget(self.btn_apply)

        self.btn_ok = QPushButton("OK", self)
        self.btn_ok.setStyleSheet(
            btn_style.replace("background: #2a2a2a;", "background: #e57e25; font-weight: bold; color: #fff;")
        )
        self.btn_ok.clicked.connect(self._ok)
        bot_bar.addWidget(self.btn_ok)

        self.btn_cancel = QPushButton("Cancel", self)
        self.btn_cancel.setStyleSheet(btn_style)
        self.btn_cancel.clicked.connect(self.reject)
        bot_bar.addWidget(self.btn_cancel)

        main_layout.addLayout(bot_bar)

    def _load_current_settings(self):
        # Working Space
        ws_idx = self.working_space_combo.findText(self.color_mgr.render_working_space)
        if ws_idx >= 0:
            self.working_space_combo.setCurrentIndex(ws_idx)

        # View Transform
        vt_idx = self.view_transform_combo.findText(self.color_mgr.active_view)
        if vt_idx >= 0:
            self.view_transform_combo.setCurrentIndex(vt_idx)

        # File Rules
        self._populate_table(self.color_mgr.file_rules)

    def _populate_table(self, rules: List[Dict[str, str]]):
        self.rules_table.blockSignals(True)
        self.rules_table.setRowCount(len(rules))
        available_cs = self.color_mgr.get_available_colorspaces()

        for row, r in enumerate(rules):
            name = r.get("name", "")
            pattern = r.get("pattern", "")
            ext = r.get("extension", "")
            regex = r.get("regex", "")
            cs = r.get("colorspace", "sRGB Encoded Rec.709 (sRGB)")

            is_default = (name == "Default")

            # 0. Name
            display_name = f"≡  {name}" if not is_default else name
            item_name = QTableWidgetItem(display_name)
            item_name.setData(Qt.UserRole, name)
            if is_default:
                f = item_name.font()
                f.setItalic(True)
                item_name.setFont(f)
                item_name.setForeground(QColor("#888"))
                item_name.setFlags(item_name.flags() & ~Qt.ItemIsEditable)
            self.rules_table.setItem(row, 0, item_name)

            # 1. Pattern
            item_pat = QTableWidgetItem(pattern)
            if is_default:
                item_pat.setFlags(item_pat.flags() & ~Qt.ItemIsEditable)
            self.rules_table.setItem(row, 1, item_pat)

            # 2. Extension
            item_ext = QTableWidgetItem(ext)
            if is_default:
                item_ext.setFlags(item_ext.flags() & ~Qt.ItemIsEditable)
            self.rules_table.setItem(row, 2, item_ext)

            # 3. Regex
            item_regex = QTableWidgetItem(regex)
            if is_default:
                item_regex.setFlags(item_regex.flags() & ~Qt.ItemIsEditable)
            self.rules_table.setItem(row, 3, item_regex)

            # 4. Color Space Combo
            cs_combo = QComboBox()
            cs_combo.setStyleSheet(
                "background: #252525; border: 1px solid #444; color: #ddd; font-size: 8pt; padding: 1px 4px;"
            )
            for c in available_cs:
                cs_combo.addItem(c)
            idx = cs_combo.findText(cs)
            if idx >= 0:
                cs_combo.setCurrentIndex(idx)
            else:
                cs_combo.addItem(cs)
                cs_combo.setCurrentText(cs)
            cs_combo.currentTextChanged.connect(self._on_combo_changed)
            self.rules_table.setCellWidget(row, 4, cs_combo)

        self.rules_table.blockSignals(False)

    def _on_cell_changed(self, row: int, col: int):
        # Setting regex clears pattern & extension like Houdini
        if col == 3:
            item_regex = self.rules_table.item(row, 3)
            if item_regex and item_regex.text().strip():
                self.rules_table.blockSignals(True)
                item_pat = self.rules_table.item(row, 1)
                item_ext = self.rules_table.item(row, 2)
                if item_pat:
                    item_pat.setText("")
                if item_ext:
                    item_ext.setText("")
                self.rules_table.blockSignals(False)

    def _on_combo_changed(self, _):
        pass

    def _extract_rules_from_table(self) -> List[Dict[str, str]]:
        rules = []
        for r in range(self.rules_table.rowCount()):
            name_it = self.rules_table.item(r, 0)
            pat_it = self.rules_table.item(r, 1)
            ext_it = self.rules_table.item(r, 2)
            reg_it = self.rules_table.item(r, 3)
            cs_w = self.rules_table.cellWidget(r, 4)

            name = (name_it.text().lstrip("≡ ").strip() or name_it.data(Qt.UserRole) or "") if name_it else ""
            pattern = pat_it.text() if pat_it else ""
            extension = ext_it.text() if ext_it else ""
            regex = reg_it.text() if reg_it else ""
            colorspace = cs_w.currentText() if isinstance(cs_w, QComboBox) else "sRGB Encoded Rec.709 (sRGB)"

            rules.append({
                "name": name,
                "pattern": pattern,
                "extension": extension,
                "regex": regex,
                "colorspace": colorspace,
            })
        return rules

    def _move_rule_up(self):
        row = self.rules_table.currentRow()
        if row <= 0:
            return
        rules = self._extract_rules_from_table()
        # Do not move if it's default or swapping past default
        if rules[row].get("name") == "Default":
            return
        rules[row - 1], rules[row] = rules[row], rules[row - 1]
        self._populate_table(rules)
        self.rules_table.selectRow(row - 1)

    def _move_rule_down(self):
        row = self.rules_table.currentRow()
        if row < 0 or row >= self.rules_table.rowCount() - 1:
            return
        rules = self._extract_rules_from_table()
        # Default rule must always remain at the very bottom
        if rules[row].get("name") == "Default" or rules[row + 1].get("name") == "Default":
            return
        rules[row], rules[row + 1] = rules[row + 1], rules[row]
        self._populate_table(rules)
        self.rules_table.selectRow(row + 1)

    def _add_rule(self):
        rules = self._extract_rules_from_table()
        # Insert before Default rule
        new_rule = {
            "name": f"rule_{len(rules)}",
            "pattern": "*",
            "extension": "png",
            "regex": "",
            "colorspace": "sRGB Encoded Rec.709 (sRGB)",
        }
        if rules and rules[-1].get("name") == "Default":
            rules.insert(len(rules) - 1, new_rule)
            ins_row = len(rules) - 2
        else:
            rules.append(new_rule)
            ins_row = len(rules) - 1
        self._populate_table(rules)
        self.rules_table.selectRow(ins_row)

    def _remove_rule(self):
        row = self.rules_table.currentRow()
        if row < 0:
            return
        rules = self._extract_rules_from_table()
        if rules[row].get("name") == "Default":
            QMessageBox.information(self, "Rule Protection", "The Default fallback rule cannot be removed.")
            return
        rules.pop(row)
        self._populate_table(rules)
        if row < len(rules):
            self.rules_table.selectRow(row)

    def _reset_default_rules(self):
        res = QMessageBox.question(
            self,
            "Reset OCIO Rules",
            "Reset all color rules to Houdini default patterns?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if res == QMessageBox.Yes:
            self._populate_table(self.color_mgr.HOUDINI_FILE_RULES)

    def _apply(self):
        ws = self.working_space_combo.currentText()
        vt = self.view_transform_combo.currentText()
        rules = self._extract_rules_from_table()

        self.color_mgr.set_render_working_space(ws, notify=False)
        self.color_mgr.set_display_and_view(self.color_mgr.active_display, vt, notify=False)
        self.color_mgr.set_file_rules(rules, notify=True)
        try:
            from usd_composer.core.preferences import PreferencesManager
            prefs = PreferencesManager.get_instance()
            prefs.set("ocio.working_space", ws, save_now=False)
            prefs.set("ocio.active_view", vt, save_now=False)
            prefs.set("ocio.file_rules", rules, save_now=True)
        except Exception:
            pass
        self.rules_applied.emit()

    def _ok(self):
        self._apply()
        self.accept()
