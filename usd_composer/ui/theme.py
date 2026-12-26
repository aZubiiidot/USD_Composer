"""
Houdini Solaris compact dark theme stylesheet (QSS) for USD Composer.
"""

import os


def _combo_arrow_svg_url() -> str:
    return os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "resources",
        "icons",
        "actions",
        "chevron_down.svg",
    ).replace("\\", "/")


HOUDINI_DARK_QSS = """
/* Global Application Style */
QWidget {
    background-color: #262626;
    color: #dadada;
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    font-size: 9pt;
    selection-background-color: #4a7696;
    selection-color: #ffffff;
}

/* Main Window and Splitters */
QMainWindow {
    background-color: #1c1c1c;
}

QSplitter::handle {
    background-color: #161616;
}

QSplitter::handle:horizontal {
    width: 3px;
}

QSplitter::handle:vertical {
    height: 3px;
}

QSplitter::handle:hover {
    background-color: #e57e25;
}

/* Tab Bar (Compact Top Tabs) */
QTabWidget::pane {
    border: 1px solid #181818;
    background: #262626;
    top: -1px;
}

QTabBar {
    background: #1a1a1a;
}

QTabBar::tab {
    background: #1c1c1c;
    color: #969696;
    padding: 2px 8px;
    min-height: 18px;
    max-height: 20px;
    border: 1px solid #121212;
    border-bottom: none;
    margin-right: 1px;
}

QTabBar::tab:selected {
    background: #2b2b2b;
    color: #ffffff;
    border-top: 2px solid #e57e25;
}

QTabBar::tab:hover {
    background: #252525;
    color: #e0e0e0;
}

/* Menus and Toolbars */
QMenuBar {
    background-color: #1a1a1a;
    border-bottom: 1px solid #121212;
    color: #e0e0e0;
}

QMenuBar::item {
    background: transparent;
    color: #e0e0e0;
    padding: 3px 8px;
}

QMenuBar::item:selected {
    background-color: #353535;
    color: #ffffff;
}

QMenu {
    background-color: #242424;
    border: 1px solid #3a3a3a;
    padding: 2px;
}

QMenu::item {
    padding: 3px 20px 3px 16px;
}

QMenu::item:selected {
    background-color: #3d5975;
}

QMenu::separator {
    height: 1px;
    background: #363636;
    margin: 2px 0;
}

/* ScrollBars */
QScrollBar:vertical {
    border: none;
    background: #1c1c1c;
    width: 8px;
    margin: 0px;
}

QScrollBar::handle:vertical {
    background: #424242;
    min-height: 18px;
    border-radius: 3px;
    margin: 1px;
}

QScrollBar::handle:vertical:hover {
    background: #5c5c5c;
}

QScrollBar:horizontal {
    border: none;
    background: #1c1c1c;
    height: 8px;
}

QScrollBar::handle:horizontal {
    background: #424242;
    min-width: 18px;
    border-radius: 3px;
    margin: 1px;
}

QScrollBar::add-line, QScrollBar::sub-line {
    background: none;
    border: none;
}

/* Compact Inputs, Edits & Buttons */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: #1b1b1b;
    border: 1px solid #383838;
    border-radius: 2px;
    padding: 1px 4px;
    min-height: 17px;
    max-height: 20px;
    color: #ffffff;
}

QTextEdit, QPlainTextEdit {
    background-color: #1b1b1b;
    border: 1px solid #383838;
    border-radius: 2px;
    padding: 2px 4px;
    color: #ffffff;
}

QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border: 1px solid #e57e25;
}

QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 17px;
    border-left: 1px solid #323232;
    background-color: #252525;
    border-top-right-radius: 2px;
    border-bottom-right-radius: 2px;
}

QComboBox::down-arrow {
    image: url("__COMBO_ARROW_URL__");
    width: 9px;
    height: 9px;
}

QComboBox QAbstractItemView {
    background-color: #222222;
    color: #dadada;
    border: 1px solid #444444;
    selection-background-color: #3d3024;
    selection-color: #ffffff;
    outline: 0;
    padding: 2px;
}

QComboBox QAbstractItemView::item {
    min-height: 18px;
    max-height: 19px;
    padding: 1px 6px;
}

QPushButton {
    background-color: #343434;
    border: 1px solid #464646;
    border-radius: 2px;
    padding: 1px 8px;
    min-height: 17px;
    color: #efefef;
}

QPushButton:hover {
    background-color: #444444;
    border: 1px solid #5c5c5c;
}

QPushButton:pressed {
    background-color: #222222;
}

QPushButton:checked {
    background-color: #e57e25;
    border-color: #ff9d47;
    color: #ffffff;
}

/* Compact Tree and Table Views */
QTreeView, QTableView, QListView {
    background-color: #1e1e1e;
    alternate-background-color: #232323;
    border: 1px solid #161616;
    gridline-color: #2b2b2b;
    outline: none;
}

QTreeView::item, QTableView::item {
    padding: 0px 2px;
    min-height: 17px;
    max-height: 19px;
    border: none;
}

QTreeView::item:hover, QTableView::item:hover {
    background-color: #2b3947;
}

QTreeView::item:selected, QTableView::item:selected {
    background-color: #385573;
    color: #ffffff;
}

QHeaderView::section {
    background-color: #181818;
    color: #a8a8a8;
    padding: 1px 4px;
    min-height: 18px;
    max-height: 20px;
    border: none;
    border-right: 1px solid #282828;
    border-bottom: 1px solid #282828;
    font-weight: 600;
    font-size: 8pt;
}

/* CheckBox */
QCheckBox {
    spacing: 4px;
}

QCheckBox::indicator {
    width: 13px;
    height: 13px;
    background-color: #1b1b1b;
    border: 1px solid #444444;
    border-radius: 2px;
}

QCheckBox::indicator:checked {
    background-color: #e57e25;
    border-color: #e57e25;
}

/* Horizontal Slider (Houdini style numeric slider) */
QSlider::groove:horizontal {
    height: 4px;
    background-color: #1b1b1b;
    border: 1px solid #383838;
    border-radius: 2px;
}

QSlider::sub-page:horizontal {
    background-color: #e57e25;
    border: 1px solid #b8621a;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background-color: #cfcfcf;
    border: 1px solid #555555;
    width: 10px;
    height: 12px;
    margin: -5px 0px;
    border-radius: 2px;
}

QSlider::handle:horizontal:hover {
    background-color: #ffffff;
    border-color: #e57e25;
}

/* Status Bar & Busy Progress */
QStatusBar {
    background-color: #181818;
    border-top: 1px solid #121212;
    color: #888888;
    max-height: 20px;
    font-size: 8pt;
}

QStatusBar QProgressBar {
    background-color: #121212;
    border: 1px solid #383838;
    border-radius: 2px;
    color: #d8d8d8;
    font-size: 7.5pt;
    max-height: 14px;
    text-align: center;
}

QStatusBar QProgressBar::chunk {
    background-color: #e57e25;
    border-radius: 1px;
}

QStatusBar QLabel#BusyStatusLabel {
    color: #cccccc;
    font-size: 8pt;
    padding: 0px 6px;
}
""".replace("__COMBO_ARROW_URL__", _combo_arrow_svg_url())
