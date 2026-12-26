"""
Material Network Panel with Breadcrumb Header, Right-Side Jump-Up Button, and Empty State.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedLayout,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from usd_composer.core.material_network import BUILDER_TYPE_META
from usd_composer.ui.icon_manager import IconManager
from usd_composer.ui.material_network.scene import MaterialNetworkScene
from usd_composer.ui.material_network.view import MaterialNetworkView


class MaterialNetworkPanel(QWidget):
    """
    Dockable Material Network panel:
    - Displays Builders when a `MaterialLibraryNode` is selected in the Stage Node Editor.
    - Double-click dives into the selected Builder's left-to-right shader graph.
    - Right-aligned Jump-Up (`↑`) button returns to the Builder overview level.
    """

    selection_changed = Signal(object)  # MaterialBuilder | ShaderNodeInstance | None
    graph_modified = Signal(object)     # MaterialLibraryNode

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.current_library_node = None
        self._active_builder_id: Optional[str] = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Top Breadcrumb + Right-Aligned Jump-Up Bar
        self.top_bar = QFrame(self)
        self.top_bar.setFixedHeight(26)
        self.top_bar.setStyleSheet("""
            QFrame {
                background-color: #222222;
                border-bottom: 1px solid #141414;
            }
            QPushButton#BreadcrumbBtn {
                background: transparent;
                border: none;
                color: #d6d6d6;
                font-size: 8.5pt;
                font-weight: bold;
                padding: 2px 6px;
            }
            QPushButton#BreadcrumbBtn:hover {
                color: #e57e25;
            }
            QToolButton#JumpUpBtn {
                background-color: #2d2d2d;
                color: #e0e0e0;
                border: 1px solid #444444;
                border-radius: 3px;
                font-size: 9pt;
                font-weight: bold;
                padding: 1px 6px;
                min-height: 18px;
            }
            QToolButton#JumpUpBtn:hover:enabled {
                background-color: #3d2c1e;
                border-color: #e57e25;
                color: #ffffff;
            }
            QToolButton#JumpUpBtn:disabled {
                background-color: #1f1f1f;
                color: #555555;
                border-color: #2a2a2a;
            }
        """)
        hbar = QHBoxLayout(self.top_bar)
        hbar.setContentsMargins(6, 2, 6, 2)
        hbar.setSpacing(4)

        self.btn_lib_crumb = QPushButton("", self.top_bar)
        self.btn_lib_crumb.setObjectName("BreadcrumbBtn")
        self.btn_lib_crumb.setCursor(Qt.PointingHandCursor)
        self.btn_lib_crumb.clicked.connect(self.jump_up)
        hbar.addWidget(self.btn_lib_crumb)

        self.lbl_sep = QLabel("▸", self.top_bar)
        self.lbl_sep.setStyleSheet("color: #777777; border: none;")
        hbar.addWidget(self.lbl_sep)

        self.lbl_builder_crumb = QLabel("", self.top_bar)
        self.lbl_builder_crumb.setStyleSheet("color: #e57e25; font-size: 8.5pt; font-weight: bold; border: none;")
        hbar.addWidget(self.lbl_builder_crumb)

        hbar.addStretch(1)

        self.btn_add = QToolButton(self.top_bar)
        self.btn_add.setObjectName("JumpUpBtn")
        self.btn_add.setIcon(IconManager.get_icon("material_network/add.svg", 14))
        self.btn_add.setIconSize(QSize(14, 14))
        self.btn_add.setFixedSize(24, 20)
        self.btn_add.setToolTip("Add Node (Tab)")
        self.btn_add.clicked.connect(lambda: self.view.open_tab_menu())
        hbar.addWidget(self.btn_add)

        self.btn_layout = QToolButton(self.top_bar)
        self.btn_layout.setObjectName("JumpUpBtn")
        self.btn_layout.setIcon(IconManager.get_icon("material_network/auto_layout.svg", 14))
        self.btn_layout.setIconSize(QSize(14, 14))
        self.btn_layout.setFixedSize(24, 20)
        self.btn_layout.setToolTip("Auto-Layout Left-to-Right (L)")
        self.btn_layout.clicked.connect(lambda: self.scene.auto_layout_active())
        hbar.addWidget(self.btn_layout)

        self.btn_up = QToolButton(self.top_bar)
        self.btn_up.setObjectName("JumpUpBtn")
        self.btn_up.setIcon(IconManager.get_icon("material_network/jump_up.svg", 14))
        self.btn_up.setIconSize(QSize(14, 14))
        self.btn_up.setFixedSize(24, 20)
        self.btn_up.setToolTip("Jump Up to Material Library (U)")
        self.btn_up.clicked.connect(self.jump_up)
        hbar.addWidget(self.btn_up)

        root.addWidget(self.top_bar)

        # Stacked content: 0 = Empty hint, 1 = Interactive Graph View
        self.stack_host = QWidget(self)
        self.stack = QStackedLayout(self.stack_host)
        self.stack.setContentsMargins(0, 0, 0, 0)

        self.empty_label = QLabel(
            "Select a Material Library node in the Node Editor to view or build its Material Network.",
            self.stack_host,
        )
        self.empty_label.setAlignment(Qt.AlignCenter)
        self.empty_label.setWordWrap(True)
        self.empty_label.setStyleSheet("background-color: #181818; color: #7e7e7e; font-size: 9pt; padding: 24px;")
        self.stack.addWidget(self.empty_label)

        self.scene = MaterialNetworkScene(self)
        self.view = MaterialNetworkView(self.scene, self.stack_host)
        self.stack.addWidget(self.view)

        root.addWidget(self.stack_host, 1)

        self.scene.selection_changed.connect(self.selection_changed.emit)
        self.scene.dive_requested.connect(self.dive_into)
        self.scene.jump_up_requested.connect(self.jump_up)
        self.scene.graph_modified.connect(self._on_scene_graph_modified)

        self._update_header()

    @property
    def active_builder_id(self) -> Optional[str]:
        return self._active_builder_id

    def set_material_library(self, node) -> None:
        if node is not None and getattr(node, "node_type", "") != "material_library":
            node = None
        if node is not self.current_library_node:
            self._active_builder_id = None
        self.current_library_node = node
        self.scene.set_context(node, self._active_builder_id)
        self._update_header()

    def dive_into(self, builder_id: str) -> None:
        if self.current_library_node is None:
            return
        if builder_id not in self.current_library_node.material_network.builders:
            return
        self._active_builder_id = builder_id
        self.scene.set_context(self.current_library_node, builder_id)
        self._update_header()
        self.view.frame_all()

    def jump_up(self) -> None:
        if self._active_builder_id is None:
            return
        self._active_builder_id = None
        self.scene.set_context(self.current_library_node, None)
        self._update_header()

    def refresh_from_library(self) -> None:
        if self.current_library_node is None:
            return
        self.scene.set_context(self.current_library_node, self._active_builder_id)
        self._update_header()

    def _on_scene_graph_modified(self) -> None:
        self._update_header()
        if self.current_library_node is not None:
            self.graph_modified.emit(self.current_library_node)

    def _update_header(self) -> None:
        has_lib = self.current_library_node is not None
        self.stack.setCurrentIndex(1 if has_lib else 0)
        self.btn_add.setEnabled(has_lib)

        if not has_lib:
            self.btn_lib_crumb.setText("Material Network")
            self.lbl_sep.setVisible(False)
            self.lbl_builder_crumb.setVisible(False)
            self.btn_up.setEnabled(False)
            self.btn_layout.setVisible(False)
            return

        self.btn_lib_crumb.setText(self.current_library_node.name)
        builder = self.scene.get_active_builder()
        if builder is not None:
            nice_type = BUILDER_TYPE_META.get(builder.builder_type, (builder.builder_type, "#e57e25"))[0]
            self.lbl_sep.setVisible(True)
            self.lbl_builder_crumb.setVisible(True)
            self.lbl_builder_crumb.setText(f"{builder.name}  [{nice_type}]")
            self.btn_up.setEnabled(True)
            self.btn_layout.setVisible(True)
        else:
            self.lbl_sep.setVisible(False)
            self.lbl_builder_crumb.setVisible(False)
            self.btn_up.setEnabled(False)
            self.btn_layout.setVisible(False)
