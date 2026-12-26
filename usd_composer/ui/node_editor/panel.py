"""
Unified Diveable Node Editor Panel.

Hosts the Stage (LOP) `NodeView` at root (`stage`) and smoothly dives into nested
networks such as `MaterialLibraryNode` (`stage / materiallibrary1`) and its
`MaterialBuilder` shader graphs (`stage / materiallibrary1 / mtlxmaterial1`)
using a shared Houdini-style breadcrumb bar and right-aligned Jump-Up (`↑`) button.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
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

from usd_composer.ui.material_network.panel import MaterialNetworkPanel
from usd_composer.ui.node_editor.view import NodeView


def is_diveable_stage_node(node) -> bool:
    """Returns True if `node` can be dived into from the Stage Node Editor."""
    if node is None:
        return False
    if getattr(node, "is_diveable", False):
        return True
    return getattr(node, "node_type", "") == "material_library"


class NodeEditorPanel(QWidget):
    """
    Unified Houdini Solaris-style Node Editor with multi-level dive-in breadcrumbs:
      - Level 0: `stage` (`NodeView`)
      - Level 1: `stage / <material_library>` (`MaterialNetworkPanel` Builder overview)
      - Level 2: `stage / <material_library> / <builder>` (`MaterialNetworkPanel` Shader graph)
    """

    node_selected = Signal(object)               # Stage node_id (str | None)
    material_selection_changed = Signal(object)  # MaterialBuilder | ShaderNodeInstance | None
    material_graph_modified = Signal(object)     # MaterialLibraryNode

    def __init__(
        self,
        graph,
        undo_stack=None,
        shared_scene=None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.graph = graph
        self.undo_stack = undo_stack
        self._current_lib_node = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # --- Unified Top Breadcrumb Bar ---
        self.top_bar = QFrame(self)
        self.top_bar.setFixedHeight(26)
        self.top_bar.setStyleSheet("""
            QFrame {
                background-color: #222222;
                border-bottom: 1px solid #141414;
            }
            QPushButton#CrumbBtn {
                background: transparent;
                border: none;
                color: #c8c8c8;
                font-size: 8.5pt;
                font-weight: bold;
                padding: 2px 5px;
            }
            QPushButton#CrumbBtn:hover {
                color: #e57e25;
            }
            QPushButton#CrumbActiveBtn {
                background: transparent;
                border: none;
                color: #e57e25;
                font-size: 8.5pt;
                font-weight: bold;
                padding: 2px 5px;
            }
            QLabel#CrumbSep {
                color: #666666;
                border: none;
                font-size: 8.5pt;
                padding: 0px 1px;
            }
            QToolButton#NetToolBtn {
                background-color: #2d2d2d;
                color: #e0e0e0;
                border: 1px solid #444444;
                border-radius: 3px;
                font-size: 9pt;
                font-weight: bold;
                padding: 1px 6px;
                min-height: 18px;
            }
            QToolButton#NetToolBtn:hover:enabled {
                background-color: #3d2c1e;
                border-color: #e57e25;
                color: #ffffff;
            }
            QToolButton#NetToolBtn:disabled {
                background-color: #1f1f1f;
                color: #555555;
                border-color: #2a2a2a;
            }
        """)

        hbar = QHBoxLayout(self.top_bar)
        hbar.setContentsMargins(6, 2, 6, 2)
        hbar.setSpacing(2)

        self.btn_root_crumb = QPushButton("stage", self.top_bar)
        self.btn_root_crumb.setObjectName("CrumbActiveBtn")
        self.btn_root_crumb.setCursor(Qt.PointingHandCursor)
        self.btn_root_crumb.clicked.connect(self.jump_to_root)
        hbar.addWidget(self.btn_root_crumb)

        self.lbl_sep1 = QLabel("/", self.top_bar)
        self.lbl_sep1.setObjectName("CrumbSep")
        hbar.addWidget(self.lbl_sep1)

        self.btn_lib_crumb = QPushButton("", self.top_bar)
        self.btn_lib_crumb.setObjectName("CrumbBtn")
        self.btn_lib_crumb.setCursor(Qt.PointingHandCursor)
        self.btn_lib_crumb.clicked.connect(self._jump_to_library_level)
        hbar.addWidget(self.btn_lib_crumb)

        self.lbl_sep2 = QLabel("/", self.top_bar)
        self.lbl_sep2.setObjectName("CrumbSep")
        hbar.addWidget(self.lbl_sep2)

        self.btn_builder_crumb = QPushButton("", self.top_bar)
        self.btn_builder_crumb.setObjectName("CrumbActiveBtn")
        hbar.addWidget(self.btn_builder_crumb)

        hbar.addStretch(1)

        self.btn_add = QToolButton(self.top_bar)
        self.btn_add.setObjectName("NetToolBtn")
        self.btn_add.setText("+")
        self.btn_add.setToolTip("Add Node (Tab)")
        self.btn_add.clicked.connect(self._on_add_clicked)
        hbar.addWidget(self.btn_add)

        self.btn_layout = QToolButton(self.top_bar)
        self.btn_layout.setObjectName("NetToolBtn")
        self.btn_layout.setText("Layout")
        self.btn_layout.setToolTip("Auto-Layout Left-to-Right (L)")
        self.btn_layout.clicked.connect(lambda: self.material_panel.scene.auto_layout_active())
        hbar.addWidget(self.btn_layout)

        self.btn_up = QToolButton(self.top_bar)
        self.btn_up.setObjectName("NetToolBtn")
        self.btn_up.setText("↑")
        self.btn_up.setToolTip("Jump Up One Level (U)")
        self.btn_up.clicked.connect(self.jump_up)
        hbar.addWidget(self.btn_up)

        root.addWidget(self.top_bar)

        # --- Stacked Network Canvases ---
        self.stack_host = QWidget(self)
        self.stack = QStackedLayout(self.stack_host)
        self.stack.setContentsMargins(0, 0, 0, 0)

        # Page 0: Stage NodeView
        self.stage_view = NodeView(
            graph,
            undo_stack=undo_stack,
            parent=self.stack_host,
            shared_scene=shared_scene,
        )
        self.stack.addWidget(self.stage_view)

        # Page 1: Nested Material Network (reuses MaterialNetworkPanel with its inner header hidden)
        self.material_panel = MaterialNetworkPanel(self.stack_host)
        self.material_panel.top_bar.hide()
        self.material_panel.scene.undo_stack = undo_stack
        self.stack.addWidget(self.material_panel)

        root.addWidget(self.stack_host, 1)

        # Wire signals
        self.stage_view.node_selected.connect(self.node_selected.emit)
        self.stage_view.node_dive_requested.connect(self.dive_into_stage_node_id)

        self.material_panel.selection_changed.connect(self.material_selection_changed.emit)
        self.material_panel.graph_modified.connect(self._on_material_graph_modified)
        self.material_panel.scene.dive_requested.connect(self._on_builder_dived)
        # Re-route jump_up from inside MaterialNetworkView ('U' / Backspace) to unified jump_up
        try:
            self.material_panel.scene.jump_up_requested.disconnect()
        except (RuntimeError, TypeError):
            pass
        self.material_panel.scene.jump_up_requested.connect(self.jump_up)

        self.stack.setCurrentIndex(0)
        self.refresh_breadcrumbs()

    # ------------------------------------------------------------------
    # Properties & Inspection Helpers
    # ------------------------------------------------------------------
    @property
    def current_library_node(self):
        return self._current_lib_node

    @property
    def is_in_stage(self) -> bool:
        return self.stack.currentIndex() == 0

    def get_breadcrumb_path(self) -> str:
        """Returns the current path string, e.g. 'stage', 'stage/materiallibrary1', 'stage/materiallibrary1/mtlxmaterial1'."""
        if self.stack.currentIndex() == 0 or self._current_lib_node is None:
            return "stage"
        parts = ["stage", str(self._current_lib_node.name)]
        bid = self.material_panel.active_builder_id
        if bid and bid in self._current_lib_node.material_network.builders:
            parts.append(str(self._current_lib_node.material_network.builders[bid].name))
        return "/".join(parts)

    def get_active_focus_widget(self) -> QWidget:
        if self.stack.currentIndex() == 1:
            return self.material_panel.view
        return self.stage_view

    # ------------------------------------------------------------------
    # Multi-Level Dive & Jump Navigation
    # ------------------------------------------------------------------
    def dive_into_stage_node_id(self, node_id: str) -> bool:
        if not self.graph or not node_id:
            return False
        node = self.graph.get_node(node_id)
        return self.dive_into_stage_node(node)

    def dive_into_stage_node(self, node) -> bool:
        if not is_diveable_stage_node(node):
            return False
        self._current_lib_node = node
        self.material_panel.set_material_library(node)
        self.stack.setCurrentIndex(1)
        self.refresh_breadcrumbs()
        self.material_panel.view.setFocus(Qt.OtherFocusReason)
        return True

    def dive_into_builder(self, builder_id: str) -> None:
        if self._current_lib_node is None:
            return
        self.material_panel.dive_into(builder_id)
        self.refresh_breadcrumbs()
        self.material_panel.view.setFocus(Qt.OtherFocusReason)

    def _on_builder_dived(self, _builder_id: str) -> None:
        self.refresh_breadcrumbs()

    def _jump_to_library_level(self) -> None:
        if self._current_lib_node is None:
            self.jump_to_root()
            return
        if self.material_panel.active_builder_id is not None:
            self.material_panel.jump_up()
        self.stack.setCurrentIndex(1)
        self.refresh_breadcrumbs()
        self.material_panel.view.setFocus(Qt.OtherFocusReason)

    def jump_to_root(self) -> None:
        prev_lib = self._current_lib_node
        self._current_lib_node = None
        self.material_panel.set_material_library(None)
        self.stack.setCurrentIndex(0)
        self.refresh_breadcrumbs()
        self.stage_view.setFocus(Qt.OtherFocusReason)
        if prev_lib is not None and self.graph and prev_lib.id in self.graph.nodes:
            self.node_selected.emit(prev_lib.id)

    def jump_up(self) -> None:
        if self.stack.currentIndex() == 0:
            return
        if self.material_panel.active_builder_id is not None:
            # Level 2 (Builder shader graph) -> Level 1 (MaterialLibrary builders)
            self.material_panel.jump_up()
            self.refresh_breadcrumbs()
            self.material_panel.view.setFocus(Qt.OtherFocusReason)
        else:
            # Level 1 (MaterialLibrary builders) -> Level 0 (Stage root)
            self.jump_to_root()

    def refresh_from_library(self) -> None:
        if self._current_lib_node is not None:
            if self.graph and self._current_lib_node.id not in self.graph.nodes:
                self.jump_to_root()
                return
            self.material_panel.refresh_from_library()
        self.refresh_breadcrumbs()

    def refresh_breadcrumbs(self) -> None:
        in_stage = (self.stack.currentIndex() == 0 or self._current_lib_node is None)
        if in_stage:
            self.btn_root_crumb.setObjectName("CrumbActiveBtn")
            self.lbl_sep1.hide()
            self.btn_lib_crumb.hide()
            self.lbl_sep2.hide()
            self.btn_builder_crumb.hide()
            self.btn_add.hide()
            self.btn_layout.hide()
            self.btn_up.setEnabled(False)
            self.btn_up.setToolTip("At Stage Root")
        else:
            self.btn_root_crumb.setObjectName("CrumbBtn")
            self.lbl_sep1.show()
            self.btn_lib_crumb.setText(str(self._current_lib_node.name))
            self.btn_lib_crumb.show()
            self.btn_add.show()
            self.btn_up.setEnabled(True)

            bid = self.material_panel.active_builder_id
            b = self._current_lib_node.material_network.builders.get(bid) if bid else None
            if b is not None:
                self.btn_lib_crumb.setObjectName("CrumbBtn")
                self.lbl_sep2.show()
                self.btn_builder_crumb.setText(str(b.name))
                self.btn_builder_crumb.show()
                self.btn_layout.show()
                self.btn_up.setToolTip(f"Jump Up to {self._current_lib_node.name} (U)")
            else:
                self.btn_lib_crumb.setObjectName("CrumbActiveBtn")
                self.lbl_sep2.hide()
                self.btn_builder_crumb.hide()
                self.btn_layout.hide()
                self.btn_up.setToolTip("Jump Up to stage (U)")

        # Re-polish buttons so QSS objectName styling updates immediately
        for btn in (self.btn_root_crumb, self.btn_lib_crumb, self.btn_builder_crumb):
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _on_add_clicked(self) -> None:
        if self.stack.currentIndex() == 1:
            self.material_panel.view.open_tab_menu()

    def _on_material_graph_modified(self, lib_node) -> None:
        self.refresh_breadcrumbs()
        self.material_graph_modified.emit(lib_node)
